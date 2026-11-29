"""The container memory report: reading the counters, the free-tier verdict, and that it never fails a build."""

import pytest

from scripts import report_container_memory as memory

MB = 2**20


def fake(values: dict[tuple[str, str], str]):
    """A stand-in for `docker compose exec`: answers by (service, which counter)."""
    calls = []

    def run(command):
        calls.append(command)
        service, counter = command[4], ("peak" if "peak" in command[-1] or "max_usage" in command[-1] else "now")
        return values.get((service, counter), "")

    run.calls = calls
    return run


@pytest.mark.parametrize("peak_mb, expected", [(300, "with room to spare"), (449.9, "with room to spare"), (450, "but only just"),
                                              (511.9, "but only just"), (512, "does NOT fit"), (1065, "does NOT fit"), (None, "unknown")])
def test_the_verdict_against_a_512_mb_free_tier(peak_mb, expected):
    assert expected in memory.verdict(peak_mb)


def test_the_counters_are_read_inside_each_container_and_converted_to_mb():
    run = fake({("api", "peak"): str(420 * MB), ("api", "now"): str(380 * MB), ("dashboard", "peak"): str(190 * MB), ("dashboard", "now"): f"{150 * MB}\n"})
    text = memory.report(run)
    assert "| api | 380 MB | 420 MB | fits a 512 MB free tier with room to spare |" in text
    assert "| dashboard | 150 MB | 190 MB | - |" in text
    assert all(call[:5] == ["docker", "compose", "exec", "-T", call[4]] for call in run.calls)


def test_both_cgroup_versions_are_tried():
    assert "memory.peak" in memory.PEAK and "memory.max_usage_in_bytes" in memory.PEAK  # cgroup v2, then v1
    assert "memory.current" in memory.CURRENT and "memory.usage_in_bytes" in memory.CURRENT


@pytest.mark.parametrize("answer", ["", "cat: no such file", "max", "-5"])
def test_an_unreadable_counter_is_shown_as_unknown_not_as_a_crash(answer):
    run = fake({("api", "peak"): answer, ("api", "now"): answer})
    text = memory.report(run)
    assert "| api | ? | ? | unknown (the counter could not be read) |" in text


def test_it_writes_to_the_actions_summary_and_always_exits_0(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert memory.main(fake({("api", "peak"): str(900 * MB)})) == 0  # even when the API does not fit, the build is not failed
    assert "does NOT fit" in summary.read_text(encoding="utf-8")
    assert "## Container memory" in capsys.readouterr().out


def test_without_docker_at_all_it_still_reports_and_exits_0(monkeypatch):
    monkeypatch.setattr(memory.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("docker")))
    assert memory.main() == 0
