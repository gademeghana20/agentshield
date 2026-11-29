"""Report how much memory the running containers needed at their peak, and whether the API fits a 512 MB free hosting tier.

    python3 scripts/report_container_memory.py     # run after `docker compose up` and the smoke test (which runs real scans)

It reads each container's own memory counters from inside the container (Linux cgroups: memory.peak on cgroup v2, or the older
max_usage_in_bytes on cgroup v1), prints a small table and, in GitHub Actions, adds it to the run's summary page. It only reports:
it always exits 0, so it never fails a build. The free-tier question is the reason it exists: the API must stay under 512 MB.
"""

import os
import subprocess
import sys
from collections.abc import Callable

SERVICES = ("api", "dashboard")
FREE_TIER_MB = 512
COMFORTABLE_MB = 450  # leaves room for traffic spikes and for Linux and Windows differing
PEAK = "cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null"
CURRENT = "cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null"

Runner = Callable[[list[str]], str]


def run_command(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def read_mb(service: str, counter: str, run: Runner = run_command) -> float | None:
    """One counter of one compose service, in MB, or None when it cannot be read (no container, no cgroup file)."""
    out = run(["docker", "compose", "exec", "-T", service, "sh", "-c", counter]).strip()
    return int(out) / 2**20 if out.isdigit() else None


def verdict(peak_mb: float | None) -> str:
    if peak_mb is None:
        return "unknown (the counter could not be read)"
    if peak_mb < COMFORTABLE_MB:
        return f"fits a {FREE_TIER_MB} MB free tier with room to spare"
    if peak_mb < FREE_TIER_MB:
        return f"fits a {FREE_TIER_MB} MB free tier, but only just"
    return f"does NOT fit a {FREE_TIER_MB} MB free tier"


def report(run: Runner = run_command) -> str:
    lines = ["## Container memory", "", "| Container | Now | Peak | 512 MB free tier |", "|---|---|---|---|"]
    for service in SERVICES:
        now, peak = read_mb(service, CURRENT, run), read_mb(service, PEAK, run)
        shown = [f"{value:.0f} MB" if value is not None else "?" for value in (now, peak)]
        lines.append(f"| {service} | {shown[0]} | {shown[1]} | {verdict(peak) if service == 'api' else '-'} |")
    lines += ["", "Measured after the smoke test, which runs real scans of all three demo chatbots (so the personal-data finder has loaded).",
              "It is one run on GitHub's Linux machine: a busier service can need more."]
    return "\n".join(lines) + "\n"


def main(run: Runner = run_command) -> int:
    text = report(run)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
