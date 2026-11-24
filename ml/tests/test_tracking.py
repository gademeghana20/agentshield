import getpass
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from ml import tracking
from ml.training import experiments

ROOT = Path(__file__).resolve().parents[2]
SHA = "f2efde7e0f506389413540bedae37baf338d4604cdd9b771a7e3e2b6076f0bde"
LABELS = ("benign", "prompt_injection", "jailbreak", "sensitive_info_extraction", "unsafe_request")


def stat(mean, std=0.01):
    return {"mean": mean, "std": std}


def entry(f1, diff, verdict, description="a candidate"):
    return {
        "description": description, "seconds": 1.5, "verdict": verdict,
        "summary": {"macro_f1": stat(f1), "accuracy": stat(f1 + 0.01), "attack_recall": stat(0.9), "attack_false_positive_rate": stat(0.05),
                    "recall_per_class": {label: 0.8 for label in LABELS}},
        "difference_vs_baseline": {"observed": diff, "low": diff - 0.02, "high": diff + 0.02},
    }


def fake_results(chosen="baseline_lr_word"):
    return {
        "meta": {"dataset_sha256": SHA, "examples_pooled": 428, "repeats": 3, "folds": 5, "seed": 42, "scikit_learn": "1.7.0", "xgboost": "3.0.0", "test_split_used": False},
        "no_skill": {"macro_f1": stat(0.1)},
        "comparison": {"baseline_lr_word": entry(0.80, 0.0, "reference", "the reference"), "lr_c10": entry(0.82, 0.02, "no clear difference", "weaker regularization")},
        "selection": {"chosen": chosen, "reason": "No candidate clearly won."},
    }


def read_back(directory):
    client, _ = tracking.open_store(directory)
    experiment = client.get_experiment_by_name(tracking.EXPERIMENT)
    return client, client.search_runs([experiment.experiment_id], max_results=100)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tracking")
    run_id = tracking.log_comparison(fake_results(), directory)
    return directory, run_id


# ---- what is recorded --------------------------------------------------------------------------------------------

def test_one_parent_and_one_child_per_candidate_are_recorded(recorded):
    directory, run_id = recorded
    _, runs = read_back(directory)
    assert len(runs) == 3
    parents = [r for r in runs if r.data.tags["kind"] == "model_comparison"]
    children = [r for r in runs if r.data.tags["kind"] == "candidate"]
    assert [p.info.run_id for p in parents] == [run_id] and {c.data.tags["mlflow.parentRunId"] for c in children} == {run_id}
    assert {c.info.run_name for c in children} == {"baseline_lr_word", "lr_c10"} and all(r.info.status == "FINISHED" for r in runs)


def test_the_parent_records_data_settings_versions_and_the_decision(recorded):
    directory, run_id = recorded
    client, _ = read_back(directory)
    run = client.get_run(run_id)
    params = run.data.params
    assert params["dataset_sha256"] == SHA and params["examples_pooled"] == "428" and params["seed"] == "42" and params["test_split_used"] == "False"
    assert params["scikit_learn"] == "1.7.0" and params["python"] and "git_commit" in params and "git_uncommitted_changes" in params
    assert params["selection_reason"] == "No candidate clearly won." and run.data.tags["chosen_model"] == "baseline_lr_word"
    assert run.data.metrics["candidates"] == 2 and run.data.metrics["no_skill_macro_f1_mean"] == 0.1


def test_the_full_result_is_stored_with_the_parent(recorded):
    directory, run_id = recorded
    client, _ = read_back(directory)
    stored = client.list_artifacts(run_id)
    assert [a.path for a in stored] == ["model_comparison.json"]
    local = client.download_artifacts(run_id, "model_comparison.json")
    assert json.loads(Path(local).read_text(encoding="utf-8")) == fake_results()


def test_each_candidate_records_scores_with_spread_and_the_difference_interval(recorded):
    directory, _ = recorded
    _, runs = read_back(directory)
    child = next(r for r in runs if r.info.run_name == "lr_c10")
    m = child.data.metrics
    assert m["macro_f1_mean"] == 0.82 and m["macro_f1_std"] == 0.01 and m["attack_recall_mean"] == 0.9
    assert (m["diff_macro_f1_observed"], m["diff_macro_f1_low"], m["diff_macro_f1_high"]) == (0.02, 0.0, 0.04)
    assert m["recall_jailbreak"] == 0.8 and m["seconds"] == 1.5
    assert child.data.tags["verdict"] == "no clear difference" and child.data.tags["chosen"] == "False" and child.data.params["dataset_sha256"] == SHA
    assert next(r for r in runs if r.info.run_name == "baseline_lr_word").data.tags["chosen"] == "True"


def test_nothing_recorded_contains_prompts_or_text_beyond_the_fingerprint(recorded):
    directory, _ = recorded
    _, runs = read_back(directory)
    values = [str(v) for r in runs for v in (*r.data.params.values(), *r.data.tags.values())]
    assert all(len(v) < 600 for v in values) and not any("prompt" in v.lower() and len(v) > 100 for v in values)


# ---- nothing personal, nothing outside this machine ----------------------------------------------------------------

def test_the_user_name_and_script_path_are_replaced_with_fixed_text(recorded):
    directory, _ = recorded
    _, runs = read_back(directory)
    for run in runs:
        assert run.data.tags["mlflow.user"] == tracking.FIXED_USER and run.data.tags["mlflow.source.name"] == tracking.FIXED_SOURCE
        everything = " | ".join([*run.data.tags.values(), *run.data.params.values()])
        assert getpass.getuser() not in everything and str(ROOT) not in everything and str(ROOT).replace("\\", "/") not in everything


def test_telemetry_is_switched_off_even_when_the_environment_asks_for_it():
    env = {**os.environ, "MLFLOW_DISABLE_TELEMETRY": "false", "DO_NOT_TRACK": "false", "PYTHONPATH": str(ROOT)}
    code = "import ml.tracking as t; t.load_mlflow(); from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY as M; import os; print(M.get(), os.environ['DO_NOT_TRACK'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "True true", out.stderr[-500:]


def test_no_network_connection_is_attempted_and_the_environments_tracking_address_is_ignored(tmp_path, monkeypatch):
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("a network connection was attempted")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://evil.example:5000")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    run_id = tracking.log_comparison(fake_results(), tmp_path)
    assert attempts == [] and run_id
    assert (tmp_path / "mlflow.db").exists()


def test_the_store_is_a_local_file_and_the_function_has_no_address_parameter(tmp_path):
    import inspect

    assert list(inspect.signature(tracking.log_comparison).parameters) == ["results", "directory"]
    assert tracking.DEFAULT_DIR == ROOT / ".mlflow"
    client, _ = tracking.open_store(tmp_path / "store")
    assert client.tracking_uri.startswith("sqlite:///")


def test_the_tracking_folder_is_ignored_by_git():
    out = subprocess.run(["git", "check-ignore", "-q", ".mlflow/artifacts/model_comparison.json"], cwd=ROOT)
    assert out.returncode == 0


# ---- history, failures, helpers ------------------------------------------------------------------------------------

def test_recording_twice_keeps_both_and_lists_newest_first(tmp_path):
    first = tracking.log_comparison(fake_results(), tmp_path)
    second = tracking.log_comparison(fake_results("lr_c10"), tmp_path)
    listed = tracking.list_comparisons(tmp_path)
    assert [r["run_id"] for r in listed] == [second, first] and listed[0]["chosen_model"] == "lr_c10" and listed[1]["chosen_model"] == "baseline_lr_word"
    assert listed[0]["dataset_sha256"] == SHA and tracking.list_comparisons(tmp_path, limit=1)[0]["run_id"] == second


def test_nothing_recorded_yet_lists_nothing_and_creates_nothing(tmp_path):
    assert tracking.list_comparisons(tmp_path / "empty") == [] and not (tmp_path / "empty").exists()


def test_a_failure_while_recording_marks_the_run_failed(tmp_path, monkeypatch):
    results = fake_results()
    del results["comparison"]["lr_c10"]["summary"]  # breaks the child's metrics
    with pytest.raises(KeyError):
        tracking.log_comparison(results, tmp_path)
    assert tracking.list_comparisons(tmp_path)[0]["status"] == "FAILED"


def test_git_state_fails_soft(monkeypatch):
    def broken(*args, **kwargs):
        raise FileNotFoundError("no git")

    monkeypatch.setattr(subprocess, "run", broken)
    assert tracking.git_state() == {"git_commit": "unknown", "git_uncommitted_changes": "unknown"}


def test_git_state_reports_a_real_commit():
    state = tracking.git_state()
    assert len(state["git_commit"]) == 40 and state["git_uncommitted_changes"] in ("True", "False")


def test_the_cli_lists_runs_and_flags_uncommitted_changes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path)
    assert tracking.main(["x"]) == 0 and "No comparison has been recorded yet" in capsys.readouterr().out
    monkeypatch.setattr(tracking, "git_state", lambda: {"git_commit": "a" * 40, "git_uncommitted_changes": "True"})
    tracking.log_comparison(fake_results(), tmp_path)
    assert tracking.main(["x"]) == 0
    out = capsys.readouterr().out
    assert "chosen=baseline_lr_word" in out and "data=f2efde7e" in out and "commit=aaaaaaaa (uncommitted changes)" in out


# ---- the opt-in flag on the experiment runner ----------------------------------------------------------------------------

def test_without_the_flag_mlflow_is_never_imported():
    code = ("import sys, ml.training.experiments as e\n"
            "e.run_experiments = lambda: " + repr(fake_results()) + "\n"
            "e.render_report = lambda r: 'report'\n"
            "e.main(['x'])\nprint('mlflow' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=ROOT, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr[-500:]


def test_the_flag_records_the_run_after_printing_the_results(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(experiments, "run_experiments", lambda: fake_results())
    monkeypatch.setattr(experiments, "render_report", lambda r: "THE REPORT")
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path)
    assert experiments.main(["x", "--track"]) == 0
    out = capsys.readouterr().out
    assert out.index("THE REPORT") < out.index("Recorded in MLflow") and len(tracking.list_comparisons(tmp_path)) == 1


def test_a_recording_failure_is_reported_but_never_hides_the_results(monkeypatch, capsys):
    monkeypatch.setattr(experiments, "run_experiments", lambda: fake_results())
    monkeypatch.setattr(experiments, "render_report", lambda r: "THE REPORT")
    monkeypatch.setattr(tracking, "log_comparison", lambda results, directory=None: (_ for _ in ()).throw(RuntimeError("disk full")))
    assert experiments.main(["x", "--track"]) == 1
    out = capsys.readouterr().out
    assert "THE REPORT" in out and "TRACKING FAILED (RuntimeError)" in out and "disk full" not in out


def test_a_real_one_candidate_comparison_can_be_recorded(tmp_path):
    results = experiments.run_experiments(repeats=1, folds_per_repeat=3, names=["lr_c10"], n_resamples=50)
    run_id = tracking.log_comparison(results, tmp_path)
    client, runs = read_back(tmp_path)
    assert len(runs) == 3 and client.get_run(run_id).data.params["test_split_used"] == "False"
    child = next(r for r in runs if r.info.run_name == "lr_c10")
    assert child.data.metrics["macro_f1_mean"] == results["comparison"]["lr_c10"]["summary"]["macro_f1"]["mean"]
