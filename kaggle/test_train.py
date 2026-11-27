"""Exercise the kernel's checkpoint and dependency handling without contacting Kaggle."""
import json
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

import train
from src import pipeline


def test_failed_job_preserves_outputs_and_resumes_in_a_clean_session(tmp_path, monkeypatch):
    mounts = tmp_path / "input"
    code = mounts / "re-price-code"
    prepared = mounts / "re-price-prepared-data"
    code.mkdir(parents=True)
    prepared.mkdir()
    with ZipFile(code / "project.bundle", "w") as bundle:
        bundle.writestr("data/processed/feature_registry.csv", "starter")
    for name in ["joined.parquet", "fred.parquet"]:
        (prepared / name).write_bytes(name.encode())
    previous = tmp_path / "first"
    previous.mkdir()
    monkeypatch.chdir(previous)
    monkeypatch.setattr(train, "INPUT", mounts)
    monkeypatch.setattr(train, "WORK", previous)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["train.py", "--quick", "--keep-going"])
    monkeypatch.setattr(pipeline, "STAGES", [(n, [n]) for n in
                        ["features", "eda", "benchmark", "dependent", "feature_store"]])
    monkeypatch.setattr(pipeline, "NEEDS", {"dependent": ["benchmark"], "report_figures": ["benchmark"]})
    calls = []
    fail_refit = True

    def run(command, **kwargs):
        assert kwargs["env"]["RE_QUICK"] == "1"
        stage = command[-1]
        calls.append(stage)
        if stage == "features":
            (train.WORK / "data/processed/feature_registry.csv").write_text("regenerated")
        return SimpleNamespace(returncode=int(stage == "final" and fail_refit))

    monkeypatch.setattr(train.subprocess, "run", run)
    train.main()
    state = json.loads((previous / "run_status.json").read_text())
    assert state["failed"] == ["benchmark"] and state["skipped"] == ["dependent"]
    assert "feature_store" in state["completed"]
    resumed = tmp_path / "next"
    resumed.mkdir()
    monkeypatch.setattr(train, "WORK", resumed)
    sys.argv.extend(["--resume-from", str(previous)])
    registry = previous / "data/processed/feature_registry.csv"
    registry.write_text("truncated")
    with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
        train.main()
    registry.write_text("regenerated")
    fail_refit = False
    calls.clear()
    train.main()
    assert calls[-2:] == ["final", "dependent"]
    assert "features" not in calls and "feature_store" not in calls
    assert (resumed / "data/processed/feature_registry.csv").read_text() == "regenerated"
    assert json.loads((resumed / "run_status.json").read_text())["status"] == "complete"
