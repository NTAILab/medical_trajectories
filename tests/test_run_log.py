from __future__ import annotations

import json

import pytest

from medical_transformer.run_log import RunContext


def _events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_run_context_persists_completed_lifecycle(tmp_path) -> None:
    with RunContext("run-1", tmp_path, "benchmark") as run:
        with run.step("benchmark.model", architecture="dual_cross_pq"):
            pass

    events = _events(tmp_path / "events.jsonl")
    assert [event["status"] for event in events] == [
        "started",
        "started",
        "completed",
        "completed",
    ]
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "completed"
    assert status["finished_at"] is not None


def test_run_context_persists_failure_and_reraises(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with RunContext("run-2", tmp_path, "training"):
            raise RuntimeError("boom")

    events = _events(tmp_path / "events.jsonl")
    failure = events[-1]
    assert failure["status"] == "failed"
    assert failure["error_type"] == "RuntimeError"
    assert "RuntimeError: boom" in failure["traceback"]
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "failed"
    assert status["error"] == {"type": "RuntimeError", "message": "boom"}
