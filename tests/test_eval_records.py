import json

from obsidian_harness.events import ExecutionSummary
from evals.records import append_record


def test_append_record_preserves_previous_executions(tmp_path):
    path = tmp_path / "results.jsonl"
    summary = ExecutionSummary(model="model-a", input_tokens=5, model_calls=2)
    append_record(path, "first", "abc1234", True, summary)
    append_record(path, "second", "abc1234", False, summary)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["case"] for record in records] == ["first", "second"]
    assert records[0] == {
        "case": "first", "model": "model-a", "git_commit": "abc1234",
        "success": True, "input_tokens": 5, "output_tokens": 0,
        "tool_calls": 0, "failed_tool_calls": 0, "model_calls": 2,
        "duration_ms": 0,
    }
    assert records[1]["success"] is False
