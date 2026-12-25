import json
from pathlib import Path

from obsidian_harness.events import ExecutionSummary


def append_record(path: Path, case: str, git_commit: str | None, success: bool, summary: ExecutionSummary) -> None:
    record = {"case": case, "model": summary.model, "git_commit": git_commit, "success": success, **summary.model_dump(exclude={"model"})}
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")
