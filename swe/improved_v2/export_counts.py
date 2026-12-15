"""Export counts from the final OpenCode traces, excluding retry directories."""

import csv
import hashlib
import json
import sys
from pathlib import Path

LABELS = ("H0", "H1", "H2_alternative")
WARNING = "Warning: you just modified a file that appears to be a test or test-utility file."


def count_events(path: Path) -> dict[str, int]:
    calls = inputs = outputs = warnings = edit_errors = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["type"] == "step_finish":
                tokens = event["part"]["tokens"]
                calls += 1
                inputs += tokens["input"] + tokens["cache"]["read"] + tokens["cache"]["write"]
                outputs += tokens["output"] + tokens.get("reasoning", 0)
            elif event["type"] == "tool_use":
                tool = event["part"]
                state = tool["state"]
                warnings += WARNING in state.get("output", "")
                edit_errors += tool["tool"] == "edit" and state["status"] == "error"
    return {
        "calls": calls,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "test_warnings": warnings,
        "edit_errors": edit_errors,
    }


def export(campaign: Path) -> None:
    plan = json.loads((campaign / "final-alternative/plan.json").read_text())
    rows = []
    for task in plan["test"]:
        key = hashlib.sha256(task.encode()).hexdigest()[:16]
        for label in LABELS:
            run = "final-alternative" if label == "H2_alternative" else "final"
            folder = campaign / run / "results" / label / key
            result = json.loads((folder / "result.json").read_text())
            if (
                not result["valid_evaluation"]
                or result["score"] not in (0, 1)
                or result["task_id"] != task
                or result["candidate_id"] != plan["candidate_ids"][label]
            ):
                raise ValueError(f"Unexpected evaluation for {task}, {label}")
            counts = count_events(folder / "native_swe/generation/opencode.jsonl")
            usage = result["usage"][result["role"]]
            if not usage["usage_complete"] or any(
                counts[k] != usage[k] for k in ("calls", "input_tokens", "output_tokens")
            ):
                raise ValueError(f"Usage mismatch for {task}, {label}")
            rows.append({"task_id": task, "label": label, "score": int(result["score"]), **counts})
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: export_counts.py CAMPAIGN_DIR")
    export(Path(sys.argv[1]))
