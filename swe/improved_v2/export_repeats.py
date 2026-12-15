"""Export only final scores and counters from the three local test archives."""

import csv
import json
import sys
import tarfile
from pathlib import Path

ARCHIVES = ("swe-bench-test-1", "swe-bench-test-2", "vm-results")
FIELDS = (
    "benchmark", "repeat", "task_id", "variant", "candidate_id", "score",
    "passed", "tests", "timed_out", "calls", "input_tokens", "output_tokens",
)


def records(path):
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.name.endswith("/result.json"):
                continue
            if path.name.startswith("vm-") and not member.name.startswith("swe-bench-test-3/"):
                continue
            run = member.name.split("/")[0] if path.name.startswith("vm-") else path.name
            repeat = int(run.split(".")[0].rsplit("-", 1)[1])
            data = json.load(archive.extractfile(member))
            if data["valid_evaluation"] is not True or data["score"] not in (0, 1):
                raise ValueError(f"Invalid final evaluation in {member.name}")
            if data["model"] != "opencode-go/qwen3.7-plus":
                raise ValueError("Unexpected solver")
            usage = data["usage"][data["role"]]
            if not usage["usage_complete"]:
                usage = {}
            elif usage["total_tokens"] != usage["input_tokens"] + usage["output_tokens"]:
                raise ValueError("Inconsistent token counters")
            if data["benchmark"] != "swe_bench_pro":
                raise ValueError("Unexpected benchmark")
            yield (
                data["benchmark"], repeat, data["task_id"], data["label"].split("_")[0],
                data["candidate_id"], int(data["score"]),
                data.get("passed_required_tests"),
                data.get("required_tests"),
                int(bool(data.get("agent_timed_out"))),
                usage.get("calls"), usage.get("input_tokens"), usage.get("output_tokens"),
            )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    rows = [row for name in ARCHIVES for row in records(directory / f"{name}.tar.gz")]
    if len(rows) != 360 or len({row[:4] for row in rows}) != 360:
        raise ValueError("Expected 360 unique final evaluations")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(sorted(rows))
