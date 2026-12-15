"""Recompute the published SWE-bench Pro results without model or network access."""

import csv
import json
from itertools import combinations
from pathlib import Path

from swe.improved_v2.export_counts import LABELS
from swe.improved_v2.paired import compare

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/improved_autosaddler_v2"
SPEC = ROOT / "swe/improved_v2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_split(manifest, tasks):
    groups = [manifest[key] for key in ("train", "development", "test")]
    if [len(group) for group in groups] != [24, 16, 40] or len(set().union(*groups)) != 80:
        raise ValueError("Expected 24/16/40 distinct tasks")
    if len(tasks) != 40 or set(tasks) != set(manifest["test"]):
        raise ValueError("Test plan differs from manifest")
    if set(tasks).intersection(manifest["previously_exposed_test_ids"]):
        raise ValueError("Test set contains a previously exposed task")


def summarize(rows, counts, tasks):
    if [row["task_id"] for row in rows] != tasks:
        raise ValueError("Paired CSV must follow the test plan in bootstrap order")
    index = {(row["task_id"], row["label"]): row for row in counts}
    expected = {(task, label) for task in tasks for label in LABELS}
    if len(index) != len(counts) or set(index) != expected:
        raise ValueError("Expected one trace per task and variant")

    scores, usage = {}, {}
    for label in LABELS:
        traces = [index[task, label] for task in tasks]
        values = [row[label] for row in rows]
        if any(v not in ("0", "1") or v != t["score"] for v, t in zip(values, traces, strict=True)):
            raise ValueError(f"Invalid or conflicting score for {label}")
        scores[label] = list(map(int, values))
        totals = {}
        for key in ("calls", "input_tokens", "output_tokens"):
            numbers = [int(row[key]) for row in traces]
            if min(numbers) < 0:
                raise ValueError(f"Negative {key} for {label}")
            totals[key] = sum(numbers)
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
        usage[label] = totals

    return {
        "tasks": len(tasks),
        "scores": {k: sum(v) for k, v in scores.items()},
        "pass_at_1": {k: sum(v) / len(tasks) for k, v in scores.items()},
        "usage": usage,
        "paired": {
            f"{b}_minus_{a}": compare(scores[a], scores[b]) for a, b in combinations(LABELS, 2)
        },
    }


def verify():
    plan = read_json(RESULTS / "plan.json")
    tasks = plan["test"]
    check_split(read_json(SPEC / "manifest.json"), tasks)
    ids = plan["candidate_ids"]
    if ids["H2_original"] != ids["H0"] or ids["H2_alternative"] == ids["H0"]:
        raise ValueError("Unexpected H2 selection")
    for arm, key in (("H1", "H1"), ("H2", "H2_original")):
        selection = read_json(RESULTS / arm / "complete.json")
        if selection["candidate_id"] != ids[key] or selection["completed_iterations"] != 6:
            raise ValueError(f"Unexpected selection for {arm}")

    rows = read_csv(RESULTS / "paired-40.csv")
    counts = read_csv(RESULTS / "counts.csv")
    report = summarize(rows, counts, tasks)
    saved = read_json(RESULTS / "analysis.json")
    for key, value in {**report, "candidate_ids": ids}.items():
        if value != saved[key]:
            raise ValueError(f"Published analysis differs at {key}")

    for label in LABELS:
        print(
            f"{label}: {report['scores'][label]}/{len(tasks)}, "
            f"{report['pass_at_1'][label]:.1%}, {report['usage'][label]['total_tokens']} tokens"
        )
    for name, stats in report["paired"].items():
        print(
            f"{name}: {stats['delta_pp']:+.1f} pp, 95% CI {stats['bootstrap_95_pp']}, "
            f"p={stats['mcnemar_exact_two_sided_p']:.4f}"
        )
    for project in sorted({task.split("__")[0] for task in tasks}):
        subset = [row for row in rows if row["task_id"].startswith(project + "__")]
        print(
            project.removeprefix("instance_"),
            *(f"{sum(int(r[k]) for r in subset)}/{len(subset)}" for k in LABELS),
        )
    warnings = [int(r["test_warnings"]) for r in counts if r["label"] == "H2_alternative"]
    print(
        "H2 tasks with warnings:",
        sum(x > 0 for x in warnings),
        "repeated:",
        sum(x > 1 for x in warnings),
    )


if __name__ == "__main__":
    verify()
