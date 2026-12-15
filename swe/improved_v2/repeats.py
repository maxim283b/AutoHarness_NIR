"""Pair final runs within task and repeat. Bootstrap whole tasks."""

from itertools import combinations, product
from random import Random

VARIANTS = ("H0", "H1", "H2")
REPEATS = ("1", "2", "3")
COUNTERS = ("calls", "input_tokens", "output_tokens")


def paired(differences):
    # All three outcomes for a task travel together in a bootstrap sample.
    net = [sum(task) for task in differences]
    total = len(net) * len(REPEATS)
    rng = Random(20261207)
    samples = sorted(sum(rng.choices(net, k=len(net))) for _ in range(25_000))

    def pp(count):
        return round(100 * count / total, 2)

    return {
        "wins": sum(task.count(1) for task in differences),
        "losses": sum(task.count(-1) for task in differences),
        "delta_pp": pp(sum(net)),
        "ci95_pp": [pp(samples[625]), pp(samples[24374])],
    }


def analyze(rows, tasks, ids):
    index = {(r["task_id"], r["repeat"], r["variant"]): r for r in rows}
    if len(index) != len(rows) or set(index) != set(product(tasks, REPEATS, VARIANTS)):
        raise ValueError("Expected one score per task, repeat and variant")
    for (_, _, variant), row in index.items():
        if row["candidate_id"] != ids[variant] or row["score"] not in ("0", "1"):
            raise ValueError("Unexpected candidate or score")
        counters = [row[k] for k in COUNTERS]
        if any(counters) and not all(value.isdecimal() for value in counters):
            raise ValueError("Incomplete or negative counters")

    matched = [
        (t, r) for t, r in product(tasks, REPEATS)
        if all(index[t, r, h]["input_tokens"] for h in VARIANTS)
    ]

    def score(task, repeat, variant):
        return int(index[task, repeat, variant]["score"])

    results = {}
    for h in VARIANTS:
        solved = [sum(score(t, r, h) for t in tasks) for r in REPEATS]
        counts = {k: sum(int(index[t, r, h][k]) for t, r in matched) for k in COUNTERS}
        results[h] = {
            "solved": solved,
            "total_solved": sum(solved),
            "solved_every_time": sum(all(score(t, r, h) for r in REPEATS) for t in tasks),
            "usage": {
                "runs": len(matched),
                "solved": sum(score(t, r, h) for t, r in matched),
                **counts,
                "total_tokens": counts["input_tokens"] + counts["output_tokens"],
            },
        }
    for a, b in combinations(VARIANTS, 2):
        results[f"{b}-{a}"] = paired([
            [score(t, r, b) - score(t, r, a) for r in REPEATS] for t in tasks
        ])
    return results


def summarize_events(rows, events):
    """Count sessions once, even when multiple messages appear in a session."""
    scores = {(r["task_id"], r["repeat"], r["variant"]): int(r["score"]) for r in rows}
    keys = {(t, r) for t, r, _ in scores}
    if len(events) != len(keys) or {(e["task_id"], e["repeat"]) for e in events} != keys:
        raise ValueError("Expected one event record per task and repeat")
    counts = {}
    for event in events:
        key = event["task_id"], event["repeat"]
        if not all(event[k].isdecimal() for k in ("restored", "warnings", "reminders")):
            raise ValueError("Missing or invalid event counter")
        counts[key] = {k: int(event[k]) for k in ("restored", "warnings", "reminders")}
        counts[key]["either"] = counts[key]["warnings"] + counts[key]["reminders"]

    report = {}
    for kind in ("restored", "warnings", "reminders", "either"):
        variant = "H1" if kind == "restored" else "H2"
        active = [key for key, c in counts.items() if c[kind]]
        pairs = [(scores[t, r, variant], scores[t, r, "H0"]) for t, r in active]
        report[kind] = {
            "occurrences": sum(c[kind] for c in counts.values()),
            "runs": len(active),
            "runs_by_repeat": [sum(rep == r for _, rep in active) for r in REPEATS],
            "tasks": len({t for t, _ in active}),
            "solved": sum(score for score, _ in pairs),
            "wins": pairs.count((1, 0)),
            "losses": pairs.count((0, 1)),
        }
    return report
