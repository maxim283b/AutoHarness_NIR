import unittest

from swe.improved_v2.repeats import analyze, summarize_events
from verify_results import FULL, full_report, read_csv, read_json


class RepeatedResultsTest(unittest.TestCase):
    def test_published_report(self):
        self.assertEqual(full_report(), read_json(FULL / "summary.json"))

    def setUp(self):
        rows = read_csv(FULL / "runs.csv")
        self.task = next(r["task_id"] for r in rows if "ea04e00" in r["task_id"])
        self.rows = [r for r in rows if r["task_id"] == self.task]
        self.ids = {r["variant"]: r["candidate_id"] for r in self.rows}

    def report(self):
        return analyze(self.rows, [self.task], self.ids)

    def test_missing_usage_keeps_score_and_excludes_entire_triplet(self):
        for key in ("calls", "input_tokens", "output_tokens"):
            self.rows[0][key] = ""
        report = self.report()
        for h in self.ids:
            self.assertEqual(report[h]["usage"]["runs"], 2)
        self.assertEqual(report["H0"]["total_solved"], 2)
        self.assertEqual(report["H2"]["total_solved"], 1)
        # A bootstrap draw with one task always includes the same three repeats.
        self.assertEqual(report["H2-H0"]["ci95_pp"], [-33.33, -33.33])

    def test_candidate_change(self):
        self.rows[0]["candidate_id"] = self.ids["H1"]
        with self.assertRaises(ValueError):
            self.report()

    def test_duplicate_run(self):
        self.rows[-1] = self.rows[0]
        with self.assertRaises(ValueError):
            self.report()

    def test_invalid_counter(self):
        self.rows[0]["output_tokens"] = "-1"
        with self.assertRaises(ValueError):
            self.report()


class EventsTest(unittest.TestCase):
    def setUp(self):
        self.rows = read_csv(FULL / "runs.csv")
        self.events = read_csv(FULL / "events.csv")

    def test_overlapping_events_count_once(self):
        report = summarize_events(self.rows, self.events)
        self.assertEqual(report["either"]["runs"], 70)
        self.assertEqual(report["either"]["solved"], 29)
        self.assertEqual(report["restored"]["wins"], 11)
        self.assertEqual(report["reminders"]["runs_by_repeat"], [3, 4, 4])

    def test_missing_log_is_not_zero(self):
        self.events[0]["reminders"] = ""
        with self.assertRaises(ValueError):
            summarize_events(self.rows, self.events)
