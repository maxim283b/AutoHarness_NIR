import unittest

from swe.improved_v2.paired import compare
from verify_results import RESULTS, SPEC, check_split, read_csv, read_json, summarize


class PairedTest(unittest.TestCase):
    def test_no_discordant_pairs(self):
        result = compare([1, 0], [1, 0])
        self.assertEqual(result["bootstrap_95_pp"], [0, 0])
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 1)

    def test_exact_tail_and_direction(self):
        result = compare([0] * 6, [1] * 6)
        self.assertEqual(result["better"], 6)
        self.assertEqual(result["delta_pp"], 100)
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 2 / 64)

    def test_reject_invalid_pairs(self):
        for left, right in (([], []), ([1], [0, 1]), ([1], [2])):
            with self.assertRaises(ValueError):
                compare(left, right)


class PublishedResultsTest(unittest.TestCase):
    def setUp(self):
        self.tasks = read_json(RESULTS / "plan.json")["test"]
        self.rows = read_csv(RESULTS / "paired-40.csv")
        self.counts = read_csv(RESULTS / "counts.csv")

    def test_report(self):
        saved = read_json(RESULTS / "analysis.json")
        for key, value in summarize(self.rows, self.counts, self.tasks).items():
            self.assertEqual(value, saved[key], key)

    def test_split_overlap(self):
        manifest = read_json(SPEC / "manifest.json")
        manifest["train"][0] = self.tasks[0]
        with self.assertRaises(ValueError):
            check_split(manifest, self.tasks)

    def test_duplicate_trace(self):
        self.counts[1] = self.counts[0]
        with self.assertRaises(ValueError):
            summarize(self.rows, self.counts, self.tasks)

    def test_score_mismatch(self):
        self.rows[0]["H0"] = str(1 - int(self.rows[0]["H0"]))
        with self.assertRaises(ValueError):
            summarize(self.rows, self.counts, self.tasks)
