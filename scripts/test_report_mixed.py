import json
import math
from pathlib import Path
import unittest
from report_mixed import report


def cases():
    return [dict(seed=i, payload=80, tokens=50, bytes_scored=100,
                 delta={"uniform5": -0.02, "shuffle": -0.01}) for i in range(3)]


class Decision(unittest.TestCase):
    def test_strict_win(self):
        rows = cases()
        self.assertTrue(report(rows)["advance"])
        for control in ("uniform5", "shuffle"):
            rows = cases()
            rows[1]["delta"][control] = 0.
            self.assertFalse(report(rows)["advance"])

    def test_missing_duplicate_or_mismatched(self):
        rows = cases()
        for bad in (rows[:2], rows[:2] + [rows[0]], rows[:2] + [dict(rows[2], payload=81)]):
            with self.assertRaises(ValueError):
                report(bad)


class StoredComparisons(unittest.TestCase):
    def test_exact_budget_contrasts(self):
        results = Path(__file__).resolve().parents[1] / "results"
        primary = json.loads((results / "mixed.json").read_text())
        self.assertEqual(primary, report(primary["rows"]))
        tail = json.loads((results / "tail.json").read_text())
        self.assertEqual(len(tail["rows"]), 3)
        for main, extra in zip(primary["rows"], tail["rows"]):
            self.assertEqual(main["seed"], extra["seed"])
            self.assertEqual(extra["offset"], 3000*32768 + 129*512)
            self.assertEqual(set(main["mixed"]),set(main["shuffle"]))
            self.assertGreater(main["shuffle_changes"],0)
            for key in ("uniform5","shuffle"):
                self.assertAlmostEqual(main["bpb"]["mixed"]-main["bpb"][key], main["delta"][key])
                scores = extra["metrics"]
                self.assertAlmostEqual(scores["mixed"]["bpb"]-scores[key]["bpb"],extra["delta"][key])
            counts = {(v["tokens"],v["bytes"]) for v in scores.values()}
            self.assertEqual(len(counts),1)
            for entry in scores.values():
                self.assertAlmostEqual(entry["nats"] / (entry["bytes"]*math.log(2)), entry["bpb"])
        replay = json.loads((results / "resume.json").read_text())
        self.assertEqual(replay["original"],replay["replay"])
        self.assertEqual(replay["original"]["bpb"],primary["rows"][1]["bpb"]["mixed"])


if __name__ == "__main__":
    unittest.main()
