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


if __name__ == "__main__":
    unittest.main()
