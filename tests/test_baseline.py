import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parameter_golf_study.baseline import measure


class BaselineTests(unittest.TestCase):
    def test_known_result(self):
        self.assertAlmostEqual(measure(0.6931471805599453, 1, 8, 2)["bits_per_byte"], 1)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            measure(1, 0, 1, 2)
