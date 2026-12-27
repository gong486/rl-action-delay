import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

import blocks
import jitter
from analysis import summarize, validate
from run import ROOT


class DelayTests(unittest.TestCase):
    def test_balanced_schedules(self):
        for reset in range(94001, 94021):
            for n in blocks.SIZES:
                mask = blocks.schedule(reset, n)
                self.assertEqual(len(mask), 1000)
                self.assertEqual(mask.sum(), 500)
                self.assertTrue(np.all(mask.reshape(-1, n) == mask[::n, None]))
            self.assertEqual(np.sum(mask[:-1] != mask[1:]), 1)

    def test_nested_jitter(self):
        schedules = [jitter.schedule(94001, p) for p in jitter.RATES]
        self.assertFalse(schedules[0].any())
        self.assertTrue(schedules[-1].all())
        for a, b in itertools.pairwise(schedules):
            self.assertFalse((a & ~b).any())

    def test_invalid_grid(self):
        rows = [{"test_seed": s, "score": 1} for s in [1, 2]]
        for bad in (rows[:1], rows + rows, [rows[0], {"test_seed": 2, "score": "nan"}]):
            with self.assertRaises(ValueError):
                validate(bad, ["test_seed"], [[1, 2]])

    def test_released_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            means, details, pairs = summarize(ROOT / "data", Path(tmp))
        self.assertEqual(len(means), 84)
        self.assertEqual(len(details), 552)
        grouped = [p for p in pairs if "block" in p["comparison"]]
        self.assertEqual([p["positive"] for p in grouped], [8] * 4)
        self.assertAlmostEqual(grouped[1]["mean"], 1310.048, places=2)
        self.assertTrue(all(p["loo_min"] > 0 for p in grouped))
        pong = [r for r in means if r["task"] == "Pong" and r["method"] == "center"]
        np.testing.assert_allclose([r["mean"] for r in pong], [31 / 3, -19.1])

    def test_replay_controls(self):
        from verify import check_fixed, read

        rows = read(ROOT / "data/jitter.csv")
        with self.assertRaises(ValueError):
            check_fixed([], rows)
