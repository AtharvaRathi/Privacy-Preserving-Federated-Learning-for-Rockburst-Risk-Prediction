import math
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from opacus.accountants import RDPAccountant

from rockburst.data import MINES, TEST_WINDOWS_PER_MINE, dataset, generate
from rockburst.learning import DELTA, federated, fit, model, weights
from rockburst.transport import read_trace


class ResearchAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_small_and_nondivisible_sampling(self):
        for n in (13, 256, 257):
            with self.subTest(windows=n):
                data = dataset(*generate(MINES[0], n, 17))
                accountant = RDPAccountant()
                log = {}
                fit(model(), data, torch.Generator().manual_seed(17), 2,
                    accountant, 1.2, 0.95, diagnostics=log, log_clipping=True)
                batch = min(256, n)
                steps = 2 * math.ceil(n / batch)
                self.assertEqual(accountant.history, [(1.2, batch / n, steps)])
                self.assertEqual(log["optimizer_steps"], steps)
                self.assertTrue(0 <= log["clipped_fraction"] <= 1)

    def test_failed_upload_and_skipped_round(self):
        data = dataset(*generate(MINES[0], 13, 17))
        sites = [(MINES[0], data, data, [True, False, True, False],
                  [True, False, False, False]),
                 (MINES[1], data, data, [False, True, False, False],
                  [False, False, False, False])]
        _, _, log, eps = federated(model(), sites, 4, 1, "fixed", 1.2, 17)
        self.assertEqual([row["optimizer_steps"] for row in log], [1, 0, 0, 1, 1, 0, 0, 0])
        self.assertEqual(sum(row["accepted"] for row in log), 1)
        expected = RDPAccountant()
        expected.step(noise_multiplier=1.2, sample_rate=1)
        self.assertAlmostEqual(eps[1], expected.get_epsilon(delta=DELTA))
        expected.step(noise_multiplier=1.2, sample_rate=1)
        self.assertAlmostEqual(eps[0], expected.get_epsilon(delta=DELTA))
        self.assertGreater(eps[0], eps[1])

    def test_saved_trace_and_payload(self):
        packed = b"".join(arr.tobytes(order="C") for arr in weights(model()))
        self.assertEqual(len(packed), 2008)
        path = Path(__file__).resolve().parents[1] / "results/study/traces/stressed-43-C.csv"
        ids, down, up, metrics = read_trace(path, MINES[2].windows, 12, len(packed))
        self.assertTrue(np.all(np.diff(ids) > 0))
        self.assertTrue(np.all(~up | down))
        self.assertEqual(len(ids), metrics[0]["packets_received"])
        self.assertAlmostEqual(metrics[0]["throughput_kbps"],
                               len(ids) * 256 * 8 / metrics[0]["simulation_seconds"] / 1000)

    def test_future_shock_changes_labels_only(self):
        rng = np.random.default_rng(17)

        class AlteredFuture:
            def normal(self, loc, scale, size):
                draw = rng.normal(loc, scale, size)
                return draw + 10 if scale == 0.38 else draw

            def poisson(self, rate):
                return rng.poisson(rate)

        raw, target = generate(MINES[0], 256, 17)
        with patch("rockburst.data.np.random.default_rng", return_value=AlteredFuture()):
            altered, altered_target = generate(MINES[0], 256, 17)
        np.testing.assert_array_equal(raw, altered)
        self.assertFalse(np.array_equal(target, altered_target))

    def test_independent_test_windows(self):
        for seed in (17, 29, 43):
            for i, mine in enumerate(MINES):
                raw, _ = generate(mine, mine.windows, [seed, i, 0])
                heldout, _ = generate(mine, TEST_WINDOWS_PER_MINE, [seed, i, 1])
                self.assertFalse({row.tobytes() for row in raw} &
                                 {row.tobytes() for row in heldout})


if __name__ == "__main__":
    unittest.main()
