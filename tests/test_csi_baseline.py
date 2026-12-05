"""Independent numerical checks for the legacy CSI model and sweep entry point."""

import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.benchmark import BenchmarkConfig, CombiningStatistics, _watts, run_benchmark
from ai_5g_load_balancing.cell_free.experiments import baseline_sweep
from ai_5g_load_balancing.cell_free.phy import complex_normal, large_scale_gain
from ai_5g_load_balancing.topology import reference_topology_spec


class BaselineValidation(unittest.TestCase):
    def test_channel_moments(self):
        size = 40_000
        samples = complex_normal(np.random.default_rng(42), (size, 5, 1, 4))
        gain = large_scale_gain(reference_topology_spec(4), 3.5, 3.0)
        self.assertTrue(np.all(np.isfinite(gain) & (gain > 0)))
        channels = samples * np.sqrt(gain[:, None, :])
        normalised = channels / np.sqrt(gain[:, None, :])
        # Six standard errors per link under CN(0,1).
        self.assertTrue(np.all(abs(normalised.mean(axis=0)) < 6 / np.sqrt(size)))
        np.testing.assert_allclose((abs(channels) ** 2).mean(axis=0)[:, 0], gain,
                                   rtol=6 / np.sqrt(size))

    def test_units_and_invalid_inputs(self):
        self.assertAlmostEqual(_watts(0), 0.001)
        self.assertEqual(_watts(30), 1)
        self.assertAlmostEqual(_watts(-94), 3.981071705534969e-13)
        for config in (BenchmarkConfig(blocks=1), BenchmarkConfig(reuse_pilots=8),
                       BenchmarkConfig(pilot_power_dbm=4000), BenchmarkConfig(frequency_ghz=0)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                run_benchmark(reference_topology_spec(8), config)
        np.testing.assert_array_equal(CombiningStatistics(2).spectral_efficiency(10, .8, 1), [0, 0])

    def test_sweep_snr_and_paired_analytical_error(self):
        spec = {"benchmark": {"blocks": 640}, "network": {"users": 6},
                "sweeps": {"received_pilot_snr_db": [-5, 15]}}
        rows = baseline_sweep(spec)
        for row in rows:
            self.assertAlmostEqual(row["median_received_pilot_snr_db"], row["value"])
            self.assertLessEqual(abs(row["nmse"] - row["analytical_nmse"]),
                                 5 * row["nmse_mc_standard_error"])
            self.assertTrue(np.all(np.asarray(row["per_ue_se_bps_hz"]) >= 0))
        for ls, lmmse in zip([r for r in rows if r["estimator"] == "LS"],
                             [r for r in rows if r["estimator"] == "LMMSE"]):
            self.assertLess(lmmse["analytical_nmse"], ls["analytical_nmse"])
