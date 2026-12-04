import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.channel_models import Deployment, Propagation, covariance_root
from ai_5g_load_balancing.cell_free.pilot_assignment import assign_pilots
from ai_5g_load_balancing.cell_free.scenarios import ScenarioConfig, wireless_sweep


class WirelessTests(unittest.TestCase):
    def test_covariance_and_average_power(self):
        rng = np.random.default_rng(42)
        topology = Deployment(access_points=2, users=2).build(rng)
        model = Propagation(los_probability=1, rician_k=2, ap_correlation=.3,
                            antenna_correlation=.6).build(topology, 2, rng)
        samples = np.stack([model.sample(rng) for _ in range(5000)])
        np.testing.assert_allclose((abs(samples) ** 2).mean(axis=0),
                                   np.broadcast_to(model.gain[:, None], model.mean.shape), rtol=.06)
        centered = (samples - model.mean)[..., 0].reshape(len(samples), -1)
        centered /= np.sqrt(np.repeat(model.scatter[:, 0], 2))
        covariance = centered.T @ centered.conj() / len(centered)
        expected = np.kron(model.ap_correlation, model.array_correlation)
        np.testing.assert_allclose(covariance, expected, atol=.065)
        for invalid in ([[1, 2], [0, 1]], [[1, 2], [2, 1]], [[1, 0]]):
            with self.assertRaises(ValueError):
                covariance_root(invalid)

    def test_local_lmmse_and_paired_trace(self):
        config = ScenarioConfig(
            propagation=Propagation(los_probability=.75, rician_k=2, antenna_correlation=.7),
            blocks=1200, pilots=2,
        )
        scenario = config.build(12)
        errors = [(abs(scenario.local.estimate(pilots) - channel) ** 2).mean(axis=1)
                  for channel, pilots in scenario.trace()]
        np.testing.assert_allclose(np.mean(errors, axis=0), scenario.local.mse, rtol=.10)
        first = next(scenario.trace())
        for a, b in zip(first, next(scenario.trace())):
            np.testing.assert_array_equal(a, b)

    def test_pilots_and_wireless_report(self):
        gain = np.ones((3, 5))
        with self.assertRaises(ValueError):
            assign_pilots(gain, 3, "orthogonal", np.random.default_rng(0))
        for method in ("round_robin", "random", "greedy"):
            result = assign_pilots(gain, 3, method, np.random.default_rng(0))
            self.assertEqual(set(result), {0, 1, 2})
        rows = wireless_sweep({"scenario": {"blocks": 4}, "sweeps": {"pilots": [2, 8]}})
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["geometry"], rows[1]["geometry"])
