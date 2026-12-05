import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.async_network import AsyncConfig, run_async
from ai_5g_load_balancing.cell_free.channel_dynamics import TemporalConfig
from ai_5g_load_balancing.cell_free.fronthaul import LinkConfig
from ai_5g_load_balancing.cell_free.scenarios import ScenarioConfig


class AsyncTests(unittest.TestCase):
    def test_temporal_covariance_and_stale_prediction(self):
        scenario = ScenarioConfig(blocks=512).build(15)
        channel = np.stack([h for h, _ in scenario.trace(.65)])
        centered = (channel - scenario.channel.mean) / np.sqrt(scenario.channel.scatter[:, None])
        cross = np.mean(centered[1:] * centered[:-1].conj())
        self.assertAlmostEqual(cross.real, .65, delta=.03)
        results = run_async(scenario, AsyncConfig(periods=(4,)), TemporalConfig(rho=.3),
                            LinkConfig(length_km=50), 42)
        predicted = next(row for row in results if row["estimator"] == "Age-aware prediction")
        self.assertLess(predicted["nmse"], results[1]["nmse"])

    def test_messages_cannot_arrive_before_evaluation(self):
        scenario = ScenarioConfig(blocks=5).build(15)
        results = run_async(scenario, AsyncConfig(periods=(1,)), TemporalConfig(rho=1),
                            LinkConfig(length_km=5000), 42)
        predicted = next(row for row in results if row["estimator"] == "Age-aware prediction")
        self.assertEqual(predicted["arrived_by_end"], 0)
        self.assertIsNone(predicted["mean_neighbor_age_seconds"])
        self.assertAlmostEqual(predicted["nmse"], results[0]["nmse"], places=12)
