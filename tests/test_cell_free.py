import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.benchmark import BenchmarkConfig, run_benchmark
from ai_5g_load_balancing.cell_free.phy import (
    maximum_ratio_response,
    pilot_estimator_weights,
    pilot_observations,
    strongest_ap_mask,
)
from ai_5g_load_balancing.topology import reference_topology_spec


class PilotEstimationTests(unittest.TestCase):
    def test_noiseless_orthogonal_pilots_recover_each_channel(self):
        channel = np.array([[[1 + 2j, 3 - 1j], [4j, -2 + 1j]]])
        assignment = np.array([1, 0])
        observations = pilot_observations(channel, assignment, 4.0, np.zeros((1, 2, 2)))
        np.testing.assert_array_equal(observations[..., assignment] / 2, channel)

    def test_reused_pilot_observation_includes_both_users(self):
        channel = np.array([[[1 + 2j, 3 - 1j]]])
        assignment = np.array([0, 0])
        observation = pilot_observations(channel, assignment, 4.0, np.zeros((1, 1, 1)))
        np.testing.assert_array_equal(observation, [[[8 + 2j]]])
        (ls_weight, ls_mse), (lmmse_weight, lmmse_mse) = pilot_estimator_weights(
            np.array([[2.0, 1.0]]), assignment, 4.0, 4.0
        )
        self.assertEqual(ls_weight, 0.5)
        np.testing.assert_allclose(ls_mse, [[2.0, 3.0]])
        np.testing.assert_allclose(lmmse_weight, [[0.25, 0.125]])
        np.testing.assert_allclose(lmmse_mse, [[1.0, 0.75]])


class CombiningTests(unittest.TestCase):
    def test_selected_aps_combine_coherently_and_keep_interference(self):
        channel = np.array([[[1j, 2]], [[3, 1j]]])
        gains = np.array([[1.0, 4.0], [9.0, 1.0]])
        strongest = strongest_ap_mask(gains, 1)
        np.testing.assert_array_equal(strongest, [[False, True], [True, False]])
        effective, weight_energy = maximum_ratio_response(
            channel, channel, strongest_ap_mask(gains, 2)
        )
        np.testing.assert_array_equal(effective, [[10, 1j], [-1j, 5]])
        np.testing.assert_array_equal(weight_energy, [10, 5])


class BenchmarkTests(unittest.TestCase):
    def test_paired_estimates_match_analytical_mse(self):
        topology = reference_topology_spec(num_users=6)
        config = BenchmarkConfig(seed=5, blocks=1500, antennas_per_ap=2)
        report = run_benchmark(topology, config)
        self.assertEqual(len(report["results"]), 18)
        for row in report["results"]:
            with self.subTest(
                pilot_scenario=row["pilot_scenario"],
                estimator=row["estimator"],
                aps_per_ue=row["aps_per_ue"],
            ):
                np.testing.assert_allclose(row["nmse"], row["analytical_nmse"], rtol=0.07)
                self.assertEqual(len(row["per_ue_se_bps_hz"]), 6)
                self.assertGreater(row["median_se_bps_hz"], 0)
                self.assertLessEqual(row["p05_se_bps_hz"], row["median_se_bps_hz"])

    def test_fixed_seed_reproduces_report(self):
        topology = reference_topology_spec(num_users=4)
        config = BenchmarkConfig(blocks=8)
        self.assertEqual(run_benchmark(topology, config), run_benchmark(topology, config))
