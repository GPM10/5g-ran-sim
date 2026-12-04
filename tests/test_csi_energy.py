import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.energy_model import EnergyConfig, energy_sweep, pareto_mask
from ai_5g_load_balancing.cell_free.scenarios import ScenarioConfig


class EnergyTests(unittest.TestCase):
    def test_components_and_pareto(self):
        scenario = ScenarioConfig(pilots=4, coherence_symbols=200, block_seconds=.002,
                                  pilot_power_dbm=30).build(42)
        row = EnergyConfig().account(scenario, active_aps=3, macs=1000, transmitted_bits=2000, sum_se=2)
        self.assertAlmostEqual(row["energy_components_joules"]["ue_pilots"], 8 * 4 * .002 / 200)
        self.assertAlmostEqual(row["achievable_information_bits_per_block"], 2 * 20e6 * .002)
        self.assertEqual(row["energy_joules_per_block"], sum(row["energy_components_joules"].values()))
        np.testing.assert_array_equal(pareto_mask(np.asarray([[1, 2], [2, 1], [1, 3], [3, 3]])),
                                      [True, True, False, False])

    def test_energy_grid_is_paired(self):
        rows = energy_sweep({"scenario": {"blocks": 4}, "grid": {"cluster_size": [1, 3], "bits": [4, 8]}})
        self.assertEqual(len(rows), 4)
        self.assertTrue(any(row["pareto_accuracy_energy"] for row in rows))
        self.assertTrue(all(row["network_nmse"] >= 0 for row in rows))
