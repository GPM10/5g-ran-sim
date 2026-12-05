import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.channel_models import Deployment, Propagation
from ai_5g_load_balancing.cell_free.distributed_csi import JointLmmse, run_cooperation
from ai_5g_load_balancing.cell_free.fronthaul import LinkConfig
from ai_5g_load_balancing.cell_free.scenarios import ScenarioConfig


class DistributedTests(unittest.TestCase):
    def test_independent_joint_matches_local(self):
        scenario = ScenarioConfig(propagation=Propagation(los_probability=1, rician_k=2,
                                                          antenna_correlation=.3)).build(1)
        _, pilots = next(scenario.trace())
        solver = JointLmmse(scenario)
        local = scenario.local.estimate(pilots)
        for ap in range(len(pilots)):
            np.testing.assert_allclose(solver.estimate(ap, dict(enumerate(pilots))), local[ap],
                                       rtol=1e-10, atol=1e-19)

    def test_one_round_full_graph_matches_central_and_unavailable_matches_local(self):
        scenario = ScenarioConfig(deployment=Deployment(access_points=3, users=6),
                                  propagation=Propagation(ap_correlation=.85), blocks=160).build(1)
        rows = run_cooperation(scenario, 2, 2, LinkConfig(), None, 21)
        self.assertAlmostEqual(rows[2]["nmse"], rows[4]["nmse"], places=12)
        self.assertLess(rows[2]["nmse"], rows[1]["nmse"])
        self.assertEqual(rows[5]["attempted_neighbor_messages_per_block"], 0)
        offline = run_cooperation(scenario, 1, 2, LinkConfig(available=False), None, 21)
        self.assertAlmostEqual(offline[1]["nmse"], offline[4]["nmse"], places=12)
        self.assertEqual(offline[4]["neighbor_bits_per_block"], 0)
