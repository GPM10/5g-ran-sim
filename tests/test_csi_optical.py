import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.channel_models import Propagation
from ai_5g_load_balancing.cell_free.distributed_csi import JointLmmse
from ai_5g_load_balancing.cell_free.optical_processing import OpticalConfig, OpticalEstimator, run_optical
from ai_5g_load_balancing.cell_free.scenarios import ScenarioConfig


class OpticalTests(unittest.TestCase):
    def test_lossless_unitary_reproduces_joint_mmse(self):
        scenario = ScenarioConfig(propagation=Propagation(ap_correlation=.6, los_probability=.6,
                                                          rician_k=1)).build(9)
        _, pilots = next(scenario.trace())
        transfer, assumed = OpticalConfig().transform(len(pilots), np.random.default_rng(42))
        np.testing.assert_allclose(transfer @ transfer.conj().T, np.eye(len(pilots)), atol=1e-14)
        optical = OpticalEstimator(scenario, assumed, 0)
        projected = np.einsum("rl,lmp->rmp", transfer, pilots)
        joint = JointLmmse(scenario)
        expected = np.stack([joint.estimate(ap, dict(enumerate(pilots))) for ap in range(len(pilots))])
        np.testing.assert_allclose(optical.estimate(projected), expected, atol=1e-14)

    def test_passive_rank_and_digital_budget(self):
        transfer, assumed = OpticalConfig(rank=3, coefficient_bits=4, phase_std_rad=.5,
                                         calibrated=False).transform(5, np.random.default_rng(1))
        self.assertEqual(np.linalg.matrix_rank(transfer), 3)
        self.assertLessEqual(np.linalg.norm(transfer, ord=2), 1 + 1e-12)
        self.assertFalse(np.allclose(transfer, assumed))
        rows = run_optical(ScenarioConfig(blocks=8).build(42), OpticalConfig(rank=2), 42)
        self.assertLess(rows[-1]["pilot_output_bits_per_block"], rows[1]["pilot_output_bits_per_block"])
