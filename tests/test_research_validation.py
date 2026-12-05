import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.distributed_csi import CooperationGraph
from ai_5g_load_balancing.cell_free.numerical_validation import dense_reference, validate
from ai_5g_load_balancing.cell_free.optical_mesh import decompose_orthogonal, synthesize_mesh
from ai_5g_load_balancing.cell_free.optical_processing import OpticalConfig
from ai_5g_load_balancing.cell_free.scalability import central_expected_nmse, covariance_provisioning
from ai_5g_load_balancing.cell_free.scenarios import ScenarioConfig


class ResearchValidationTests(unittest.TestCase):
    def test_independent_scalar_and_dense_estimator_references(self):
        report = validate(128)
        for row in report["scalar_rows"]:
            self.assertAlmostEqual(row["reference_nmse"], row["production_analytical_nmse"], places=12)
        for result in report["dense_solvers"].values():
            self.assertLess(result["relative_error"], 1e-12)

    def test_central_mode_sum_matches_dense_posterior(self):
        scenario = ScenarioConfig.from_dict({
            "deployment": {"access_points": 4, "users": 5}, "pilots": 3, "antennas": 2,
            "propagation": {"ap_correlation": .75, "ap_decorrelation_m": 60,
                            "antenna_correlation": .3, "los_probability": .7, "rician_k": 2},
        }).build(42)
        _, _, _, dense_nmse = dense_reference(scenario, np.eye(8))
        self.assertAlmostEqual(central_expected_nmse(scenario), dense_nmse, places=12)

    def test_adjacent_mesh_realizes_dct_and_stays_passive_under_offsets(self):
        rng = np.random.default_rng(42)
        dct, _ = OpticalConfig().transform(8, rng)
        signs, rotations = decompose_orthogonal(dct)
        self.assertEqual(len(rotations), 28)
        np.testing.assert_allclose(synthesize_mesh(signs, rotations, np.zeros(28)), dct, atol=1e-14)
        perturbed = synthesize_mesh(signs, rotations, rng.normal(0, .1, 28))[:4]
        np.testing.assert_allclose(perturbed @ perturbed.T, np.eye(4), atol=1e-14)

    def test_provisioning_counts_duplicate_delivery_per_destination(self):
        graph = CooperationGraph(((1,), (0, 2), (1,)), np.zeros((3, 3)))
        first, second = covariance_provisioning(graph, 2, 2)
        self.assertEqual(first["dense_bits"], 800)
        self.assertEqual(first["parametric_bits"], 1088)
        self.assertEqual(second["dense_bits"], 1056)
        self.assertEqual(second["mean_neighborhood_aps"], 3)
