import importlib.util
import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.learning import learning_sweep, pack_complex, unpack_complex


class LearningTests(unittest.TestCase):
    def test_complex_representation(self):
        values = np.arange(24).reshape(2, 3, 4) + 2j
        np.testing.assert_array_equal(unpack_complex(pack_complex(values)), values)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is only required by learning")
    def test_train_and_evaluate_on_disjoint_topologies(self):
        spec = {"scenario": {"blocks": 6}, "sweeps": {"capacity_bps": [1000]},
                "training": {"training_topologies": 2, "validation_topologies": 1, "epochs": 2}}
        rows = learning_sweep(spec)
        graph = next(row for row in rows if row["estimator"] == "GraphSAGE residual")
        training, validation = map(set, (graph["training_topology_seeds"], graph["validation_topology_seeds"]))
        self.assertFalse(training & validation)
        self.assertNotIn(graph["test_topology_seed"], training | validation)
        self.assertEqual(graph["neighbor_bits_per_block"], 0)
        self.assertTrue(np.isfinite(graph["nmse"]))
        self.assertEqual(len(graph["history"]), 2)
