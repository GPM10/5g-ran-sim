import unittest

import numpy as np

from ai_5g_load_balancing.cell_free.fronthaul import Link, LinkConfig, Quantization
from ai_5g_load_balancing.cell_free.scenarios import ScenarioConfig
from ai_5g_load_balancing.cell_free.transport_experiment import run_transport


class FronthaulTests(unittest.TestCase):
    def test_quantization_range_distortion_and_bit_budget(self):
        values = np.array([-.65 + .13j, .37 - .93j, 1.6 + 2j])
        a = Quantization(4, 1).encode(values)
        b = Quantization(8).encode(values)
        self.assertEqual(a.saturated, 2)
        self.assertEqual(a.bit_count, 2 * len(values) * 4)
        self.assertEqual(b.bit_count, 2 * len(values) * 8 + 64)
        self.assertLess(np.mean(abs(b.decode() - values) ** 2), 1e-4)
        np.testing.assert_array_equal(Quantization(4).encode(values * 0).decode(), values * 0)

    def test_time_loss_and_admission(self):
        config = LinkConfig(capacity_bps=1000, length_km=4, processing_seconds=.01,
                            max_queue_seconds=.1, protocol_bits=0)
        link = Link(1, 2, config, np.random.default_rng(42))
        first = link.send(100, 0)
        second = link.send(100, .05)
        self.assertAlmostEqual(first.arrival, .11002)
        self.assertAlmostEqual(second.queue_seconds, .05)
        self.assertEqual(link.send(100, .06).status, "queue_rejected")
        self.assertEqual(link.transmitted_bits, 200)
        self.assertFalse(first.usable_at(.1))
        mean, peak = link.utilization(3, .1)
        self.assertAlmostEqual(mean, 2 / 3)
        self.assertAlmostEqual(peak, 1)
        lost = Link(1, 2, LinkConfig(loss_probability=1), np.random.default_rng(42))
        self.assertEqual(lost.send(40, 0).status, "lost")
        self.assertGreater(lost.transmitted_bits, 0)

    def test_processing_splits_and_capacity(self):
        scenario = ScenarioConfig(pilots=1, clustering="all", blocks=16).build(42)
        cfg = LinkConfig(protocol_bits=0)
        quant = Quantization(12)
        central = run_transport(scenario, "central_pilots", cfg, quant, 42, 12)
        local = run_transport(scenario, "local_csi", cfg, quant, 42, 12)
        self.assertLess(central["bits_per_update"], local["bits_per_update"])
        self.assertAlmostEqual(sum(local["bits_per_ap"]), sum(local["attributed_bits_per_ue"]))
        blocked = run_transport(scenario, "central_pilots", LinkConfig(capacity_bps=100),
                                quant, 42, 12)
        self.assertEqual(blocked["mean_se_bps_hz"], 0)
        self.assertGreater(blocked["nmse"], central["nmse"])
