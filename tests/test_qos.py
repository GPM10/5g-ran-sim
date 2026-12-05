import unittest

import numpy as np

from ai_5g_load_balancing.controller import strongest_signal_policy
from ai_5g_load_balancing.environment import NetworkEnvironment
from ai_5g_load_balancing.models import BaseStation, UserEquipment
from ai_5g_load_balancing.qos import PacketQueue, PacketScheduler, QosConfig
from ai_5g_load_balancing.qos_benchmark import run_benchmark
from ai_5g_load_balancing.utils import TelemetryCollector


class PacketQueueTests(unittest.TestCase):
    def test_partial_packet_expires_and_later_packets_complete_on_time(self):
        queue = PacketQueue(.1, .05)
        queue.enqueue(.1, 0)
        sent, _ = queue.serve(1, 0, .1)
        self.assertAlmostEqual(sent, .05)
        self.assertEqual(queue.missed, 1)
        self.assertEqual(queue.latencies_ms, [])
        self.assertEqual(queue.backlog_mbits, 0)
        queue.enqueue(.2, .1)
        sent, _ = queue.serve(4, .1, .2)
        self.assertAlmostEqual(sent, .2)
        np.testing.assert_allclose(queue.latencies_ms, [25, 50])
        self.assertEqual(queue.offered, 3)
        self.assertEqual(queue.missed, 1)

    def test_packetization_carries_subpacket_bits_between_slots(self):
        queue = PacketQueue(.012, .04)
        queue.enqueue(.006, 0)
        self.assertEqual(queue.offered, 0)
        queue.enqueue(.006, .01)
        self.assertEqual(queue.offered, 1)
        self.assertAlmostEqual(queue.next_deadline, .05)


class PacketSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.users = [UserEquipment(0, 0, 0, traffic_profile="control"),
                      UserEquipment(1, 0, 0, traffic_profile="embb")]

    def test_deadline_share_prioritizes_earlier_expiry_with_fair_floor(self):
        sched = PacketScheduler(self.users, QosConfig(deadline_share=.75), .01, "deadline")
        for queue in sched.queues.values():
            queue.enqueue(1, 0)
        remaining = np.ones(2)
        allocation = sched.allocate(self.users, [1, 1], 8, remaining)
        self.assertEqual(allocation, {0: 7, 1: 1})
        np.testing.assert_allclose(remaining, [.93, .99])

    def test_round_robin_rotates_single_residual_block(self):
        sched = PacketScheduler(self.users, QosConfig(), .01, "rr")
        self.assertEqual(sched.allocate(self.users, [1, 1], 1, np.ones(2)), {0: 1, 1: 0})
        sched.slot += 1
        self.assertEqual(sched.allocate(self.users, [1, 1], 1, np.ones(2)), {0: 0, 1: 1})

    def test_multicarrier_rates_feed_one_packet_queue(self):
        ue = UserEquipment(0, 10, 10, traffic_profile="control", mobility_profile="static")
        bs = BaseStation(0, 10, 10, carriers=[
            {"name": band, "frequency_ghz": frequency, "bandwidth_mhz": 20,
             "tx_power_dbm": 30, "resource_blocks": 32}
            for band, frequency in (("primary", 3.5), ("secondary", 4.0))
        ])
        env = NetworkEnvironment(
            [bs], [ue], telemetry=TelemetryCollector(), qos_config=QosConfig(packet_size_mbits=.006),
            rl_config={"timestep_s": .01, "fading": {"mean_power": True},
                       "demand_shape": {"season_amplitude": 0, "spike_probability": 0}},
        )
        env.step(strongest_signal_policy)
        metrics = env.last_user_metrics[0]
        self.assertAlmostEqual(metrics["throughput"], .6)
        self.assertEqual(len(metrics["carrier_rates"]), 2)
        self.assertAlmostEqual(sum(c["throughput_mbps"] for c in metrics["carrier_rates"]), .6)
        self.assertEqual(len(env.packet_scheduler.queues[0].latencies_ms), 1)
        env.reset_for_rl()
        self.assertEqual(env.packet_scheduler.queues[0].offered, 0)


class QosBenchmarkTests(unittest.TestCase):
    def test_paired_traffic_accounting_and_deadline_tradeoff(self):
        rows = {row["scheduler"]: row["classes"] for row in run_benchmark()["results"]}
        for profile in ("urllc", "embb"):
            self.assertEqual(len({stats[profile]["offered_packets"] for stats in rows.values()}), 1)
            for stats in rows.values():
                flow = stats[profile]
                self.assertEqual(flow["offered_packets"], flow["missed_packets"] +
                                 flow["delivered_packets"] + flow["pending_packets"])
        self.assertLess(rows["deadline"]["urllc"]["missed_packets"], rows["rr"]["urllc"]["missed_packets"])
        self.assertGreater(rows["deadline"]["embb"]["minimum_user_burst_goodput_mbps"], 0)
