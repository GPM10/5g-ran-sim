import unittest

from ai_5g_load_balancing.packet_transport import PacketServer
from ai_5g_load_balancing.qos import RadioDelivery
from ai_5g_load_balancing.resilience_benchmark import run_benchmark


class PacketServerTests(unittest.TestCase):
    def test_partial_serialization_resumes_at_new_rate(self):
        server = PacketServer(.2)
        packet = RadioDelivery(0, 0, 0, .02, 1, .1)
        self.assertEqual(server.feed([(.02, packet)], .05, 1), ([], []))
        self.assertAlmostEqual(server.backlog_mbits, .07)
        self.assertEqual(server.feed([], .1, 0), ([], []))
        delivered, dropped = server.feed([], .2, 2)
        self.assertEqual(dropped, [])
        self.assertEqual(delivered[0][1], packet)
        self.assertAlmostEqual(delivered[0][0], .135)

    def test_buffer_admission_observes_previous_serialization(self):
        first = RadioDelivery(0, 0, 0, 0, 1, .1)
        second = RadioDelivery(1, 0, 0, .02, 1, .1)
        server = PacketServer(.1)
        delivered, dropped = server.feed([(0, first), (.02, second)], .1, 1)
        self.assertEqual(dropped, [second])
        self.assertEqual(delivered, [(.1, first)])
        self.assertAlmostEqual(server.sent_mbits, .1)


class ResilienceBenchmarkTests(unittest.TestCase):
    def test_paired_traffic_is_accounted_for_through_application_delivery(self):
        baseline, path_aware = run_benchmark()["results"]
        self.assertEqual(baseline["offered_by_origin_window"], path_aware["offered_by_origin_window"])
        for result in (baseline, path_aware):
            for stats in result["classes"].values():
                self.assertEqual(stats["delivered"], stats["on_time"] + stats["late"])
                self.assertEqual(stats["offered"], stats["delivered"] + stats["pending"]
                                 + stats["wan_dropped"] + stats["upf_dropped"] + stats["radio_expired"])
                self.assertEqual(stats["pending"], 0)
        self.assertGreater(baseline["classes"]["urllc"]["wan_dropped"], 0)
        self.assertLess(path_aware["classes"]["urllc"]["deadline_miss_pct_resolved"],
                        baseline["classes"]["urllc"]["deadline_miss_pct_resolved"])
        self.assertTrue(baseline["recovery_required"])
        self.assertIsNotNone(baseline["recovery_s"])
