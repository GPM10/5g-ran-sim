import unittest

from ai_5g_load_balancing.controller import strongest_signal_policy
from ai_5g_load_balancing.environment import NetworkEnvironment
from ai_5g_load_balancing.handover_interfaces import HandoverInterfaceConfig, HandoverInterfaces
from ai_5g_load_balancing.mobility import MobilityConfig
from ai_5g_load_balancing.models import BaseStation, UserEquipment
from ai_5g_load_balancing.utils import TelemetryCollector


def delivered(model: HandoverInterfaces) -> list[tuple[str, str]]:
    return [(event["interface"], event["message"]) for event in model.events
            if event["event"] == "message_delivered"]


class HandoverProtocolTests(unittest.TestCase):
    def test_xn_preparation_and_n2_path_switch_use_separate_deadlines(self):
        model = HandoverInterfaces(HandoverInterfaceConfig(timeout_s=.1))
        self.assertFalse(model.prepare(1, 10, 20, 0))
        model.advance(.019)
        self.assertFalse(model.prepare(1, 10, 20, .019))
        model.advance(.020)
        self.assertTrue(model.prepare(1, 10, 20, .020))
        model.radio_switched(1, .020)
        model.radio_service_resumed(1, .085)
        model.advance(.125)
        self.assertEqual(delivered(model), [
            ("Xn-C", "HANDOVER REQUEST"), ("Xn-C", "HANDOVER REQUEST ACKNOWLEDGE"),
            ("N2", "PATH SWITCH REQUEST"), ("N2", "PATH SWITCH REQUEST ACKNOWLEDGE"),
        ])
        self.assertEqual(model.events[-1]["event"], "path_switch_acknowledged")

    def test_n2_preparation_and_notification_when_no_xn_link_exists(self):
        model = HandoverInterfaces(HandoverInterfaceConfig(xn_pairs=()))
        self.assertFalse(model.prepare(2, 10, 20, 1))
        model.advance(1.080)
        self.assertTrue(model.prepare(2, 10, 20, 1.080))
        model.radio_switched(2, 1.080)
        model.radio_service_resumed(2, 1.280)
        model.advance(1.3)
        self.assertEqual(delivered(model), [("N2", name) for name in (
            "HANDOVER REQUIRED", "HANDOVER REQUEST", "HANDOVER REQUEST ACKNOWLEDGE",
            "HANDOVER COMMAND", "HANDOVER NOTIFY",
        )])
        self.assertEqual(model.events[-1]["event"], "handover_notified")

    def test_target_rejection_returns_to_source_through_the_amf(self):
        model = HandoverInterfaces(
            HandoverInterfaceConfig(mode="n2", target_load_limit=.5), lambda _: .8,
        )
        self.assertFalse(model.prepare(2, 10, 20, 0))
        model.advance(.08)
        self.assertFalse(model.prepare(2, 10, 20, .08))
        self.assertEqual(model.events[-1]["event"], "rejected")
        self.assertEqual(delivered(model)[-2:], [
            ("N2", "HANDOVER FAILURE"), ("N2", "HANDOVER PREPARATION FAILURE"),
        ])

    def test_losses_time_out_and_respect_retry_wait(self):
        model = HandoverInterfaces(HandoverInterfaceConfig(loss_probability=1, timeout_s=.1, retry_wait_s=.2))
        model.prepare(2, 10, 20, 0)
        model.advance(.1)
        self.assertEqual(model.events[-1]["event"], "timed_out")
        self.assertFalse(model.prepare(2, 10, 20, .2))
        self.assertEqual(sum(event["event"] == "preparation_started" for event in model.events), 1)
        self.assertFalse(model.prepare(2, 10, 20, .31))
        self.assertEqual(sum(event["event"] == "message_lost" for event in model.events), 2)

    def test_cancelled_transaction_does_not_consume_late_acknowledgement(self):
        model = HandoverInterfaces(HandoverInterfaceConfig())
        model.prepare(2, 10, 20, 0)
        model.advance(.01)
        model.cancel_preparation(2, .015)
        model.prepare(2, 10, 30, .015)
        model.advance(.02)
        self.assertFalse(model.prepare(2, 10, 30, .02))
        model.advance(.035)
        self.assertTrue(model.prepare(2, 10, 30, .035))
        self.assertEqual([event["target_cell"] for event in model.events
                          if event["event"] == "prepared"], [30])


class HandoverInterfaceEnvironmentTests(unittest.TestCase):
    def test_source_keeps_serving_until_prepared_then_radio_interrupts(self):
        cells = [BaseStation(10, 15, 15, height_m=5), BaseStation(20, 35, 15, height_m=5)]
        ue = UserEquipment(0, 15, 15, traffic_profile="control",
                           trajectory=[{"x": 15, "y": 15}, {"x": 35, "y": 15, "hold_steps": 8}])
        env = NetworkEnvironment(
            cells, [ue], telemetry=TelemetryCollector(),
            mobility_config=MobilityConfig(time_to_trigger_s=0, interruption_s=.1),
            handover_interface_config=HandoverInterfaceConfig(mode="xn", xn_delay_ms=75),
            rl_config={"timestep_s": .1, "fading": {"mean_power": True}},
        )
        trace = []
        for _ in range(6):
            env.step(strongest_signal_policy)
            trace.append(env.last_user_metrics[0])
        self.assertEqual([row["serving_cell"] for row in trace], [10, 10, 10, 20, 20, 20])
        self.assertGreater(trace[2]["throughput"], 0)
        self.assertEqual(trace[3]["throughput"], 0)
        self.assertGreater(trace[4]["throughput"], 0)
        self.assertEqual([event["event"] for event in env.handover_interfaces.events
                          if event["event"] == "path_switch_acknowledged"], ["path_switch_acknowledged"])
        env.reset_for_rl()
        self.assertEqual(env.handover_interfaces.events, [])
