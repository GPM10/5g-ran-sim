import unittest

from ai_5g_load_balancing.controller import strongest_signal_policy
from ai_5g_load_balancing.environment import NetworkEnvironment
from ai_5g_load_balancing.mobility import MobilityConfig, MobilityTracker
from ai_5g_load_balancing.mobility_benchmark import run_benchmark
from ai_5g_load_balancing.models import BaseStation, UserEquipment
from ai_5g_load_balancing.utils import TelemetryCollector


class MobilityTrackerTests(unittest.TestCase):
    def test_candidate_must_stay_above_hysteresis_for_full_timer(self):
        t = MobilityTracker(MobilityConfig(time_to_trigger_s=.2), .1)
        qualifies = {1: -67, 2: -61, 3: -70}
        other = {1: -67, 2: -70, 3: -61}
        self.assertEqual(t.decide(0, 1, 2, qualifies, 0).serving_cell, 1)
        self.assertEqual(t.decide(0, 1, 3, other, 1).serving_cell, 1)
        self.assertEqual(t.decide(0, 1, 2, qualifies, 2).serving_cell, 1)
        self.assertEqual(t.decide(0, 1, 2, qualifies, 3).serving_cell, 1)
        self.assertTrue(t.decide(0, 1, 2, qualifies, 4).handover)

    def test_short_returns_count_only_after_interruption(self):
        t = MobilityTracker(MobilityConfig(time_to_trigger_s=0, interruption_s=.2, ping_pong_window_s=.5), .1)
        self.assertTrue(t.decide(0, 1, 2, {1: -70, 2: -60}, 0).handover)
        blocked = t.decide(0, 2, 1, {1: -60, 2: -70}, 1)
        self.assertEqual(blocked.unavailable_reason, "handover_interruption")
        self.assertFalse(blocked.handover)
        self.assertTrue(t.decide(0, 2, 1, {1: -60, 2: -70}, 2).ping_pong)
        self.assertFalse(t.decide(0, 1, 2, {1: -70, 2: -60}, 8).ping_pong)

    def test_radio_failure_and_recovery_with_coverage_gate(self):
        t = MobilityTracker(MobilityConfig(failure_timer_s=.2, recovery_delay_s=.2), .1)
        weak = {1: -110, 2: -109}
        self.assertEqual(t.decide(0, 1, 2, weak, 0).serving_cell, 1)
        self.assertFalse(t.decide(0, 1, 2, weak, 1).radio_link_failure)
        self.assertTrue(t.decide(0, 1, 2, weak, 2).radio_link_failure)
        self.assertIsNone(t.decide(0, None, 2, {1: -109, 2: -86}, 3).serving_cell)
        self.assertIsNone(t.decide(0, None, 2, weak, 4).serving_cell)
        recovered = t.decide(0, None, 2, {1: -109, 2: -86}, 5)
        self.assertTrue(recovered.recovered)
        self.assertFalse(recovered.handover)
        self.assertEqual(recovered.serving_cell, 2)

    def test_initial_acquisition_waits_for_signal_without_counting_a_failure(self):
        t = MobilityTracker(MobilityConfig(), .1)
        result = t.decide(1, None, 1, {1: -110}, 0)
        self.assertEqual(result.unavailable_reason, "no_coverage")
        self.assertFalse(result.radio_link_failure)
        result = t.decide(1, None, 1, {1: -80}, 1)
        self.assertEqual(result.serving_cell, 1)
        self.assertIsNone(result.unavailable_reason)
        self.assertFalse(result.recovered)


class MobilityEnvironmentTests(unittest.TestCase):
    def make_environment(self, enabled=True):
        cells = [BaseStation(10, 10, 10, height_m=5), BaseStation(20, 90, 10, height_m=5)]
        ue = UserEquipment(0, 10, 10, traffic_profile="control",
                           trajectory=[{"x": 10, "y": 10}, {"x": 90, "y": 10, "hold_steps": 8}])
        config = MobilityConfig(time_to_trigger_s=0, interruption_s=.2) if enabled else None
        env = NetworkEnvironment(
            cells, [ue], mobility_config=config, telemetry=TelemetryCollector(),
            rl_config={"timestep_s": .1, "fading": {"mean_power": True},
                       "demand_shape": {"season_amplitude": 0, "spike_probability": 0}},
        )
        return env

    def test_classic_interruption_preserves_backlog_and_resumes_service(self):
        env = self.make_environment()
        env.step(strongest_signal_policy)
        self.assertGreater(env.last_user_metrics[0]["throughput"], 0)
        env.step(strongest_signal_policy)
        first = env.last_user_metrics[0]
        self.assertEqual(first["serving_cell"], 20)
        self.assertTrue(first["handover"])
        self.assertEqual(first["carrier_rates"], [])
        self.assertEqual(first["throughput"], 0)
        env.step(strongest_signal_policy)
        self.assertGreater(env.last_user_metrics[0]["queue_mbits"], first["queue_mbits"])
        self.assertEqual(env.last_user_metrics[0]["throughput"], 0)
        env.step(strongest_signal_policy)
        self.assertGreater(env.last_user_metrics[0]["throughput"], 0)
        self.assertIsNone(env.last_user_metrics[0]["unavailable_reason"])

    def test_rl_uses_same_state_machine_and_reports_actual_cell_id(self):
        env = self.make_environment()
        env.reset_for_rl()
        env.step_with_actions([0], candidate_map=[[0, 1]])
        _, _, info = env.step_with_actions([1], candidate_map=[[0, 1]])
        metric = info["metrics"][0]
        self.assertEqual(metric["serving_cell"], 20)
        self.assertTrue(metric["handover"])
        self.assertEqual(metric["throughput"], 0)
        env.reset_for_rl()
        _, _, info = env.step_with_actions([1], candidate_map=[[0, 1]])
        self.assertIsNone(info["metrics"][0]["unavailable_reason"])

    def test_legacy_mode_services_the_new_cell_immediately(self):
        env = self.make_environment(enabled=False)
        env.step(strongest_signal_policy)
        env.step(strongest_signal_policy)
        self.assertEqual(env.history["handover_count"], [0, 1])
        self.assertGreater(env.last_user_metrics[0]["throughput"], 0)


class MobilityBenchmarkTests(unittest.TestCase):
    def test_paired_routes_cover_ping_pong_and_recovery(self):
        results = run_benchmark()["results"]
        rows = {(row["route"], row["profile"], row["policy"]): row for row in results}
        for profile in ("pedestrian", "vehicular"):
            immediate = rows["boundary", profile, "immediate"]
            guarded = rows["boundary", profile, "guarded"]
            self.assertLess(guarded["ping_pongs"], immediate["ping_pongs"])
            self.assertLess(guarded["without_radio_service_s"], immediate["without_radio_service_s"])
            recovery = rows["coverage_gap", profile, "guarded"]
            self.assertEqual((recovery["radio_link_failures"], recovery["recoveries"]), (1, 1))
            self.assertGreater(recovery["without_radio_service_s"], 0)
