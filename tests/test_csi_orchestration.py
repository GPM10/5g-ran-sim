import unittest

from ai_5g_load_balancing.cell_free.orchestration import orchestration_sweep


class OrchestrationTests(unittest.TestCase):
    def test_capacity_changes_causal_action(self):
        rows = orchestration_sweep({
            "scenario": {"blocks": 4},
            "windows": [{"capacity_bps": 1e9}, {"capacity_bps": 1.95e7}],
        })
        self.assertEqual(len(rows), 6)
        greedy = [row for row in rows if row["policy"] == "Greedy nominal score"]
        self.assertNotEqual(greedy[0]["action"], greedy[1]["action"])
        self.assertEqual(len({row["scenario_seed"] for row in rows[:3]}), 1)
