import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ai_5g_load_balancing.cell_free.__main__ import main
from ai_5g_load_balancing.cell_free.reporting import aggregate


class ReportingTests(unittest.TestCase):
    def test_seed_pairing(self):
        rows = [{"estimator": name, "seed": seed, "nmse": base + delta, "samples": 200}
                for seed, base in ((12, .5), (42, .75))
                for name, delta in (("LMMSE", 0), ("LS", .25))]
        _, ls = aggregate(rows)
        self.assertEqual(ls["sample_count"], 400)
        self.assertEqual(ls["metrics"]["nmse"]["seed_count"], 2)
        self.assertEqual(ls["paired_difference"]["nmse"]["ci95"], [.25, .25])

    def test_experiment_cli_exports_json_and_csv(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            config = directory / "config.json"
            config.write_text(json.dumps({"benchmark": {"blocks": 4}, "sweeps": {"pilot_power_dbm": [0]}}))
            main(["experiment", "baseline", "--config", str(config), "--output", root, "--no-plots"])
            report = json.loads((directory / "metrics.json").read_text())
            with (directory / "metrics.csv").open(newline="", encoding="utf-8") as file:
                self.assertEqual(len(report["results"]), len(list(csv.DictReader(file))))
            self.assertTrue(report["aggregate"])
