from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import json

from tools import verified_full_run as driver
from tools.verified_full_table import METHODS, aggregate, break_even, latex, verified_payload


class TableAccounting(unittest.TestCase):
    def test_strict_break_even_all_slope_and_setup_signs(self):
        baseline = dict(query_ns=100, setup_ns=100)
        for setup in (83, 100, 120):
            for query in (70, 100, 120):
                result = break_even(10, baseline, dict(setup_ns=setup, query_ns=query))
                for n in range(1, 200):
                    within = bool(result and result["min_rows"] <= n and (
                        result["max_rows"] is None or n <= result["max_rows"]))
                    self.assertEqual(within, 10 * setup + n * query < 1000 + n * 100)

    @staticmethod
    def sample_fold(values):
        results = {m: {"stable": 1, "terminal_loss": 1, "strict_initial": 3,
                       "unresolved": 1, "row_steps": 0, "facet_failures": [],
                       "interval_failures": []} for m in METHODS}
        samples = []
        for setup, query in values:
            samples.append({"methods": {m: dict(setup_ns=setup, query_ns=query,
                                                 total_ns=setup + query, process_ns=setup + query,
                                                 cpu_load_percent=[100., 0.]) for m in METHODS}})
        return dict(queries=3, horizons=[dict(horizon=.5, results=results, samples=samples,
                                             sampled_departures=1, sampled_losses=1)])

    def test_sum_replicates_before_median_and_total_before_median(self):
        first = self.sample_fold([(6, 8), (1, 4), (5, 5)])
        second = self.sample_fold([(3, 5), (10, 4), (1, 10)])
        archive = {"protocol": {"repeats": 3}, "environment": {"logical_cores": 2}}
        row = aggregate(archive, [first, second], 0)
        method = row["methods"]["interval"]
        self.assertEqual(method["median"],
                         dict(setup_ns=9, query_ns=13, total_ns=21, process_ns=21))
        self.assertEqual(method["pass_totals"]["total_ns"], [22, 19, 21])
        self.assertEqual(method["weighted_load_percent"], [100., 0.])
        self.assertEqual(row["queries"], 6)
        self.assertEqual(method["decided"], 4)
        self.assertIn("0.50 & 4 & 4 & 4", latex({"scopes": {"all": [row]}}))

    def test_decision_archive_rejects_modified_counts_and_sources(self):
        # Exercise the real check and raw writer on one iris fold. No network
        # or machine-specific reference timings are needed for this test.
        fold = next(driver.cases(driver.CACHE))
        with (TemporaryDirectory() as scratch, patch.dict(driver.EXPECTED, {"iris": 50}, clear=True),
              patch.object(driver.transfer, "FOLDS", 1), patch.object(driver, "cases", return_value=[fold])):
            path = Path(scratch) / "decisions.json"
            driver.run(SimpleNamespace(output=path, cpu=None, repeats=0, cache=None))
            archive = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(verified_payload(archive)), 1)
            modified = deepcopy(archive)
            modified["folds"][0]["horizons"][0]["results"]["facet"]["stable"] += 1
            with self.assertRaisesRegex(ValueError, "totals"):
                verified_payload(modified)
            archive["code_sha256"]["crossing/affine_safe.py"] = "modified"
            with self.assertRaisesRegex(ValueError, "code"):
                verified_payload(archive)


if __name__ == "__main__":
    unittest.main()
