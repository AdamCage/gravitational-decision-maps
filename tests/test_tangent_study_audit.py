"""Tamper checks against the small development archive, no model fitting."""

import gzip
import json
import unittest

from tangent_study.audit import summarize
from tangent_study.data import ROOT


class StudyAuditTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(gzip.decompress((ROOT / "dev/raw.json.gz").read_bytes()))

    def test_paired_world_tampering(self):
        row = next(r for r in self.raw["rows"] if r["family"] == "permuted")
        row["predictions"]["gated_one"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "Paired worlds"):
            summarize(self.raw)

    def test_missing_world(self):
        self.raw["rows"].pop()
        with self.assertRaisesRegex(ValueError, "roster"):
            summarize(self.raw)

    def test_invariant_violations(self):
        row = next(r for r in self.raw["rows"] if r["family"] == "invariant")
        row["predictions"]["gated_exact"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "invariant"):
            summarize(self.raw)

    def test_development_is_not_a_final_decision(self):
        results = summarize(self.raw, inputs=True)
        self.assertIsNone(results["go"])
        self.assertEqual(results["positive"]["worlds"], 8)


if __name__ == "__main__":
    unittest.main()
