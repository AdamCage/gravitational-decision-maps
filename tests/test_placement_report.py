"""Check the read-only export with the archived JSON documents. No raw signals."""
from collections import Counter
import csv
from fractions import Fraction as F
from io import StringIO
import unittest

from placement_study import report as r


class TestPlacementReport(unittest.TestCase):
    def test_artifacts_match_sources_and_cover_all_subjects(self):
        data, timing, proof = r.read()
        out = r.render_csv(data, timing)
        self.assertEqual(out, (r.BASE/"summary.csv").read_text(encoding="utf-8"))
        self.assertEqual(r.render_md(data, timing, proof), (r.BASE/"RESULTS.md").read_text(encoding="utf-8"))
        rows = list(csv.DictReader(StringIO(out)))
        self.assertEqual(Counter(row["scope"] for row in rows), {"person": 18*27, "fold": 4*30, "corpus": 60})
        self.assertEqual(len({(v["source"], v["direction"], v["person"], v["method"]) for v in rows}), len(rows))
        for row in rows:
            self.assertAlmostEqual(float(row["accuracy_pct"]) + float(row["error_pct"]), 100.)
            if row["scope"] == "person":
                self.assertNotIn(row["method"], r.POOLED)
                self.assertFalse(row["queries"])
                timings = timing[f"{row['source']}_{row['direction']}"]["predict"]
                self.assertEqual(float(row["roster_person_batch_s"]), timings[(int(row["person"])-1)%len(timings)])
            else:
                self.assertAlmostEqual(float(row["accuracy_pct"]), float(100*F(row["accuracy_fraction"])))
                self.assertAlmostEqual(float(row["roster_minus_method_pp"]), float(100*F(row["delta_fraction"])))
        flips = Counter(row["source"] for row in rows if row["sign_flip"] == "True")
        self.assertEqual(flips, {"dsads": 8, "mhealth": 4})

    def test_thresholds_are_strict_and_apply_to_every_control(self):
        a = {k: F(0) for k in r.METHODS}
        a["roster"] = F(1, 200)
        for k in ("single", "encoder", "receiver", "oracle"):
            self.assertFalse(r.verdicts(a)[k])
        a["roster"] += F(1, 10**12)
        self.assertTrue(all(r.verdicts(a).values()))
        a["hard"] = a["roster"]
        self.assertFalse(r.verdicts(a)["receiver"])
        self.assertTrue(r.verdicts(a)["encoder"])

    def test_checks_fail_on_missing_stress_or_incorrect_subject_score(self):
        data, timing, proof = r.read()
        key = proof["dsads"]["accuracy"]
        previous = key.pop("chronological")
        with self.assertRaisesRegex(ValueError, "audit coverage"):
            r.validate(data, timing, proof)
        key["chronological"] = previous
        data["mhealth"]["folds"]["0"]["people"]["10"]["roster"] += 1.
        with self.assertRaisesRegex(ValueError, "Person-weighted"):
            r.validate(data, timing, proof)

    def test_redraw_includes_identity_and_tv_is_separate(self):
        data, timing, proof = r.read()
        cert = proof["mhealth"]["sensitivity"]
        r0, loss, gain = map(F, (cert["strict_until"], cert["reset_cost"], cert["initial_gain"]))
        self.assertEqual(gain-r0*loss, 0)
        self.assertEqual(round(100*r0, 2), F("21.93"))
        self.assertEqual(round(100*r0*5/6, 2), F("18.28"))
        self.assertEqual(round(100*(gain-r.MARGIN)/loss, 2), F("19.55"))
        self.assertIsNone(proof["dsads"]["sensitivity"]["strict_until"])
        self.assertAlmostEqual(cert["reset_grid_pp"]["10"] - cert["lower_example_pp"], 2.)
        cert["lower_example_pp"] += .001
        with self.assertRaisesRegex(ValueError, "total variation"):
            r.validate(data, timing, proof)


if __name__ == "__main__":
    unittest.main()
