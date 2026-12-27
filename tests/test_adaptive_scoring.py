"""Scoring tests with fabricated decisions and explicitly supplied targets."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_study.scoring import PRIMARY, _gate, score
from tests.test_adaptive_audit import _fixture


class AdaptiveScoringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "mock.json"
        self.report, self.arrays = _fixture()
        a = self.arrays
        self.labels = np.ones_like(a["ids"], dtype=np.uint8)
        for key in a:
            if key.startswith("test/"):
                a[key].fill(0)
        a["events"] = np.tile(np.array([0, 1, 2, 3, 4, 6, 6, 6], dtype=np.uint8), (4, 8))
        a["abstain"] = a["events"] == 0
        a["test/adaptive"][~a["abstain"]] = 1
        a["test/profile"][a["events"] == 2] = 1
        a["test/clean"].fill(1)
        a["test/clean"][0, 1] = 2
        a["test/clean_adaptive"][:] = a["test/clean"]
        self._write()

    def _write(self):
        for i, run in enumerate(self.report["runs"]):
            name = run["selected"]
            self.arrays["test/selected"][i] = self.arrays[
                "test/" + ("raw" if name == "identity" else name)][i]
        archive = self.path.with_suffix(".npz")
        np.savez(archive, **self.arrays)
        self.report["decisions_sha256"] = sha256(archive.read_bytes()).hexdigest()
        self.path.write_text(json.dumps(self.report), encoding="utf-8")

    def test_scored_order_and_denominator(self):
        result = score(self.path, self.labels)
        self.assertEqual(result, score(str(self.path), self.labels.ravel()))
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["passed"])
        self.assertEqual(result["design"]["rows"], self.labels.size)
        self.assertEqual(result["abstain_rate"], 1 / 8)
        accuracy = result["accuracy"]
        self.assertEqual(accuracy["adaptive"], 7 / 8)
        self.assertEqual(accuracy["profile"], 1 / 8)
        self.assertEqual(accuracy["selected"], 1 / 32)
        self.assertEqual(accuracy["clean"], 255 / 256)
        self.assertEqual(result["agreement"]["clean"], 1.)
        self.assertEqual(result["agreement"]["adaptive"], 223 / 256)
        self.assertEqual(set(result["agreement"]), set(accuracy))
        self.assertNotIn("legacy", accuracy)
        self.assertEqual(set(result["contrasts"]), set(accuracy) - {"adaptive"})
        for name in PRIMARY:
            c = result["contrasts"][name]
            self.assertEqual(c["delta_pp"], 100 * (accuracy["adaptive"] - accuracy[name]))
            self.assertGreater(c["paired2_ci95_pp"][0], 0)

    def test_observed_event_counts_and_no_events(self):
        r = score(self.path, self.labels)
        groups = r["subgroups"]
        self.assertEqual(set(groups), {"0", "1", "2", "3", "4", "6"})
        self.assertEqual(groups["0"]["abstain_rate"], 1.)
        self.assertEqual(groups["6"]["rows"], 96)
        self.assertEqual(groups["6"]["delta_pp"]["profile"], 100.)
        self.assertEqual(groups["2"]["delta_pp"]["profile"], 0.)
        self.assertEqual(set(groups["2"]["accuracy"]), set(r["accuracy"]))
        self.assertEqual(sum(g["rows"] for g in groups.values()), self.labels.size)
        self.arrays["events"].fill(2)
        self._write()
        self.assertEqual(set(score(self.path, self.labels)["subgroups"]), {"2"})
        del self.arrays["events"]
        self._write()
        self.assertEqual(score(self.path, self.labels)["subgroups"], {})

    def test_profile_loss_clean_loss_and_oversize_are_preserved(self):
        self.arrays["test/profile"].fill(1)
        self.arrays["test/clean_adaptive"][1, 2] = 0
        self.report["runs"][1]["adaptive"]["bytes"] = 2 ** 20 + 1
        self._write()
        r = score(self.path, self.labels)
        self.assertFalse(r["passed"])
        self.assertTrue(r["gate"]["raw"] and r["gate"]["selected"])
        for name in ("profile", "clean", "memory"):
            self.assertFalse(r["gate"][name])
        self.assertEqual(r["clean_loss_pp"], 100 / 256)
        self.assertEqual(r["contrasts"]["profile"]["delta_pp"], -12.5)
        self.assertEqual(r["contrasts"]["profile"]["losses"], 32)

    def test_exact_gate_boundaries_and_strict_intervals(self):
        c = {name: dict(wins=14, losses=4, ci95_pp=[.1, 2.], paired2_ci95_pp=[.1, 2.])
             for name in PRIMARY}
        self.assertTrue(all(_gate(c, 1000, 3, 2 ** 20).values()))
        c["raw"]["wins"] -= 1
        c["selected"]["paired2_ci95_pp"][0] = 0.
        c["profile"]["ci95_pp"][0] = 0.
        self.assertFalse(any(_gate(c, 1000, 4, 2 ** 20 + 1).values()))

    def test_reject_bad_targets_events_and_archive(self):
        y = self.labels
        for bad in (y.T, y[:, :-1], y.astype(float), y.astype(bool), y + 100, -y.astype(int)):
            with self.assertRaisesRegex(ValueError, "labels"):
                score(self.path, bad)
        for bad in (y.T, y.astype(float), y * 5):
            self.arrays["events"] = bad
            self._write()
            with self.assertRaisesRegex(ValueError, "event"):
                score(self.path, y)
        with self.path.with_suffix(".npz").open("ab") as archive:
            archive.write(b"altered")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            score(self.path, y)


if __name__ == "__main__":
    unittest.main()
