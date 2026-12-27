"""Tamper checks using fabricated arrays and a temporary reference corpus only."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from physical_study import audit
from physical_study.common import combine, export


def _fixture():
    rng = np.random.default_rng(7950)
    rows = []
    for r, best in enumerate(("identity", "small", "earlier")):
        n = 48
        y = rng.integers(0, 3, n, dtype=np.uint8)
        t = rng.integers(0, 3, 256)
        hits = {"identity": [245, 220, 228][r], "profile": 256, "oversize": 255,
                "earlier": 245, "later": 245, "small": [243, 245, 241][r]}
        sizes = [0, 1024, 2**20 + 1, 2**20, 2**20, 128]
        methods = {k: dict(hits=v, bytes=size) for (k, v), size in zip(hits.items(), sizes)}
        val = {"teacher": t}
        pred = {}
        for k, count in hits.items():
            val[k] = (t + (np.arange(256) >= count)) % 3
            pred["raw" if k == "identity" else k] = rng.integers(0, 3, n, dtype=np.uint8)
        pred.update(clean=y.copy(), clean_profile=y.copy(), quant=y.copy(),
                    selected=pred["raw" if best == "identity" else best].copy())
        rows.append(dict(ids=np.arange(n*r, n*r+n), labels=y, blocks=np.arange(n)//4,
                         val=val, test=pred, info=dict(methods=methods, selected=best,
                                                     diagnostics={"arbitrary": 0.1})))
    result, arrays = combine(rows)
    result.update(source="fixture", channel="mock")
    arrays["metadata"] = np.arange(5)
    return result, arrays


class PhysicalAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "mock.json"
        self.report, self.arrays = _fixture()
        with redirect_stdout(io.StringIO()):
            export(self.path, self.report, self.arrays)

    def _rewrite(self, new_data=False):
        if new_data:
            data = self.path.with_suffix(".npz")
            np.savez_compressed(data, **self.arrays)
            self.report["decisions_sha256"] = sha256(data.read_bytes()).hexdigest()
        self.path.write_text(json.dumps(self.report), encoding="utf-8")

    def test_roundtrip_selection_and_cli(self):
        checked = audit.verify(str(self.path))
        self.assertEqual(checked["rows"], 144)
        self.assertEqual(checked["selected"], ["identity", "small", "earlier"])
        self.assertEqual(checked["ci95_pp"], self.report["contrasts"]["selected"]["ci95_pp"])
        with patch("sys.argv", ["audit", str(self.path), str(self.path)]), redirect_stdout(io.StringIO()) as out:
            audit.main()
        self.assertEqual(json.loads(out.getvalue())["verified"], [checked, checked])

    def test_npz_digest(self):
        with self.path.with_suffix(".npz").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit.verify(self.path)

    def test_bad_validation_hits_and_selection(self):
        self.report["runs"][0]["methods"]["profile"]["hits"] -= 1
        self._rewrite()
        with self.assertRaisesRegex(ValueError, "validation hits"):
            audit.verify(self.path)
        self.report["runs"][0]["methods"]["profile"]["hits"] += 1
        for r, bad in [(0, "earlier"), (1, "profile"), (2, "oversize"), (2, "later")]:
            with self.subTest(winner=bad):
                old = self.report["runs"][r]["selected"]
                self.report["runs"][r]["selected"] = bad
                self._rewrite()
                with self.assertRaisesRegex(ValueError, "validation selection"):
                    audit.verify(self.path)
                self.report["runs"][r]["selected"] = old

    def test_selected_vector_substituted(self):
        self.arrays["test/selected"][1, 3] ^= 1
        self._rewrite(True)
        with self.assertRaisesRegex(ValueError, "selected decisions"):
            audit.verify(self.path)

    def test_validation_vector_substituted(self):
        self.arrays["val/teacher"][0, 2] ^= 1
        self._rewrite(True)
        with self.assertRaisesRegex(ValueError, "validation hits"):
            audit.verify(self.path)

    def test_metadata_changes(self):
        for field, key in [("accuracy", "profile"), ("design", "rows")]:
            with self.subTest(metric=key):
                self.report[field][key] += 1
                self._rewrite()
                with self.assertRaisesRegex(ValueError, field):
                    audit.verify(self.path)
                self.report[field][key] -= 1
        self.report["contrasts"]["clean"]["losses"] += 1
        self._rewrite()
        with self.assertRaisesRegex(ValueError, "contrasts"):
            audit.verify(self.path)

    def test_primary_independent_of_common_statistics(self):
        # If both the published summary and its generator share an error,
        # the second calculation still has to reject the estimate.
        with patch.object(audit, "summarize", return_value=self.report):
            for field in ("ci95_pp", "paired2_ci95_pp"):
                with self.subTest(field=field):
                    self.report["contrasts"]["selected"][field][0] += 1
                    self._rewrite()
                    with self.assertRaisesRegex(ValueError, "Independent primary"):
                        audit.verify(self.path)
                    self.report["contrasts"]["selected"][field][0] -= 1
            self.report["contrasts"]["selected"]["delta_pp"] += 10
            self._rewrite()
            with self.assertRaisesRegex(ValueError, "Independent primary delta"):
                audit.verify(self.path)

    def test_duplicate_ids_across_replicates(self):
        self.arrays["ids"][1, 1] = self.arrays["ids"][0, 0]
        self._rewrite(True)
        with self.assertRaisesRegex(ValueError, "frame IDs"):
            audit.verify(self.path)

    def test_missing_arm_and_invalid_blocks(self):
        self.arrays["blocks"][0, 1] = 2
        self._rewrite(True)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            audit.verify(self.path)
        self.arrays["blocks"][0, 1] = 0
        del self.report["runs"][2]["methods"]["oversize"]
        self._rewrite()
        with self.assertRaisesRegex(ValueError, "method roster"):
            audit.verify(self.path)

    def test_reference_alignment_uses_ids(self):
        # Never access the actual source archives during a fixture test.
        with patch.object(audit, "REFERENCE", self.path.parent):
            self.report["source"] = "letters"
            reference = self.path.parent / "letters.npz"
            source = self.arrays["labels"].ravel()[::-1].copy()
            self.arrays["ids"] = len(source) - 1 - self.arrays["ids"]
            np.savez(reference, labels=source)
            digest = sha256(reference.read_bytes()).hexdigest()
            manifest = dict(sha256={"paired_study/results/letters.npz": digest})
            (self.path.parent / "release.json").write_text(json.dumps(manifest), encoding="utf-8")
            self._rewrite(True)
            self.assertEqual(audit.verify(self.path)["rows"], 144)
            self.arrays["labels"][1, 0] ^= 1
            self._rewrite(True)
            with self.assertRaisesRegex(ValueError, "published image ID"):
                audit.verify(self.path)
            self.arrays["ids"][1, 0] = len(source)
            self._rewrite(True)
            with self.assertRaisesRegex(ValueError, "out of range"):
                audit.verify(self.path)
            reference.write_bytes(b"tamper")
            with self.assertRaisesRegex(ValueError, "Reference label archive"):
                audit.verify(self.path)

    def test_duplicate_json_key(self):
        original = self.path.read_text(encoding="utf-8")
        self.path.write_text('{"source":"fake",' + original[1:], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            audit.verify(self.path)
