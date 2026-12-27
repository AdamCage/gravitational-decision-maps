"""Tamper checks on fabricated unlabelled prediction archives."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_study.audit import check_contrast, verify
from paired_study.verify_external import parameter_bytes
from physical_study.stats import summarize


def _methods(d, count):
    ridge = dict(penalty=.01)
    kernel = dict(gamma=.05, decay=.001, residual=False)
    configs = dict(identity={}, offset={}, direct=ridge, residual=ridge, distill=ridge,
                   mlp=dict(penalty=.01, iterations=10, converged=True), krr=kernel,
                   nystrom=dict(kernel, count=128), attention=dict(gamma=1.),
                   profile=dict(profiles=count, cutoff=.025), one_axis={},
                   mahalanobis=dict(shrink=1.), clip=dict(radius=3.))
    if count:
        configs["student"] = dict(scale=1.)
    configs["mix"] = dict(left="identity", right="residual", weight=.25)
    sizes, methods = {}, {}
    for key, cfg in configs.items():
        sizes[key] = parameter_bytes(key, cfg, sizes, d, count)
        methods[key] = dict(config=cfg, bytes=sizes[key])
    if not count:
        methods["student"] = dict(config=dict(unavailable=True), bytes=8)
    methods["range_reject"] = dict(config=dict(bound=float(np.sqrt(d - 1))), bytes=8)
    methods["mad_reject"] = dict(config=dict(radius=4.), bytes=8)
    for name in ("hist_score", "hist_teacher", "context_boost"):
        methods[name] = dict(config={}, bytes=100000)
    return methods


def _fixture():
    rng = np.random.default_rng(128041)
    r, n, d = 4, 64, 101
    a = dict(ids=rng.permutation(r*n).reshape(r, n),
             blocks=np.arange(r*n).reshape(r, n)//16,
             abstain=rng.random((r, n)) < .2, extra=np.arange(4))
    teacher = rng.integers(d, size=(r, 256), dtype=np.uint8)
    a["val/teacher"] = teacher
    a["val/adaptive"] = teacher.copy()
    names = _methods(d, 2)
    for name in names:
        a["val/" + name] = (teacher + 1) % d
    for name in (set(names) - {"identity"}) | {"raw", "selected", "clean", "clean_adaptive",
                                                  "adaptive", "axes_model", "no_context",
                                                  "ungated", "regression"}:
        a["test/" + name] = rng.integers(d, size=(r, n), dtype=np.uint8)
    a["test/adaptive"][a["abstain"]] = a["test/raw"][a["abstain"]]
    runs = []
    for i, winner in enumerate(("identity", "profile", "clip", "hist_teacher")):
        methods = _methods(d, 0 if i == 0 else 2)
        # KRR exceeds 1 MiB at d=101. Keep it even though it wins on hit count.
        counts = dict(krr=256, **{winner: 245})
        if i == 0:
            counts.update(student=245, offset=245)
            a["test/student"][i] = a["test/raw"][i]
        if i == 2:
            counts.update(range_reject=245, mad_reject=245)
        if i == 3:
            counts.update(hist_score=245, context_boost=245)
            methods["hist_score"]["bytes"] = 100001
        for key, row in methods.items():
            hits = row["hits"] = counts.get(key, 180)
            a["val/" + key][i, :hits] = teacher[i, :hits]
        a["test/selected"][i] = a["test/" + ("raw" if i == 0 else winner)][i]
        runs.append(dict(methods=methods, adaptive=dict(bytes=43000, hits=256), selected=winner))
    return dict(tag="mock", kind="fixture", condition="mock", source="food", runs=runs), a


class AdaptiveAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "mock.json"
        self.report, self.arrays = _fixture()
        self._write()

    def _write(self, arrays=True):
        if arrays:
            archive = self.path.with_suffix(".npz")
            np.savez(archive, **self.arrays)
            self.report["decisions_sha256"] = sha256(archive.read_bytes()).hexdigest()
        self.path.write_text(json.dumps(self.report), encoding="utf-8")

    def test_api_and_ties(self):
        self.assertEqual(verify(self.path), dict(rows=256, replicates=4,
                         selected=["identity", "profile", "clip", "hist_teacher"]))
        for i, bad in enumerate(("offset", "krr", "mad_reject", "context_boost")):
            with self.subTest(wrong=bad):
                run = self.report["runs"][i]
                good = run["selected"]
                run["selected"] = bad
                self._write(False)
                with self.assertRaisesRegex(ValueError, "selection"):
                    verify(self.path)
                run["selected"] = good

    def test_sha_and_duplicate_key(self):
        with self.path.with_suffix(".npz").open("ab") as file:
            file.write(b"appended")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(self.path)
        self.path.write_text('{"tag":1,"tag":2}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify(self.path)

    def test_out_of_bounds_ids_and_classes(self):
        self.arrays["ids"][1, 0] = 25250
        self._write()
        with self.assertRaisesRegex(ValueError, "source partition"):
            verify(self.path)
        self.arrays["ids"][1, 0] = 25249
        self.arrays["test/clean"][1, 0] = 101
        self._write()
        with self.assertRaisesRegex(ValueError, "test/clean"):
            verify(self.path)

    def test_metadata_tampering(self):
        original = deepcopy(self.report)
        for key in ("profile", "offset", "mad_reject", "hist_teacher", "adaptive", "order", "hits"):
            with self.subTest(key=key):
                self.report = deepcopy(original)
                run = self.report["runs"][2]
                table = run["methods"]
                if key == "order":
                    table["clip"] = table.pop("clip")
                elif key == "adaptive":
                    run[key]["bytes"] = 0
                elif key == "hits":
                    run["adaptive"]["hits"] -= 1
                else:
                    table[key]["bytes"] = 0
                self._write(False)
                with self.assertRaises(ValueError):
                    verify(self.path)

    def test_decisions_and_block_tampering(self):
        original = deepcopy(self.arrays)
        for key in ("val/adaptive", "val/profile", "test/selected", "test/axes_model",
                    "ids", "blocks", "abstain", "test/adaptive", "test/student", "labels"):
            with self.subTest(key=key):
                self.arrays = deepcopy(original)
                a = self.arrays
                if key == "ids":
                    a[key][1, 0] = a[key][0, 0]
                elif key == "blocks":
                    a[key][1, 0] += 1
                elif key == "abstain":
                    a[key] = a[key].astype(np.uint8)
                elif key == "test/adaptive":
                    a[key][a["abstain"]] = (a["test/raw"][a["abstain"]] + 1) % 101
                elif key == "test/axes_model":
                    del a[key]
                elif key == "labels":
                    a[key] = np.zeros_like(a["ids"])
                else:
                    a[key][0, 0] = (a[key][0, 0] + 1) % 101
                self._write()
                with self.assertRaises(ValueError):
                    verify(self.path)

    def test_independent_contrast(self):
        rng = np.random.default_rng(444)
        a, b = self.arrays["test/adaptive"], self.arrays["test/selected"]
        y = np.where(rng.random(a.shape) < .35, a, b)
        blocks = self.arrays["blocks"]
        pred = dict(profile=a.ravel(), selected=b.ravel(), raw=b.ravel(), clean=y.ravel())
        result = summarize(pred, y.ravel(), blocks.ravel(), np.repeat(np.arange(4), 64))
        c = result["contrasts"]["selected"]
        check_contrast(a, b, y, blocks, c)
        for key in c:
            with self.subTest(key=key):
                bad = deepcopy(c)
                if isinstance(c[key], list):
                    bad[key][0] += 1
                else:
                    bad[key] += 1
                with self.assertRaises(ValueError):
                    check_contrast(a, b, y, blocks, bad)
        with self.assertRaises(ValueError):
            check_contrast(a.ravel(), b, y, blocks, c)


if __name__ == "__main__":
    unittest.main()
