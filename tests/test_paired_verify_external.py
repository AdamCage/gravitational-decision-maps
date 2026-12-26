"""Synthetic, independently specified receipts. No training or external files."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from paired_study import verify_external as check


def fixture():
    # Three classes, three profiles. All baselines tie on validation, identity is smallest.
    table = {
        "identity": (0, {}),
        "offset": (24, {}),
        "direct": (96, {"penalty": 1.}),
        "residual": (96, {"penalty": .1}),
        "distill": (96, {"penalty": .01}),
        "mlp": (5400, {"penalty": .01, "iterations": 150, "converged": False}),
        "krr": (49160, {"gamma": 1., "decay": .03, "residual": True}),
        "nystrom": (6152, {"gamma": .25, "decay": 1., "residual": False, "count": 128}),
        "attention": (49160, {"gamma": 5.}),
        "profile": (104, {"cutoff": .025, "profiles": 3}),
        "one_axis": (104, {}),
        "mahalanobis": (128, {"shrink": 1.}),
        "clip": (8, {"radius": 4.}),
        "student": (80, {"scale": .6}),
        "mix": (104, {"left": "identity", "right": "residual", "weight": .5}),
    }
    labels = (np.arange(1000) % 3).astype(np.uint8)
    truth = np.tile(labels, (5, 1))
    wrong = (truth + 1) % 3
    data = {
        "labels": labels,
        "blocks": np.random.default_rng(220399).permutation(7000)[:6400].reshape(5, 1280),
        "test_hashes": np.arange(1000).astype(str),
        "validation/teacher": np.zeros((5, 256), dtype=np.uint8),
    }
    acc, contrasts = {}, {}
    for k in [*table, "selected"]:
        data[k] = (truth if k == "profile" else wrong).copy()
        acc[k] = float(k == "profile")
        if k != "profile":
            contrasts[k] = dict(delta_pp=100., ci95_pp=[100., 100.], by_seed_pp=[100.] * 5, wins=5000, losses=0)
        if k != "selected":
            data["validation/" + k] = data["validation/teacher"].copy()
    for z in ("clean", "coarse", "double", "redrawn", "white"):
        for k in ("identity", "profile", "selected"):
            name = z + "/" + k
            data[name] = truth.copy()
            acc[name] = 1.
    # Exactly 0.3 pp degradation and 1.25x latency are permitted.
    data["clean/profile"][:, :3] = wrong[:, :3]
    acc["clean/profile"] = .997
    runs = []
    for seed in (398111, 398137, 398171, 398191, 398213):
        batches = {n: dict(samples_ns={"profile": [125] * 96 + [900] * 5, "identity": [100] * 101},
                           p95_ns={"profile": 125., "identity": 100.}, ratio=1.25) for n in ("1", "32", "512")}
        timing = dict(compiled_parameter_bytes={"profile": 136, "identity": 0}, batches=batches)
        methods = {k: dict(bytes=b, config=c.copy(), hits=256) for k, (b, c) in reversed(table.items())}
        fit = dict.fromkeys(("linear", "mlp", "kernels", "profile", "domain", "mix"), .01)
        runs.append(dict(methods=methods, timing=timing, fit_seconds=fit, seed=seed, selected="identity"))
    summary = dict(accuracy=acc, contrasts=contrasts, clean_loss_pp=.3, passed=True,
                   median_p95_ratio=dict.fromkeys(("1", "32", "512"), 1.25),
                   gate=dict(accuracy=True, clean=True, latency=True, memory=True))
    report = dict(source="fixture", training_rows=7000, queries=1000, classes=3, runs=runs,
                  head_seconds=.2, cpu=0, input_sha256="0" * 64, summary=summary,
                  versions=dict.fromkeys(("python", "numpy", "numba", "scipy", "sklearn", "host"), "test"))
    return report, data


class VerifyExternalTest(unittest.TestCase):
    def test_receipt_digest_and_inclusive_gates(self):
        report, data = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            archive = path.with_suffix(".npz")
            np.savez_compressed(archive, **data)
            report["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertTrue(check.verify(path)["passed"])
            with archive.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                check.verify(path)

    def test_wrong_rows_hashes_seed_or_selected(self):
        for field in ("blocks", "test_hashes", "seed", "selected", "coarse/selected", "validation/identity"):
            report, data = fixture()
            if field == "seed":
                report["runs"][0]["seed"] += 1
            elif field == "test_hashes":
                data[field][0] = data[field][1]
            else:
                data[field][0, 0] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.audit(report, data)

    def test_validation_winner_and_parameter_accounting(self):
        for field in ("selected", "bytes", "cutoff", "hits", "compiled"):
            report, data = fixture()
            run = report["runs"][0]
            if field == "selected":
                # Another family is now better even though the recorded hits are consistent.
                data["validation/identity"][0, 0] = 1
                run["methods"]["identity"]["hits"] = 255
            elif field == "cutoff":
                run["methods"]["profile"]["config"]["cutoff"] = .1
            elif field == "compiled":
                run["timing"]["compiled_parameter_bytes"]["profile"] = 7
            else:
                run["methods"]["mix"][field] -= 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.audit(report, data)

    def test_timing_samples_and_negative_scientific_outcome(self):
        report, data = fixture()
        for run in report["runs"][:3]:
            batch = run["timing"]["batches"]["32"]
            batch["samples_ns"]["profile"][95] = 126
        with self.assertRaisesRegex(ValueError, "p95"):
            check.audit(report, data)
        for run in report["runs"][:3]:
            batch = run["timing"]["batches"]["32"]
            batch["p95_ns"]["profile"] = 126.
            batch["ratio"] = 1.26
        summary = report["summary"]
        summary["median_p95_ratio"]["32"] = 1.26
        with self.assertRaisesRegex(ValueError, "gates"):
            check.audit(report, data)
        summary["gate"]["latency"] = summary["passed"] = False
        self.assertFalse(check.audit(report, data)["latency"])

    def test_selected_mix_compiled_component_bytes(self):
        report, data = fixture()
        run = report["runs"][0]
        run["selected"] = "mix"
        for name, row in run["methods"].items():
            if name != "mix":
                data["validation/" + name][0, 0] = 1
                row["hits"] = 255
        # 104 + 80 + 8 dense, 16 + (40 * 3 + 16) + 8 compiled.
        run["methods"]["mix"].update(bytes=192, config=dict(left="one_axis", right="student", weight=.25))
        timing = run["timing"]
        timing["compiled_parameter_bytes"] = {"profile": 136, "mix": 160}
        for batch in timing["batches"].values():
            for key in ("samples_ns", "p95_ns"):
                batch[key]["mix"] = batch[key].pop("identity")
        self.assertTrue(check.audit(report, data)["memory"])
        timing["compiled_parameter_bytes"]["mix"] = 192
        with self.assertRaisesRegex(ValueError, "timing payload"):
            check.audit(report, data)

    def test_reject_inconsistent_summary(self):
        for field in ("accuracy", "delta_pp", "ci95_pp", "by_seed_pp", "losses", "passed"):
            report, data = fixture()
            summary = report["summary"]
            row = summary["contrasts"]["selected"]
            if field == "accuracy":
                summary[field]["redrawn/profile"] = .8
            elif field == "passed":
                summary[field] = False
            elif isinstance(row[field], list):
                row[field][0] -= 1
            else:
                row[field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.audit(report, data)

    def test_class_conditioned_bootstrap_keeps_seeds_together(self):
        # Two opposite five-vote changes within one class, two neutral examples in the other.
        votes = np.array([-5, 5, 0, 0], dtype=np.int8)
        np.testing.assert_array_equal(check.interval(votes, np.array([0, 0, 1, 1])), [-50., 50.])
        np.testing.assert_array_equal(check.interval(votes, np.arange(4)), [0., 0.])

    def test_two_distinct_real_sources_required(self):
        food = {"source": "food", "passed": True}
        letters = {"source": "letters", "passed": True}
        self.assertTrue(check.protocol([letters, food]))
        letters["passed"] = False
        self.assertFalse(check.protocol([food, letters]))
        for pair in ([food], [food, food], [food, {"source": "fixture", "passed": True}]):
            with self.assertRaises(ValueError):
                check.protocol(pair)


if __name__ == "__main__":
    unittest.main()
