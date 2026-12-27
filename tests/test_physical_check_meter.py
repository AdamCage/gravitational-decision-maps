"""Purely synthetic recordings with a temporary source head and decision reports."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from paired_study.external import inputs
from paired_study.profiles import learn, shell
from physical_study import audit, check_meter as cm
from physical_study.common import combine, digest, export, feature_digest
from physical_study.stats import diagnostics
from physical_study.timing import decode, encode, standards


def _json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def _source(folder, cache, source, d):
    rng = np.random.default_rng(7181 + d)
    train, test = 6656, 5130
    data = dict(x_train=rng.normal(size=(train, 8)), x_test=rng.normal(size=(test, 8)),
                sha_train=np.arange(train), sha_test=train + np.arange(test),
                y_train=np.arange(train) % d, y_test=rng.integers(d, size=test, dtype=np.uint8))
    cache_file = cache / (source + ".npz")
    np.savez(cache_file, **data)
    blocks, cal, query = inputs(data)
    previous = folder / (source + ".npz")
    np.savez(previous, labels=data["y_test"], blocks=blocks,
             **{"clean/identity": np.tile(query.astype(np.float16).argmax(1), (5, 1)),
                "validation/teacher": np.stack(cal)[:, 1024:].argmax(2)})
    info = dict(training_rows=train, input_sha256=digest(cache_file))
    _json(previous.with_suffix(".json"), info)
    ids = np.random.default_rng(625007).permutation(test)[:5120].reshape(5, 1024)
    return dict(cache=info["input_sha256"], cal_ids=blocks, ids=ids, labels=data["y_test"][ids],
                z=np.concatenate((np.stack(cal), query[ids]), axis=1))


def _finalists(count, d):
    ridge = dict(penalty=1.)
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
        sizes[key] = cm.parameter_bytes(key, cfg, sizes, d, count)
        methods[key] = dict(config=cfg, bytes=sizes[key])
    if not count:
        methods["student"] = dict(config=dict(unavailable=True), bytes=8)
    methods["range_reject"] = dict(config=dict(bound=float(np.sqrt(d - 1))), bytes=8)
    return methods


def _run(folder, ref, s, k, i, start):
    seed = cm.SEEDS[i]
    path = folder / f"{s}_{k}_{i}.npz"
    z = ref["z"][i]
    def us(a):
        return ((70. + 2. * a) / 1000).astype("f4").astype("f8") * 1000
    levels = standards(4096, seed + 43)
    noisy = z.copy()
    if i > 0:
        noisy[::5, i] += 3.
    def wall(a):
        return np.full((a.size + 255) // 256, 20000000, dtype=np.int64)
    raw = dict(z=z, us=us(noisy), pre=us(levels), post=us(levels + 1),
               wall_ns=wall(z), pre_wall_ns=wall(levels), post_wall_ns=wall(levels),
               ids=ref["ids"][i], cal_ids=ref["cal_ids"][i], labels=ref["labels"][i])
    np.savez(path, **raw)
    host = {"name": "Synthetic RTX 4080 SUPER"}
    meta = dict(source=s, seed=seed, direction=k, round_trip=True, before=host, after=host,
                cuda_runtime=13000, cache=ref["cache"], sha256=digest(path),
                start_utc=start.isoformat(), end_utc=(start + timedelta(seconds=8)).isoformat())
    _json(path.with_suffix(".json"), meta)
    x, q, scale = decode(raw["pre"], raw["post"], raw["us"], z, seed)
    scale.update(batch_wall_seconds=float(raw["wall_ns"].sum() * 1e-9),
                 payload_bytes=int(encode(z, 128).sum()))
    model = shell(learn(x[:1024], z[:1024]))
    corrected = model(x[1024:])
    methods = _finalists(len(model.bank), z.shape[1])
    clip = np.where(abs(x) > np.sqrt(z.shape[1] - 1) + 1e-9, 0., x)
    val = {"teacher": z[1024:1280].argmax(1)}
    test = dict(clean=z[1280:].argmax(1), quant=q[1280:].argmax(1),
                clean_profile=model(z[1280:]).argmax(1))
    # Stand-ins for untrained controls all tie identity and lose the size tie.
    for key in methods:
        a = dict(profile=corrected, range_reject=clip[1024:]).get(key, x[1024:])
        val[key] = a[:256].argmax(1)
        test["raw" if key == "identity" else key] = a[256:].argmax(1)
        methods[key]["hits"] = int((val[key] == val["teacher"]).sum())
    selected = max(("identity", "range_reject"), key=lambda k: methods[k]["hits"])
    test["selected"] = test["raw" if selected == "identity" else selected]
    info = dict(scale=scale, record=meta, methods=methods, selected=selected, profiles=len(model.bank),
                outgoing_sha256=feature_digest(z), received_sha256=feature_digest(x),
                diagnostics=diagnostics(z[1280:], x[1280:], corrected[256:]))
    return dict(ids=raw["ids"], labels=raw["labels"], blocks=np.arange(1024) // 32, info=info,
                val=val, test={k: v.astype(np.uint8) for k, v in test.items()})


class CheckMeterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        cls.records, cls.reports, cls.cache = (folder / k for k in ("records", "reports", "cache"))
        cls.records.mkdir()
        cls.cache.mkdir()
        for obj, attr, value in ((audit, "REFERENCE", folder), (cm, "SOURCES", {"letters": 6, "food": 7})):
            mock = patch.object(obj, attr, value)
            mock.start()
            cls.addClassCleanup(mock.stop)
        with threadpool_limits(limits=1), redirect_stdout(io.StringIO()):
            refs = {s: _source(folder, cls.cache, s, d) for s, d in cm.SOURCES.items()}
            _json(folder / "release.json", {"sha256": {
                "paired_study/results/" + f.name: digest(f) for f in folder.glob("*.*")}})
            now = datetime(2026, 1, 1, tzinfo=timezone.utc)
            rows = {}
            for i in range(5):
                letters, food = ("letters", "food") if i % 2 == 0 else ("food", "letters")
                for s in (letters, food):
                    for k in (("h2d", "d2h") if s == letters else ("d2h", "h2d")):
                        run = _run(cls.records, refs[s], s, k, i, now)
                        rows.setdefault((s, k), []).append(run)
                        now += timedelta(seconds=10)
            for (s, k), repeats in rows.items():
                info, decisions = combine(repeats)
                info.update(source=s, channel=k)
                export(cls.reports / f"{s}_{k}", info, decisions)
            cls.ref = cm._reference("letters", cls.cache)
            cls.info = cm._read(cls.reports / "letters_h2d.json")["runs"][1]

    def setUp(self):
        with np.load(self.records / "letters_h2d_1.npz") as file:
            self.raw = dict(file)
        with np.load(self.reports / "letters_h2d.npz") as file:
            self.decisions = dict(file)

    def test_all_records_and_feature_cache(self):
        result = cm.verify(self.records, self.reports, self.cache)
        self.assertTrue(result["feature_cache_checked"])
        self.assertEqual(result["records"], 20)
        self.assertFalse(result["primary_passed"])
        self.assertFalse(result["both_directions_passed"])

    def test_missing_and_modified_files(self):
        extra = self.records / "extra.npz"
        extra.touch()
        try:
            with self.assertRaisesRegex(ValueError, "twenty"):
                cm.verify(self.records, self.reports)
        finally:
            extra.unlink()
        path = self.records / "letters_h2d_0.npz"
        old = path.read_bytes()
        try:
            path.write_bytes(old + b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                cm.verify(self.records, self.reports)
        finally:
            path.write_bytes(old)

    def test_clock_and_raw_checks(self):
        meta = self.info["record"]
        with self.assertRaisesRegex(ValueError, "order"):
            cm._clock(meta, datetime.fromisoformat(meta["end_utc"]))
        with self.assertRaisesRegex(ValueError, "round trip"):
            cm._clock(dict(meta, round_trip=False), None)
        for key in ("wall_ns", "post_wall_ns", "pre", "us", "z"):
            with self.subTest(key=key):
                value = self.raw[key].copy()
                value.flat[0] = 0 if "wall" in key else .12345678
                with self.assertRaises(ValueError):
                    cm._measurements({**self.raw, key: value}, 6, 8)

    def test_corrupted_decisions_split_and_fit(self):
        def replay():
            cm._replay(self.raw, self.info, cm.SEEDS[1], self.ref, 1, self.decisions)
        for key in ("test/clean", "test/profile", "test/raw", "val/profile", "blocks", "test/quant"):
            with self.subTest(key=key):
                self.decisions[key][1, 0] += 1
                with self.assertRaisesRegex(ValueError, key):
                    replay()
                self.decisions[key][1, 0] -= 1
        self.raw["cal_ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "cal_ids"):
            replay()
        self.raw["cal_ids"][0] -= 1
        self.raw["pre"] = self.raw["post"]
        with self.assertRaisesRegex(ValueError, "slope|offset"):
            replay()

    def test_gate_requires_both_intervals_and_controls(self):
        c = dict(delta_pp=1., ci95_pp=[.1, 2.], paired2_ci95_pp=[.1, 2.])
        report = dict(accuracy=dict(clean=.6, clean_profile=.6), runs=[self.info],
                      contrasts=dict(selected=c.copy(), raw=c.copy()))
        self.assertTrue(cm._gate(report)["passed"])
        report["contrasts"]["raw"]["paired2_ci95_pp"] = [0., 2.]
        self.assertFalse(cm._gate(report)["passed"])

    def test_missing_control_and_wrong_budget(self):
        table = _finalists(2, 6)
        table["krr"]["bytes"] = 2 ** 21
        with self.assertRaisesRegex(ValueError, "krr.bytes"):
            cm._methods(table, 2, 6)
        del table["krr"]
        with self.assertRaisesRegex(ValueError, "roster"):
            cm._methods(table, 2, 6)


if __name__ == "__main__":
    unittest.main()
