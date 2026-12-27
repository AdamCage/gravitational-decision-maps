"""Synthetic-only byte accounting with temporary decision archives and a fake reader."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from utility_study import traffic as t


def _fixture(source, i):
    d = {"food": 101, "letters": 47}[source]
    rng = np.random.default_rng([d, i, 193])
    states = rng.permutation([0, 1]*8).astype("u1")
    ids = rng.permutation(512)+512*i
    z = rng.normal(size=(1792, d))
    z = (z-z.mean(1, keepdims=True))/z.std(1, keepdims=True)
    probes = z[:128].reshape(16, 8, d)
    payload = z[1280:].reshape(16, 32, d)
    # Independent reference, including banker's rounding and 64-bit totals.
    def lengths(values):
        return np.array([[sum(round((11+v)*(131072 if k == 0 else 16384)) for v in vector)
                          for vector in block] for block, k in zip(values, states, strict=True)],
                        dtype=np.int64)
    actual, pilot = lengths(payload), lengths(probes)
    cost = {"payload": {"bytes": int(actual.sum())}, "probes": {"bytes": int(pilot.sum())}}
    digest = f"{d+i:064x}"
    row = dict(rep=i, z=z, probe_z=probes, states=states, ids=ids,
               metadata=dict(cost=cost, sha256=digest))
    log = dict(rep=i, source=source, panel="meter", record=digest)
    data = dict(ids=ids.reshape(16, 32), states=states)
    expected = {}
    for name in t.routing.NAMES:
        if name.startswith("active"):
            budgets = np.array([8, 4, 2, 1, 0])
            count = budgets[np.minimum(np.arange(16)%5 + int(name[-1]), 4)]
        elif name.startswith("global"):
            count = np.full(16, [8, 4, 2, 1, 0][min(int(name[-1])+i, 4)])
        else:
            count = np.full(16, t.scoring.FIXED[name])
        data["cost/"+name] = count.astype("u1")
        expected[name] = sum(int(a[:n].sum()) for a, n in zip(pilot, count, strict=True))
    return row, (data, log), expected, actual, pilot


class TrafficTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.fixtures = {s: [_fixture(s, i) for i in range(5)] for s in ("food", "letters")}
        for source, runs in cls.fixtures.items():
            t.experiment._save(cls.folder, source+"_meter", [r[1] for r in runs])

    def setUp(self):
        def read_rows(source, records):
            self.assertEqual(records, self.folder/"synthetic")
            return iter(r[0] for r in self.fixtures[source])
        self.enterContext(patch.object(t.meter, "runs", side_effect=read_rows))

    def test_per_window_prefix_and_complete_totals(self):
        result = t.report(self.folder/"synthetic", self.folder)
        self.assertEqual(set(result), {"food_meter", "letters_meter"})
        json.dumps(result, allow_nan=False)
        for source, runs in self.fixtures.items():
            for row, _, _, payload, probes in runs:
                actual, prefix = t._window_bytes(row)
                np.testing.assert_array_equal(actual, payload.sum(1))
                for b in (0, 1, 2, 4, 8):
                    np.testing.assert_array_equal(prefix[:, b], probes[:, :b].sum(1))
            payload = sum(int(r[3].sum()) for r in runs)
            probes = sum(int(r[4].sum()) for r in runs)
            selected = {k: sum(r[2][k] for r in runs) for k in t.routing.NAMES}
            self.assertGreater(payload, 2**32)
            self.assertEqual(selected["b0"], 0)
            self.assertEqual(selected["b8"], probes)
            self.assertEqual(result[source+"_meter"],
                             dict(payload_bytes=payload, all_probe_bytes=probes, probe_bytes=selected))

    def test_reject_changed_full_byte_totals(self):
        row = self.fixtures["food"][1][0]
        for group in ("payload", "probes"):
            cost = row["metadata"]["cost"][group]
            with patch.dict(cost, bytes=cost["bytes"]+1), self.assertRaisesRegex(ValueError, "bytes"):
                t.report(self.folder/"synthetic", self.folder)

    def test_reject_bad_requests_and_decision_bindings(self):
        data, logs = t.experiment.read(self.folder, "food_meter")
        for key, bad, error in (
                ("ids", data["ids"][:, :, ::-1], "ID order"),
                ("states", 1-data["states"], "states"),
                ("cost/active1", np.full((5, 16), 3), "probe count"),
                ("cost/active0", np.zeros((5, 16), dtype=float), "probe count"),
                ("cost/global3", np.zeros((5, 15), dtype=int), "probe count"),
                ("cost/global0", data["cost/active0"], "Nonconstant"),
                ("cost/b2", data["cost/b4"], "fixed budget")):
            with self.subTest(key=key), patch.dict(data, {key: bad}), patch.object(
                    t.experiment, "read", return_value=(data, logs)), self.assertRaisesRegex(ValueError, error):
                t.report(self.folder/"synthetic", self.folder)
        logs[0]["record"] = "0"*64
        with patch.object(t.experiment, "read", return_value=(data, logs)), self.assertRaisesRegex(
                ValueError, "records differ"):
            t.report(self.folder/"synthetic", self.folder)
