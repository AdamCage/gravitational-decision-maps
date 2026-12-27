"""Synthetic fixtures only. No acquisition, original inputs or saved reports."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators import PairedScoreRepair
from physical_study import check_radio as check, pluto, radio


class CheckRadio(unittest.TestCase):
    def test_requires_full_roster_and_never_fetches(self):
        with TemporaryDirectory() as folder, patch.object(pluto, "download", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                check.verify(folder, measurements=True)
            with self.assertRaises(FileNotFoundError):
                check._trace(15, 7, Path(folder), Path(folder))

    def test_codec_and_direct_control(self):
        rng = np.random.default_rng(413)
        z = rng.uniform(-7., 7., (128, 47))
        for bits in (4, 7):
            words = check._quantize(z, bits)
            np.testing.assert_array_equal(words, radio.pack(z, bits))
            flips = rng.integers(1 << bits, size=words.shape, dtype=np.uint8)
            x = check._scores(words ^ flips, bits)
            np.testing.assert_array_equal(x, radio.unpack(words ^ flips, bits))
            np.testing.assert_array_equal(check._direct(z.argmax(1), flips, bits),
                                          radio.send_label(z, x, bits))

    def test_depleted_assignment(self):
        for bits in (4, 7):
            tx = np.arange(600, dtype=np.uint16).astype(np.uint8) % 4
            request = np.zeros(523, dtype=np.uint8)
            expected, n = radio.positions(tx, request, 1 << bits, 31)
            actual, missing = check._assign(tx, request, bits, "matched", 31)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(n, missing)
            self.assertGreater(missing, 0)

    def test_counts_hashes_and_reconstruction(self):
        rng = np.random.default_rng(328)
        tx = rng.integers(128, size=pluto.N, dtype=np.uint8)
        rx = tx.copy()
        rx[::71] ^= 5
        rec = pluto.Capture(tx, rx, 2*len(tx[::71])/(7*len(tx)), 15, 7, 1850000000, .1,
                            65536, 1., pluto.RECORDS[15].sha256, (.95, 1.05))
        meta = {k: v for k, v in asdict(rec).items() if k not in ("tx", "rx")}
        z = rng.normal(size=(2304, 47))
        z -= z.mean(1, keepdims=True)
        z /= z.std(1, keepdims=True)
        words = check._quantize(z, 7)
        for mode in ("ordered", "matched"):
            x, _, logs = radio.replay(z, [(tx, rx, meta)], 7, mode, 0)
            log = json.loads(json.dumps(logs[0]))
            flips = np.zeros_like(words)
            for record in (None, rec):
                check._capture(log, 15, 7, 15, mode, 0, 0, words, flips, record, {})
            np.testing.assert_array_equal(x, check._scores(words ^ flips, 7))
            log["parts"][1]["positions_sha256"] = "0"*64
            with self.assertRaises(ValueError):
                check._capture(log, 15, 7, 15, mode, 0, 0, words, flips, rec, {})
            log["parts"][2]["seed"] += 1
            with self.assertRaises(ValueError):
                check._capture(log, 15, 7, 15, mode, 0, 0, words, flips, None, {})

    def test_profile_and_diagnostics(self):
        rng = np.random.default_rng(934)
        z = rng.normal(size=(1296, 47))
        z -= z.mean(1, keepdims=True)
        z /= z.std(1, keepdims=True)
        words = radio.pack(z, 4)
        flips = np.zeros_like(words)
        flips[::11, 0, 0] = 4
        x = radio.unpack(words ^ flips, 4)
        with threadpool_limits(limits=1):
            model = PairedScoreRepair().fit(x[:1024], z[:1024])
            run = dict(received_sha256=check._hash(x, "<f8"), profiles=model.n_profiles_,
                       diagnostics=check.diagnostics(z[1280:], x[1280:], model.transform(x[1280:])))
            rows = {"alternative/sent": radio.send_label(z[1280:], x[1280:], 4),
                    "test/clean_profile": model.predict(z[1280:])}
            for group, raw, part in (("val", "identity", x[1024:1280]), ("test", "raw", x[1280:])):
                rows[group+"/"+raw] = part.argmax(1)
                rows[group+"/profile"] = model.predict(part)
                rows[group+"/range_reject"] = np.where(abs(part) > np.sqrt(46)+1e-9, 0., part).argmax(1)
            check._decoded(z, words, flips, 4, run, rows)
            rows["test/profile"][0] ^= 1
            with self.assertRaises(ValueError):
                check._decoded(z, words, flips, 4, run, rows)

    def test_sizes_and_empty_bank_order(self):
        for p in (2, 0):
            sizes = [0, 376, 18048, 18048, 18048, 73336, 770056, 96264, 770056,
                     776 if p else 8, 18056, 1544 if p else 8, 8, 760 if p else 8,
                     18056, 8]
            table = {k: dict(hits=0, bytes=n, config={})
                     for k, n in zip(check.ROSTER, sizes, strict=True)}
            table["profile"]["config"] = dict(profiles=p, cutoff=.025)
            table["nystrom"]["config"] = dict(count=128)
            table["student"]["config"] = dict(scale=1.) if p else dict(unavailable=True)
            table["mahalanobis"]["config"] = dict(shrink=.1)
            table["range_reject"]["config"] = dict(bound=float(np.sqrt(46)))
            table["mix"]["config"] = dict(left="identity", right="residual", weight=.5)
            if not p:
                table["student"] = table.pop("student")
                table["range_reject"] = table.pop("range_reject")
            run = dict(profiles=p, methods=table)
            check._methods(run)
            table["krr"]["bytes"] += 8
            with self.assertRaises(ValueError):
                check._methods(run)
