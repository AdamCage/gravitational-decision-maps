"""Offline tests for importing PLUTO measurements. No held-out decisions are read."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from physical_study import pluto


class TestPluto(unittest.TestCase):
    def setUp(self):
        points = np.arange(-15, 16, 2)[:, None] + 1j * np.arange(-7, 8, 2)
        self.points = points.ravel()
        self.code = np.arange(pluto.M)[::-1]
        self.tx = np.tile(np.arange(pluto.M, dtype=np.uint8), 4)
        mask = np.random.default_rng(42).integers(0, pluto.M, len(self.tx), dtype=np.uint8)
        self.rx = self.tx ^ mask
        self.z = self.points[np.argsort(self.code)[self.rx]] / 1.03

    def test_positions_one_based_and_msb_first(self):
        ber = dict(errPosX=[1, 7, 9, 21], nBitsTotal=28, nBitErrX=4, BERx=4/28)
        ser = dict(errPosX=[1, 2, 3], nSymsTotal=4, nSymErrX=3, SERx=3/4)
        np.testing.assert_array_equal(pluto._recorded_errors(ber, ser, 4), [65, 32, 1, 0])
        with self.assertRaisesRegex(ValueError, "indices disagree"):
            pluto._recorded_errors(ber, dict(ser, errPosX=[1, 2, 4]), 4)
        with self.assertRaisesRegex(ValueError, "error rates"):
            pluto._recorded_errors(dict(ber, BERx=0), ser, 4)

    def test_invalid_positions(self):
        for bad in ([1, 1], [4, 3], [0], [8], [2.4]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pluto._matlab_positions(bad, 7)

    def test_exact_reconstruction_with_permuted_map(self):
        tx, rx, gain, (lo, hi) = pluto._reconstruct(
            self.z, self.points, self.code, self.tx ^ self.rx, period=pluto.M
        )
        np.testing.assert_array_equal(tx, self.tx)
        np.testing.assert_array_equal(rx, self.rx)
        self.assertTrue(lo < 1.03 < hi)
        self.assertTrue(lo < gain < hi)
        decoded = self.code[np.argmin(abs(self.z[:, None] * gain - self.points), axis=1)]
        np.testing.assert_array_equal(decoded, rx)

    def test_single_impossible_rx_rejected(self):
        mask = self.tx ^ self.rx
        mask[0] ^= 127
        with self.assertRaisesRegex(ValueError, "nearest-point|gain interval"):
            pluto._reconstruct(self.z, self.points, self.code, mask, period=pluto.M)

    def test_tied_labels_rejected(self):
        with self.assertRaisesRegex(ValueError, "nearest-point"):
            pluto._gain_interval(np.array([0j]), np.array([-1+0j, 1+0j]), np.array([0]))

    def test_another_periodic_solution_outside_fit_window_is_rejected(self):
        # A gain below two decodes +1, a gain above two decodes +3.
        with self.assertRaisesRegex(ValueError, "unique strict periodic"):
            pluto._reconstruct(
                np.ones(4, dtype=complex), np.array([-3, -1, 1, 3], dtype=complex),
                np.arange(4), np.zeros(4, dtype=np.uint8), period=1
            )

    def test_counts_are_indexed_by_constellation_order(self):
        count = np.bincount(self.tx)[self.code]
        disagreements = self.rx != self.tx
        n_symbols = np.bincount(self.tx, weights=disagreements)[self.code]
        n_bits = np.bincount(self.tx, weights=np.bitwise_count(self.rx ^ self.tx))[self.code]
        ber = dict(nBits_sym=7*count, nBitErrX_sym=n_bits, BERx_sym=n_bits/(7*count))
        ser = dict(nSymsTx_x=count, SERxSym=n_symbols/count)
        pluto._check_counts(self.tx, self.rx, self.code, ber, ser)
        with self.assertRaisesRegex(ValueError, "bit error counts"):
            pluto._check_counts(self.tx, self.rx, self.code[::-1], ber, ser)

    def test_refuse_unregistered_data_before_mat_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pluto_15.5.mat"
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Cached MAT digest"):
                pluto.download(pluto.PILOT, Path(tmp))
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                pluto.load(path)

    def test_unstressed_capture_cannot_be_used_as_clean_decisions(self):
        raw = b"placeholder"
        rec = pluto.Record(0, len(raw), pluto.sha256(raw).hexdigest())
        with patch.dict(pluto.RECORDS, {float("inf"): rec}), patch.object(Path, "read_bytes", return_value=raw):
            with self.assertRaisesRegex(ValueError, "Inf stores raw IQ"):
                pluto.load(Path("unused"))


if __name__ == "__main__":
    unittest.main()
