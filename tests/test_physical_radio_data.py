"""Receiver integrity checks on artificial fixtures only. No external files or links."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal
from threadpoolctl import threadpool_limits

from physical_study import radio_data as r


class PhysicalRadioData(unittest.TestCase):
    def test_inventory_and_duplicate(self):
        self.assertEqual((len(r.CAPTURES),len(r.ELIGIBLE),len(r.HASHES)),(27,25,58))
        self.assertNotIn(r.PILOT,r.ELIGIBLE)
        self.assertNotIn("10km_29_5",r.ELIGIBLE)
        self.assertNotIn("1m_28_6",r.CAPTURES)
        self.assertEqual({p for k in r.CAPTURES for p in r.files(k)}|{r.DEMO},set(r.HASHES))
        seen = {}
        for name in r.CAPTURES:
            rx = tuple(r.HASHES[k] for k in r.files(name)[-2:])
            if rx in seen:
                self.assertEqual(seen[rx],r.DUPLICATES[name])
            else:
                seen[rx] = name
        self.assertEqual(len(seen),26)
        with self.assertRaises(ValueError):
            r.files("../16QAM")

    def test_checked_cache_fails_closed(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/r.DEMO
            p.parent.mkdir(parents=True)
            p.write_bytes(b"not the reference")
            with patch.object(r,"urlopen",side_effect=AssertionError("network")):
                with self.assertRaises(ValueError):
                    r._download(tmp,r.DEMO)

    def test_code_order(self):
        data = np.unpackbits(np.arange(16,dtype=np.uint8)[:,None],axis=1)[:,4:].ravel()
        np.testing.assert_array_equal(r._codes(data),np.arange(16))
        np.testing.assert_allclose(r.POINTS[[0,1,2,4,8,15]]*np.sqrt(10),
                                   [-3+3j,-3+1j,-3-3j,-1+3j,3+3j,1-1j])
        self.assertAlmostEqual(np.mean(abs(r.POINTS)**2),1.)
        with self.assertRaises(ValueError):
            r._codes([1,1,2,1])
        with self.assertRaises(ValueError):
            r._codes([1,1,1])

    def test_receive_filter_alignment(self):
        impulse = r._filter()
        self.assertEqual(len(impulse),101)
        np.testing.assert_allclose(impulse,impulse[::-1],atol=1e-14)
        self.assertAlmostEqual(impulse@impulse,1.)
        rng = np.random.default_rng(42)
        x = rng.normal(size=4000)+1j*rng.normal(size=4000)
        expected = signal.lfilter(impulse,[1.],x)[::10][10:]
        for shift in (-58,0,124):
            lag,observed = r._synchronize(x,np.roll(x,shift))
            self.assertEqual(lag,shift)
            np.testing.assert_allclose(observed,expected,rtol=0.,atol=3e-15)

    def test_equalizer_does_not_consult_payload_labels(self):
        tx = np.random.default_rng(41).integers(0,16,size=100000,dtype=np.uint8)
        sent = r.POINTS[tx[:-10]]
        observed = (.6+.3j)*sent + (.2-.05j)*sent.conj()+.04j
        with threadpool_limits(limits=1):
            decoded = r._decode(r.PILOT,12,observed,tx)
        self.assertEqual((len(decoded.tx),decoded.tx.dtype),(89000,np.uint8))
        np.testing.assert_array_equal(decoded.tx,tx[10500:99500])
        np.testing.assert_array_equal(decoded.tx,decoded.rx7)
        np.testing.assert_array_equal(decoded.tx,decoded.rx21)
        with self.assertRaises(ValueError):
            r._equalize(observed[:500],tx[:10000],21)
        with self.assertRaises(ArithmeticError), threadpool_limits(limits=1):
            r._equalize(observed*0.,tx[:10000],7)
