import unittest
import numpy as np

from physical_study.radio import pack, unpack, transfer, positions, plan, replay, send_label, OPTICAL, CABLE


class ReplayTest(unittest.TestCase):
    def test_roundtrip(self):
        for bits, digits in [(4,3), (7,2)]:
            k = 1 << (digits*bits)
            z = np.linspace(-7, 7, k)
            words = pack(z,bits)
            self.assertEqual(list(words[1]), [0]*(digits-1)+[1])
            self.assertEqual(list(words[-1]), [(1 << bits)-1]*digits)
            np.testing.assert_allclose(unpack(words,bits),z,atol=1e-14)
            with self.assertRaises(ValueError):
                pack(np.array([7.01]),bits)

    def test_label(self):
        z = np.eye(47)
        for bits in (4,7):
            words = pack(z,bits)
            words[:,0,0] ^= 1
            np.testing.assert_array_equal(send_label(z,unpack(words,bits),bits),np.arange(47))
            words[:,0,2 if bits==4 else 1] ^= 1
            expected = np.arange(47) ^ (16 if bits==4 else 1)
            np.testing.assert_array_equal(send_label(z,unpack(words,bits),bits),expected)

    def test_assignment(self):
        tx = np.tile(np.arange(16,dtype=np.uint8),60)
        msg = np.arange(512).astype(np.uint8)%16
        pos, exhausted = positions(tx,msg,16,703)
        self.assertEqual(exhausted,0)
        wanted = msg ^ np.random.default_rng(703).integers(16,size=len(msg),dtype=np.uint8)
        np.testing.assert_array_equal(tx[pos],wanted)
        for k in range(16):
            p = pos[wanted==k]
            np.testing.assert_array_equal(p,np.flatnonzero(tx==k)[:len(p)])
        # A depleted bin is counted. No position can be used twice.
        pos, exhausted = positions(tx*0,msg,16,703)
        self.assertEqual(exhausted,int(np.count_nonzero(wanted)))
        self.assertEqual(len(pos),len(np.unique(pos)))

    def test_offsets_and_order(self):
        rx = np.arange(32,dtype=np.uint8)%16
        tx = rx ^ 3
        words = rx[:24].reshape(4,2,3)
        for mode in ("matched","ordered"):
            received, meta = transfer(tx,rx,words,4,mode,1)
            np.testing.assert_array_equal(received,words^3)
            self.assertEqual(meta["bit_errors"],48)
            self.assertEqual(meta["by_digit_errors"],[8,8,8])
        rx = tx.copy()
        rx[4] ^= 2
        received,_ = transfer(tx,rx,words,4,"ordered",1)
        self.assertEqual(np.flatnonzero(received!=words).tolist(),[4])
        with self.assertRaises(ValueError):
            transfer(tx[:16],rx[:16],words,4,"matched",1)

    def test_full_fixture(self):
        rng = np.random.default_rng(3)
        for bits, pools, files, count in [(4,OPTICAL,5,1120),(7,CABLE,1,1024)]:
            z = rng.uniform(-7.,7.,size=(1280+count,47))
            streams = []
            for i in range(files):
                tx = rng.integers(1<<bits,size=pools[-1],dtype=np.uint8)
                streams.append((tx,tx.copy(),{}))
                for j,(a,b) in enumerate(plan(bits,i)):
                    self.assertLessEqual(pack(z[a:b],bits).size,pools[j+1]-pools[j])
                    self.assertTrue(b<=1024 or 1024<=a<b<=1280 or 1280<=a)
            for mode in ("matched","ordered"):
                x,q,logs = replay(z,streams,bits,mode,1)
                np.testing.assert_array_equal(x,q)
                self.assertLess(abs(q-z).max(),7./(2**(12 if bits==4 else 14)-1))
                self.assertEqual(len(logs),files)
            with self.assertRaises(ArithmeticError):
                replay(z,streams[:-1],bits,"matched",1)


if __name__=="__main__":
    unittest.main()
