import unittest

import numpy as np
from drift_study import streams as s


class Streams(unittest.TestCase):
    def test_schedule(self):
        for name in s.SOURCES:
            for i in range(5):
                state = s.schedule(name, i)
                self.assertEqual(len(state), 16)
                self.assertEqual(set(state), set(range(5)))
                self.assertEqual(state[0], 0)
                self.assertEqual(np.count_nonzero(state), 8)
                self.assertEqual(s.meter_states(name, i).sum(), 8)
                rows = s.probes(name, i)
                self.assertEqual(rows.shape, (16,8))
                self.assertEqual(np.unique(rows).size, 128)
                self.assertLess(rows.max(), s.FIT)

    def test_rewire(self):
        rng = np.random.default_rng(16)
        a = s.wiring(47, rng)
        b = s.rewire(a, rng)
        np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(b, axis=1))
        np.testing.assert_array_equal(np.count_nonzero(a != b, axis=1), 2)
        np.testing.assert_array_equal(b.diagonal(), np.ones(47))

    def test_shared_streams_and_lag(self):
        rng = np.random.default_rng(43)
        z = rng.normal(size=(2304, 17))
        cal, panels = s.generate(z, "letters", 3)
        self.assertEqual(tuple(panels), s.PANELS)
        self.assertEqual(cal.shape, (1280, 17))
        a, b = panels["main"], panels["lag"]
        stable = a["states"] == 0
        self.assertEqual(a["query"].shape, (16, 64, 17))
        np.testing.assert_array_equal(a["query"][stable], panels["null"]["query"][stable])
        np.testing.assert_array_equal(a["query"][:,32:], b["query"][:,32:])
        edges = np.r_[False, np.diff(a["states"]) != 0]
        np.testing.assert_array_equal(a["probe_x"][~edges], b["probe_x"][~edges])
        self.assertTrue(np.all(np.any(a["probe_x"][edges] != b["probe_x"][edges], axis=(1,2))))
        np.testing.assert_array_equal(panels["clean"]["query"].reshape(-1,17), z[1280:].astype("f2"))
        # Perturbing every held-out frame cannot affect calibration or any probe.
        z[1280:] += 1
        other, nxt = s.generate(z, "letters", 3)
        np.testing.assert_array_equal(cal, other)
        for k in s.PANELS:
            np.testing.assert_array_equal(nxt[k]["probe_x"], panels[k]["probe_x"])
