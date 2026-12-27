"""Synthetic retest summaries for both routing rules. No fitting or data I/O."""

import unittest
import numpy as np

from drift_study.retest_audit import check
from tests.test_drift_audit import fixture as original_fixture, _copy_actions


V2 = {"v2": "switch", "v2_1": "probe1", "v2_2": "probe2", "v2_4": "probe4"}


def fixture(n=40, coupled=4, d=7):
    data, info = original_fixture(n)
    info.update(d=d, coupled=coupled, reference_rms=.9)
    gain = np.tile([.5, .49, .30, 0., -.2, .70, -.5, .1], 2)
    if 2*coupled >= d:
        alarms = [0, 1, 1, 1, 1, 0, 1, 1]
        modes = [0, 0, 2, 1, 1, 0, 1, 0]
    else:
        alarms = [0, 0, 1, 1, 1, 0, 0, 0]
        modes = [0, 0, 2, 1, 1, 0, 0, 0]
    for key, old in V2.items():
        level = data["diag/"+old][:, 2]
        data["struct/"+key] = np.column_stack((gain, level+.10, level, np.tile(alarms, 2)))
        data["mode/"+key] = np.tile(np.array(modes, np.uint8), 2)
        _copy_actions(data, key)
    return data, info


class RetestAuditTests(unittest.TestCase):
    def test_sizes_and_exact_coupling_threshold(self):
        for size in (32, 40):
            for d, coupled in ((46, 23), (46, 22), (47, 24), (47, 23), (101, 51), (101, 50)):
                data, info = fixture(size, coupled, d)
                for value in data.values():
                    value.setflags(write=False)
                check(data, info)
        for size in (31, 39, 64):
            with self.assertRaisesRegex(ValueError, "ids"):
                check(*fixture(size))

    def test_scale_thresholds_strict(self):
        data, info = fixture(coupled=3)
        for i, level in enumerate((.15, 3.9, 3.91)):
            data["diag/probe1"][i, 2] = level
            data["struct/v2_1"][i, 1:] = [level+.1, level, float(i == 2)]
            data["mode/v2_1"][i] = int(i == 2)
        # For row 2 the original rank still raises an alarm, but RMS is now high.
        data["mode/probe1"][2] = 1
        for key in ("probe1", "v2_1"):
            _copy_actions(data, key)
        check(data, info)
        for i in (0, 1):
            data["struct/v2_1"][i, 3] = 1.
            with self.assertRaisesRegex(ValueError, "incorrect alarm"):
                check(data, info)
            data["struct/v2_1"][i, 3] = 0.

    def test_alarm_can_leave_full_active(self):
        data, info = fixture()
        data["mode/v2"][1] = 1
        _copy_actions(data, "v2")
        with self.assertRaisesRegex(ValueError, "mode/v2"):
            check(data, info)

    def test_diagnostics_and_modes_cannot_be_substituted(self):
        for key in V2:
            for column, value in ((0, np.nan), (0, .49), (1, .2), (2, .3), (3, .5)):
                data, info = fixture()
                data["struct/"+key][0, column] = value
                with self.subTest(key=key, column=column), self.assertRaises(ValueError):
                    check(data, info)
            data, info = fixture()
            data["mode/"+key][3] = 2
            _copy_actions(data, key)
            with self.assertRaisesRegex(ValueError, "wrong policy choice"):
                check(data, info)

    def test_inconsistent_copies_in_both_versions(self):
        for name in (*V2, *V2.values(), "energy", "teacher", "mae"):
            for prefix, column in (("pred/", 39), ("error/", 0), ("error/", 1)):
                data, info = fixture()
                data[prefix+name][-1, column] += 1
                with self.subTest(name=name, prefix=prefix), self.assertRaisesRegex(ValueError, prefix+name):
                    check(data, info)

    def test_original_rank_and_ties_still_enforced(self):
        data, info = fixture()
        data["diag/probe4"][1, 1] = 1/65
        with self.assertRaisesRegex(ValueError, "incorrect rank"):
            check(data, info)
        for key in ("teacher", "mae"):
            data, info = fixture()
            data["mode/"+key][2] = 2
            _copy_actions(data, key)
            with self.assertRaisesRegex(ValueError, "wrong policy choice"):
                check(data, info)

    def test_missing_fields_and_bad_reference(self):
        for name in ("struct/v2_4", "error/neural", "diag/energy", "mode/v2", "pred/sparse"):
            data, info = fixture()
            del data[name]
            with self.assertRaises(ValueError):
                check(data, info)
        for key, value in (("coupled", -1), ("coupled", True), ("coupled", 8),
                           ("reference_rms", -.1), ("reference_rms", np.inf),
                           ("reference_rms", .1)):
            data, info = fixture()
            info[key] = value
            with self.assertRaises(ValueError):
                check(data, info)
        data, info = fixture()
        data["ids"][-1, -1] = 0
        with self.assertRaisesRegex(ValueError, "duplicate payload"):
            check(data, info)


if __name__ == "__main__":
    unittest.main()
