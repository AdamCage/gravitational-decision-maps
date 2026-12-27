"""Independent synthetic summaries only. No estimator fitting or data files."""

import unittest

import numpy as np

from drift_study.audit import check


FIXED = ("full", "context", "raw")
DETECTORS = ("switch", "energy", "probe1", "probe2", "probe4")


def _copy_actions(data, name):
    choices = data["mode/"+name]
    for prefix in ("pred/", "error/"):
        data[prefix+name] = np.stack([data[prefix+FIXED[j]][i] for i, j in enumerate(choices)])


def fixture(n=64):
    info = {"d": 7, "reference": {str(k): [[1., .5]]*(256//k) for k in (1, 2, 4, 8)}}
    data = {
        "states": np.arange(16, dtype=np.uint8) % 5,
        "ids": np.arange(n*16).reshape(16, n),
        "clean": np.zeros((16, n), dtype=np.uint8),
        "probe_hits": np.tile([[4, 4, 1], [1, 2, 6], [7, 7, 7], [5, 5, 4]], (4, 1)).astype(np.uint8),
        "probe_mae": np.tile([[.5, .4, .1], [.2, .5, .4], [.2, .2, .2], [.3, .3, .9]], (4, 1)),
        "mode/teacher": np.tile(np.array([1, 2, 0, 0], np.uint8), 4),
        "mode/mae": np.tile(np.array([2, 0, 0, 0], np.uint8), 4),
    }
    for j, name in enumerate((*FIXED, "sparse", "neural")):
        data["pred/"+name] = np.full((16, n), j, dtype=np.uint8)
        data["error/"+name] = np.tile([.1*(j+1), .2*(j+1)], (16, 1))

    for name in DETECTORS:
        budget = int(name[-1]) if name.startswith("probe") else 8
        tiny = 1/(256//budget+1)
        # Exact ties with the reference count as upper-tail observations.
        rows = np.array([
            [.75, 1., .20, .80, 3.],
            [1., 1., .20, .40, 4.],
            [1.50, tiny, .1199, .40, 0.],
            [1.25, tiny, .12, .40, 2.],
            [1.35, tiny, .12, .68, 3.],
            [1.60, tiny, .50, .6799, 1.],
            [.50, 1., .50, .30, 0.],
            [1.50, tiny, .50, .20, 5.],
        ])
        choices = [0, 0, 2, 1, 2, 1, 0, 1]
        if name == "energy":
            rows[:, 0] = [.4, .50, .6, .25, .6, 1.60, .50, .4]
            rows[:, 1] = [1., 1., tiny, 1., tiny, tiny, 1., 1.]
            rows[:, 4] = 1
            choices = [0, 0, 2, 0, 2, 1, 0, 0]
        data["diag/"+name] = np.tile(rows, (2, 1))
        data["mode/"+name] = np.tile(np.array(choices, dtype=np.uint8), 2)
    for name in (*DETECTORS, "teacher", "mae"):
        _copy_actions(data, name)
    return data, info


class AuditTests(unittest.TestCase):
    def test_valid_both_sizes_no_input_mutation(self):
        for size in (32, 64):
            data, info = fixture(size)
            data["clean_switch"] = data["clean"].copy()
            info["rep"] = 2
            for value in data.values():
                value.setflags(write=False)
            check(data, info)

    def test_budget_specific_rank_at_alarm_boundary(self):
        for budget in (1, 2, 4):
            data, info = fixture()
            n = 256//budget
            name = f"probe{budget}"
            # Each integer from 1 to n is represented once, in descending order.
            info["reference"][str(budget)] = [[float(v), 0.] for v in range(n, 0, -1)]
            for rank in ((n+1)//20, (n+1)//20+1):
                stat = n-rank+2
                data["diag/"+name][:] = [stat, rank/(n+1), .5, .2, 2.]
                data["mode/"+name][:] = 1 if rank/(n+1) <= .05 else 0
                _copy_actions(data, name)
                check(data, info)
                data["diag/"+name][0, 1] = (rank-1)/(n+1)
                with self.assertRaisesRegex(ValueError, "incorrect rank"):
                    check(data, info)

    def test_bad_selectors_even_if_values_recopied(self):
        for name in (*DETECTORS, "teacher", "mae"):
            with self.subTest(name=name):
                data, info = fixture()
                data["mode/"+name][0] = (data["mode/"+name][0]+1) % 3
                _copy_actions(data, name)
                with self.assertRaisesRegex(ValueError, "wrong policy choice"):
                    check(data, info)

    def test_altered_predictions_and_errors(self):
        for name in (*DETECTORS, "teacher", "mae"):
            for prefix, column in (("pred/", 2), ("error/", 0), ("error/", 1)):
                with self.subTest(name=name, prefix=prefix, column=column):
                    data, info = fixture()
                    key = prefix+name
                    data[key][4, column] += 1
                    with self.assertRaisesRegex(ValueError, key):
                        check(data, info)

    def test_bad_diagnostics(self):
        for key, row, col, value in (
            ("switch", 1, 1, 1/33),  # A tie must not be counted as a strict exceedance.
            ("probe1", 2, 1, 1/33),  # The eight-probe reference is invalid here.
            ("energy", 2, 4, 2.),
            ("probe4", 1, 4, 3.5),
            ("probe2", 1, 4, 6.),
            ("probe4", 2, 3, 1.01),
            ("energy", 3, 2, .18),  # Incompatible RMS for the same eight probes.
            ("energy", 5, 0, 1.7),  # Larger than the maximum statistic.
            ("switch", 5, 4, 5.),  # Inconsistent argmax tie break.
            ("switch", 7, 4, 1.),  # Energy is strictly smaller than the maximum.
        ):
            with self.subTest(key=key, row=row, col=col, value=value):
                data, info = fixture()
                data["diag/"+key][row, col] = value
                with self.assertRaises(ValueError):
                    check(data, info)

    def test_reference_checks(self):
        for bad in (None, [[0., 1.]]*32, [[1., .5]]*31, [[1., float("nan")]]*32,
                    [[1., .5]]*31 + [[1.]], [["x", "y"]]*32):
            data, info = fixture()
            info["reference"]["8"] = bad
            with self.assertRaises(ValueError):
                check(data, info)

    def test_bad_values_missing_and_wrong_types(self):
        for key, pos, value in (("ids", (0, 1), 0), ("ids", (0, 0), -1),
                                ("states", 1, 5), ("clean", (3, 7), 7),
                                ("pred/sparse", (5, 1), 7), ("error/neural", (2, 1), np.nan),
                                ("error/raw", (2, 0), -1.), ("probe_hits", (0, 1), 9),
                                ("probe_mae", (2, 1), np.inf)):
            with self.subTest(key=key, pos=pos):
                data, info = fixture()
                data[key][pos] = value
                with self.assertRaises(ValueError):
                    check(data, info)
        for key in ("states", "pred/full", "error/context", "mode/mae", "diag/probe1"):
            data, info = fixture()
            original = data.pop(key)
            with self.assertRaises(ValueError):
                check(data, info)
            data[key] = original.astype(bool)
            with self.assertRaises(ValueError):
                check(data, info)
        data, info = fixture()
        data["diag/teacher"] = data["diag/switch"]
        with self.assertRaisesRegex(ValueError, "unexpected policy"):
            check(data, info)


if __name__ == "__main__":
    unittest.main()
