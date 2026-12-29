"""Two independent, pinned score sources for the recovery study.

Run python -B -m regime_study.sources prepare to build label-free score files.
Only labels(name) decodes Test labels. See SOURCES.md for sources and splits.
"""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import warnings
from zipfile import ZipFile

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1] / ".research" / "regime" / "sources"
SOURCES = ("isolet", "fashion")
HEADS = ("ridge", "logistic")
CLASSES = {"isolet": 26, "fashion": 10}
QUERY = {"isolet": 256, "fashion": 1024}
TRAIN = {"isolet": 6238, "fashion": 60000}
TEST = {"isolet": 1559, "fashion": 10000}
REPS, FIT, VAL = 5, 512, 128
CAL = FIT + VAL
SEEDS = {"isolet": (1152011, 1152031), "fashion": (1152041, 1152059)}
PENALTY = .01
PARTITIONS = {
    "isolet": "75dd97de9598dcf627091a9927e8059e9336f213bdfe3f237ae942d47029f556",
    "fashion": "b0553c17531cac2d596654c9f8f1bf9824e017aecd40289ecafd072e2c92a051",
}
DIGESTS = {
    ("isolet", "ridge"): "babbabc3e068d2d49374d36fb40f8236a3a1f28fba205497788c2ee904d62e09",
    ("isolet", "logistic"): "280a3edb11d9340277a9c3f6c4e25165e85077351ec1bf87c9a5b24bdd09451c",
    ("fashion", "ridge"): "d7364c7da261280f7eb28675a02c7737e2e3beead6925fcd0747efe1b11f33a0",
    ("fashion", "logistic"): "03ca326f5c0e7b0446e8349b71cfc94f082d01ca82ca876bf018c41b048063fb",
}
ISO = "https://archive.ics.uci.edu/static/public/54/isolet.zip"
FASHION = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
FILES = {
    "isolet.zip": (10072073, "fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053"),
    "train-images-idx3-ubyte.gz": (26421880, "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"),
    "train-labels-idx1-ubyte.gz": (29515, "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
    "t10k-images-idx3-ubyte.gz": (4422102, "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"),
    "t10k-labels-idx1-ubyte.gz": (5148, "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"),
}


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _file(key):
    size, expected = FILES[key]
    path = ROOT / key
    if path.exists():
        body = path.read_bytes()
    else:
        with urlopen(ISO if key == "isolet.zip" else FASHION + key, timeout=180) as r:
            body = r.read(size + 1)
    _check(len(body) == size and sha256(body).hexdigest() == expected, f"Bad SHA-256 or size for {key}")
    if not path.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
            tmp.write(body)
        Path(tmp.name).replace(path)
    return body


def _uncompress(data):
    """Decode UNIX compress block-mode 16-bit streams in the pinned ISOLET ZIP.

    Codes are LSB first. A group of eight is padded on clear or width change.
    No system 'uncompress', ZIP extraction to disk, or third-party decoder needed.
    """
    _check(data[:3] == b"\x1f\x9d\x90", "Unexpected UNIX compress format")
    table = [bytes([v]) for v in range(256)] + [None] * (65536 - 256)
    out = bytearray()
    offset, width, new, prev = 3, 9, 257, None
    while offset < len(data):
        group = data[offset:offset+width]
        offset += width
        bits = int.from_bytes(group, "little")
        mask = (1 << width) - 1
        for _ in range(8 * len(group) // width):
            code, bits = bits & mask, bits >> width
            if code == 256:
                width, new, prev = 9, 257, None
                break
            if code < new:
                entry = table[code]
            elif code == new and prev is not None:
                entry = prev + prev[:1]
            else:
                raise ValueError("Invalid LZW code in ISOLET")
            out.extend(entry)
            if prev is not None and new < 65536:
                table[new] = prev + entry[:1]
                new += 1
            prev = entry
            if new == (1 << width) and width < 16:
                width += 1
                break
    return bytes(out)


def _isolet_features(rows):
    """Strip the class field before NumPy sees the bytes."""
    data = b"\n".join(row.rsplit(b",", 1)[0] for row in rows)
    x = np.loadtxt(BytesIO(data), delimiter=",", dtype=np.float64, ndmin=2)
    _check(x.shape == (len(rows), 617) and np.isfinite(x).all(), "Bad ISOLET data")
    x[x == 0] = 0.  # Treat both signs of floating-point zero as identical.
    return x


def _isolet_targets(rows, idx):
    values = np.array([float(rows[i].rsplit(b",", 1)[1]) for i in idx.ravel()])
    _check(np.isin(values, np.arange(1, 27)).all(), "Invalid ISOLET class")
    return (values - 1).astype(np.uint8).reshape(idx.shape)


def _isolet():
    with ZipFile(BytesIO(_file("isolet.zip"))) as zf:
        train = _uncompress(zf.read("isolet1+2+3+4.data.Z")).splitlines()
        test = _uncompress(zf.read("isolet5.data.Z")).splitlines()
    _check(len(train) == TRAIN["isolet"] and len(test) == TEST["isolet"], "ISOLET row count")
    return _isolet_features(train), _isolet_features(test), train, test


def _fashion_images(split):
    data = gzip.decompress(_file(split + "-images-idx3-ubyte.gz"))
    n = TRAIN["fashion"] if split == "train" else TEST["fashion"]
    _check(struct.unpack(">IIII", data[:16]) == (2051, n, 28, 28), "Invalid image header")
    pixels = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, 14, 2, 14, 2)
    return pixels.sum(axis=(2, 4), dtype=np.uint16).reshape(n, 196)


def _fashion_targets(split, idx):
    data = gzip.decompress(_file(split + "-labels-idx1-ubyte.gz"))
    n = TRAIN["fashion"] if split == "train" else TEST["fashion"]
    _check(struct.unpack(">II", data[:8]) == (2049, n) and len(data) == 8+n, "Bad label file")
    y = np.frombuffer(data, dtype=np.uint8, offset=8)[idx]
    _check(np.all(y < 10), "Invalid Fashion-MNIST class")
    return y


def _hashes(x):
    return np.array([sha256(r.tobytes()).hexdigest() for r in x], dtype="S64")


def _unique(train, test):
    """Exclude all same-part duplicates and any test match to the original Train."""
    def single(a):
        _, idx, counts = np.unique(a, return_index=True, return_counts=True)
        return np.sort(idx[counts == 1])
    i, j = single(train), single(test)
    return i, j[~np.isin(test[j], train)]


def _split(name, x, q):
    train, test = _unique(_hashes(x), _hashes(q))
    _check(len(train) > REPS*CAL and len(test) >= REPS*QUERY[name], "Insufficient unique rows")
    t, u = SEEDS[name]
    order = np.random.default_rng(t).permutation(train)
    ids = np.random.default_rng(u).permutation(test)[:REPS*QUERY[name]]
    fit, cal = order[REPS*CAL:], order[:REPS*CAL].reshape(REPS, CAL)
    split = np.concatenate((fit, cal.ravel(), ids)).astype("<i8")
    _check(sha256(split.tobytes()).hexdigest() == PARTITIONS[name], "Source split mismatch")
    return fit, cal, ids.reshape(REPS, QUERY[name])


def _inputs(name):
    _check(name in SOURCES, "Unknown source")
    if name == "isolet":
        x, q, train, _ = _isolet()
    else:
        x, q = _fashion_images("train"), _fashion_images("t10k")
    head, cal, ids = _split(name, x, q)
    y = _isolet_targets(train, head) if name == "isolet" else _fashion_targets("train", head)
    return x, q, head, cal, ids, y


def _scores(x, y, evaluation, d, head):
    """Train-only feature standardization, with a free intercept for both heads."""
    _check(head in HEADS and np.array_equal(np.unique(y), np.arange(d)), "Unexpected head or classes")
    n = len(x)
    with threadpool_limits(limits=1):
        x = x.astype(float)
        mean = x.mean(axis=0)
        scale = np.maximum(1e-6, x.std(axis=0))
        x -= mean
        x /= scale
        v = (evaluation - mean) / scale
        if head == "ridge":
            target = np.eye(d)[y]
            center = target.mean(0)
            coef = np.linalg.solve(x.T @ x / n + PENALTY*np.eye(x.shape[1]),
                                   x.T @ (target - center) / n)
            scores = v @ coef + center
        else:
            estimator = LogisticRegression(solver="lbfgs", C=1/(n*PENALTY), max_iter=500,
                                           tol=1e-6, random_state=1152079)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                estimator.fit(x, y)
            scores = estimator.decision_function(v)
        scores -= scores.mean(1, keepdims=True)
        rms = np.sqrt((scores*scores).mean(1, keepdims=True))
        _check(np.isfinite(rms).all() and (rms > 0).all(), "Constant or nonfinite scores")
        return scores/rms


def _build(name, head, inputs):
    x, q, fit, cal, ids, y = inputs
    evaluation = np.vstack((x[cal.ravel()], q[ids.ravel()]))
    d = CLASSES[name]
    z = _scores(x[fit], y, evaluation, d, head)
    return dict(z_cal=z[:cal.size].reshape(*cal.shape, d), z_test=z[cal.size:].reshape(*ids.shape, d),
                ids=ids.astype(np.int64))


def _digest(batch):
    h = sha256()
    for key in ("z_cal", "z_test", "ids"):
        a = np.ascontiguousarray(batch[key], dtype="<i8" if key == "ids" else "<f8")
        h.update(a.tobytes())
    return h.hexdigest()


def _validate(name, head, batch):
    _check(set(batch) == {"z_cal", "z_test", "ids"}, "Unexpected score fields")
    ids = batch["ids"]
    _check(ids.shape == (REPS, QUERY[name]) and ids.dtype == np.int64
           and ids.min() >= 0 and ids.max() < TEST[name] and len(np.unique(ids)) == ids.size,
           "Invalid query order")
    for key, n in (("z_cal", CAL), ("z_test", QUERY[name])):
        a = batch[key]
        _check(a.shape == (REPS, n, CLASSES[name]) and a.dtype == np.float64 and np.isfinite(a).all()
               and abs(a.mean(-1)).max() < 1e-10 and abs((a*a).mean(-1) - 1).max() < 1e-10,
               "Invalid standardized scores")
    got = _digest(batch)
    _check(got == DIGESTS[(name, head)], f"{name} {head} score hash mismatch: {got}")
    return batch


def _save(name, head, inputs):
    batch = _validate(name, head, _build(name, head, inputs))
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{name}_{head}.npz"
    if not path.exists():
        with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
            np.savez_compressed(tmp, **batch)
        Path(tmp.name).replace(path)
    return batch


def load(name, head):
    """Return scores and Test row IDs. Rebuild on first use if necessary."""
    _check(name in SOURCES and head in HEADS, "Unknown source or head")
    path = ROOT / f"{name}_{head}.npz"
    if not path.exists():
        return _save(name, head, _inputs(name))
    with np.load(path, allow_pickle=False) as archive:
        return _validate(name, head, dict(archive))


def labels(name):
    """Only for the post-lock join. Regenerate and verify the full Test row order."""
    _check(name in SOURCES, "Unknown source")
    if name == "isolet":
        x, q, _, test = _isolet()
    else:
        x, q = _fashion_images("train"), _fashion_images("t10k")
    ids = _split(name, x, q)[-1]
    return _isolet_targets(test, ids) if name == "isolet" else _fashion_targets("t10k", ids)


def prepare():
    """Refit both heads and verify caches without opening any Test label field."""
    for name in SOURCES:
        inputs = _inputs(name)
        for head in HEADS:
            rebuilt = _save(name, head, inputs)
            cached = load(name, head)
            for k, v in rebuilt.items():
                np.testing.assert_array_equal(v, cached[k])
            print(name, head, len(inputs[2]), cached["z_test"].shape, _digest(cached), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare",))
    cli.parse_args()
    prepare()
