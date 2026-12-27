"""Measured symbol decisions from the Guiomar et al. ADALM-PLUTO archive.

The recorded bit-error locations are authoritative. Reconstruct the TX/RX word
labels only if period, full nearest-neighbour geometry and archived counters agree.
The Inf entry has no author decisions and is never silently treated as clean.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

DEFAULT_DIR = Path(".research/physical/search-m")
URL = "https://zenodo.org/records/1477072/files/pluto_data.tar"
ARCHIVE_BYTES = 10034488320
PILOT = 15.5
CONDITIONS = (15, 18, 21, 24, 25.5)
UNSTRESSED = float("inf")
N = 291600
PERIOD = 65536
BITS = 7
M = 1 << BITS


@dataclass(frozen=True)
class Record:
    offset: int
    size: int
    sha256: str


RECORDS = {
    PILOT: Record(1024, 8928625, "e1c99af510da0373d04dc5958cad02461d2c3b3c847f6591da79f1d1e01ff38f"),
    15: Record(8930304, 8872834, "7ef484447192c3e1ca835a87c3dd8384364daf4a22590cd815d28c8754626e27"),
    18: Record(61864960, 8743917, "28729159fe3ee7939b2ade5fd6d64256aaba814c732ce762bc6bdbf424f0a28a"),
    21: Record(113662464, 8557464, "6ff68709a2b4c0e4fa1764f8656c00ef57cddb50cb41985f4a76737acf7923c1"),
    24: Record(164575232, 8440633, "5afa9a0efe1791c7c40150e15818ad015cf5d79e5832d0c07ddf99f3005fa4e7"),
    25.5: Record(173016576, 8408866, "263592311b37f2135fb0b92f2aaaff4e4064db376abe668ce0dbeea8d01fe7f1"),
    UNSTRESSED: Record(298812928, 6162480, "3cb6a2fe95b9a5bc331b26718b1c1ad726e5ef8d13eda2f2563ef30babda5171"),
}


@dataclass(frozen=True)
class Capture:
    tx: np.ndarray
    rx: np.ndarray
    ber: float
    snr_db: float
    bits: int
    frequency_hz: int
    rolloff: float
    period: int
    gain: float
    sha256: str
    gain_interval: tuple[float, float]


def _require(test, why):
    if not test:
        raise ValueError(why)


def download(snr: float, directory: Path = DEFAULT_DIR) -> Path:
    """Download only the registered MAT member. Reject unpinned cached data."""
    record = RECORDS[snr]
    target = Path(directory) / f"pluto_{snr:g}.mat"
    if target.exists():
        _require(sha256(target.read_bytes()).hexdigest() == record.sha256, "Cached MAT digest mismatch")
        return target
    end = record.offset + record.size - 1
    request = Request(URL, headers={"Range": f"bytes={record.offset}-{end}"})
    with urlopen(request, timeout=120) as response:
        _require(response.status == 206 and response.headers["Content-Range"] ==
                 f"bytes {record.offset}-{end}/{ARCHIVE_BYTES}", "Unexpected archive range")
        body = response.read(record.size + 1)
    _require(len(body) == record.size and sha256(body).hexdigest() == record.sha256, "MAT digest mismatch")
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("xb") as file:
        file.write(body)
    return target


def _matlab_positions(raw, limit):
    x = np.asarray(raw).reshape(-1)
    idx = x.astype(np.int64)
    _require(np.array_equal(x, idx) and np.all((idx > 0) & (idx <= limit)) and
             np.all(np.diff(idx) > 0), "Invalid MATLAB error positions")
    return idx-1


def _words(tx):
    sig = tx["SIG"]
    _require((sig["nSyms"], sig["M"], sig["nBpS"], sig["rollOff"], sig["symRate"], sig["nSpS"]) ==
             (PERIOD, M, BITS, .1, 1000000, 2), "Unexpected TX waveform")
    ps = tx["PRBS_Params"]
    _require((ps["degree"], ps["seed"], ps["applyBitDelay"], ps["evenLength"]) == (16, 1, 0, 1),
             "Unexpected training sequence configuration")
    q = tx["QAM"]
    bit_table = np.asarray(q["sym2bitMap"])
    _require(bit_table.shape == (M, BITS) and np.all((bit_table == 0) | (bit_table == 1)),
             "Expected 128 binary seven-bit words")
    code = bit_table @ (1 << np.arange(BITS)[::-1])
    _require(np.array_equal(np.sort(code), np.arange(M)), "Expected a bijective 7-bit map")
    points = np.asarray(q["IQmap"], dtype=np.complex128)
    _require(points.shape == (M,) and np.all(np.isfinite(points)) and len(np.unique(points)) == M,
             "Unexpected IQ constellation")
    return points, code


def _recorded_errors(ber, ser, n=N):
    bits = _matlab_positions(ber["errPosX"], n*BITS)
    symbols = _matlab_positions(ser["errPosX"], n)
    _require(np.array_equal(np.unique(bits//BITS), symbols), "Bit and symbol error indices disagree")
    _require(ber["nBitsTotal"] == n*BITS and ber["nBitErrX"] == len(bits) and
             ser["nSymsTotal"] == n and ser["nSymErrX"] == len(symbols), "Wrong error counts")
    _require(abs(ber["BERx"]-len(bits)/(n*BITS)) < 1e-12 and
             abs(ser["SERx"]-len(symbols)/n) < 1e-12, "Wrong reported error rates")
    mask = np.zeros(n*BITS, dtype=np.uint8)
    mask[bits] = 1
    return (mask.reshape(n, BITS) @ (1 << np.arange(BITS)[::-1])).astype(np.uint8)


def _gain_interval(samples, points, index):
    """Intersect nearest-point half lines, retaining one witness at each finite bound."""
    lo, hi = 0., np.inf
    witnesses = [None, None]
    norms = points.real**2 + points.imag**2
    for j, point in enumerate(points):
        selected = np.flatnonzero(index == j)
        block = samples[selected]
        if len(block) == 0:
            continue
        # The candidate j must satisfy
        # 2*g*Re(z*conj(q_r-q_j)) <= |q_r|^2 - |q_j|^2 for every rival r.
        coefficients = 2*np.real(np.outer(block, (points-point).conj()))
        a = coefficients.max(0)
        b = norms - norms[j]
        other = np.arange(len(points)) != j
        _require(np.all((a < 0) | (b > 0) | ~other), "Infeasible nearest-point labels")
        lower = np.flatnonzero(b < 0)
        upper = np.flatnonzero(a > 0)
        if len(lower):
            rival = lower[np.argmax(b[lower]/a[lower])]
            if b[rival]/a[rival] > lo:
                lo = float(b[rival]/a[rival])
                witnesses[0] = selected[coefficients[:, rival].argmax()]
        if len(upper):
            rival = upper[np.argmin(b[upper]/a[upper])]
            if b[rival]/a[rival] < hi:
                hi = float(b[rival]/a[rival])
                witnesses[1] = selected[coefficients[:, rival].argmax()]
    _require(0 <= lo < hi and np.isfinite(hi), "No bounded common positive gain interval")
    return (lo, hi), [i for i in witnesses if i is not None]


def _check_unique(samples, points, code, error_mask, period, interval, witnesses):
    """Exclude any other strict periodic decoding for any positive global gain.

    Every globally feasible gain must be feasible for every individual phase
    of the period. Enumerate all TX words at a few such phases. If intersecting
    their feasible sets already leaves only the verified interval, all remaining
    phases necessarily have the same nearest decisions throughout that interval.
    """
    words = np.arange(len(points))
    inverse = np.argsort(code)
    norms = points.real**2 + points.imag**2
    low, high = np.array([0.]), np.array([np.inf])
    phases = [i % period for i in witnesses] + list(range(min(period, 128)))
    for phase in dict.fromkeys(phases):
        z = samples[phase::period]
        # Dimensions are repeats, candidate transmitted words, rival points.
        index = inverse[error_mask[phase::period, None] ^ words]
        a = 2*np.real(z[:, None, None] * (points-points[index, None]).conj())
        b = norms - norms[index, None]
        valid = np.all((a < 0) | (b > 0) | (index[..., None] == words), axis=(0, 2))
        lo = np.divide(b, a, out=np.zeros_like(a), where=(a < 0) & (b < 0)).max(axis=(0, 2))
        hi = np.divide(b, a, out=np.full_like(a, np.inf), where=(a > 0) & (b > 0)).min(axis=(0, 2))
        left = np.maximum(low[:, None], lo[valid])
        right = np.minimum(high[:, None], hi[valid])
        keep = left < right
        low, high = left[keep], right[keep]
        if len(low) == 1 and (low[0], high[0]) == interval:
            return
    raise ValueError("Cannot establish a unique strict periodic decoding")


def _reconstruct(samples, points, code, error_mask, period=PERIOD):
    """Use a coarse fit only to propose the repeated message, then verify every sample."""
    n = len(samples)
    _require(samples.shape == (n,) and error_mask.shape == (n,) and np.isfinite(samples).all()
             and n >= 3*period, "Invalid measured sample sequence")
    positions = np.arange(n) % period
    tree = cKDTree(np.c_[points.real, points.imag])
    xy = np.c_[samples.real, samples.imag]

    def words(g):
        return code[tree.query(xy*g)[1]].astype(np.uint8)

    def mismatch(g):
        v = words(g) ^ error_mask
        return float(np.mean(v[period:] != v[:-period]))

    fit = minimize_scalar(mismatch, method="bounded", bounds=(.95, 1.10), options={"xatol": 1e-8})
    _require(fit.success, "Scale fit did not converge")
    provisional = words(fit.x) ^ error_mask
    counts = np.zeros((period, M), dtype=np.int16)
    np.add.at(counts, (positions, provisional), 1)
    _require(np.all(counts.max(axis=1)*2 > counts.sum(axis=1)), "Ambiguous periodic word")
    tx = counts.argmax(axis=1).astype(np.uint8)[positions]
    rx = tx ^ error_mask
    (lo, hi), witnesses = _gain_interval(samples, points, np.argsort(code)[rx])
    g = (lo+hi)/2
    _require(np.array_equal(words(g), rx), "Nearest decisions disagree with the recorded errors")
    _check_unique(samples, points, code, error_mask, period, (lo, hi), witnesses)
    return tx, rx, g, (lo, hi)


def _check_counts(tx, rx, code, ber, ser):
    # Source summaries use constellation-point order rather than decimal code order.
    count = np.bincount(tx, minlength=M)[code]
    symbol_errors = np.bincount(tx[tx != rx], minlength=M)[code]
    bit_errors = np.bincount(tx, weights=np.bitwise_count(tx ^ rx), minlength=M)[code]
    _require(np.array_equal(count, ser["nSymsTx_x"]) and np.array_equal(count*BITS, ber["nBits_sym"]),
             "Per-symbol transmission counts disagree")
    _require(np.array_equal(bit_errors, ber["nBitErrX_sym"]) and np.all(count > 0),
             "Per-symbol bit error counts disagree")
    _require(np.allclose(symbol_errors/count, ser["SERxSym"], atol=1e-12, rtol=0.) and
             np.allclose(bit_errors/(BITS*count), ber["BERx_sym"], atol=1e-12, rtol=0.),
             "Per-symbol error rates disagree")


def load(path: Path) -> Capture:
    """Recover decimal MSB-first TX/RX words from a pinned, author-processed capture."""
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    snr = next((k for k, rec in RECORDS.items() if rec.sha256 == digest), None)
    _require(snr is not None, "Unregistered MAT digest")
    _require(snr != UNSTRESSED, "Inf stores raw IQ only. There are no author decision labels.")
    data = loadmat(path, simplify_cells=True, variable_names=["TX", "RES", "Srx_afterDSP"])
    points, code = _words(data["TX"])
    z = np.asarray(data["Srx_afterDSP"], dtype=np.complex128)
    _require(z.shape == (N,), "Unexpected capture length")
    ber, ser = data["RES"]["BER"], data["RES"]["SER"]
    mask = _recorded_errors(ber, ser)
    tx, rx, g, interval = _reconstruct(z, points, code, mask)
    _check_counts(tx, rx, code, ber, ser)
    return Capture(tx, rx, float(ber["BERx"]), snr, BITS, 1850000000, .1, PERIOD, g, digest, interval)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snr", type=float, choices=list(RECORDS), default=PILOT)
    cli.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    cli.add_argument("--download-only", action="store_true")
    args = cli.parse_args()
    file = download(args.snr, args.directory)
    print(file, RECORDS[args.snr].sha256)
    if not args.download_only:
        capture = load(file)
        print(len(capture.tx), capture.ber, capture.gain_interval)
