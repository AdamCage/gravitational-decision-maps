"""Audit all fourteen radio reports without fitting the comparator grid.

Default checks archived decisions, source heads against published teacher
decisions, metadata and consistency. --measurements also reads the pinned local
traces, reconstructs the assignments and scores, and fits PairedScoreRepair.
Neither mode downloads data. Consistency does not authenticate the experiment.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from threadpoolctl import threadpool_limits

from . import audit, pluto, radio_data
from .audit import _equal, _object, _require
from .stats import diagnostics


DEFAULT = Path(__file__).with_name("radio_results")
FIT, CAL, D = 1024, 1280, 47
MODES = ("matched", "ordered")
SETTINGS = {4: (7, 21), 7: (15, 18, 21, 24, 25.5)}
POOLS = {4: (0, 36800, 47000, 68000, 89000),
         7: (0, 122000, 158000, 191400, 224800, 258200, 291600)}
DESIGN = {4: (5, 1120, 5120, 112), 7: (1, 1024, 13120, 256)}
ROSTER = ("identity", "offset", "direct", "residual", "distill", "mlp", "krr",
          "nystrom", "attention", "profile", "one_axis", "mahalanobis", "clip",
          "student", "mix", "range_reject")


def _tag(bits, setting, mode):
    family = "arof" if bits == 4 else "pluto"
    return f"{family}_{setting:g}_{mode}".replace(".", "p")


def _hash(a, dtype):
    return sha256(np.asarray(a, dtype=dtype).tobytes()).hexdigest()


def _digest(s):
    _require(type(s) is str and re.fullmatch("[0-9a-f]{64}", s), "Invalid SHA-256")


def _same(x, y, what):
    _require(np.array_equal(x, y), what)


def _count(x, upper, what):
    _require(type(x) is int and 0 <= x <= upper, what)


def _methods(run):
    p = run["profiles"]
    _count(p, D, "Profile count")
    table = run["methods"]
    order = list(ROSTER)
    if not p:
        order.remove("student")
        order.insert(-1, "student")
    _equal(order, list(table), "Method tie order")
    config = {k: v["config"] for k, v in table.items()}
    for key, row in table.items():
        _require(set(row) == {"hits", "config", "bytes"} and type(config[key]) is dict, key)
    _equal(dict(profiles=p, cutoff=.025), config["profile"], "Profile settings")
    _equal(dict(bound=float(np.sqrt(D-1))), config["range_reject"], "Rejection bound")
    if not p:
        _equal(dict(unavailable=True), config["student"], "Empty student")
    else:
        _require(config["student"]["scale"] in (.3, .6, 1., 2.), "Student scale")
    n = config["nystrom"]["count"]
    _require(n in (128, 512), "Landmark count")
    shrink = config["mahalanobis"]["shrink"]
    _require(shrink in (1., .5, .1, .01, .001, 1e-6), "Covariance shrinkage")
    sizes = dict(identity=0, offset=D, direct=D*(D+1), residual=D*(D+1), distill=D*(D+1),
                 mlp=D*192+96+D, krr=2*FIT*D+1, nystrom=2*n*D+1, attention=2*FIT*D+1,
                 profile=p*(D+1)+1, one_axis=D*(D+1)+1, clip=1, student=p*D+1,
                 mahalanobis=p*((1 if shrink == 1 else 2)*D+2)+1, range_reject=1)
    mix = config["mix"]
    choices = ("identity", "residual", "nystrom", "one_axis", "mahalanobis", "student", "mlp")
    a, b = mix["left"], mix["right"]
    _require(choices.index(a) < choices.index(b) and (p or "student" not in (a, b))
             and mix["weight"] in (.25, .5, .75), "Mixture components")
    sizes["mix"] = sizes[a]+sizes[b]+1
    for name, size in sizes.items():
        _equal(int(8*size), table[name]["bytes"], name+" parameter bytes")


def _quantize(z, bits):
    digits = 3 if bits == 4 else 2
    levels = (1 << (bits*digits)) - 1
    code = np.rint((z/7 + 1)*(levels/2)).astype(np.int64)
    words = np.empty(z.shape+(digits,), dtype=np.uint8)
    for i in reversed(range(digits)):
        code, words[..., i] = np.divmod(code, 1 << bits)
    _require(not code.any(), "Out-of-range outgoing code")
    return words


def _scores(words, bits):
    code = np.zeros(words.shape[:-1], dtype=np.int64)
    for digit in np.moveaxis(words, -1, 0):
        code = (code << bits) + digit
    return 7. * (2.*code / ((1 << (bits*words.shape[-1]))-1) - 1.)


def _assign(tx, message, bits, mode, seed):
    if mode == "ordered":
        return np.arange(message.size), 0
    rng = np.random.default_rng(seed)
    requested = message.ravel() ^ rng.integers(1 << bits, size=message.size, dtype=np.uint8)
    # Independent implementation: find each symbol's indices directly.
    pos = np.full(message.size, -1, dtype=np.int64)
    for symbol in range(1 << bits):
        have = np.flatnonzero(tx == symbol)
        want = np.flatnonzero(requested == symbol)
        k = min(len(have), len(want))
        pos[want[:k]] = have[:k]
    missing = pos < 0
    n = int(missing.sum())
    if n:
        pos[missing] = np.setdiff1d(np.arange(len(tx)), pos[~missing])[:n]
    _require(np.unique(pos).size == message.size and pos.min() >= 0, "Position reuse")
    return pos, n


def _direct(clean, flips, bits):
    """Bit-majority on three successive copies, keeping out-of-range words."""
    width = 2 if bits == 4 else 1
    noise = flips.reshape(len(flips), -1)[:, :3*width].reshape(-1, 3, width)
    masks = noise[..., -1].astype(np.int64)
    if width == 2:
        masks += noise[..., 0].astype(np.int64) << bits
    majority = np.zeros(len(clean), dtype=np.int64)
    for bit in range(bits*width):
        majority += ((((masks >> bit) & 1).sum(axis=1) >= 2).astype(np.int64) << bit)
    return clean ^ majority


def _metadata(meta, bits, name, errors):
    if bits == 4:
        delay, streams = meta["delay_samples"], meta["stream_sha256"]
        _require(type(delay) is int and abs(delay) < 1000000, "Delay")
        _require(set(streams) == {"tx", "rx7", "rx21"}, "Stream roster")
        for value in streams.values():
            _digest(value)
        raw = {k: radio_data.HASHES[k] for k in radio_data.files(name)}
        expected = dict(name=name, revision=radio_data.REVISION, raw_sha256=raw, duplicate_of=None,
                        delay_samples=delay, rotated_rx_seam_sample=(-delay)%1000000 or None,
                        known_symbols=10000, fit_centers=[10, 9990], interval=[10500, 99500],
                        modulation="16QAM", symbol_rate_baud=1000000000, fir_taps=[7, 21],
                        sample_shift_after_alignment=0, stream_sha256=streams)
    else:
        lo, hi = meta["gain_interval"]
        _require(0 <= lo < hi and np.isfinite(hi), "Gain interval")
        expected = dict(ber=errors/(291600*7), snr_db=name, bits=7, frequency_hz=1850000000,
                        rolloff=.1, period=65536, gain=(lo+hi)/2, sha256=pluto.RECORDS[name].sha256,
                        gain_interval=[lo, hi])
    _equal(expected, meta, "Trace metadata")


def _plan(bits, i):
    if bits == 7:
        return [(0, FIT), (FIT, CAL)] + [(CAL+j*256, CAL+(j+1)*256) for j in range(4)]
    train = (0, 205, 410, 615, 820, FIT)
    val = (FIT, 1076, 1128, 1180, 1232, CAL)
    start = CAL+i*224
    return [train[i:i+2], val[i:i+2], (start, start+112), (start+112, start+224)]


def _check_errors(n, s, b, bits):
    _count(s, n, "Symbol errors")
    _count(b, s*bits, "Bit errors")
    _require(s <= b, "Bit errors below symbol errors")


def _capture(log, name, bits, setting, mode, rep, i, words, flips, record, seen):
    pools = POOLS[bits]
    meta = log["metadata"]
    _require(set(log) == {"metadata", "parts", "symbols", "symbol_errors", "bit_errors"},
             "Trace fields")
    _equal(pools[-1], log["symbols"], "Trace length")
    ns, nb = log["symbol_errors"], log["bit_errors"]
    _check_errors(pools[-1], ns, nb, bits)
    _metadata(meta, bits, name, nb)
    def fixed(key, value):
        _equal(seen.setdefault(key, value), value, str(key))
    fixed(("metadata", name), meta)
    fixed(("counts", name, setting), [ns, nb])
    if bits == 4:
        fixed("shared TX", meta["stream_sha256"]["tx"])
    if record is not None:
        if bits == 4:
            rx = getattr(record, f"rx{setting}")
            expected = record.metadata
        else:
            rx = record.rx
            expected = {k: v for k, v in vars(record).items() if k not in ("tx", "rx")}
            expected["gain_interval"] = list(expected["gain_interval"])
        _equal(expected, meta, "Measured metadata")
        mask = record.tx ^ rx
        _equal(int(np.count_nonzero(mask)), ns, "Trace symbol errors")
        _equal(int(np.bitwise_count(mask).sum()), nb, "Trace bit errors")
    free = pools[-1]
    digits = words.shape[-1]
    for j, ((first, last), part) in enumerate(zip(_plan(bits, i), log["parts"], strict=True)):
        start, stop = pools[j:j+2]
        seed = 629000 + rep*100 + 10*i + j
        chunk = words[first:last]
        used = chunk.size
        s, b = part["symbol_errors"], part["bit_errors"]
        counts = part["by_digit_errors"]
        _check_errors(used, s, b, bits)
        _require(len(counts) == digits and sum(counts) == s, "Digit errors")
        for count in counts:
            _count(count, used//digits, "Digit count")
        ns, nb, free = ns-s, nb-b, free-used
        digest, exhausted = part["positions_sha256"], part["exhausted"]
        _digest(digest)
        _count(exhausted, used, "Exhaustion")
        if mode == "ordered":
            _equal(_hash(np.arange(used), "<i8"), digest, "Ordered positions")
            _equal(0, exhausted, "Ordered exhaustion")
        if bits == 4:
            fixed(("assignment", mode, name, j), [digest, exhausted])
        expected = dict(rows=[first, last], interval=[start, stop], seed=seed, used=used,
                        capacity=stop-start, positions_sha256=digest, exhausted=exhausted,
                        symbol_errors=s, bit_errors=b, by_digit_errors=counts)
        if record is not None:
            pos, missed = _assign(record.tx[start:stop], chunk, bits, mode, seed)
            delta = mask[start:stop][pos].reshape(chunk.shape)
            flips[first:last] = delta
            expected.update(positions_sha256=_hash(pos, "<i8"), exhausted=missed,
                            symbol_errors=int(np.count_nonzero(delta)),
                            bit_errors=int(np.bitwise_count(delta).sum()),
                            by_digit_errors=(delta != 0).sum(axis=(0, 1)).tolist())
        _equal(expected, part, f"{name} part {j}")
    _check_errors(free, ns, nb, bits)


def _decoded(z, words, flips, bits, run, rows):
    from gdm_estimators import PairedScoreRepair

    x = _scores(words ^ flips, bits)
    _equal(_hash(x, "<f8"), run["received_sha256"], "Received scores")
    model = PairedScoreRepair().fit(x[:FIT], z[:FIT])
    _equal(int(model.n_profiles_), run["profiles"], "Recomputed profile count")
    corrected = model.transform(x[CAL:])
    _equal(diagnostics(z[CAL:], x[CAL:], corrected), run["diagnostics"], "Diagnostics")
    reject = np.where(abs(x) > np.sqrt(D-1)+1e-9, 0., x)
    for group, sel in (("val", slice(FIT, CAL)), ("test", slice(CAL, None))):
        raw = "identity" if group == "val" else "raw"
        _same(x[sel].argmax(1), rows[group+"/"+raw], "Uncorrected decisions")
        _same(model.predict(x[sel]), rows[group+"/profile"], "Repaired decisions")
        _same(reject[sel].argmax(1), rows[group+"/range_reject"], "Rejection decisions")
    _same(model.predict(z[CAL:]), rows["test/clean_profile"], "Clean repair")
    if "alternative/sent" in rows:
        sent = _direct(z[CAL:].argmax(1), flips[CAL:], bits)
        _same(sent, rows["alternative/sent"], "Reconstructed direct labels")


def _archive(data, report, bits, mode, anchor):
    keys = {"ids", "labels", "blocks"}
    keys.update("val/"+k for k in (*ROSTER, "teacher"))
    keys.update("test/"+k for k in set(ROSTER)-{"identity"})
    keys.update(("test/raw", "test/selected", "test/clean", "test/clean_profile", "test/quant"))
    if anchor:
        keys.add("source/z")
    if mode == "ordered":
        keys.add("alternative/sent")
        a = data["alternative/sent"]
        _require(a.shape == data["labels"].shape and a.dtype == np.uint8 and
                 (bits == 4 or int(a.max()) < 128), "Direct control array")
        direct = dict(accuracy=float(np.mean(a == data["labels"])),
                      changed=int(np.count_nonzero(a != data["test/clean"])),
                      invalid=int(np.count_nonzero(a >= D)), symbols_per_frame=6 if bits == 4 else 3)
        _equal(direct, report["direct"], "Direct control")
    else:
        _require("direct" not in report, "Unexpected direct control")
    _require(set(data) == keys, "Archive roster")


def _source(z, bits, reference):
    r, n, offset, _ = DESIGN[bits]
    order = np.random.default_rng(625007).permutation(len(reference["labels"]))
    ids = order[offset:offset+r*n].reshape(r, n)
    _require(z.shape == (r, CAL+n, D) and z.dtype == np.float64 and np.isfinite(z).all()
             and np.max(np.abs(z.mean(2))) <= 1e-10
             and np.max(np.abs((z*z).mean(2)-1)) <= 1e-10, "Invalid source scores")
    _same(z[:, FIT:CAL].argmax(2), reference["teacher"][:r], "Published validation teacher")
    # The reference study converts even its clean channel to float16.
    _same(z[:, CAL:].astype(np.float16).argmax(2), reference["clean"][np.arange(r)[:, None], ids],
          "Published clean decisions")
    return ids


def _trace(name, bits, arof_cache, pluto_cache):
    if bits == 4:
        return radio_data.load_capture(arof_cache, name)
    return pluto.load(Path(pluto_cache)/f"pluto_{name:g}.mat")


def _run(z, run, rows, bits, setting, mode, rep, records, seen):
    _methods(run)
    _equal(_hash(z, "<f8"), run["outgoing_sha256"], "Outgoing scores")
    _digest(run["received_sha256"])
    words = _quantize(z, bits)
    _same(rows["val/teacher"], z[FIT:CAL].argmax(1), "Validation decisions")
    _same(rows["test/clean"], z[CAL:].argmax(1), "Clean decisions")
    _same(rows["test/clean_profile"], rows["test/clean"], "Clean profile")
    _same(rows["test/quant"], _scores(words[CAL:], bits).argmax(1), "Quantized decisions")
    diag = run["diagnostics"]
    _equal(D, diag["classes"], "Diagnostic width")
    _equal(len(z)-CAL, diag["rows"], "Diagnostic rows")
    for group, method in (("received", "raw"), ("corrected", "profile")):
        d = diag[group]
        acc = float(np.mean(rows["test/clean"] == rows["test/"+method]))
        _equal(acc, d["clean_agreement"], "Diagnostic agreement")
        hist = d["peak_count_histogram"]
        _require(len(hist) == D+1 and sum(hist) == len(z)-CAL, "Peak histogram size")
        for value in hist:
            _count(value, len(z)-CAL, "Peak histogram")
        _equal(sum(hist[1:]), d["peak_rows"], "Peak rows")
        _equal(sum(hist[1:])/(len(z)-CAL), d["peak_rate"], "Peak rate")
        _equal(sum(j*k for j, k in enumerate(hist)), d["peaks_total"], "Peak total")
    names = radio_data.ELIGIBLE[rep*5:rep*5+5] if bits == 4 else (setting,)
    flips = np.zeros_like(words) if records else None
    for i, (name, log) in enumerate(zip(names, run["captures"], strict=True)):
        _capture(log, name, bits, setting, mode, rep, i, words, flips, records.get(name), seen)
    if records:
        _decoded(z, words, flips, bits, run, rows)


def verify(out=DEFAULT, measurements=False, arof_cache=radio_data.CACHE, pluto_cache=pluto.DEFAULT_DIR):
    """Raise on any discrepancy. No remote lookup, checkpoint writing, or feature cache required."""
    out = Path(out)
    tags = {_tag(b, s, m) for b in SETTINGS for s in SETTINGS[b] for m in MODES}
    for ext in (".json", ".npz"):
        actual = {p.stem for p in out.glob("*"+ext) if p.stem.startswith(("arof_", "pluto_"))}
        _require(tags == actual, "Expected fourteen radio reports and archives")
    _require(len(set(radio_data.ELIGIBLE)) == len(radio_data.ELIGIBLE) == 25, "Optical traces")
    checked, seen, records = {}, {}, {}
    with threadpool_limits(limits=1):
        for bits, settings in SETTINGS.items():
            r, n, _, block = DESIGN[bits]
            anchor = _tag(bits, settings[0], "matched")
            for setting in settings:
                for mode in MODES:
                    tag = _tag(bits, setting, mode)
                    path = out/(tag+".json")
                    checked[tag] = audit.verify(path)
                    report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
                    for key, value in dict(channel=tag, source="letters", symbol_bits=bits, replay=mode).items():
                        _equal(value, report[key], tag+"."+key)
                    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
                        data = dict(archive)
                    _archive(data, report, bits, mode, tag == anchor)
                    if tag == anchor:
                        if bits == 4:
                            # audit.verify already checked this reference file against release.json.
                            with np.load(audit.REFERENCE/"letters.npz", allow_pickle=False) as f:
                                ref = dict(labels=f["labels"], teacher=f["validation/teacher"],
                                           clean=f["clean/identity"])
                            first_cal = data["source/z"][0, :CAL]
                        else:
                            _same(first_cal, data["source/z"][0, :CAL], "Shared calibration")
                        z = data["source/z"]
                        ids = _source(z, bits, ref)
                        if measurements:
                            names = radio_data.ELIGIBLE if bits == 4 else settings
                            records = {k: _trace(k, bits, arof_cache, pluto_cache) for k in names}
                    _same(ids, data["ids"], "Query ID order")
                    _same(data["blocks"], np.tile(np.arange(n)//block, (r, 1)), "Block order")
                    for i, (scores, run) in enumerate(zip(z, report["runs"], strict=True)):
                        rows = {k: v[i] for k, v in data.items()}
                        _run(scores, run, rows, bits, setting, mode, i, records, seen)
    return dict(measurements=measurements, reports=len(checked), verified=checked)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--measurements", action="store_true", help="Replay from local files only")
    cli.add_argument("--arof-cache", type=Path, default=radio_data.CACHE)
    cli.add_argument("--pluto-cache", type=Path, default=pluto.DEFAULT_DIR)
    print(json.dumps(verify(**vars(cli.parse_args())), indent=2, allow_nan=False))
