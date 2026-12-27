"""Evaluate a frozen score repair on two families of measured symbol pairs."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import radio_data, pluto
from .common import CAL, SEEDS, combine, export, frames, score, source_data

MODES = ("matched", "ordered")
OPTICAL = (0, 36_800, 47_000, 68_000, 89_000)
CABLE = (0, 122_000, 158_000, 191_400, 224_800, 258_200, 291_600)


def pack(z, bits):
    """Fixed offset binary. Most significant digit first. Never clip a valid source."""
    if bits not in (4, 7) or not np.isfinite(z).all() or np.max(abs(z)) > 7:
        raise ValueError("Invalid scores or modulation")
    digits = 3 if bits == 4 else 2
    levels = (1 << (bits * digits)) - 1
    code = np.rint((z / 7 + 1) * (levels / 2)).astype(np.int32)
    shifts = bits * np.arange(digits - 1, -1, -1)
    return ((code[..., None] >> shifts) & ((1 << bits) - 1)).astype(np.uint8)


def unpack(words, bits):
    digits = 3 if bits == 4 else 2
    if bits not in (4, 7) or words.shape[-1] != digits or words.dtype != np.uint8 or words.max() >= 1 << bits:
        raise ValueError("Invalid words")
    code = words @ (1 << (bits * np.arange(digits - 1, -1, -1)))
    return 7. * (2. * code / ((1 << (bits * digits)) - 1) - 1.)


def positions(tx, message, alphabet, seed):
    """Assign the first unused observation of each requested symbol using TX alone."""
    if len(tx) < len(message):
        raise ValueError("Insufficient measured symbols")
    offsets = np.random.default_rng(seed).integers(alphabet, size=len(message), dtype=np.uint8)
    wanted = message ^ offsets
    # Stable sorts act as FIFO queues. Handle rare depleted bins deterministically.
    queues = np.argsort(tx, kind="stable")
    starts = np.bincount(tx, minlength=alphabet).cumsum()
    ordered = np.argsort(wanted, kind="stable")
    ends = np.bincount(wanted, minlength=alphabet).cumsum()
    assigned = np.full(len(message), -1, dtype=np.int64)
    a = b = 0
    for end, stop in zip(starts, ends, strict=True):
        n = min(end-a, stop-b)
        assigned[ordered[b:b+n]] = queues[a:a+n]
        a, b = end, stop
    missed = assigned < 0
    if missed.any():
        free = np.ones(len(tx), dtype=bool)
        free[assigned[~missed]] = False
        assigned[missed] = np.flatnonzero(free)[:missed.sum()]
    if np.unique(assigned).size != len(assigned) or not np.array_equal(
            tx[assigned[~missed]], wanted[~missed]):
        raise ArithmeticError("Invalid assignment")
    return assigned, int(missed.sum())


def transfer(tx, rx, words, bits, mode, seed):
    """Read each assigned TX/RX position once. Calibration and query pools are disjoint."""
    alphabet = 1 << bits
    msg = words.ravel()
    if (tx.dtype != np.uint8 or rx.dtype != np.uint8 or words.dtype != np.uint8 or
            tx.ndim != 1 or tx.shape != rx.shape or not len(msg) or len(tx) < len(msg) or
            max(tx.max(), rx.max(), msg.max()) >= alphabet):
        raise ValueError("Misaligned input or invalid symbol")
    if mode == "matched":
        pos, exhausted = positions(tx, msg, alphabet, seed)
    elif mode == "ordered":
        pos, exhausted = np.arange(len(msg)), 0
    else:
        raise ValueError("Unknown replay")
    # Undo the known XOR relabeling using only the actual recorded receiver decisions.
    relabel = msg ^ tx[pos]
    received = rx[pos] ^ relabel
    flips = msg ^ received
    return received.reshape(words.shape), dict(
        positions_sha256=sha256(pos.astype("<i8").tobytes()).hexdigest(),
        used=len(pos), capacity=len(tx), exhausted=exhausted, seed=seed,
        symbol_errors=int(np.count_nonzero(flips)),
        bit_errors=int(np.bitwise_count(flips).sum()),
        by_digit_errors=np.count_nonzero(flips.reshape(words.shape), axis=(0, 1)).tolist(),
    )


def plan(bits, i):
    """Row ranges in z. One training, one validation, then separate time blocks."""
    if bits == 4 and 0 <= i < 5:
        return [(205*i, min(205*(i+1), 1024)), (1024+52*i, min(1024+52*(i+1), CAL)),
                (CAL+224*i, CAL+224*i+112), (CAL+224*i+112, CAL+224*(i+1))]
    if bits == 7 and i == 0:
        return [(0, 1024), (1024, CAL)] + [(CAL+256*k, CAL+256*(k+1)) for k in range(4)]
    raise ValueError("Unexpected capture")


def replay(z, sources, bits, mode, rep):
    words = pack(z, bits)
    out = np.empty_like(words)
    visited = np.zeros(len(z), dtype=int)
    pools = OPTICAL if bits == 4 else CABLE
    logs = []
    for i, (tx, rx, meta) in enumerate(sources):
        if tx.shape != (pools[-1],) or rx.shape != tx.shape:
            raise ValueError("Incorrect length")
        parts = []
        for j, (first, last) in enumerate(plan(bits, i)):
            sl = slice(pools[j], pools[j+1])
            seed = 629000 + 100*rep + 10*i + j
            out[first:last], log = transfer(tx[sl], rx[sl], words[first:last], bits, mode, seed)
            visited[first:last] += 1
            parts.append(dict(log, rows=[first, last], interval=[sl.start, sl.stop]))
        logs.append(dict(metadata=meta, parts=parts, symbols=len(tx),
                         symbol_errors=int(np.count_nonzero(tx != rx)),
                         bit_errors=int(np.bitwise_count(tx ^ rx).sum())))
    if not np.all(visited == 1):
        raise ArithmeticError("Every score must be transmitted exactly once")
    return unpack(out, bits), unpack(words, bits), logs


def send_label(clean, corrupt, bits):
    """Three copies of the 6-bit clean decision at the start of each ordered frame."""
    n = len(clean)
    width = 2 if bits == 4 else 1
    high = bits * np.arange(width-1, -1, -1)
    digits = (clean.argmax(1)[:,None] >> high) & ((1 << bits)-1)
    mask = (pack(clean, bits) ^ pack(corrupt, bits)).reshape(n,-1)
    triplet = digits[:,None,:] ^ mask[:,:3*width].reshape(n,3,width)
    a, b, c = triplet.transpose(1,0,2)
    decoded = ((a & b) | (a & c) | (b & c)) @ (1 << high)
    return decoded.astype(np.uint8)


def evaluate_run(data, sources, bits, mode, rep):
    n, offset, block = (1120, 5120, 112) if bits == 4 else (1024, 13120, 256)
    z, ids, y = frames(data, rep, n, offset)
    x, quant, logs = replay(z, sources, bits, mode, rep)
    info, test, val = score(z, x, quant, SEEDS[rep])
    info.update(captures=logs)
    run = dict(info=info, test=test, val=val, labels=y, ids=ids, blocks=np.arange(n)//block)
    if mode == "ordered":
        run["direct"] = send_label(z[CAL:], x[CAL:], bits)
    run["z"] = z
    return run


def save(out, tag, runs, bits, mode):
    result, archive = combine(runs)
    result.update(source="letters", channel=tag, symbol_bits=bits, replay=mode)
    if mode == "ordered":
        sent = np.stack([r["direct"] for r in runs])
        archive["alternative/sent"] = sent
        result["direct"] = dict(accuracy=float(np.mean(sent == archive["labels"])),
                                changed=int(np.sum(sent != archive["test/clean"])),
                                invalid=int(np.sum(sent >= 47)), symbols_per_frame=6 if bits == 4 else 3)
    if tag in ("arof_7_matched", "pluto_15_matched"):
        archive["source/z"] = np.stack([r["z"] for r in runs])
    export(out/tag, result, archive)


def optical(data, out):
    if len(radio_data.ELIGIBLE) != 25 or len(set(radio_data.ELIGIBLE)) != 25:
        raise ValueError("Changed optical roster")
    records = []
    for name in radio_data.ELIGIBLE:
        print("Decoding", name, flush=True)
        records.append(radio_data.load_capture(radio_data.CACHE, name))
    for taps in (7, 21):
        for mode in MODES:
            runs = []
            for rep in range(5):
                group = records[5*rep:5*(rep+1)]
                inputs = [(c.tx, getattr(c, f"rx{taps}"), c.metadata) for c in group]
                runs.append(evaluate_run(data, inputs, 4, mode, rep))
            save(out, f"arof_{taps}_{mode}", runs, 4, mode)


def cable(data, out):
    for snr in pluto.CONDITIONS:
        print("Validating", snr, flush=True)
        c = pluto.load(pluto.download(snr))
        meta = {key: value for key, value in vars(c).items() if key not in ("tx", "rx")}
        if c.snr_db != snr or c.bits != 7:
            raise ValueError("Condition mismatch")
        for mode in MODES:
            run = evaluate_run(data, [(c.tx, c.rx, meta)], 7, mode, 0)
            tag = f"pluto_{snr:g}_{mode}".replace(".", "p")
            save(out, tag, [run], 7, mode)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=["arof", "pluto"])
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        (optical if args.family == "arof" else cable)(source_data("letters"), args.out)
