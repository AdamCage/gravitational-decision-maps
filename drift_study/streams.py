"""Registered stream design. Neither the wiring nor the transition schedule goes to a receiver."""
import numpy as np

from adaptive_study.channels import wiring, transmit, FIT, CAL, SOURCES

SEEDS = (810013, 810023, 810037, 810049, 810053)
WINDOWS, PAYLOAD, PROBES = 16, 64, 8
STATES = ("stable", "rewired", "axes", "dense", "weak")
PANELS = ("main", "partial", "lag", "null", "clean", "rate")
LEVELS = (2, 3, 4, 6)


def stream(source, rep, stage):
    if rep not in range(5) or source not in SOURCES:
        raise ValueError("Invalid source or repeat")
    return np.random.default_rng([SEEDS[rep], SOURCES.index(source), stage])


def schedule(source, rep, stage=1):
    """Four reference and four changed episodes. Each side occupies eight windows."""
    rng = stream(source, rep, stage)
    durations = np.column_stack([rng.permutation([1, 2, 2, 3]) for _ in range(2)])
    labels = np.column_stack([np.zeros(4, dtype=int), rng.permutation([1, 2, 3, 4])])
    return np.repeat(labels.ravel(), durations.ravel()).astype(np.uint8)


def meter_states(source, rep):
    return (schedule(source, rep, 89) != 0).astype(np.uint8)


def probes(source, rep):
    return stream(source, rep, 2).permutation(FIT)[:WINDOWS * PROBES].reshape(WINDOWS, PROBES)


def rewire(bank, rng):
    """Keep each primary direction and secondary magnitude, replace every side location."""
    side = bank - np.eye(len(bank))
    old = side.argmax(1)
    new = np.array([rng.choice(np.flatnonzero((np.arange(len(bank)) != j) &
                                              (np.arange(len(bank)) != k)))
                    for j, k in enumerate(old)])
    out = np.eye(len(bank))
    out[np.arange(len(bank)), new] = side.max(1)
    return out


def _events(z, bank, rng, single=False):
    k = np.ones(len(z), dtype=int) if single else rng.choice(LEVELS, size=len(z))
    return transmit(z, bank, k, rng)


def generate(z, source, rep):
    z = np.asarray(z)
    if z.ndim != 2 or len(z) != CAL + WINDOWS * PAYLOAD or z.shape[1] < 6:
        raise ValueError("Expected 1,280 calibration pairs and 1,024 held-out rows")
    d = z.shape[1]
    bank = wiring(d, stream(source, rep, 3))
    changed = rewire(bank, stream(source, rep, 4))
    partial = bank.copy()
    rows = stream(source, rep, 5).permutation(d)[:d//4]
    partial[rows] = changed[rows]
    cal = _events(z[:CAL], bank, stream(source, rep, 6))
    pilot = z[probes(source, rep)]
    query = z[CAL:].reshape(WINDOWS, PAYLOAD, d)
    clean = np.concatenate((pilot, query), axis=1)
    flat = clean.reshape(-1, d)
    # Share the primary impulse draws across the stable and altered sparse variants.
    def impulses(matrix):
        return _events(flat, matrix, stream(source, rep, 7)).reshape(clean.shape)

    def dense(std):
        return (clean + stream(source, rep, 8).normal(0, std, clean.shape)).astype("f2").astype("f8")

    original = impulses(bank)
    coded = np.stack((original, impulses(changed), impulses(np.eye(d)), dense(.5), dense(.05)))
    state = schedule(source, rep)
    i = np.arange(WINDOWS)
    main = coded[state, i]
    subset = np.where((state != 0)[:, None, None], impulses(partial), original)
    # The first half after each boundary, including the pilots, still has the preceding law.
    lag = main.copy()
    split = PROBES + PAYLOAD // 2
    lag[:, :split] = coded[np.r_[0, state[:-1]], i, :split]
    simple = _events(flat, bank, stream(source, rep, 9), single=True).reshape(clean.shape)
    panels = dict(main=main, partial=subset, lag=lag, null=original,
                  clean=clean.astype("f2").astype("f8"), rate=simple)
    out = {}
    for key, x in panels.items():
        labels = state if key in ("main", "lag") else (state != 0).astype(np.uint8)
        if key in ("null", "rate", "clean"):
            labels = np.full(WINDOWS, int(key == "clean"), dtype=np.uint8)
        out[key] = dict(probe_z=pilot, probe_x=x[:, :PROBES], query=x[:, PROBES:], states=labels)
    return cal, out
