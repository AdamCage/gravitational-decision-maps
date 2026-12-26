"""Synthetic acquisition fragments and blinded learner inputs."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "protocol.json"
SPEC = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
GEN = SPEC["generator"]
FAMILIES = tuple(GEN["positive"] + GEN["controls"])
SHARED = ("parallel", "turn", "jump", "permuted")


def seeds(stage):
    if stage == "development":
        return tuple(GEN["development_seeds"])
    if stage == "evaluation":
        first = GEN["evaluation_seed_start"]
        return tuple(range(first, first + GEN["evaluation_worlds"]))
    raise ValueError(f"Unknown stage {stage}")


def digest(*values):
    h = sha256()
    for array in values:
        dtype = "<f8" if np.issubdtype(array.dtype, np.floating) else "<i8"
        h.update(np.asarray(array.shape, dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Fragments:
    x: np.ndarray
    y: np.ndarray
    fragment: np.ndarray
    group: np.ndarray
    fold: np.ndarray

    def fingerprint(self):
        return digest(self.x, self.y, self.fragment, self.group, self.fold)

    def subset(self, keep):
        return Fragments(*(a[keep] for a in (self.x, self.y, self.fragment, self.group, self.fold)))

    def splits(self):
        for held in np.unique(self.fold):
            mask = self.fold == held
            fit, valid = self.subset(~mask), self.subset(mask)
            if (np.intersect1d(fit.fragment, valid.fragment).size or
                    set(fit.y) != {0, 1} or set(valid.y) != {0, 1}):
                raise ValueError("Invalid grouped split")
            yield fit, valid


@dataclass(frozen=True)
class World:
    core: Fragments
    query: np.ndarray
    truth: np.ndarray


def make_world(family, seed):
    """Return no latent parameters or track identifiers in the learner interface."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family}")
    base = "parallel" if family in SHARED else family
    rng = np.random.default_rng(np.random.SeedSequence([GEN["domain"], seed, FAMILIES.index(base)]))
    d = GEN["dimensions"]
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    shift = rng.uniform(-0.5, 0.5, d)
    slope = rng.uniform(-0.10, 0.10)
    curvature = 0.0
    jitter, width, sigma = GEN["center_jitter"], GEN["training_half_width"], GEN["noise_sd"]
    if family == "slow_bend":
        curvature = rng.choice([-1, 1]) * rng.uniform(0.07, 0.15)
    if family == "invariant":
        jitter = slope = sigma = 0.0
    if family == "isotropic":
        width, sigma = 0.0, 0.10

    def measure(t, tracks, outside):
        y = 0.32*tracks - 0.48 + slope*t + 0.5*curvature*t**2
        sign = 1 - 2*(tracks % 2)
        if family == "intersection":
            y += 0.095*sign*t
        if outside and family == "turn":
            y += 1.5*sign*(np.abs(t)-1.31)**2
        if outside and family == "jump":
            y += 0.48
        coords = rng.normal(0.0, sigma, size=(len(t), d))
        coords[:, 0] += t
        coords[:, 1] += y
        return coords @ rotation + shift

    n = GEN["training_rows_per_fragment"]
    f = GEN["fragments_per_track"]
    tracks = np.repeat(np.arange(4), f*n)
    which = np.repeat(np.arange(4*f), n)
    groups = np.arange(len(tracks)) % GEN["groups_per_fragment"]
    ids = rng.permutation(4*f)[which]
    center = np.tile(GEN["centers"], 4) + rng.uniform(-jitter, jitter, 4*f)
    t = center[which] + rng.uniform(-width, width, len(tracks))
    if family == "invariant":
        t = np.tile(t[:f*n], 4)
    x = measure(t, tracks, False)
    order = rng.permutation(len(t))
    core = Fragments(x[order], tracks[order] % 2, ids[order], groups[order], which[order] % f)

    m = GEN["test_rows_per_track"]
    tracks = np.repeat(np.arange(4), m)
    t = np.tile(np.repeat([-1.0, 1.0], m//2), 4) * rng.uniform(*GEN["test_abs_uniform"], size=4*m)
    if family == "invariant":
        t = np.tile(t[:m], 4)
    z = measure(t, tracks, True)
    labels = tracks % 2
    if family == "permuted":
        labels = 1 - labels
    order = rng.permutation(len(z))
    return World(core, z[order], labels[order])
