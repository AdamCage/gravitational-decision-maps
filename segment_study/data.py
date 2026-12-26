"""Calibration-only operating-point extrapolation in a synthetic channel bank."""

import numpy as np


PARAMS = {"classes": 8, "gain": 2.0, "noise_sd": 1.0, "intercept_sd": .45,
          "shared_slope_sd": .8, "test_conditions": [1.6, 2.4], "test_per_class": 32}
FAMILIES = ("assigned", "perturbed", "collisions", "saturation", "reverse", "null")


def simulate(family, seed, params=PARAMS):
    if family not in FAMILIES:
        raise ValueError(f"Unknown world {family}")
    base = family if family in ("perturbed", "collisions", "null") else "assigned"
    rng = np.random.default_rng(np.random.SeedSequence([26027001, FAMILIES.index(base), seed]))
    k = params["classes"]
    a = rng.normal(0, params["intercept_sd"], size=(k, k))
    b = rng.normal(0, params["shared_slope_sd"], size=k)
    index = rng.integers(k, size=k) if family == "collisions" else rng.permutation(k)
    directions = np.eye(k)[index]*params["gain"]
    if family == "perturbed":
        directions *= rng.uniform(.80, 1.20, size=(k, 1))
        directions += .10*np.roll(directions, 1, axis=1)
    elif family == "null":
        directions.fill(0)
    r = np.sqrt(.1025)
    t = np.repeat([-r, -.15, .15, r], 4)
    def noise(n):
        x = rng.normal(0, params["noise_sd"], size=(n, k))
        if family == "perturbed":
            x = (x + .15*np.roll(x, 1, axis=1))/np.sqrt(1+.15**2)
        return x
    z = a[:, None, :]+t[None, :, None]*(b+directions)[:, None, :] + noise(k*len(t)).reshape(k, len(t), k)
    core = np.concatenate([np.broadcast_to(t[None, :, None], (k, len(t), 1)), z], axis=-1)
    targets = np.repeat(np.arange(k), params["test_per_class"])
    rng.shuffle(targets)
    m = len(targets)
    u = rng.uniform(*params["test_conditions"], size=(m, 1))*rng.choice([-1., 1.], size=(m, 1))
    effect = u
    if family == "saturation":
        effect = np.clip(u, -.4, .4)
    if family == "reverse":
        effect = -u
    y = a[targets]+u*b+effect*directions[targets]+noise(m)
    return core, np.column_stack([u, y]), targets
