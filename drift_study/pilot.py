"""Development-only detector diagnostic on generated heads. No benchmark inputs."""
import numpy as np
from threadpoolctl import threadpool_limits

from adaptive_study.channels import wiring, transmit
from gdm_estimators.switching import ScoreChannelSwitch
from .streams import rewire


def fixture(d=21, seed=773):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(2048, d))
    z[np.arange(len(z)), rng.integers(d, size=len(z))] += 3.
    z = (z-z.mean(1, keepdims=True))/z.std(1, keepdims=True)
    b = wiring(d, rng)
    def impulses(bank):
        return transmit(z, bank, rng.choice([2, 3, 4, 6], size=len(z)), rng)
    x = impulses(b)
    cases = dict(stable=x, other=impulses(rewire(b, rng)), axes=impulses(np.eye(d)),
                 noise=z+rng.normal(0, .5, z.shape), weak=z+rng.normal(0, .05, z.shape))
    model = ScoreChannelSwitch(random_state=seed).fit(x[:1024], z[:1024],
                    validation=(x[1024:1280], z[1024:1280]))
    return model, z[1280:], {k:v[1280:] for k,v in cases.items()}


def pilot():
    for d in (41, 97):
        model, z, cases = fixture(d)
        print(d, model.parameter_bytes_, model.full_.n_coupled_)
        for key, x in cases.items():
            decisions = [model.observe(x[j:j+8], z[j:j+8]) for j in range(0,len(z),8)]
            print(key, len(decisions), sum(int(a.alarm) for a in decisions),
                  {k:sum(a.mode == k for a in decisions) for k in ("full","context","raw")})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        pilot()
