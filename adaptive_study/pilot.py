"""Development-only comparisons on previously seen calibration rows. No true labels."""
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators.adaptive import AdaptiveScoreRepair
from .channels import counts, transmit, wiring


def pilot(root,source):
    z = []
    for i in [0,1]:
        with np.load(root/f"{source}_h2d_{i}.npz",allow_pickle=False) as f:
            z.append(f["z"][:1280])
    z = np.vstack(z)
    rng = np.random.default_rng(11621)
    bank = wiring(z.shape[1],rng)
    k = np.r_[counts(1280,rng,"mixed"),counts(1280,rng,"multiple")]
    x = transmit(z,bank,k,rng)
    q,t = x[1280:],z[1280:]
    for pursuit in (True,False):
        m = AdaptiveScoreRepair(pursuit=pursuit).fit(
            x[:1024],z[:1024],validation=(x[1024:1280],z[1024:1280]))
        restored,skip = m.restore(q)
        mean,proto = m._components(q)
        blend = (1-m.blend_)*mean+m.blend_*proto
        blend[skip] = q[skip]
        print(source,dict(pursuit=pursuit, coupled=m.n_coupled_, skipped=int(skip.sum()),
                          agreement=float((restored.argmax(1)==t.argmax(1)).mean()),
                          mae=float(abs(restored-t).mean()), blend_mae=float(abs(blend-t).mean()),
                          bytes=m.parameter_bytes_))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path,default=Path(".research/physical/meter"))
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        for task in ("food","letters"):
            pilot(args.records,task)
