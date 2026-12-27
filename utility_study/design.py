"""Prospective schedules. State IDs are evaluator-only and never selector inputs."""
import numpy as np

from drift_study import streams

TASKS = ("food","letters","external","k49")
PHYSICAL = ("food","letters")
SEEDS = (1031107,1031117,1031141,1031161,1031183)
CAL, FIT, W, N, MAX_PROBES = 1280,1024,16,64,8
BUDGETS = (0,1,2,4,8)
PRICES = (0.,.0625,.25,1.,2.)
PRIMARY = 1.
STATES = ("stable","rewired","axes","dense","weak","partial","single","clean")
PANELS = ("main","partial","lag","stable","single","clean")


def rng(s,i,stage):
    if s not in TASKS or i not in range(5):
        raise ValueError("Invalid source or repeat")
    return np.random.default_rng([SEEDS[i],TASKS.index(s),stage])


def schedule(s,i):
    return rng(s,i,0).permutation(np.repeat(np.arange(5,dtype=np.uint8),[8,2,2,2,2]))


def probes(s,i,development):
    ids = rng(s,i,1).permutation(FIT)
    return ids[:256].reshape(2,W,MAX_PROBES)[int(not development)]


def _check(z,n,d=None):
    if (z.ndim != 2 or z.shape[0] != n or z.shape[1] < 6 or
            (d is not None and z.shape[1] != d) or not np.isfinite(z).all()):
        raise ValueError("Invalid clean scores")


def calibration(z,s,i,development):
    _check(z,CAL)
    offset = 100 if development else 200
    basis = streams.wiring(z.shape[1],rng(s,i,offset))
    return streams._events(z,basis,rng(s,i,offset+1)),basis


def panels(cal,z,s,i,development):
    """Build eight paired training scenarios or six held-out evaluations."""
    _check(cal,CAL)
    d = cal.shape[1]
    _check(z,W*N,d)
    offset = 100 if development else 200
    _, bank = calibration(cal,s,i,development)
    alt = streams.rewire(bank,rng(s,i,offset+2))
    part = bank.copy()
    rows = rng(s,i,offset+3).permutation(d)[:d//4]
    part[rows] = alt[rows]
    pz = cal[probes(s,i,development)]
    clean = np.concatenate((z.reshape(W,N,d),pz),axis=1)
    def impulse(basis, single=False):
        g = rng(s,i,offset+4+int(single))
        return streams._events(clean.reshape(-1,d),basis,g,single).reshape(clean.shape)
    noise = rng(s,i,offset+6).normal(size=clean.shape)
    def quantize(x):
        return x.astype("f2").astype("f8")
    coded = np.stack((impulse(bank),impulse(alt),impulse(np.eye(d)),
                      quantize(clean+.5*noise),quantize(clean+.05*noise),
                      impulse(part),impulse(bank,True),quantize(clean)))
    def wrap(x,y):
        return dict(query=x[:,:N],probe_x=x[:,N:],probe_z=pz,states=y)
    def fixed(j):
        return wrap(coded[j],np.full(W,j,dtype=np.uint8))
    if development:
        return {k:fixed(j) for j,k in enumerate(STATES)}
    states = schedule(s,i)
    main = coded[states,np.arange(W)]
    quarter = (states!=0).astype(np.uint8)*5
    lag = main.copy()
    previous = np.r_[states[0],states[:-1]]
    # Payload is buffered first. The probe follows the second half of a mixed window.
    lag[:,:N//2] = coded[previous,np.arange(W),:N//2]
    return dict(main=wrap(main,states),partial=wrap(coded[quarter,np.arange(W)],quarter),
                lag=wrap(lag,states),stable=fixed(0),single=fixed(6),clean=fixed(7))
