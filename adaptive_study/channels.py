"""Registered generation of paired channels, independent of all fitted procedures."""
import numpy as np

FIT, VAL, QUERY = 1024, 256, 1024
CAL = FIT + VAL
SOURCES = ("food", "letters", "external")
SEEDS = (913361,913373,913393,913399,913417)
COUNTS = np.array([2,3,4,6], dtype=np.uint8)
CONDITIONS = ("multiple","single","mixed","axes","rewired","dense","clean")


def stream(source, rep, stage):
    if source not in SOURCES or not 0 <= rep < len(SEEDS) or not 0 <= stage <= 99:
        raise ValueError("Unknown random stream")
    return np.random.default_rng([SEEDS[rep], SOURCES.index(source), stage])


def wiring(d, rng):
    """One weaker response shared by each occurrence of a given primary error."""
    if d < 6:
        raise ValueError("Need six distinct positions")
    bank = np.eye(d)
    row = np.arange(d)
    bank[row,(row+rng.integers(1,d,d))%d] = rng.uniform(.10,.45,d)
    return bank


def counts(n, rng, kind):
    if n % 32:
        raise ValueError("Incomplete blocks")
    if kind=="multiple":
        block = np.repeat(COUNTS,8)
    elif kind=="mixed":
        block = np.repeat([0,1,2,3,4,6],[4,4,6,6,6,6])
    elif kind=="single":
        return np.ones(n,dtype=np.uint8)
    else:
        raise ValueError("Unknown count design")
    return np.concatenate([rng.permutation(block) for _ in range(n//32)]).astype(np.uint8)


def transmit(z, bank, k, rng):
    """Distinct primary positions per frame. Secondary responses may coincide."""
    n,d = z.shape
    if (d<6 or bank.shape!=(d,d) or k.shape!=(n,) or k.dtype.kind not in "iu"
            or k.min()<0 or k.max()>6 or not np.isfinite(z).all() or not np.isfinite(bank).all()):
        raise ValueError("Invalid transmitted frame or count")
    pairs = np.argsort(rng.random((n,d)),axis=1)[:,:6]
    active = np.arange(6)[None,:] < k[:,None]
    amplitudes = rng.uniform(1.,9.,(n,6))*rng.choice([-1.,1.],size=(n,6))*active
    x = z+np.einsum("ni,nij->nj",amplitudes,bank[pairs])
    return x.astype(np.float16).astype(np.float64)


def simulate(z, source, rep):
    """Generate a mixed calibration and linked stress panels on the same queries."""
    if z.ndim!=2 or len(z)!=CAL+QUERY or not np.isfinite(z).all():
        raise ValueError("Expected 1280 calibration pairs and 1024 queries")
    d = z.shape[1]
    bank = wiring(d,stream(source,rep,1))
    kc = counts(CAL,stream(source,rep,2),"mixed")
    observed = transmit(z[:CAL],bank,kc,stream(source,rep,3))
    q = z[CAL:]
    k = counts(QUERY,stream(source,rep,4),"multiple")
    test = {"multiple":transmit(q,bank,k,stream(source,rep,5))}
    strata = {"multiple":k}
    for j,key in enumerate(("single","mixed")):
        strata[key] = counts(QUERY,stream(source,rep,6+2*j),key)
        test[key] = transmit(q,bank,strata[key],stream(source,rep,7+2*j))
    # Exactly the same primary positions and signed amplitudes in these three panels.
    test["axes"] = transmit(q,np.eye(d),k,stream(source,rep,5))
    test["rewired"] = transmit(q,wiring(d,stream(source,rep,10)),k,stream(source,rep,5))
    test["dense"] = (q+stream(source,rep,11).normal(0,.5,q.shape)).astype("f2").astype("f8")
    test["clean"] = q.astype("f2").astype("f8")
    return observed, test, strata
