"""Post-standardization corruption. Only this module sees the true response."""
import numpy as np


MODES = ("impulse","dense","rewired","student","mixture","burst","weak",
         "clean","multilink","clipped","correlated")
PRIMARY = MODES[:2]
WIDTH = 64
FIT = 512
VAL = 128
SEEDS = (2890149,2890157,2890163,2890181,2890187)


def response(rng,d,extra=False):
    if d < 6:
        raise ValueError("At least six positions needed")
    order = np.argsort(rng.random((d,d))+np.eye(d)*2,axis=1)
    b = np.eye(d)
    row = np.arange(d)
    b[row,order[:,0]] = rng.uniform(.14,.46,d)*rng.choice([-1.,1.],d)
    if extra:
        b[row,order[:,1]] = rng.uniform(.08,.27,d)*rng.choice([-1.,1.],d)
    return b


def _spikes(rng,n,d):
    k = rng.integers(1,4,n)
    idx = np.argsort(rng.random((n,d)),axis=1)[:,:3]
    primary = np.zeros((n,d))
    a = rng.uniform(1,8,(n,3))*rng.choice([-1.,1.],(n,3))*(np.arange(3)<k[:,None])
    np.put_along_axis(primary,idx,a,axis=1)
    return primary,k


def simulate(cal,z,seed):
    """Identical input and wiring across all modes, except explicit stress changes."""
    cal = np.asarray(cal,dtype=float)
    z = np.asarray(z,dtype=float)
    if z.ndim!=2 or len(z)%WIDTH or not len(z) or cal.shape!=(FIT+VAL,z.shape[1]):
        raise ValueError("Require 640 calibration rows and complete 64-frame windows")
    n,d = z.shape
    rng = np.random.default_rng(seed)
    b = response(rng,d)
    ec,_ = _spikes(rng,len(cal),d)
    a,k = _spikes(rng,n,d)
    # E[U(1,8)^2] = 73/3. Match the second moment even conditional on k.
    sigma = np.sqrt((73./3.) * k[:,None]/d)
    normal = rng.standard_normal(z.shape)*sigma
    t5 = rng.standard_t(5,z.shape)*np.sqrt(.6)*sigma
    burst = (rng.random((n,1))<.125)*np.sqrt(8.)*normal
    corrupted = {"impulse":z+a@b,
                 "dense":z+normal@b,
                 "rewired":z+a@response(rng,d),
                 "student":z+t5@b,
                 "mixture":z+((a+normal)/np.sqrt(2.))@b,
                 "burst":z+burst@b,
                 "weak":z+.15*a@b,
                 "clean":z,
                 "multilink":z+a@response(rng,d,True),
                 "clipped":np.clip(z+a@b,-3.,3.),
                 "correlated":z+(a*(1+.35*np.tanh(z)))@b}
    def quantize(x):
        return x.astype("f2").astype("f8")
    return quantize(cal+ec@b),{name:quantize(corrupted[name]) for name in MODES}
