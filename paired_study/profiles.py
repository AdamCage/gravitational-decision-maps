"""Learn recurring additive errors from paired, standardized score vectors."""
from dataclasses import dataclass

import numpy as np


def standardize(raw):
    x = np.asarray(raw, dtype=np.float64)
    x = x - x.mean(1,keepdims=True)
    s = np.sqrt(np.mean(x*x,axis=1,keepdims=True))
    if not np.all(np.isfinite(s) & (s>0)):
        raise ValueError("A score row has no finite, positive scale")
    return x/s


def learn(x, y, cutoff=.025):
    """Estimate a ray per distinct peak error index. Normalize each retained ray to sum 1."""
    x,y = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if x.shape!=y.shape or x.ndim!=2 or len(x)<2 or x.shape[1]<3:
        raise ValueError("Expected paired score matrices")
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or not 0 <= cutoff < 1:
        raise ValueError("Invalid pair or cutoff")
    e = x-y
    i = np.argmax(abs(e),axis=1)
    peak = e[np.arange(len(i)),i]
    use = abs(peak)>.25
    d = x.shape[1]
    bank = np.zeros((d,d))
    np.add.at(bank,i[use],peak[use,None]*e[use])
    # Pool paired differences with weights proportional to the squared peak.
    bank[abs(bank)<cutoff*np.diag(bank)[:,None]]=0.
    total = bank.sum(1)
    good = abs(total)>.05*np.diag(bank)
    if not good.any():
        return np.empty((0,d))
    return np.ascontiguousarray(bank[good]/total[good,None])


@dataclass
class ProfileModel:
    """Each inverse is linear in the measurement. The selector compares quadratic residuals."""
    bank: np.ndarray
    axis: np.ndarray
    length: np.ndarray
    shift: np.ndarray
    rule: str
    threshold: float = .1

    @property
    def size(self):
        return sum(a.nbytes for a in {id(a):a for a in
                    [self.bank,self.axis,self.length,self.shift]}.values()) + 8

    def __call__(self,x):
        if not len(self.bank):
            return x
        amplitude = x.sum(axis=1,keepdims=True)
        projections = x@self.axis.T
        if self.rule=="shell":
            excess = np.einsum("ij,ij->i",x,x)[:,None]-x.shape[1]
            score = abs(excess+amplitude*(amplitude*self.length-2*projections))
        elif self.rule=="gaussian":
            score = amplitude*(amplitude*self.length-2*(projections-self.shift))
        else:
            raise ValueError("Unknown selector")
        choice = np.argmin(score,axis=1)
        return x-(amplitude*(abs(amplitude)>self.threshold))*self.bank[choice]


def shell(bank,threshold=.1):
    """Test candidates against the second moment after inversion of the first moment."""
    return ProfileModel(bank,bank,np.einsum("ij,ij->i",bank,bank),np.empty(0),"shell",threshold)


def gaussian(bank,y,shrink):
    """Matched detector with the same rays and the same exact first-moment information."""
    if not 0<shrink<=1:
        raise ValueError("Use strictly positive shrinkage")
    mean = y.mean(0)
    cov = np.cov(y.T,bias=True)
    p = (1-shrink)*cov + shrink*np.eye(cov.shape[0])
    axis = np.ascontiguousarray(np.linalg.solve(p,bank.T).T) if shrink!=1 else bank
    length = np.einsum("ij,ij->i",axis,bank)
    return ProfileModel(bank,axis,length,axis@mean,"gaussian")
