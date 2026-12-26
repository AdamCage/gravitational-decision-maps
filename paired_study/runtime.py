"""Single-thread inference timing. Optional Numba is only required to run the experiment."""
import gc
from time import perf_counter_ns

import numpy as np


def sparse_top1(x,j,k,u,v,length,mode,scale,write_scores=False):
    """0 learned profile, 1 single-axis analytic inverse, 2 independent Cauchy scores."""
    n,d=x.shape
    out=np.empty((n,d if write_scores else 1),dtype=np.float64)
    row=np.empty(d,dtype=np.float64)
    for i in range(n):
        mass=0.
        energy=0.
        for a in range(d):
            b=x[i,a]
            row[a]=b
            mass+=b
            energy+=b*b
        if mode==2 or abs(mass)>.1:
            win=0
            low=np.inf
            if mode==1:
                z=energy-d+mass*mass
                for a in range(d):
                    err=abs(z-2*mass*row[a])
                    if err<low:
                        low=err
                        win=a
                row[win]-=mass
            elif mode==0 and len(j)==d:
                # The learned peaks are sorted, so a complete bank can read linearly.
                for a in range(d):
                    dot=row[a]*u[a]+row[k[a]]*v[a]
                    err=abs((energy-d)+mass*(mass*length[a]-2*dot))
                    if err<low:
                        low=err
                        win=a
                row[win]-=mass*u[win]
                row[k[win]]-=mass*v[win]
            else:
                h=scale*scale
                for a in range(len(j)):
                    p=row[j[a]]
                    q=row[k[a]]
                    if mode==0:
                        err=abs((energy-d)+mass*(mass*length[a]-2*(p*u[a]+q*v[a])))
                    else:
                        # Unchanged Cauchy factors cancel in the candidate likelihood ratio.
                        b=p-mass*u[a]
                        c=q-mass*v[a]
                        err=((h+b*b)*(h+c*c))/((h+p*p)*(h+q*q))
                    if err<low:
                        low=err
                        win=a
                row[j[win]]-=mass*u[win]
                row[k[win]]-=mass*v[win]
        if write_scores:
            for a in range(d):
                out[i,a]=row[a]
        else:
            out[i,0]=row.argmax()
    return out


def fast(methods,name,jit,scores=False):
    entry = methods[name]
    if name=="mix":
        a,na=fast(methods,entry.config["left"],jit,True)
        b,nb=fast(methods,entry.config["right"],jit,True)
        w=entry.config["weight"]
        return (lambda x:(w*a(x)+(1-w)*b(x)).argmax(1)),na+nb+8
    if name not in ("profile","one_axis","student"):
        return (entry.predict if scores else lambda x:entry.predict(x).argmax(1)),entry.size
    bank = methods["profile"].predict.bank
    if not len(bank) or np.any((bank!=0).sum(1)>2):
        return (entry.predict if scores else lambda x:entry.predict(x).argmax(1)),entry.size
    if name=="one_axis":
        j=k=np.empty(0,dtype=np.int64)
        u=v=length=np.empty(0)
    else:
        j,k=np.argsort(-abs(bank),axis=1)[:,:2].T.copy()
        idx=np.arange(len(j))
        u,v=bank[idx,j],bank[idx,k]
        length=u*u+v*v
    if name=="profile" and len(j)==bank.shape[1] and not np.array_equal(j,np.arange(len(j))):
        raise ValueError("Noncanonical peak ordering")
    mode=("profile","one_axis","student").index(name)
    scale=entry.config.get("scale",1.)
    def predict(x):
        result=jit(x,j,k,u,v,length,mode,scale,scores)
        return result if scores else result[:,0]
    return predict,sum(a.nbytes for a in (j,k,u,v,length))+16


def benchmark(methods,best,x,reference,seed,repeats=101):
    """Independent warm-up, exact top-1 parity check and randomly interleaved calls."""
    from numba import njit
    jit=njit(cache=True)(sparse_top1)
    rng=np.random.default_rng(seed)
    names=["profile",best]
    funcs,sizes={},{}
    for name in names:
        funcs[name],sizes[name]=fast(methods,name,jit)
        actual=np.concatenate([funcs[name](x[i:i+512]) for i in range(0,len(x),512)])
        if not np.array_equal(actual,reference[name]):
            raise ArithmeticError(f"Different top-1 in timing kernel for {name}")
    result={}
    for n in (1,32,512):
        samples={name:[] for name in names}
        for step in range(20+repeats):
            block=x[rng.integers(len(x),size=n)]
            order=names if rng.random()<.5 else names[::-1]
            enabled=gc.isenabled()
            gc.disable()
            try:
                for name in order:
                    t=perf_counter_ns()
                    predicted=funcs[name](block)
                    dt=perf_counter_ns()-t
                    if predicted.shape!=(n,):
                        raise ArithmeticError("Bad output")
                    if step>=20:
                        samples[name].append(dt)
            finally:
                if enabled:
                    gc.enable()
        p={k:float(np.percentile(v,95)) for k,v in samples.items()}
        result[str(n)]=dict(samples_ns=samples,p95_ns=p,ratio=p["profile"]/p[best])
    return dict(batches=result,compiled_parameter_bytes=sizes)
