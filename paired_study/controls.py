"""Validation using teacher labels alone. No evaluation data enter this module."""
from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from .memory import Affine, ridge_path
from .profiles import gaussian, learn, shell


LIMIT = 2**20
RIDGE = (10.,1.,.1,.01,.001,.0001)


@dataclass
class Entry:
    predict: object
    size: int
    config: dict
    hits: int

    @property
    def key(self):
        return self.hits,-self.size


def kernel(x,centers,gamma):
    distance = ((x*x).sum(1)[:,None]+(centers*centers).sum(1)-2*x@centers.T)
    return np.exp(-gamma*np.maximum(0,distance)/x.shape[1])


def train(x,y,xv,yv,seed):
    """Fit on pairs and rank by validation matches, bytes, then fixed insertion order."""
    d = x.shape[1]
    truth = yv.argmax(1)
    methods,seconds = {},{}
    def record(name,predict,size,**setting):
        scores = predict(xv)
        if scores.shape!=yv.shape or not np.isfinite(scores).all():
            raise ArithmeticError("Invalid prediction")
        candidate = Entry(predict,size,setting,int((scores.argmax(1)==truth).sum()))
        if name not in methods or candidate.key>methods[name].key:
            methods[name]=candidate

    tic = perf_counter()
    record("identity",lambda q:q,0)
    mean = (y-x).mean(0)
    record("offset",lambda q:q+mean,mean.nbytes)
    zero = Affine(np.zeros((d,d)),np.zeros(d))
    raw = Affine(np.eye(d),np.zeros(d))
    labels = np.eye(d)[y.argmax(1)]
    for name,target,base in [("direct",y,zero),("residual",y,raw),("distill",labels,zero)]:
        for a,g,_ in ridge_path(x,target,base,RIDGE):
            record(name,g,g.size,penalty=a)
    seconds["linear"] = perf_counter()-tic

    tic = perf_counter()
    for alpha in (.01,1.):
        net = MLPRegressor(hidden_layer_sizes=(96,),activation="relu",alpha=alpha,
                           solver="lbfgs",random_state=seed,max_iter=150,tol=1e-6)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            net.fit(x,y-x)
        w,b = net.coefs_,net.intercepts_
        def predict(q,w=w,b=b):
            return q+np.maximum(0,q@w[0]+b[0])@w[1]+b[1]
        record("mlp",predict,sum(a.nbytes for a in w+b),penalty=alpha,iterations=int(net.n_iter_),
               converged=not any(issubclass(a.category,ConvergenceWarning) for a in caught))
    seconds["mlp"] = perf_counter()-tic

    tic = perf_counter()
    # Full KRR reference and budget-constrained low-rank kernel features.
    landmark_order = np.random.default_rng(seed).permutation(len(x))
    for gamma in (.05,.25,1.,3.):
        gram = kernel(x,x,gamma)
        for decay in (.001,.03,1.):
            a = solve(gram+decay*np.eye(len(x)),np.c_[y,y-x],assume_a="pos")
            for res in (False,True):
                coef = (a[:,d:] if res else a[:,:d]).copy()
                def krr(q,w=coef,g=gamma,r=res):
                    return kernel(q,x,g)@w + (q if r else 0.)
                record("krr",krr,x.nbytes+coef.nbytes+8,gamma=gamma,decay=decay,residual=res)
        for count in (128,512):
            if count>len(x):
                continue
            j = landmark_order[:count]
            centers = x[j].copy()
            k = gram[:,j]
            block = gram[np.ix_(j,j)]
            xx = k.T@k
            xy = k.T@np.c_[y,y-x]
            for decay in (.001,.03,1.):
                a = solve(xx+decay*block+1e-9*np.eye(count),xy,assume_a="pos")
                for res in (False,True):
                    coef = (a[:,d:] if res else a[:,:d]).copy()
                    def nys(q,w=coef,g=gamma,r=res,c=centers):
                        return kernel(q,c,g)@w + (q if r else 0.)
                    record("nystrom",nys,centers.nbytes+coef.nbytes+8,count=count,
                           gamma=gamma,decay=decay,residual=res)
    errors = y-x
    for g in (1.,5.,15.):
        def lookup(q,g=g):
            return q+softmax(g*q@x.T/d,axis=1)@errors
        record("attention",lookup,x.nbytes+errors.nbytes+8,gamma=g)
    seconds["kernels"] = perf_counter()-tic

    tic = perf_counter()
    bank = learn(x,y)
    candidate = shell(bank)
    record("profile",candidate,candidate.size,profiles=len(bank),cutoff=.025)
    seconds["profile"] = perf_counter()-tic
    tic = perf_counter()
    naive = shell(np.eye(d))
    record("one_axis",naive,naive.size)
    for shrink in (1.,.5,.1,.01,.001,1e-6):
        method = gaussian(bank,y,shrink)
        record("mahalanobis",method,method.size,shrink=shrink)
    for radius in (2.,3.,4.,5.,6.,7.):
        def clip(q,r=radius):
            return np.clip(q,-r,r)
        record("clip",clip,8,radius=radius)
    # A model with the learned dictionary and exact amplitude, using a factorized
    # heavy-tailed likelihood to account for unusually large clean scores.
    for scale in (.3,.6,1.,2.):
        def student(q,h=scale):
            s = q.sum(1,keepdims=True)
            out = np.empty_like(q)
            for i in range(0,len(q),32):
                u = q[i:i+32,None,:]-s[i:i+32,None,:]*bank
                cost = np.log1p((u/h)**2).sum(2)
                out[i:i+32] = u[np.arange(len(u)),cost.argmin(1)]
            return out
        if len(bank):
            record("student",student,bank.nbytes+8,scale=scale)
    seconds["domain"] = perf_counter()-tic
    # Mixtures are independently selected, never using the proposed correction.
    tic = perf_counter()
    shortlist = ("identity","residual","nystrom","one_axis","mahalanobis","student","mlp")
    available = [k for k in shortlist if k in methods]
    for i,left in enumerate(available):
        a = methods[left]
        for right in available[i+1:]:
            b = methods[right]
            if a.size+b.size+8>LIMIT:
                continue
            va,vb = a.predict(xv),b.predict(xv)
            for w in (.25,.5,.75):
                def mix(q,a=a,b=b,w=w):
                    return w*a.predict(q)+(1-w)*b.predict(q)
                proposal = Entry(mix,a.size+b.size+8,dict(left=left,right=right,weight=w),
                                 int(((w*va+(1-w)*vb).argmax(1)==truth).sum()))
                if "mix" not in methods or proposal.key>methods["mix"].key:
                    methods["mix"]=proposal
    seconds["mix"] = perf_counter()-tic
    competitors = [k for k,v in methods.items() if k!="profile" and v.size<=LIMIT]
    best = max(competitors,key=lambda k:methods[k].key)
    return methods,best,seconds
