"""Receiver and encoder controls for the same three four-level streams."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from gdm_estimators.roster import (LOOKUP,INVERSE,STATES,PERMS,RosterClassifier,posterior,
                                    decision_table,frequencies,codes,histogram,atoms)
from gdm_estimators.packet import PacketEncoder
from .packets import BOOKS,Encoder


BASELINES = ("single","known","hard","likelihood","site","pooled","factor","forest")
ENCODERS = ("aligned","unordered")+BOOKS
RECEIVERS = ("roster",)+BASELINES
METHODS = RECEIVERS+ENCODERS
WIDTH = 64


def learn(x,y,u,name):
    if name in ("roster","aligned","unordered"):
        encoder = PacketEncoder(aligned=name=="aligned",unordered=name=="unordered").fit(x,y,subjects=u)
    else:
        encoder = Encoder(name).fit(x,y)
    z = encoder.transform(x)
    return encoder,RosterClassifier().fit(z,y,subjects=u),z


def _univariate(mass):
    result = np.ones(64)
    for j in range(3):
        result *= np.bincount(STATES[:,j],weights=mass,minlength=4)[STATES[:,j]]
    return result/result.sum()


def _forest(x,y,u):
    """Same information, all assignments. No held-out query or history in training."""
    rng = np.random.default_rng(746759)
    features,targets = [],[]
    for person in np.unique(u):
        idx = np.flatnonzero(u==person)
        for _ in range(3):
            sel = rng.permutation(idx)
            history,q = sel[:WIDTH],sel[WIDTH:]
            for p in PERMS:
                table = histogram(x[history][:,p])
                features.append(np.column_stack((x[q][:,p],np.broadcast_to(table,(len(q),64)))))
                targets.append(y[q])
    return ExtraTreesClassifier(n_estimators=96,min_samples_leaf=4,random_state=202779,
              max_features=.55,n_jobs=1).fit(np.vstack(features),np.concatenate(targets))


def _argmax(prob):
    return np.round(prob,13).argmax(-1)


class Controls:
    def __init__(self,x,y,u):
        counts,self.classes,_ = frequencies(x,y,u)
        self.base = atoms(counts,0.)
        self.pdf = self.base[0].sum(-1)
        self.sites = _univariate(self.pdf)
        self.factor = np.empty_like(self.base)
        for j in range(len(self.classes)):
            m = self.base[0,:,j]
            self.factor[0,:,j] = m.sum()*_univariate(m)
        self.forest = _forest(x,y,u)

    def evaluate(self,cohort):
        h = histogram(cohort)
        def integrate(mass):
            logits = np.log(mass)@h[INVERSE].T * len(cohort)
            weights = np.exp(logits-logits.max())
            return weights[None,:]/weights.sum()
        def decide(p):
            return self.classes[_argmax(p)]
        aff = np.sqrt(self.pdf)@np.sqrt(h[INVERSE]).T
        w = (aff>=aff.max()-1e-13).astype(float)
        return {
            "hard":decide(decision_table(self.base,w[None,:]/w.sum())),
            "likelihood":decide(decision_table(self.base,integrate(self.pdf))),
            "site":decide(decision_table(self.base,integrate(self.sites))),
            "pooled":decide(decision_table(self.base,posterior(self.base,h,48.))),
            "factor":decide(decision_table(self.factor,integrate(self.factor.sum(-1)[0]))),
            "forest":self.forest.predict(np.column_stack((STATES,np.tile(h,(64,1))))),
        }


def receiver_tables(controls,clf,h):
    """K x 6 x 64. Index by receiver, received column permutation, received query code."""
    tables = []
    for p in PERMS:
        obs = h[:,p]
        result = controls.evaluate(obs)
        result["roster"] = clf.predict(STATES,history=obs)
        result["single"] = clf.predict(STATES)
        # One deliberately informed control receives the slot map.
        result["known"] = controls.classes[_argmax(controls.base[0])][INVERSE[len(tables)]]
        tables.append(np.stack([result[name] for name in RECEIVERS]))
    return np.stack(tables,axis=1)
