"""Pilot on earlier PAMAP2 data only."""
import numpy as np
from gdm_estimators.roster import (RosterClassifier, ORBIT, LOOKUP, STATES,
                                     codes, histogram, atoms, frequencies, posterior, decision_table)
from . import pamap
from .packets import BOOKS,features,Encoder


def trial(x,y,s,test,book):
    train = s!=test
    model = Encoder(book).fit(x[train],y[train])
    a = model.transform(x)
    clf = RosterClassifier().fit(a[train],y[train],subjects=s[train])
    idx = np.random.default_rng(43361+int(test)).permutation(np.flatnonzero(~train))
    history,q = a[idx[:64]],idx[64:]
    queries = a[q]
    counts,classes,ids = frequencies(a[train],y[train],s[train])
    table = np.zeros((64,y.max()+1),dtype=int)
    h = histogram(history)
    np.add.at(table,(ORBIT[codes(queries)],y[q]),1)
    oracle = table.max(1).sum()/len(q)
    base = atoms(counts,0.)
    w = posterior(base,h,100)
    prob = decision_table(base,w)
    align = base[0].argmax(1)
    hard = prob.argmax(1)
    plain = clf.table(None).argmax(1)
    ours = clf.table(history).argmax(1)
    z = codes(queries)
    return [oracle,*[np.mean(classes[p[z]]==y[q]) for p in (plain,ours,hard,align)],
            clf.validation_accuracy_.max(),clf.mix_,clf.temperature_]


if __name__=="__main__":
    batch = pamap.load()
    x = features(batch["signals"])
    for book in BOOKS:
        rows = np.array([trial(x,batch["y"],batch["subjects"],s,book)
                         for s in np.unique(batch["subjects"])])
        print(book,np.round(rows.mean(0),3),np.round((rows[:,2]-rows[:,0])*100,1),flush=True)
