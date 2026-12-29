"""A two-bit symbol per sensor. Every sensor uses the same encoder."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier

BOOKS = ("rms","step","l2","pitch","dynamic","posture","activity","joint","invariant")


from gdm_estimators.packet import features


class Encoder:
    def __init__(self,name):
        if name not in BOOKS:
            raise ValueError("Unknown packet code")
        self.name = name

    def fit(self,X,y):
        x = X.reshape(-1,X.shape[-1])
        self.columns = 14 if self.name=="invariant" else x.shape[1]
        if self.name in BOOKS[:4]:
            self.index = BOOKS.index(self.name)
            self.edges = np.quantile(x[:,self.index],[.25,.5,.75])
        elif self.name in ("dynamic","posture"):
            self.idx = [0,7] if self.name=="dynamic" else [0,16]
            self.cuts = np.median(x[:,self.idx],axis=0)
        else:
            labels = y.repeat(3)
            if self.name=="joint":
                labels = 3*labels+np.tile(np.arange(3),len(X))
            self.tree = DecisionTreeClassifier(criterion="entropy",max_leaf_nodes=4,
                min_samples_leaf=.08,random_state=3117).fit(x[:,:self.columns],labels)
            self.ids = np.unique(self.tree.apply(x[:,:self.columns]))
        return self

    def transform(self,X):
        x = X.reshape(-1,X.shape[-1])
        if self.name in BOOKS[:4]:
            z = np.searchsorted(self.edges,x[:,self.index],side="right")
        elif self.name in ("dynamic","posture"):
            z = (x[:,self.idx]>self.cuts)@np.array([2,1])
        else:
            z = np.searchsorted(self.ids,self.tree.apply(x[:,:self.columns]))
        return z.reshape(-1,3)
