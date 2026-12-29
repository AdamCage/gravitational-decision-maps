"""Inference-only snapshot of a fitted three-sensor model, stored as numeric NPZ arrays."""
import numpy as np
from sklearn.utils.validation import check_is_fitted
from .packet import features
from .roster import codes, histogram, posterior, decision_table


class PacketSnapshot:
    """No executable objects in the snapshot. Site samples follow the training axes."""

    def __init__(self, *, children,split,threshold,symbols,classes,atlas,temperature,samples):
        for name,value in (("children",children),("split",split),("threshold",threshold),
                           ("symbols",symbols),("classes",classes),("atlas",atlas),
                           ("temperature",temperature),("samples",samples)):
            a = np.array(value,copy=True)
            if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                raise ValueError(f"Bad numeric field {name}")
            a.setflags(write=False)
            setattr(self,name,a)
        if any(a.dtype.kind not in "iu" for a in
               (self.children,self.split,self.symbols,self.classes,self.samples)):
            raise ValueError("Indices, codes and sample counts must be integers")
        if (self.samples.ndim or self.samples<8 or self.temperature.ndim or
                not 0<=self.temperature<=1e6 or self.split.ndim!=1):
            raise ValueError("Invalid metadata")
        n = len(self.split)
        if (not n or self.threshold.shape!=(n,) or self.children.shape!=(n,2) or
                self.symbols.shape!=(n,) or self.symbols.min()<0 or self.symbols.max()>3):
            raise ValueError("Invalid tree arrays")
        for i,(l,r) in enumerate(self.children):
            if (l,r)!=(-1,-1) and not (i<l<n and i<r<n and 0<=self.split[i]<26):
                raise ValueError("Invalid tree structure")
        if (self.classes.ndim!=1 or self.classes.size<2 or self.classes.min()<0 or
                np.unique(self.classes).size!=len(self.classes) or self.atlas.ndim!=3 or
                self.atlas.shape[1:]!=(64,len(self.classes)) or not len(self.atlas) or
                self.atlas.min()<0 or self.atlas.max()>1 or
                np.any(self.atlas.sum(-1)<=0) or not np.allclose(self.atlas.sum((1,2)),1)):
            raise ValueError("Invalid class or probability tables")

    @classmethod
    def from_fitted(cls,encoder,receiver,*,samples):
        check_is_fitted(encoder,"tree_")
        check_is_fitted(receiver,"atlas_")
        if encoder.n_features_in_!=26:
            raise ValueError("Export requires the 26 local acceleration features")
        tree = encoder.tree_.tree_
        symbols = np.zeros(tree.node_count,dtype=int)
        symbols[encoder.leaf_ids_] = encoder.symbols_
        return cls(children=np.column_stack((tree.children_left,tree.children_right)),
                   split=tree.feature,threshold=tree.threshold,symbols=symbols,
                   classes=receiver.classes_,atlas=receiver.atlas_,
                   temperature=receiver.temperature_,samples=samples)

    def save(self,path):
        with open(path,"wb") as stream:
            np.savez_compressed(stream,**vars(self))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as archive:
            return cls(**dict(archive))

    def encode(self,signals):
        """One accelerometer, shape [windows, samples per window, 3]."""
        a = np.asarray(signals)
        if a.ndim!=3 or a.shape[1:]!=(int(self.samples),3):
            raise ValueError("Samples do not match the stored model")
        x = features(a[None,...])[:,0].astype(np.float32)
        row = np.arange(len(x))
        node = np.zeros(len(x),dtype=int)
        for _ in range(len(self.split)):
            active = row[self.children[node,0]>=0]
            if not len(active):
                return self.symbols[node]
            j = node[active]
            right = x[active,self.split[j]]>self.threshold[j]
            node[active] = self.children[j,right.astype(int)]
        raise ValueError("Tree path did not terminate")

    def predict_proba(self,X,*,history=None):
        """X and history contain [n,3] integer packets with the same slot order."""
        h = None if history is None else histogram(history)
        weights = posterior(self.atlas,h,float(self.temperature))
        return decision_table(self.atlas,weights)[codes(X)]

    def predict(self,X,*,history=None):
        return self.classes[self.predict_proba(X,history=history).round(13).argmax(1)]
