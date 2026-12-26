"""Receiver-side classification for one recurrent fault in standardized scores."""
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from paired_study.profiles import learn, shell, standardize


def encode_scores(raw):
    """Transmitter operation, before any measurement error. Does not change the argmax."""
    raw = check_array(raw, dtype=np.float64, ensure_min_features=3)
    return standardize(raw)


class PairedScoreRepair(TransformerMixin, BaseEstimator):
    """Estimate a profile bank from paired measurements and clean standardized scores.

    The second fit argument is a score matrix. It contains no class labels. Prediction
    returns the winning column number. Only the receiver and its fitted bank are
    used at inference. The defaults reproduce the locked score correction.
    """

    def __init__(self, *, cutoff=.025, threshold=.1):
        self.cutoff = cutoff
        self.threshold = threshold

    def _install(self, bank, fitted_rows):
        if not (np.isfinite(self.threshold) and self.threshold >= 0 and 0 <= self.cutoff < 1):
            raise ValueError("Invalid detection threshold or profile sparsity cutoff")
        d = bank.shape[1]
        if (d<3 or len(bank)>d or not np.isfinite(bank).all()
                or not np.allclose(bank.sum(1),1.,rtol=0.,atol=1e-10)):
            raise ValueError("Invalid profile dictionary")
        self.n_features_in_ = d
        self.n_pairs_ = fitted_rows
        self.model_ = shell(np.array(bank, dtype=float, order="C", copy=True), self.threshold)
        self.n_profiles_ = len(bank)
        self.parameter_bytes_ = self.model_.size
        return self

    def fit(self, X, y):
        """Learn from received X and corresponding clean, outgoing, standardized y."""
        received = check_array(X,dtype=np.float64,ensure_min_samples=2,ensure_min_features=3)
        clean = check_array(y,dtype=np.float64,ensure_min_samples=2,ensure_min_features=3)
        if clean.shape!=received.shape:
            raise ValueError("One clean score vector is required for every received vector")
        if (np.max(abs(clean.mean(1)))>1e-5 or np.max(abs((clean*clean).mean(1)-1))>1e-5):
            raise ValueError("Expected outgoing standardized scores before rounding. See encode_scores.")
        return self._install(learn(received,clean,self.cutoff),len(received))

    def transform(self, X):
        """Recover real-valued class scores. No probability calibration is implied."""
        check_is_fitted(self,"model_")
        received = check_array(X,dtype=np.float64,ensure_min_features=3)
        if received.shape[1]!=self.n_features_in_:
            raise ValueError("Changed number of scores or inconsistent channel order")
        return self.model_(received)

    def predict(self, X):
        """Return class column indices with ties broken by the first column."""
        return self.transform(X).argmax(1)

    def save(self, path):
        """Write only fitted parameters and shape metadata to a portable NumPy archive."""
        check_is_fitted(self,"model_")
        with Path(path).open("wb") as file:
            np.savez_compressed(file,format_version=1,bank=self.model_.bank,
                                threshold=self.model_.threshold,cutoff=self.cutoff,pairs=self.n_pairs_)

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as data:
            if data["format_version"].item()!=1 or data["bank"].ndim!=2:
                raise ValueError("Incompatible score repair archive")
            model = cls(cutoff=float(data["cutoff"].item()),threshold=float(data["threshold"].item()))
            return model._install(data["bank"],int(data["pairs"].item()))
