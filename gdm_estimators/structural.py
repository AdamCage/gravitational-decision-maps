"""Second, explicitly structural policy for previously calibrated score channels."""
from dataclasses import dataclass

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .adaptive import _pair
from .switching import ScoreChannelSwitch, BUDGETS


@dataclass(frozen=True)
class StructureDecision:
    mode: str
    alarm: bool
    detector: str
    gain: float
    scale_ratio: float
    rms: float
    probes: int


def inspect_structure(error, inverse, side_mass, reference_rms, coupled):
    """Use normalized sparsification when many secondary responses are identifiable."""
    a = error @ inverse
    l1 = np.abs(a)
    potential = float((l1 @ side_mass).sum())
    gain = float(np.abs(error).sum()-l1.sum()) / (.01 + potential)
    level = float(np.median(np.sqrt(np.mean(error**2, axis=1))))
    ratio = (level+.10)/(reference_rms+.10)
    if coupled:
        alarm = bool(gain < .5)
        # Some links may still help under a partial change. A positive gain
        # means that decoding still reduced total absolute coefficient mass.
        mode = "full" if gain > 0 else "context"
    else:
        alarm = bool(ratio > 4 or ratio < .25)
        mode = "context" if alarm else "full"
    if alarm and level < .12:
        mode = "raw"
    return StructureDecision(mode, alarm, "coupling" if coupled else "scale",
                             gain, ratio, level, len(error))


class StructuralChannelSwitch(ScoreChannelSwitch):
    """Route by coupling evidence, with a scale monitor on channels without a usable bank.

    Uses the same probe interface and two fitted restorers as ScoreChannelSwitch.
    Fixed effect thresholds are used for routing. The original calibrated
    diagnostics are available through inspect_original for comparison.
    """
    def __init__(self, *, random_state=0):
        super().__init__(random_state=random_state)

    def fit(self, X, y, *, validation=None):
        super().fit(X, y, validation=validation)
        x, z = _pair(X, y)
        e = x[:self.full_.n_pairs_] - z[:self.full_.n_pairs_]
        self.reference_rms_ = float(np.median(np.sqrt(np.mean(e**2, axis=1))))
        self.side_mass_ = np.abs(self.full_.context_.bank - np.eye(self.n_features_in_)).sum(1)
        self.has_coupling_ = 2*self.full_.n_coupled_ >= self.n_features_in_
        return self

    def inspect(self, pilot_x, pilot_z, *, energy_only=False):
        if energy_only:
            return self.inspect_original(pilot_x, pilot_z, energy_only=True)
        check_is_fitted(self, "side_mass_")
        x, z = _pair(pilot_x, pilot_z, self.n_features_in_)
        if len(x) not in BUDGETS:
            raise ValueError("Use 1, 2, 4 or 8 probes")
        return inspect_structure(x-z, self.inverse_, self.side_mass_,
                                 self.reference_rms_, self.has_coupling_)

    def inspect_original(self, pilot_x, pilot_z, *, energy_only=False):
        return super().inspect(pilot_x, pilot_z, energy_only=energy_only)
