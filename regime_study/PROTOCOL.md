# Prospective two-source pilot

Local file freeze without external escrow or public timestamp. Earlier Food, Letters and External were open in development. H2D is retrospective. See SOURCES.md for four fixed cells, five row groups each. Estimate top-class Test accuracy per cell on an equal mix of impulse and dense 64-row windows. Pair counterfactual inputs on the same IDs without giving both to a decoder. Same conditional noise covariance before float16. Impulse calibration only. See channels.py for all seeds and nine additional modes.

512 pairs (408 fit + 104 tune internally for actions) plus 128 held-out for router calibration. Six virtual signatures. Defaults .055/.01/.35 are heuristic. Primary comparator selected maximizes teacher agreement on the last 128 pairs equally weighting observed and rotated residuals over FIXED in code order. Full-budget controls can tune on these same validation rows. Report each individually. Use the same five actions for current-row gate, nearest signature, top-two energy threshold, linear gain regression, preceding window with persistent or alternating primary laws (first window raw) and proposed leave-one-out gate. Buffering and full-score reception required.

Save all predictions before joining any Test classes. Average modes within replicate. Unadjusted two-sided 95% Student intervals over five paired group differences, four degrees of freedom, with leave-one-group-out sensitivity. Descriptive only because heads, objects and sometimes speakers recur. No pooling heads as independent trials. Success requires each cell lower endpoint above +0.5 pp against selected, every fixed control and each of nearest, energy and regression on the primary mix. Require above −0.3 pp versus raw on clean, above −1 pp versus raw in each stress mode. Verify clean score identity and each serialized receiver ≤2 MiB. Timing under concurrent load for diagnostics only. A negative outcome rejects the broad performance claim and remains in the record. Any restricted hypothesis formulated afterwards needs fresh data.

Run from repository root with frozen environment, give the last four commands a fresh --root DIRECTORY on replay.

~~~powershell
python -B -m regime_study.sources prepare
python -B -m regime_study.experiment lock
python -B -m regime_study.experiment predict --workers 3
python -B -m regime_study.audit join
python -B -m regime_study.audit verify
~~~
