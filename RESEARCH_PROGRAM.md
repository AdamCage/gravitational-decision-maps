# Research program and evidence

## What the tests established

[Cost-aware recovery](utility_study/README.md) used labelled historical windows to estimate the benefit of each action and of buying more information. With a charge of one correct answer per probe the policy made zero purchases. It exceeded all fixed actions in four simulations of post-classifier corruption. On two deliberately varied GPU timing channels the joint fixed-action criterion failed. Even a hindsight choice of budget with the same five trained action policies could not have reached the 0.25-point purchase target at unit price on any main stream.

A [prospective follow-up](utility_study/EXTENSION_RESULTS.md) on the next 30,720 Kuzushiji-49 images failed to reproduce the additional gain seen with cheap probes. At one sixteenth of an answer per probe, 80 purchases and eight fewer correct responses cost 0.042 points relative to the same selection rule with no probes. At unit price, the trained selector gained 380 correct answers vs full recovery. A one-threshold rule gained 364 and linear ridge gained 378. These data support switching on well-separated window types. They leave the need for a nonlinear selector unresolved.

[Automatic selection](drift_study/README.md) addressed the failure of a fixed recovery model when the channel changes. The first detector fired on every window after reducing the impulse count while retaining the same links. The [paired follow-up](drift_study/RETEST_RESULTS.md) removed this failure. V2 detected all 120 deliberately altered windows in the primary simulations and 94 of 120 when a quarter of directions changed. It matched the MAE rule on 239 of 240 primary simulation decisions with lower measured CPU cost. Only Devanagari passed the accuracy thresholds against every constant action. Both GPU tasks passed detection using a scale check, yet always using full recovery produced higher accuracy. The hardware measurements cannot establish sensitivity to physical changes in coupling.

[Adaptive multi-error recovery](adaptive_study/README.md) passed the joint simulation criterion. In 15 fitted comparisons the same matched boosting control won validation. The extra accuracy ranged from 2.60 to 5.98 percentage points across the three datasets. Simulating a new response pattern after calibration reversed the advantage. The new timing measurements missed the joint criterion. Their point estimates against the fixed matched control were both +0.42 points and both block intervals included zero. The [full-vector comparison](adaptive_study/VECTORS.md) is exploratory. The study establishes a conditional result on a particular corruption law and motivates a test for changing response patterns.

The precursor is [paired recovery of standardized scores](paired_study/RESULTS.md). A single recurring measurement profile with nonzero sum can be estimated from calibration pairs. Two invariants constrain which inverse is admissible at prediction. This is a separate branch from the historical attractor dynamics. The measured gain concerns simulated errors on the scores of actual classifiers. Two errors, new wiring and white noise show different weaknesses.

[Direct duration measurements and radio replays](physical_study/README.md) delimit this result. The duration experiment improved on raw decoding on both tasks, yet lost to validation-selected controls in all ten primary runs. The primary optical replay also favored the controls. The original ML preprint predates this study. A journal revision should include these results and the assumptions needed to transfer measured errors to a different payload.

[Joint channel classification](segment_study/README.md) establishes a second, conditional result under a known one-to-one response model. Its exact posterior rule improves on independent assignment in expected accuracy under the stated law. The empirical comparison does not separate it by two points from all approximations. The [mathematical article](paper/SIMODS.md) addresses a third question, preservation of a fixed decision under transport.

| Release | Record |
|---|---|
| [v0.5.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.5.0) | Prospective design and minimum effects |
| [v0.6.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.6.0) | [800 worlds](tangent_study/README.md). Four projection steps never changed the global curve-minimizer decision. |
| [v0.7.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.7.0) | [CIFAR-100-C screen](paired_study/README.md). Compact memory missed the accuracy and clean gates. |
| [v0.8.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.8.0) | [Complete verification workload](crossing/VERIFIED-FULL.md), including slower performance at the longest horizon |
| [v0.9.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.9.0) | Executable registration for channel assignments |
| [v0.10.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.10.0) | Focused mathematical manuscript in the SIAM review class |
| [v0.11.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.11.0) | [1,200 assignment worlds](segment_study/README.md), 35 controls and an expected-risk proof |
| [v0.12.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.12.0) | Executable registration for the external paired study |
| [v0.13.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.13.0) | [Revised SIAM draft](output/pdf/article.pdf) with prior results, hypotheses and grid sensitivity clarified |
| [v0.14.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.14.0) | [Paired study](paired_study/RESULTS.md) on 44,048 held-out images across two tasks |
| [v0.15.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.15.0) | [Installable CPU package](gdm_estimators/README.md) and tested examples |
| [v0.16.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.16.0) | Single offline audit of new evidence and released source digests |
| [v0.17.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.17.0) | [Standalone ML preprint](output/pdf/profile_recovery.pdf) and [draft mathematical journal correspondence](paper/COVER_LETTER.md) |
| [v0.18.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.18.0) | Pilot transfer durations and [instrument settings](physical_study/PILOT.md) |
| [v0.19.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.19.0) | [Preregistered duration experiment](physical_study/TIMING.md) |
| [v0.20.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.20.0) | [Preregistered optical and cabled radio replays](physical_study/RADIO.md) |
| [v0.21.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.21.0) | [Direct measurement results](physical_study/DURATION_RESULTS.md), all 20 recordings and post hoc inverse diagnostics |
| [v0.22.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.22.0) | [Radio replay results](physical_study/RADIO_RESULTS.md), 14 reports and complete retraining from archived scores |
| [v0.23.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.23.0) | [Scientific synthesis](physical_study/README.md), paired effects, evidence manifest and cross-study verification |
| [v0.24.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.24.0) | [Study design](adaptive_study/DESIGN.md) and multiple-event generator |
| [v0.25.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.25.0) | [Adaptive estimator](adaptive_study/METHOD.md), paired pilots and Python wheel |
| [v0.26.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.26.0) | [Executable comparison](adaptive_study/PROTOCOL.md) including a new Devanagari classifier and 20 controls |
| [v0.27.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.27.0) | [Ten new GPU duration recordings](adaptive_study/ACQUISITION.md) with 7,680 test frames |
| [v0.28.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.28.0) | [Decision archive](adaptive_study/DECISIONS.md) published before test scoring |
| [v0.29.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.29.0) | [All 41 conditions](adaptive_study/RESULTS.md), timing, paired uncertainty estimates and full replay |
| [v0.30.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.30.0) | [Post hoc vector comparison](adaptive_study/VECTORS.md) with the matched control across 23 conditions |
| [v0.31.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.31.0) | [Synthesis](adaptive_study/README.md), figure, evidence hashes and combined offline checks |
| [v0.32.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.32.0) | [Simulation design and generator](drift_study/DESIGN.md) for automatic change detection |
| [v0.33.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.33.0) | [First selector](drift_study/METHOD.md), diagnostic pilot and wheel |
| [v0.34.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.34.0) | [Registered experiment](drift_study/PROTOCOL.md) for simulated streams and two timing resolutions |
| [v0.35.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.35.0) | [First ten series](drift_study/ACQUISITION.md) with acquisition logs and copy counts |
| [v0.36.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.36.0) | [Frozen predictions](drift_study/DECISIONS.md) before the first label join |
| [v0.37.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.37.0) | [First results](drift_study/RESULTS.md), including false alarms at unchanged wiring |
| [v0.38.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.38.0) | [Second registration](drift_study/RETEST.md), structural criterion, paired comparison and wheel |
| [v0.39.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.39.0) | [Second ten series](drift_study/RETEST_ACQUISITION.md) at the same two resolutions |
| [v0.40.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.40.0) | [Both policies](drift_study/RETEST_DECISIONS.md) on identical inputs before scoring |
| [v0.41.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.41.0) | [Retest](drift_study/RETEST_RESULTS.md), CPU comparison and hindsight transmission bound |
| [v0.42.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.42.0) | [Synthesis](drift_study/README.md), figure and offline audit of 40 conditions |
| [v0.43.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.43.0) | Register the cost-aware recovery objective and [paired criteria](utility_study/DESIGN.md) |
| [v0.44.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.44.0) | Learn expected reductions in classification error, including the value of requesting probes |
| [v0.45.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.45.0) | Enforce the paid prefix in the [public API and wheel](utility_study/METHOD.md) |
| [v0.46.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.46.0) | Freeze four [source heads](utility_study/SOURCES.md) and the payload-first measurement protocol |
| [v0.47.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.47.0) | Release [ten new GPU series](utility_study/ACQUISITION.md) with a complete eight-probe log |
| [v0.48.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.48.0) | Freeze grouped training and [24 policies](utility_study/PROTOCOL.md) across five tariffs |
| [v0.49.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.49.0) | Publish [cross-fitted historical windows](utility_study/TRAINING.md) before the evaluation streams |
| [v0.50.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.50.0) | Publish [26 panels of held-out forecasts](utility_study/DECISIONS.md) before the label join |
| [v0.51.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.51.0) | Report [paired utility and accuracy, including failed comparisons](utility_study/RESULTS.md) |
| [v0.52.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.52.0) | Register [30,720 disjoint K49 images and three matched controls](utility_study/EXTENSION.md) |
| [v0.53.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.53.0) | Publish [all follow-up decisions](utility_study/extension_decisions/lock.json) before scoring |
| [v0.54.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.54.0) | Report [follow-up results and limits of budget choice](utility_study/EXTENSION_RESULTS.md) |
| [v0.55.0](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.55.0) | Release the [combined assessment, figure and offline auditor](utility_study/README.md) |

## Rechecking the evidence

Run `uv sync --frozen` followed by `uv run --frozen python -B -m tools.research_audit`. The [offline auditor](tools/research_audit.py) checks paired source files against the public registration and archived outputs against the result release. It verifies the classifiers' archived decisions and statistical arithmetic, compares channel assignment probabilities with exhaustive enumeration, reconstructs the synthetic inputs, and checks the numerical table in the paper. These checks reproduce recorded calculations. For the subsequent physical study run `uv run --frozen python -B -m physical_study.verify`. It distinguishes integrity of the archived evidence from success under the registered criteria. [Additional commands](physical_study/README.md) replay the observed inputs and refit the competitors. The [adaptive audit](adaptive_study/verify.py) runs with `uv run --frozen python -B -m adaptive_study.verify`. It checks the source and result hashes, predictions, selection, paired intervals, external label alignment, CPU timing summaries and plotted values. [Instructions](adaptive_study/README.md) cover independent replay from raw measurements. For the two [switching experiments](drift_study/README.md), run `uv run --frozen python -B -m drift_study.verify` for the offline audit or add `--recordings .research/drift --check-source` with both unpacked timing archives and original caches. For [cost-aware selection](utility_study/README.md), `uv run --frozen python -B -m utility_study.verify` rebuilds the learned selectors from logged histories and checks both evaluations. Add `--records .research/utility/meter --check-source` with the new recording and original data caches. Acquisition on new devices and mathematical peer review remain open.

## Limits on future claims

- For paid probes the current bottleneck is the small room for improvement once an entire payload window is visible. A new experiment should first establish on development data that similar payload statistics conceal different best actions and that a pilot can distinguish them. Estimate the maximum attainable gain at the device's actual charge, compare with a single threshold and ridge, then lock a new test with physical requests. The [hindsight bound](utility_study/headroom.py) applies to the recorded five action policies only.

- The next empirical question is whether a real target device exhibits repeatable, coupled score errors across days and devices. The first duration measurements found substantial departures from the one-profile model. A subsequent study should check repeatability on a pilot instrument, then use new devices and time periods, including retransmission or direct label transfer where available. At the window lengths studied, eight paid probes lost to fixed recovery even when the most accurate of three actions was chosen with hindsight. Establish a plausible communication budget before testing more selectors. Candidate settings include mandatory reference frames or longer intervals with stable responses. Evaluate end-to-end delay, the cost of buffering a full window and any change in subsequent channel behavior when probes are skipped.
- A further distributional baseline should model the joint law of clean class prototypes and errors. The switching experiments included a sparse inverse and a neural reconstructor. A prospective test of accuracy noninferiority at lower CPU cost needs an explicit margin, matched optimized implementations and new streams. Further exploratory comparisons on Food-101 and EMNIST cannot constitute new independent confirmation on these same images.
- For the assignment model, a device study must establish a reason for distinct responses across classes. The exact posterior has exponential calibration cost. Approximations and channel collisions matter in deployment.
- The mathematical article still needs human review, authorship, declarations and an editorial decision. The separate ML findings do not establish an accuracy benefit of iterating the Gaussian field.

## Original charter as of v0.5.0

The primary objective is better classification under explicit restrictions on available observations. A second objective is a focused mathematical article on decision invariance. Accuracy, reference agreement, feature distortion, coverage and inference cost are separate outcomes.

### Stage 1 · Define the evidence needed

- [Paired calibration](paired_study/design.json). Develop a compact estimator of local logit residuals for a frozen recognition system that encounters a changed measurement channel. Learn from paired measurements without their class labels. Compare with tuned regression, kernel and memory controls. CIFAR, Oxford-IIIT Pet and PAMAP2 are development data. External tests require a subsequent public executable specification.
- [Continuation from training cores](tangent_study/protocol.json). Test whether reliable local tangent directions support extrapolation from disjoint observed fragments. This separate experiment has no access to calibration pairs. Its predeclared synthetic roster includes complementary worlds and controls for the contribution of iteration.
- [Mathematical article](paper/article.tex). Revise the scope of the invariance result against recent work on non-oscillation. Extend the finite-precision comparison to the full evaluation roster, report unresolved inputs and setup costs, and test arithmetic edge cases. Keep the archived measurements reproducible.

This stage records the design before the new synthetic evaluation. It does not report new test results. Later releases will preserve unsuccessful comparisons and distinguish pilot findings from locked outcomes. A release is a research snapshot, not a journal decision.
