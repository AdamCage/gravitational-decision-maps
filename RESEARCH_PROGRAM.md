# Research program and evidence

## What the tests established

The most useful empirical result is [paired recovery of standardized scores](paired_study/RESULTS.md). A single recurring measurement profile with nonzero sum can be estimated from calibration pairs. Two invariants constrain which inverse is admissible at prediction. This is a separate branch from the historical attractor dynamics. The measured gain concerns simulated errors on the scores of actual classifiers. Two errors, new wiring and white noise show different weaknesses.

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

## Rechecking the evidence

Run `uv sync --frozen` followed by `uv run --frozen python -B -m tools.research_audit`. The [offline auditor](tools/research_audit.py) checks paired source files against the public registration and archived outputs against the result release. It verifies the classifiers' archived decisions and statistical arithmetic, compares channel assignment probabilities with exhaustive enumeration, reconstructs the synthetic inputs, and checks the numerical table in the paper. These checks reproduce recorded calculations. For the subsequent physical study run `uv run --frozen python -B -m physical_study.verify`. It distinguishes integrity of the archived evidence from success under the registered criteria. [Additional commands](physical_study/README.md) replay the observed inputs and refit the competitors. Independent acquisition on new devices and mathematical peer review remain open.

## Limits on future claims

- The next empirical question is whether a real target device exhibits repeatable, coupled score errors across days and devices. The first duration measurements found substantial departures from the one-profile model. A subsequent study should check repeatability on a pilot instrument, then use new devices and time periods, including retransmission or direct label transfer where available. White-noise and multi-event failures make an independent test of fault detection important.
- A stronger distributional baseline could couple clean class prototypes to the amplitude distribution instead of using independent Cauchy coordinates. Further exploratory comparisons on Food-101 and EMNIST cannot constitute new independent confirmation on these same images.
- For the assignment model, a device study must establish a reason for distinct responses across classes. The exact posterior has exponential calibration cost. Approximations and channel collisions matter in deployment.
- The mathematical article still needs human review, authorship, declarations and an editorial decision. The separate ML findings do not establish an accuracy benefit of iterating the Gaussian field.

## Original charter as of v0.5.0

The primary objective is better classification under explicit restrictions on available observations. A second objective is a focused mathematical article on decision invariance. Accuracy, reference agreement, feature distortion, coverage and inference cost are separate outcomes.

### Stage 1 · Define the evidence needed

- [Paired calibration](paired_study/design.json). Develop a compact estimator of local logit residuals for a frozen recognition system that encounters a changed measurement channel. Learn from paired measurements without their class labels. Compare with tuned regression, kernel and memory controls. CIFAR, Oxford-IIIT Pet and PAMAP2 are development data. External tests require a subsequent public executable specification.
- [Continuation from training cores](tangent_study/protocol.json). Test whether reliable local tangent directions support extrapolation from disjoint observed fragments. This separate experiment has no access to calibration pairs. Its predeclared synthetic roster includes complementary worlds and controls for the contribution of iteration.
- [Mathematical article](paper/article.tex). Revise the scope of the invariance result against recent work on non-oscillation. Extend the finite-precision comparison to the full evaluation roster, report unresolved inputs and setup costs, and test arithmetic edge cases. Keep the archived measurements reproducible.

This stage records the design before the new synthetic evaluation. It does not report new test results. Later releases will preserve unsuccessful comparisons and distinguish pilot findings from locked outcomes. A release is a research snapshot, not a journal decision.
