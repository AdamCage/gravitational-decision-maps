# Research program after the first four releases

The primary objective is better classification under explicit restrictions on available observations. A second objective is a focused mathematical article on decision invariance. Accuracy, reference agreement, feature distortion, coverage and inference cost are separate outcomes.

## Stage 1 · Define the evidence needed

- [Paired calibration](paired_study/design.json). Develop a compact estimator of local logit residuals for a frozen recognition system that encounters a changed measurement channel. Learn from paired measurements without their class labels. Compare with tuned regression, kernel and memory controls. CIFAR, Oxford-IIIT Pet and PAMAP2 are development data. External tests require a subsequent public executable specification.
- [Continuation from training cores](tangent_study/protocol.json). Test whether reliable local tangent directions support extrapolation from disjoint observed fragments. This separate experiment has no access to calibration pairs. Its predeclared synthetic roster includes complementary worlds and controls for the contribution of iteration.
- [Mathematical article](paper/article.tex). Revise the scope of the invariance result against recent work on non-oscillation. Extend the finite-precision comparison to the full evaluation roster, report unresolved inputs and setup costs, and test arithmetic edge cases. Keep the archived measurements reproducible.

This stage records the design before the new synthetic evaluation. It does not report new test results. Later releases will preserve unsuccessful comparisons and distinguish pilot findings from locked outcomes. A release is a research snapshot, not a journal decision.
