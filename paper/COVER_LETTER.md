# Cover letter for SIMODS · draft for author review

Dear Editors,

Please consider *Finite Facet Tests and Verified Decision Changes in Gaussian Prototype Flows* for the SIAM Journal on Mathematics of Data Science.

A prototype-based representation can move while a classifier retains its decision. This raises a verification problem for a fixed decision rule. When can one rule out changes for every input, and when global preservation fails, which decisions can be verified without integrating the entire flow?

The manuscript gives a finite characterization for affine decisions under Gaussian prototype flows. A local argument at equilibrium connects preservation at one common horizon to invariance at all finite times. For algebraic input data, grouping the Gaussian restrictions on each facet reduces the test to exact algebraic identities. A four-site configuration shows why exceptional real bandwidths require separate treatment.

The manuscript also develops computable bounds for individual trajectories. Prior work established directed flux formulas for transitions of partitions. Here both certificates recover the leading switch probability, and an example attains a quadratic gap between their masses. In a comparison on 4,633 queries, a geometric prepass reduces total time at the two shorter horizons. At the longest horizon the prepass costs more than it saves. The paper reports unresolved queries and setup costs at every horizon.

**Related public material.** The [technical report *Decision invariance and boundary crossings in Gaussian prototype flows*](https://github.com/AdamCage/gravitational-decision-maps/blob/v0.13.0/output/pdf/manuscript.pdf) and earlier repository drafts share the invariance argument, examples and parts of the certificate analysis. The present article focuses on exact facet tests, the risk interpretation and the full comparison with validated integration. Its [source and review draft](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.13.0) and [computational records](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.8.0) are public. The technical report includes separate experiments on classification, restoration and inertia. Those applications are outside the central claim of this submission.

The manuscript discloses the use of OpenAI Codex for literature searches, mathematical development, code, experiments, figures and drafting.

Thank you for considering the manuscript.

---

**Editorial preparation, outside the letter.** This draft has no signatures or attestations. Before sending, the human authors should check the complete publication history, identify additional overlap and any conference versions, supply author and corresponding-author details, and review the [current SIMODS instructions](https://epubs.siam.org/journal/simods/instructions-for-authors) and [AI policy](https://epubs.siam.org/artificial-intelligence). Use the journal's required confirmation only after taking responsibility for the content. The [build checklist](SIMODS.md) covers the manuscript itself.

Suggested first-page note for the authors to adapt after verifying overlap

> An earlier public technical report, *Decision invariance and boundary crossings in Gaussian prototype flows*, contains related proofs and a smaller numerical study. The present version develops the exact algebraic criterion and reports the full comparison of verification procedures. The related report is available in the project repository.
