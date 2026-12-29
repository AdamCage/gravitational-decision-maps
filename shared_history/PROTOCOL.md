# One table, three votes. Local experiment specification

This is a local design lock before execution. It is editable by the investigator, has no external timestamp, and is not a public preregistration. The algorithm and the small synthetic examples motivated this comparison. DSADS and MHEALTH have already been examined in the placement study, including query labels. REALDISP is new to this receiver study. File integrity, subject coverage and eligibility were inspected before choosing the task. This is a new conditional question about **enrolled users**. No accuracy here can replace a previously reported result on unseen users.

## Scope and outcomes

Primary test on REALDISP with **ideal enrollment and self-placement evaluation** (shift). A strict win requires user-balanced OrbitVote accuracy strictly greater than B1 averaged equally over two folds. B1 maximizes over *all* common classifiers with any history-only choice of a single permutation, even granting the selector the true person and permutation. No tuning after scoring. Also report the direct comparison with the fitted hard rule and every alternative, whether positive or negative. Other methods or regimes cannot rescue the primary outcome.

Secondary tests are within-ideal recording (ideal), DSADS and MHEALTH. Compute B1 through BM and all method scores on every fold and average over directions. Above BK means no system in the specified one-read class with K tables can attain that accuracy on this finite law. The ceilings assume fixed coding and are not byte or operation lower bounds for arbitrary programs. Check whether each history histogram identifies the person and permutation on this support. Without this check the revealed-selector numbers are only upper bounds.

## Data

Two directions per dataset, first half of sorted people trains the fixed common two-bit-per-site PacketEncoder, other half are enrolled and evaluated, then swap. For the older datasets reuse the archived packet arrays of the previous study, including the 64 unlabeled calibration packets. Split its remaining random order at floor(n/2) for enrollment versus evaluation. The original source labels are indexed only for these disjoint blocks. Use all records in the fixed frames, no label filtering by receiver and no rejection of difficult people.

REALDISP uses the first ten eligible people in ID order with at least 129 usable windows in both recordings, IDs 1–5 and 8–12. Back, right lower arm, right calf, two-second windows. Train the encoder exclusively on ideal recordings of the other half. Within ideal, permute each user's rows by NumPy default_rng(945321+ID), take 64 for unlabeled history, first floor(remaining/2) for labeled enrollment, rest as test. For shift, enroll on all ideal rows, history is the first 64 after permuting self rows with seed 945421+ID, test on remaining self rows. This is offline cross-recording transfer, without asserting recording order or that all selected sensors changed placement.

Windows from one recording can be dependent. History rows are not available in chronological order. Each fold is its **own** finite probability law. Choose an enrolled person uniformly, one of that person's remaining queries uniformly, and an independent uniform permutation shared by the 64 history rows and that query. Exhaust all choices with integer hit counts. Do not treat permutations, rows, or folds as independent people. No claims of population significance, unseen-person generalization or autonomy in a streaming deployment.

## Methods

All ordinary methods receive the same labeled enrollment triples in canonical order, with group IDs, and the same anonymous inputs at prediction. They have no evaluation label, physical slot identity or test ID. No access to other queries. Lowest class on a plurality tie.

* vote uses the shared candidate table, three learned permutations per profile, and the support-gated Dirichlet-multinomial selector in estimator.py. All 56 multisets are considered per profile for each of the training hard optimum, the pooled table and each profile's table. The first optimum wins.
* hard uses the exact empirical training optimum for B1 and the identical selector. pooled uses the smoothed common table directly after estimating the assignment.
* personal uses a separate MAP table per profile, with two pseudo-observations from the pooled conditional law. mixture averages over the same profile/assignment hypotheses with the query predictive mass. Both use additional label tables. Neither belongs in general to B1.
* roster repeats the previous Hellinger estimator on the same enrollment records. forest uses 96 ExtraTrees on pseudo-histories and queries generated from enrollment, with all assignments. blind removes the history from roster.
* true_vote and true_personal grant the actual profile and assignment to the two fitted rules. Both are privileged diagnostics. BK are exact test-law optimizations, also diagnostic.

Use the frozen scripts for exact ties, data extraction and seeds. Lock code and inputs, materialize arrays, lock all prediction tables on all 64 possible query codes before scoring. Report discrepancies and failed criteria. Figures must keep analytical constructions and measured outcomes separate.
