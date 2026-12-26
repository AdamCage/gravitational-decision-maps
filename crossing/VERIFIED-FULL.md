# Verified Gaussian flow decisions on the complete transfer roster

This experiment asks when a cheap whole-path stability or terminal-loss certificate saves work compared with validated integration. Its target is the initial nearest-centroid label under a specified Gaussian flow. A strict loss can be a correction or a new classification error. Label accuracy is outside this comparison.

[Solver](affine_safe.py) · [Benchmark](../tools/verified_full_run.py) · [Read-only verifier and table generator](../tools/verified_full_table.py) · [Raw measurements](../crossing_results/verified_full_run.json) · [Summary](../crossing_results/verified_full_summary.json) · [Paper table](../paper/verified_full_table.tex)

## Reproduction

Run in the repository root with Python 3.13 and the locked dependencies. The archive check verifies source digests, row totals, agreement between stages, timing arithmetic, the derived summary and the article table. It needs no dataset download.

~~~powershell
uv sync --frozen
uv run --frozen python -m unittest discover -s tests -p test_affine_safe.py -v
uv run --frozen python -m unittest discover -s tests -p test_verified_full_table.py -v
uv run --frozen python -m tools.verified_full_table --check
~~~

To refit the centroids, recompute every certificate and compare the per-row verdicts with the archive, run the following commands. Downloads use the original UCI URLs and SHA-256 checks in [the data driver](../tools/flat_boundary_transfer.py). Already verified inputs are reused from `.research/flat-boundary-data/`. The zero-repeat run still executes all three methods and the DOP853 diagnostics.

~~~powershell
uv run --frozen python -m tools.verified_full_run --repeats 0 --output .research/verified-decisions.json
uv run --frozen python -m tools.verified_full_table --check --compare-replay .research/verified-decisions.json
~~~

For a new timing sample, choose an available logical processor or omit `--cpu`. The released run used CPU 12. The second command writes the regenerated files to scratch paths. With the default paths it regenerates the article table from the archived run.

~~~powershell
uv run --frozen python -m tools.verified_full_run --cpu 12 --repeats 3 --output .research/verified-rerun.json
uv run --frozen python -m tools.verified_full_table --raw .research/verified-rerun.json --summary .research/verified-summary.json --table .research/verified-table.tex
uv run --frozen python -m tools.verified_full_table --check --compare-replay .research/verified-rerun.json
~~~

The replay compares data and model encodings, starting labels, row-wise decisions, solver work and failure flags. It excludes machine-specific timings, load and numerical diagnostics from the equality check. Cross-platform differences in fitted binary64 inputs must be investigated before comparing certificates. The raw record hashes the centers and queries as little-endian binary64 arrays in row-major order. It retains the bandwidth as a hexadecimal float. A fold-local row number indexes the original deterministic evaluation order.

## Population and methods

This is a descriptive expansion of a previously examined benchmark. No new population-level inference or independent holdout is implied. One equally weighted prototype per class is fitted on training-standardized features. For maximum center distance $D$, the code uses $\beta=(0.35D)^2$ except for the pre-existing lower bandwidth safeguard. Seed 211, folds and sampling procedures are held fixed. No cap of 96 queries per fold is applied here.

| Source | Queries | What the three blocks represent |
|---|---:|---|
| [Iris](https://doi.org/10.24432/C56C76) | 149 | Stratified folds after exact feature deduplication |
| [Letter Recognition](https://doi.org/10.24432/C5ZP40) | 3,620 | Disjoint test blocks after excluding exact matches to the first 16,000 training rows |
| [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K) | 864 | Official subject split with at most 16 windows per held-out subject and activity. Windows may overlap |

All methods process the same batches of at most 64 rows. Method `facet` first checks the worst-offset global slab, and tests local projected drift for remaining strict starts. Method `interval` integrates outward-rounded prototype-score contrasts, with 1, 4, 16 and 64 dyadic steps attempted on successively undecided rows. Method `facet_then_interval` builds both solvers and integrates only the remaining rows of each original batch. It does not merge residual rows across batch boundaries. This makes the fallback sensitive to small residual batches. All three methods check the same two properties. Code `S` denotes preservation of the strict starting winner throughout $[0,T]$. Code `L` denotes strict loss of that winner by time $T$, without identifying the replacement or asserting a unique endpoint winner. Code `?` includes an unverified initial winner, failure of a sufficient condition and any unrecovered arithmetic exception. Solver steps count row-steps returned by successful interval evaluations. Failed retries consume wall time even if they yield no step count.

Each method has a full untimed validation pass and three timed repeats in cyclic order for every block and horizon. The run aborts on a disagreement with its own validation pass, a conflict of certified results, a discrepancy between the hybrid and the union, or a contradiction with the reference diagnostics. DOP853 samples 12 points in each of the successive time increments with `rtol=2e-10`, `atol=3e-12` and maximum step 0.125. Absence of a sampled contradiction cannot prove a whole-path assertion.

## Certificate arithmetic and safeguards

The historical [binary64 primitive operations](affine_certificate.py) and [interval solver](affine_score_interval.py) remain unchanged. The new implementation uses the same outward rounding, conservative exponential enclosure and interpretation of fitted inputs as exact real values of their binary64 encodings. IEEE arithmetic with gradual underflow is assumed. The implementation does not certify training, reported times, the statistical model or a floating-point deployment of the full classifier.

Write $m>0$ for the starting score margin against a rival, $d_i$ for site offsets in the same units on the bisector, and $w_i$ for the unnormalized positive posterior weights on the projected tube. The two tied sites have equal mass and opposite offsets, so their combined drift is zero. Let $a=e^{-T}$, $b=1-a$ and $\psi=T e^{-UT/2}$, where $U$ bounds the positive normal growth rate. The new checks enclose the signs of

$$
\sum_i w_i(am+bd_i)>0,\qquad
\sum_i w_i(m+\psi d_i)<0.
$$

The first condition must hold for every rival for a local stability verdict. The second needs one witness for strict terminal loss. Multiplication by $b$ or $\psi$ preserves the exact sign for positive finite $T$. When their computed lower endpoints include zero, no division by those endpoints is attempted. Intersecting the enclosure of $b$ with $[0,\min(1,T)]$ uses $1-e^{-T}\le T$. Rows already resolved by a stability certificate incur no switch test.

For sites $\{-1,+1\}$ and query $0.1$, both $(\beta,T)=(0.001,0.15)$ and $(1,10^{-15})$ now return a strict stable verdict. A tie at zero remains unresolved. Recoverable arithmetic errors trigger recursive bisection of the query batch so that an overflow on one row does not discard other proofs. Failed preprocessing marks all attempted rows of that stage. The hybrid still attempts the interval solver on the unresolved subset. Per-stage failure indices are recorded separately from final abstentions. Incompatible validated enclosures and logical contradictions remain fatal. Invalid user input raises an input error.

The prepass reduces extrema one block of at most eight leading sites at a time. This limits the largest projection workspace to $O(8K^3)$ entries instead of retaining the entire $K^4$ array for $K$ sites. Arithmetic remains quartic. Persistent three-index tensors and $O(BK^2)$ query arrays for batch size $B$ remain relevant. No large-$K$ performance claim is made.

## Timing interpretation

The pooled statistic is the median over repeats of the sum of the nine matched block times. The recorded setup starts from already fitted centroids. It is charged once **per block per horizon**, including repeated training geometries in Letter and HAR. Query time includes the classification calls and all fallbacks. Total time is measured from the beginning of setup to the end of the last batch. Separate setup and query medians need not sum to the median total. Fitting, input loading, numerical diagnostics, output validation and serialization are excluded. Process time is recorded over setup plus queries. On Windows the process clock can have coarse resolution for very short calls.

For measured setup $S$ and cost per complete repeated pass $c$, the hybrid saves time under the fixed-cost model exactly when $n(c_I-c_H)>S_H-S_I$. The summary evaluates this strict inequality for positive integers, for both signs of the cost difference and the zero case. It also reports an equivalent row threshold under a linear cost assumption. That translation is a projection. Changing batch occupancy, source proportions or level of parallelism requires fresh measurements.

The benchmark uses a single computational thread and processor affinity. Other jobs can affect cache, power and memory bandwidth even on different cores. Per-core process-inclusive load snapshots accompany the raw timings. In the summary, each snapshot is weighted by the measured wall time of its call. Rotating the order reduces systematic order effects but does not remove contention or thermal drift. Three repetitions characterize this particular host and workload. They are insufficient to estimate a deployment service-level objective or establish an architecture-independent speedup.

## Archived results

The full run on 26 December 2026 used Windows 11, Python 3.13.1 and logical CPU 12. The two OpenBLAS pools and the OpenMP pool each reported one thread. All starts were strict. No arithmetic failures occurred in either stage, no methods conflicted, and no verdict contradicted the sampled reference. The three horizons use the same 4,633 rows.

| Horizon | Facet resolved | Interval resolved | Hybrid stable | Hybrid terminal loss | Hybrid unresolved |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 4,543 | 4,607 | 4,406 | 216 | 11 |
| 0.50 | 3,615 | 4,543 | 3,789 | 771 | 73 |
| 1.25 | 922 | 4,378 | 2,036 | 2,345 | 252 |

The hybrid verifies 15, 17 and 3 additional stable paths compared with interval integration. The unresolved counts by source (Iris, Letter, HAR) are (0, 11, 0), (0, 68, 5) and (1, 212, 39). At 0.50 and 1.25 the sampled path left its starting cell in one more case than the number of sampled endpoint losses. These are different events.

| Horizon | Interval row-steps | Hybrid row-steps | Interval / hybrid query time | Interval / hybrid total time | Interval total, s | Hybrid total, s |
|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | 29,741 | 3,022 | 2.250 | 2.194 | 12.254 | 5.586 |
| 0.50 | 95,381 | 38,014 | 1.332 | 1.322 | 24.331 | 18.403 |
| 1.25 | 218,349 | 194,475 | 0.924 | 0.921 | 41.779 | 45.353 |

With the empirical median costs one complete pass amortizes the hybrid setup at 0.15 and 0.50. At 1.25 both the preparation and query medians favor interval integration. Repetition cannot recover this cost within the model. At that horizon the hybrid saves row-steps yet costs 8.55% more wall time including setup. Its three total times ranged from 41.669 to 45.466 seconds, compared with 40.850 to 42.835 seconds for integration. The corresponding time-weighted CPU 13 load differed between methods (14.33% hybrid, 3.66% interval). Across horizons the aggregate process-to-wall ratios of these two methods ranged from 0.982 to 0.990. The host was shared and the longer-horizon timing contrast should be remeasured under controlled load before assigning it to the algorithm alone.
