# Finite Facet Tests and Verified Decision Changes in Gaussian Prototype Flows

## Index of computational materials

This package reproduces the numerical example, the rational obstructions, and the decision table for nine fixed blocks of public features. It includes the encoded mathematical inputs and the original evaluation software. The manuscript's analytic proofs and its geometric TikZ drawing are in the separate article source.

Extract this archive into a new directory. Use CPython 3.13 and the included lock. With uv installed, run the following in the extracted directory.

~~~text
uv sync --frozen
uv run --frozen --offline python -B replay.py
uv run --frozen --offline python -B -m unittest discover -s tests -q
uv run --frozen --offline python -B replay.py --full
~~~

The first step may need package downloads. With the locked environment already available, plain Python 3.13 works for the last three steps. Neither check reads a dataset cache, a private repository, a GPU or a TeX installation. Do not pass -O, which suppresses assertions in the original scientific code.

- The short check validates SHA256SUMS.json, the original code fingerprints, source metadata, encoded arrays, exact witnesses, the earlier 725-row sampling rule, the raw decisions, recorded timing arithmetic, summary and LaTeX table. It also recomputes the reported sensitivity analysis by excluding Letter before summing the six remaining blocks within each repeat. The unit tests include arithmetic edge cases, recovery from failures and a small end-to-end example.
- The full check also reevaluates the switch-mass quadrature and the extra overlap refinement. It reruns all three certified procedures on 4,633 inputs at all three horizons, including the sampled DOP853 check. All recorded per-input decisions, initial winners, work counts and failure flags must match. Small floating-point changes in the quadrature diagnostics are compared with absolute tolerance 1e-10 and relative tolerance 1e-8. These are replay tolerances. The extra order-512 result must round to the reported magnitude.
- For a source-level refit add the following optional invocation. CACHE is a directory path of your choice. Missing Letter and HAR files will be downloaded from UCI. Iris comes with scikit-learn. The loader verifies all three source digests and the replay compares the exact encodings against the archived inputs. A library or platform change affecting any low bits should be investigated separately from solver differences.

~~~text
uv run --frozen python -B replay.py --refit CACHE
~~~

### Files and methods

| Files | Role |
|---|---|
| inputs.npz | Little-endian binary64 centers and standardized queries in row-major order. Keys end with _centers or _queries after the source and 1-based fold number. Variances are hexadecimal floats in the raw record. There are no target classes in this file. |
| crossing_results/verified_full_run.json | Original raw record with source URLs and fingerprints, software environment, protocol, nine blocks, all verdicts, numerical diagnostics, per-method wall and process times and CPU loads. |
| crossing_results/verified_full_summary.json and paper/verified_full_table.tex | Derived records and the exact tabular material typeset in the article. Sum the nine matched times in each repeat before taking the median. Setup and query medians need not sum to the median total. |
| paper/check_facet_witnesses.py and paper/facet_witnesses.json | Exact rational arithmetic on each encoded center array. The replay uses the same closest-facet function on the stored arrays. Five geometries account for nine blocks. |
| tools/switching_mass_validation.py and crossing_results/switching_mass_validation.json | Fixed two-dimensional example at five horizons with two quadrature orders and Runge–Kutta resolutions. The replay separately checks changing the order for the overlap integral alone from 256 to 512. The numerical estimates have no interval guarantee. |
| tools/flat_boundary_transfer.py, crossing/flow.py | Original hash-checked loaders, sampling design, training, score definitions and sampled trajectory diagnostics. |
| crossing/affine_certificate.py, crossing/affine_score_interval.py and crossing/affine_safe.py | Outward-rounded primitives, interval solver, geometric prepass and fallback. The arithmetic assumes IEEE binary64 with gradual underflow. Training, timings, quadrature and the numerical reference are outside those guarantees. |
| tools/verified_full_run.py and tools/verified_full_table.py | Original experiment, row-by-row comparisons, consistency checks, aggregation and table generation. |
| tools/affine_score_comparison.py, tools/flat_boundary_interval.py, crossing_results/affine_score_comparison.json | Shared scoring and fixture dependencies and the earlier capped comparison mentioned in the article. |
| tests/, replay.py, SHA256SUMS.json, pyproject.toml and uv.lock | Unit tests, package entry point, file checksums and locked dependencies. The original project metadata is retained for source integrity. |

Each procedure returns S for preservation of the initial strict decision throughout the interval, L for strict loss at its endpoint, or ? for an unresolved input. Numbering is local to each block. Global noninvariance at every positive variance does not imply a switch in any particular finite sample. No recognition accuracy claim follows from these counts.

### Data provenance and changes

All three source datasets are made available by UCI under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The encoded feature arrays in this package derive from those data and are shared under the same license. No endorsement is implied. The following preprocessing was performed with seed 211.

- R. Fisher (1936), [Iris](https://doi.org/10.24432/C56C76), UCI Machine Learning Repository. The scikit-learn 1.8.0 copy was deduplicated and partitioned into three stratified folds, retaining 149 rows.
- D. Slate (1991), [Letter Recognition](https://doi.org/10.24432/C5ZP40), UCI Machine Learning Repository. The first 16,000 rows were used for training. Exact training matches were removed from the last 4,000. The remaining 3,620 rows form three blocks.
- J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013), [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), UCI Machine Learning Repository. The official training subjects were retained. Three disjoint groups of held-out subjects contribute up to 16 windows per person and activity, totaling 864 windows. Windows can overlap.

Each block uses training-only standardization, one centroid per class and equal masses. The square root of the variance is 0.35 times the maximum center distance with a floor of 0.0001. Exact source file names, URLs and expected digests are recorded under sources in the full raw record. Original source archives are not required for the packaged offline checks.

### Fresh timing measurements

The recorded times are machine-specific. To obtain a separate set of times from the checked source data, choose a writable cache and new output paths. The original host used CPU 12. On supported systems use --cpu N to select an available logical processor. Leave the option out for an unpinned run.

~~~text
uv run --frozen python -B -m tools.verified_full_run --cache CACHE --repeats 3 --output fresh.json
uv run --frozen python -B -m tools.verified_full_table --check --compare-replay fresh.json
uv run --frozen python -B -m tools.verified_full_table --raw fresh.json --summary fresh-summary.json --table fresh-table.tex
~~~

The first command includes an untimed pass and cyclic timing order, with one computational thread and batches of at most 64. Each method pays once for preparation per block per horizon. The hybrid prepares both stages. The code excludes fitting, I/O, diagnostics and comparisons from the recorded procedure times. The comparison checks encodings and solver decisions independently of measurement times. Timing the full replay command itself would include many additional operations.
