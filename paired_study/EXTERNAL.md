# Executable external protocol · score interface

**Frozen before extracting or scoring either external source.** This is the second lock required by the [development charter](design.json). The primary question is whether paired learning can repair recurring, localized **post-standardization** errors under a one-MiB parameter budget. Target performance is top-1 against true labels on unseen items. A positive result would concern the specified artificial channel on real recognition scores. Its prevalence in field hardware is unknown. The [initial image-corruption screen](README.md) was unsuccessful. No claim for upstream image corruption, arbitrary sensor drift or iterative transport follows from this new experiment.

## Why this restriction

The sending system supplies centered, per-example RMS-normalized logits. Standardization preserves rankings. A measurement fault then adds a scaled copy of one unknown, repeatedly occurring response profile. Examples for a physical validation study might include shifts in a shared analog readout with cross-talk. The present generator is a controlled intervention, without a measured device. A paired calibration phase supplies both the transmitted and the received scores, without class labels. At prediction the receiver sees only the received scores. The transmitter does not supply a fault flag, affected index, direction, amplitude, norm correction or other side information. Clean and received vectors may not be recentered independently after the fault.

For each learned response normalized to sum one, subtract the measured sum times the response. Select the reconstruction closest in squared norm to the known number of classes. Leave rows whose absolute sum is at most 0.1 unchanged. Fit the dictionary by grouping paired errors at their unique largest absolute component, ignoring peaks at most 0.25, estimating the response by regression on that peak and dropping components below 2.5% of its magnitude. Omit near-zero-sum profiles as in [the estimator](profiles.py). No hyperparameter search for this candidate on external data. The [mathematical note](THEORY.md) explains the generic identifiability claim, an explicit finite risk separation and failure cases. Application of two known constraints to an estimated error dictionary is the candidate contribution. Priority is open.

### Development information used

The hypothesis changed after v0.7.0. In an exploratory CIFAR-100 pilot, a frozen multinomial head and this channel yielded little margin against a covariance-based detector. On DINOv2-S and CLIP B/16, respectively, the profile rule scored 87.08% and 82.62%, and an individually inspected covariance configuration reached 86.20% and 82.28%. With a regularized least-squares head the profile rule scored 83.06% and 77.02%, and the best validation family scored 78.58% and 75.72%. The change of head, nuisance model and strength range are deliberate development choices. The prospective claim is restricted to that ridge head. The normalized scores of a different head can contain exploitable correlations even for controls that ignore the second constraint. CIFAR is excluded from all confirmatory results.

## Data

1. [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/), official train and test splits, 101 classes. SHA-256 of food-101.tar.gz is `d97d15e438b7f4498f96086a4f7e2fa42a32f2712e87d3295441b2b6314053a4`. Use the complete split with frozen DINOv2-S CLS vectors. [Extraction and exact weights](EXTRACTION.md). Possible overlap with pretraining images cannot be ruled out.
2. [EMNIST Balanced](https://www.nist.gov/itl/products-and-services/emnist-dataset), official 112,800 and 18,800 images, 47 classes. The name `letters` in the code denotes this balanced alphanumeric subset. Use a fixed 441-dimensional gradient and intensity descriptor in the stored orientation, with no pretrained network. [Reader and descriptor](letters.py). Only the header, ZIP directory and bytes for this subset are needed from the NIST archive. The two ranges are pinned by SHA-256, with per-member CRC and gzip checks.

The second source was chosen before fitting for a different recognition task, larger evaluation set than FGVC Aircraft, and independence from the embedding model. Neither FGVC Aircraft nor smallNORB is used in this experiment. Exact byte duplicates within each corpus are removed by keeping the first occurrence in training followed by test order. Similar views or shared handwriting style may remain. Intervals describe sampled images conditional on the fitted systems. No writer-level or unseen-domain generalization claim.

## Fixed computation

- [Driver](external.py). Permute the deduplicated training IDs with NumPy default_rng(220399). Reserve five disjoint consecutive blocks of 1,280 rows. Fit a single affine least-squares head to one-hot labels on all remaining training rows, with feature standardization, free intercept and 0.01 penalty on the mean squared objective. No labels from the five blocks enter this step. Within each block the first 1,024 pairs are used for estimation and the last 256 for validation.
- [Channel](channels.py). Replicate seeds are 398111, 398137, 398171, 398191, 398213. Independently for each output, wire a weaker response to a uniformly chosen different output with magnitude uniform on [0.1, 0.45]. Give each affected image one uniformly selected peak, a fair sign, and an independent uniform amplitude on [1, 9] in standardized units. Use the same wiring at calibration and evaluation with fresh event draws. Round the received vector to IEEE float16, widen to float64 before prediction. The calibration and test RNG offsets are 1000 and 2000. All methods use identical inputs. The primary condition is the affected subset, with a fault on every trial. This is a stress distribution, not an estimate of field incidence.
- Prespecified secondary tests preserve the trained correction. Clean float16 transport, additional rounding to multiples of 1/8 before transport, two independent faults, a new wiring using seed offset 4000, and additive white noise with standard deviation 0.5. Report raw, selected competitor and candidate for each, without selecting a new competitor on these tests.
- [Controls](controls.py). Identity, mean offset, direct and residual ridge, hard-label distillation, residual MLP, exact Gaussian kernel ridge, 128/512-landmark Nyström ridge, full attention, a single-coordinate two-moment decoder, a matched Gaussian detector using the same learned profiles and observed sum, clipping, independent Cauchy likelihood on the same inverse candidates, and two-way mixtures. Parameter grids and order are literal in the code. A solver reaching an iteration or evaluation cap is retained and flagged. Exact kernel methods are always reported, even when ineligible under the budget.
- Inside families and across competitors, maximize validation agreements with the clean teacher. Break ties by smaller stored parameter payload and then insertion order. Exclude the candidate and arrays exceeding 1,048,576 bytes from the competitor selection. Mixtures use the independently selected family members and have no access to the candidate. Charge both components. The score interface excludes the fixed source head, raw example buffers, allocator overhead, JIT code and runtime. Compare parameter storage and report the specialized representation separately. Report training times by family.
- [Timing](runtime.py). Run with single-thread BLAS, a fixed logical CPU, float64 input, and separately warmed methods. Include top-1 in latency. For each of 1, 32 and 512 rows, draw batches with replacement from received vectors. Use 20 warm-ups, then 101 randomly interleaved calls for each method at each size and replicate. Compilation is outside the measurement. Check top-1 parity over the entire primary test set. Specialized sparse kernels apply to the candidate, single-coordinate and Cauchy controls, including these components inside mixtures. The other methods use vectorized NumPy/SciPy. Archive all recorded times. For each batch size use the median across five ratios of replicate p95 times. The wall-clock comparison is machine-specific.

## Decision and uncertainty

Require **both sources** to pass every condition below. A failure is retained, including a failure solely on latency. No new post-test selection, timing retry for a better value or pooling across sources.

1. Mean paired top-1 gain at least 1 pp over the per-replicate selected budget-feasible competitor. Strictly positive lower endpoint of a paired 95% percentile interval. Retain all other contrasts as descriptive.
2. Mean clean top-1 loss at most 0.3 pp versus the uncorrected clean transmitted scores. Check the budget on the stored and compiled candidate arrays.
3. Every batch size has median p95 ratio at most 1.25.

Combine the five correctness differences **within image first** and resample images within each true class at fixed class counts. Use 10,000 multinomial resamples of the integer differences from −5 to 5 with default_rng(711111), including ties. The mean is image-weighted. This does not pretend five independent copies of each image exist. Report per-replicate deltas separately. The composite claim is the intersection of two prespecified successes. The interval quantifies image variation conditional on these calibrations and this measurement simulation. The protocol is a public GitHub time stamp, not a third-party registry.

## Reproduction from the repository root

Use [the environment lock](../uv.lock), Python 3.13, the separate extraction dependencies in the linked guide, and Numba 0.63.1 with llvmlite 0.46.0 for inference timing. Run each source once in a new destination. The CPU argument can be changed to an available logical processor for independent replication. Different hardware may change timing and the cached numerical embeddings.

```powershell
uv sync --frozen
uv pip install --target .research/paired/jit --python .venv/Scripts/python.exe numba==0.63.1 numpy==2.3.2 llvmlite==0.46.0
$dir = ".research/paired/input"
New-Item -ItemType Directory -Force $dir
curl.exe -fsSL https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz -o "$dir/food-101.tar.gz"
$url = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
curl.exe -fsSL --range 0-33027999 $url -o "$dir/nist_prefix.bin"
curl.exe -fsSL --range 561688210-561753745 $url -o "$dir/nist_tail.bin"
.research/q1/venv/Scripts/python.exe -m paired_study.extract --source food --sha256 d97d15e438b7f4498f96086a4f7e2fa42a32f2712e87d3295441b2b6314053a4
.venv/Scripts/python.exe -m paired_study.letters
$env:PYTHONPATH = (Resolve-Path .research/paired/jit).Path
$env:OPENBLAS_NUM_THREADS = 1
$env:OMP_NUM_THREADS = 1
.venv/Scripts/python.exe -m paired_study.external --source letters --output .research/paired/replay --cpu 12
.venv/Scripts/python.exe -m paired_study.external --source food --output .research/paired/replay --cpu 12
.venv/Scripts/python.exe -m paired_study.verify_external .research/paired/replay/food.json .research/paired/replay/letters.json
```

Publish the reports, all primary and stress decisions, validation decisions and teacher labels, split indices and test hashes. Keep raw images, feature caches, checkpoints and unrelated files local. The audit reconstructs model selection from retained validation decisions and metrics from test decisions. Reproducing model fitting requires the inputs above.
