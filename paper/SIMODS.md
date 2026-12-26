# Finite Facet Tests and Verified Decision Changes in Gaussian Prototype Flows

[Review PDF](../output/pdf/article.pdf) · [Main source](article.tex) · [Full computational study](../crossing/VERIFIED-FULL.md) · [Earlier technical report](../output/pdf/manuscript.pdf)

This is the focused mathematical article prepared for human review. The previous technical report retains the historical, narrower timing experiment, restoration studies and additional material. The two versions share proofs. The focused article treats the full 4,633-query workload as a descriptive expansion of previously examined data. The two documents should be identified as related versions in editorial correspondence.

## Rebuild and check

Run from the repository root with Python 3.13, uv and Tectonic. The first command checks the stored table against the raw measurements. The second refits the centers from checked data, reconstructs the witnesses with rational arithmetic and compares the center encodings with the local-certificate archive. The third builds a new PDF at the path shown above. Use `--output .research/article-check.pdf` for a scratch build.

~~~powershell
uv run --frozen python -m tools.verified_full_table --check
uv run --frozen python -B paper/check_facet_witnesses.py --check
python -B paper/build_article.py
~~~

[SIAM's current online-only class](https://epubs.siam.org/journal-authors) is `siamonline250211.cls`. The script downloads the unmodified class directly from SIAM, checks its SHA-256 and uses it in an isolated temporary directory. No class file is included in this repository. For a local copy, pass `--class-file PATH`. The first Tectonic run may also fetch TeX packages. With XeTeX, the source suppresses a PostScript-only link package and uses the class option `nohypdvips`. The paper does not change the class fonts, text block, line spacing or line numbering.

If the class is unavailable, the source has a portable 10-point version with a six-by-eight-inch text block. For that version, run `tectonic --outdir ../output/pdf article.tex` from `paper/` without the SIAM class in the search path. This replaces the output at the same path. Use the official class to assess the submission length.

## What the evidence establishes

- [The exact witnesses](facet_witnesses.json) give the lexicographically first closest pair in each model, its squared distance, twice the sum of the signed offsets in unnormalized units, and the indices of off-plane singleton projection groups. The latter suffice to rule out global preservation for every positive variance. The test never estimates a deployment switch probability from these geometric witnesses.
- [The short-time fixture](../crossing_results/switching_mass_validation.json) uses numerical quadrature. Its estimates are distinct from the rigorous row-level bounds on the public data. Recompute it with `uv run --frozen python -m tools.switching_mass_validation --output .research/switch-mass-check.json`.
- [The full benchmark](../crossing_results/verified_full_run.json) retains row-level verdicts, setup, timing samples, code hashes and numerical diagnostics. [The summary](../crossing_results/verified_full_summary.json) records exact totals and linear amortization projections. [The generated table](verified_full_table.tex) is read directly by LaTeX.
- The example in Figure 1 uses the exact site coordinates and a TikZ evaluation of the upper-pair balance. The proof gives the exact root. A plotted zero or an approximate numerical cancellation does not certify reflection symmetry.

### Sensitivity of the overlap quadrature

The archived comparison doubles both the tangential and overlap quadrature orders from 128 to 256. To isolate the additional order-512 overlap check reported in the article, run the following from the repository root. The other integrals stay fixed. Each cell's overlap enters the union mass with a minus sign. The result is a sensitivity estimate for the lower and upper masses.

~~~powershell
@'
import numpy as np
from tools.switching_mass_validation import overlap_masses

for t in (0.08, 0.005):
    change = sum(np.subtract(overlap_masses(j, t, 256), overlap_masses(j, t, 512))
                 for j in range(3))
    print(t, change)
'@ | uv run --frozen python -B -
~~~

## Editorial material

The [draft cover letter](COVER_LETTER.md) describes the related technical report and the contribution relative to earlier work. Its signature and attestations are reserved for the human authors. The separate [score-recovery preprint](../output/pdf/profile_recovery.pdf) studies a simulated measurement channel and uses different algorithms and experiments. It is not part of this mathematical article. Rebuild that preprint from `paper/` with `tectonic --outdir ../output/pdf profile_recovery.tex`.

## Before journal submission

1. Confirm authors, affiliations, contact details, acknowledgments, funding and conflicts with the human contributors. Supply the author list and running author header in the LaTeX source.
2. Review every claim, source and computation. In particular, check the algebraic grouping argument and the conditional consequence of the two December 2026 preprints. The article gives its own proof for affine boundaries.
3. Review the disclosure under the [SIAM AI policy](https://epubs.siam.org/artificial-intelligence). The human authors must explicitly accept responsibility and add the required confirmation themselves. The draft does not attest on their behalf.
4. Check the [SIMODS instructions](https://epubs.siam.org/journal/simods/instructions-for-authors) again, including length after authors and funding are entered, overlapping reports, cover letter, supplementary files and permissions. The article links to [v0.10.0](https://github.com/AdamCage/gravitational-decision-maps/tree/v0.10.0) for the numerical evidence. Check the linked artifacts against any archival deposit before submission.
5. The public comparison addresses verified decision changes. A different paper would be needed for a claim of improved classification under a new target law. Neither a favorable timing sample nor a low rate of decision changes establishes that claim.
