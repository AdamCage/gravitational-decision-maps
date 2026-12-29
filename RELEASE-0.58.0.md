# Version 0.58.0

[Release downloads](https://github.com/AdamCage/gravitational-decision-maps/releases/tag/v0.58.0) · [SHA-256 checksums](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/SHA256SUMS)

The central comparison holds access to the unlabeled history fixed. OrbitVote and OrbitMedoid learn three ways to read one label table. They select those operations before seeing the query. A competing rule can choose a table and a permutation from the same history but may read only once.

On the [specified five-profile law](shared_history/CERTIFICATE.md), with 5% independent label noise, 384 labeled packets per profile and 128 history rows, OrbitMedoid reaches **94.9601%** accuracy with training probability at least **99.6979%**. The exact four-table one-read optimum is **93.2525%**. The selector stores profiles and distances. The theorem does not compare the total memory or latency of arbitrary algorithms.

The [REALDISP transfer test](shared_history/RESULTS.md) failed its primary criterion. OrbitVote matched the fitted single-read control at **44.35%**, below the single-table optimum of **51.26%**. OrbitMedoid was developed after that evaluation. It reproduced the same predictions on the recorded inputs.

## Install and run

Use CPython 3.13 in a separate environment. The wheel contains the estimators, including the earlier gap and sensor methods. Datasets and fitted profiles are distributed separately. Install the wheel from a checkout of this tag with

~~~text
python -m pip install output/wheels/gdm_estimators-0.58.0-py3-none-any.whl
~~~

For an example starting from the release wheel and the [shared-history archive](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/GDM-shared-history.zip), run the code from outside the source checkout. Set the path below to the extracted packet file.

~~~python
import numpy as np
from gdm_estimators.orbit.medoid import OrbitMedoidClassifier
from gdm_estimators.orbit.estimator import OrbitVoteClassifier

with np.load("shared_history/results/shift_0.npz", allow_pickle=False) as data:
    order = [2, 0, 1]
    history = data["h"][0][:, order]
    query = data["q"][:5, order]
    for estimator in (OrbitVoteClassifier, OrbitMedoidClassifier):
        model = estimator().fit(data["x"], data["y"], subjects=data["groups"])
        print(model.predict(query, history=history))
~~~

The example uses a fixed unknown slot assignment and a separate history for the same enrolled person as the queries. The input columns are two-bit symbols. Both models return the original labels.

## Reproduce the results

From the repository root, use the locked project environment to run the evidence checks.

~~~text
uv sync --frozen
uv run --frozen python -B -m tools.orbit_wheel --check --smoke
uv run --frozen python -B -m shared_history.certificate
uv run --frozen python -B -m shared_history.check_medoid
uv run --frozen python -B -m shared_history.audit
uv run --frozen python -B -m shared_history.study replay
~~~

The wheel smoke test uses uv offline with a temporary installation. The study commands use the source modules. Source measurements, eligibility rules and attribution are documented per study.

| Study | Evidence and scope | Downloads |
|---|---|---|
| [Same-history classification](shared_history/README.md) | [Theory](shared_history/THEORY.md), [REALDISP provenance](shared_history/REALDISP.md) | [Note](output/pdf/orbit-vote.pdf) · [Replay](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/GDM-shared-history.zip) |
| [Three anonymous sensors](placement_study/README.md) | [DSADS](placement_study/DSADS.md), [MHEALTH](placement_study/MHEALTH.md) and the [single-packet comparison](placement_study/RESULTS.md) | [Note](output/pdf/anonymous-sensors.pdf) · [Replay](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/GDM-three-sensors.zip) |
| [Window-based correction](regime_study/README.md) | [Sources](regime_study/SOURCES.md), [theoretical guarantee](regime_study/GAP_THEOREM.md) and [pilot results](regime_study/RESULTS.md) | [Note](output/pdf/interval-gap.pdf) · [Replay](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/GDM-window-study.zip) |
| [Gaussian prototype flows](paper/SIMODS.md) | [Scientific manuscript](output/pdf/article.pdf) and [rebuild instructions](paper/submission/README.md) | [LaTeX](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/simods-latex.zip) · [Supplement](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/simods-replication.zip) · [Index](https://github.com/AdamCage/gravitational-decision-maps/releases/download/v0.58.0/SMindex.html) |

The public manuscript is a research draft. The publication of this release is independent of journal submission. Keep the HTML index and numerical supplement in the same directory with their original file names.
