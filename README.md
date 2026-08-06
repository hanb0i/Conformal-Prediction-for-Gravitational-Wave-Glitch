# Conformal Prediction for Gravitational-Wave Glitch Classification

Code for evaluating conformal prediction on the [Gravity Spy][gs] glitch
classifier under **distribution shift** — calibrating on one LIGO detector and
predicting on the other, or calibrating on one observing run and predicting on
the next.

Conformal prediction turns a classifier's scores into a prediction *set* with a
finite-sample coverage guarantee. That guarantee holds under exchangeability
between calibration and test data. Pooling detectors and observing runs and then
splitting at random satisfies exchangeability by construction; deploying a
calibrated model on a different detector does not. This repository measures what
happens in the second case, and what it costs to fix.

The **Mondrian** (label-conditional) variant is the object of study: it forms one
threshold per class from the calibration points whose *true* label is that class,
so the guarantee holds within each class rather than only on average.

## What is here

This repository contains the **analysis code only**. Numeric results, figures and
working notes are generated locally and are not tracked — run the pipeline to
reproduce them.

| script | what it does |
|---|---|
| `fetch_data.py` | Downloads the Zenodo releases and verifies every file against the MD5 recorded in the Zenodo API |
| `build_dataset.py` | Joins the releases into one analysis table; counts and reports every dropped row |
| `cp_shift.py` | Mondrian conformal prediction across detector and observing-run splits, with bootstrap intervals |
| `transfer_curve.py` | Sweeps the number of target-domain calibration labels under two strategies: augmenting the source set, or replacing it |
| `weighted_cp.py` | Weighted conformal prediction for covariate shift, with the density ratio estimated from class scores and/or physical trigger metadata |
| `selection.py` | Asks whether annotation *selection* — which glitches volunteers labelled — confounds the comparison, via a filter-strength sweep and inverse-propensity reweighting |
| `label_model.py` | A Dawid–Skene label model over the raw volunteer votes, with per-annotator confusion matrices and workflow-conditioned label menus |
| `diagnostics.py` | Whether the size of a coverage change can be anticipated without target-domain labels |
| `run_all.sh` | The full pipeline, 15 stages, in order |

`cp_shift_original.py` is kept unmodified for diffing against the current
implementation.

## Data

Three public Zenodo releases, fetched and checksum-verified by `fetch_data.py`:

| record | contents |
|---|---|
| [`5649212`](https://doi.org/10.5281/zenodo.5649212) | Gravity Spy machine-learning classifications: per-glitch class scores and physical trigger metadata |
| [`5911227`](https://doi.org/10.5281/zenodo.5911227) | Retired volunteer classifications (combined label) |
| [`13904422`](https://doi.org/10.5281/zenodo.13904422) | Individual volunteer classifications (raw votes) |

About 2.7 GB in total. Nothing under `data/` is tracked; it is all re-fetchable
or regenerable.

**A note on label choice.** The combined label in `5911227` is derived partly
*from* the classifier posterior, so coverage measured against it is
optimistically biased. The analysis therefore derives ground truth from the
individual volunteer votes in `13904422`, which are independent of the model
under test. `cp_shift.py --truth` selects between the available label sources,
and the circularity of whichever is chosen is printed on every run.

## Requirements

Python 3.9+ and:

```
numpy  pandas  scikit-learn  matplotlib  tables
```

`tables` (PyTables) is needed to read the HDF5 release. Downloads go through
`curl`, so no Python TLS certificate configuration is required.

```sh
pip install numpy pandas scikit-learn matplotlib tables
```

## Running it

```sh
./run_all.sh          # fetch, build, and every experiment in order
```

Downloads are skipped when a file is already present and its checksum matches,
so re-running is cheap. Individual stages run standalone:

```sh
python3 fetch_data.py --record 5649212 --dest data/ml
python3 build_dataset.py
python3 cp_shift.py --truth vol --min-votes 5 --min-frac 0.8 --seed 0
python3 transfer_curve.py --min-votes 5 --min-frac 0.8 --seeds 5
```

Every script takes `--help`. Results are written to `results/` as CSV, figures
to the working directory.

## Conventions the code enforces

Deliberate choices, worth knowing before reading any output:

- **Quantiles are never clamped.** When a class has too few calibration points
  for the requested level — `ceil((n_k+1)(1-alpha)) > n_k` — no threshold
  exists. Those test points are reported as *unservable*, not silently dropped
  and not given the maximum score.
- **Two marginal-coverage conventions are reported.** `marginal` excludes
  unservable test points; `marginal_all` counts them as misses. They are not
  interchangeable, and any comparison between a weighted and an unweighted
  estimator must use `marginal_all`.
- **Effective sample size gates weighted results.** Under reweighting, a raw
  class count is not a valid support criterion, so per-class Kish ESS is
  computed and reported, and `--min-class-ess` excludes classes below a floor.
- **Cross-fitting shuffles.** The released data is ordered by observing run, so
  unshuffled *K*-fold assigns whole runs to folds and turns every out-of-fold
  prediction into an extrapolation across runs rather than an out-of-sample
  one. `--no-cv-shuffle` reproduces that behaviour for comparison; it is not
  the default.
- **Nothing is dropped silently.** Row counts are audited at every stage and
  written to `results/build_audit.csv`.

Seeds are explicit (`--seed`, default 0) and recorded in every output file.

## License

See [`LICENSE`](LICENSE).

[gs]: https://www.zooniverse.org/projects/zooniverse/gravity-spy
