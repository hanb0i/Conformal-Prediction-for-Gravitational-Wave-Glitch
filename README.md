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
| `fetch_data.py` | Downloads the Zenodo releases and verifies every file against the MD5 recorded in the Zenodo API; `--only` / `--max-bytes` / `--list` fetch selected files of a record |
| `build_dataset.py` | Joins the releases into one analysis table; counts and reports every dropped row |
| `cp_shift.py` | Mondrian conformal prediction across detector and observing-run splits, with bootstrap intervals |
| `transfer_curve.py` | Sweeps the number of target-domain calibration labels under three strategies: augmenting the source set, replacing it, or using the target threshold wherever one is attainable (`target_first`) |
| `weighted_cp.py` | Weighted conformal prediction for covariate shift, with the density ratio estimated from class scores and/or physical trigger metadata |
| `selection.py` | Asks whether annotation *selection* — which glitches volunteers labelled — confounds the comparison, via a filter-strength sweep and inverse-propensity reweighting |
| `label_model.py` | A Dawid–Skene label model over the raw volunteer votes, with per-annotator confusion matrices and workflow-conditioned label menus |
| `diagnostics.py` | Whether the size of a coverage change can be anticipated without target-domain labels |
| `run_all.sh` | The full pipeline in order: the uncleaned-table stages (1–15), the cleaned-table stages (16–27) and the verification checks (28–33) |

`cp_shift_original.py` is kept unmodified for diffing against the current
implementation.

### Cleaned-table analyses

Each reads the cleaned table through `--data` (below)
and writes `results/<prefix>_*.csv`, plus figures under `figs_rev/`.

| script | what it computes | main outputs |
|---|---|---|
| `clean_sample.py` | The cleaned analysis table: classifier training glitches removed, re-uploads collapsed to one row per glitch | `data/analysis_clean.pkl`, `results/rev_clean_audit.csv` |
| `training_overlap.py` | Which model produced the deposited scores, how the public training set overlaps each side of each shift, Table 1 with training glitches excluded, and a worst-case bound for the unpublished O3 training set | `results/rev_E6_*.csv`, `figs_rev/E6_training_overlap` |
| `conventions.py` | Table 1 under every convention for unattainable thresholds, per-class coverage for the figure, class emergence, and an exchangeable null for the worst class | `results/rev_<tag>_{table1,conventions,perclass_fig1,named_classes,emergence,null_*}.csv`, `rev_<tag>_table1.md` |
| `multiplicity.py` | Bonferroni, simultaneous sup-t and Holm corrections for reporting the worst of many per-class coverages | `results/<prefix>_{perclass,axes}.csv` |
| `o3_validity.py` | Whether the O3 class scores change version within the run, and O3a→O3b coverage with the score version held fixed | `results/<prefix>_*.csv` (change points, version mix, subsets) |
| `rev_E2V_verify.py` | An independent re-implementation of `o3_validity.py`'s checks, plus the de-duplication sensitivity | `results/<prefix>_checks.csv`, `<prefix>_donly_daily.csv` |
| `weighted_cp.py --unattainable` | Weighted CP on all four axes under one rule for unattainable thresholds, with per-class Kish ESS and the oracle frontier | `results/<out-prefix>_{<tag>,perclass_<tag>,frontier_<tag>}.csv` |
| `rev_E3a_report.py` | Collects the `weighted_cp.py` grid into tables and figures; writes no new estimates | `results/<out>_{table,named_classes,headline_class,class_ess,separability}.csv` |
| `weighted_sensitivity.py` | Sensitivity of weighted CP to the density-ratio model (classifier, calibration, truncation), and a semi-synthetic check with a known ratio | `results/<prefix>_sens*.csv`, `<prefix>_synth_*.csv` |
| `weighted_augmentation.py` | Weighted augmentation (source plus target labels, reweighted to the target) against target-only calibration, on `transfer_curve.py`'s splits | `results/<prefix>{runs,summary,paired}_<axis>.csv`; `--report`: `table`, `verdicts`, `named` |
| `aci.py` | Adaptive conformal inference, marginal and label-conditional, as an online baseline, with an exchangeable null and within-run drift | `results/rev_<tag>_{summary,perclass,budget_comparison,null_summary,drift_summary,seeds_summary}.csv` |
| `baselines.py` | Label-shift conformal prediction (BBSE, oracle and classify-and-count weights) and clustered CP under target label budgets | `results/rev_<tag>_{labelshift_*,bbse_*,budget_*}.csv` |
| `label_diagnostics.py` | Label provenance: when `1080Lines` appears, how ML routing shapes the sample, label-noise restrictions, and volunteer drift | `results/rev_<prefix>_{1080lines_*,routing_*,noise_*,drift_*}.csv` |
| `selection.py --prefix` | The selection analysis on the agreement sample, under the conventions below, over a propensity-model grid | `results/<prefix>_{selection_rates,sweep,propensity,ipw,perclass}.csv` |
| `check_C2_argmin.py` | Bootstrap frequency with which each class of the headline family is the lowest-coverage class, per axis | `results/rev_C2V_argmin.csv` |
| `check_C4_seedhalf.py` | `transfer_curve.py`'s label-budget criterion recomputed from stage 20's cells for all seeds and for each half of the seeds (first and stable n); stops unless it matches `rev_C4_budget_summary.csv` | `results/rev_C4V_seedhalf_budgets.csv` |
| `check_C5a_uncertified.py` | Which classes the uncertified labels of weighted CP under (I) come from, for the 16 seed-0 `weighted_cp.py` grid configurations; stops unless it reproduces the grid's domain AUC and uncertified count | `results/rev_C5a_uncertified_{classes,summary}.csv` |
| `check_C5b_paired_boot.py` | Paired (common-random-number) bootstrap of weighted minus unweighted per-class coverage on H1→L1, weights held fixed | `results/rev_C5bV_paired_boot.csv` |
| `check_C7_drift_classmix.py` | Separates within-class drift from changes of class mix in the static source's block coverage over each target run | `results/rev_C7V_drift_classmix.csv` |
| `check_C8_blockperm.py` | Per-class Mondrian coverage deficit against an i.i.d. permutation null and a (domain, GPS week) block-permutation null | `results/rev_C8V_blockperm.csv` |

## Data

Public Zenodo releases, fetched and checksum-verified by `fetch_data.py`:

| record | contents |
|---|---|
| [`5649212`](https://doi.org/10.5281/zenodo.5649212) | Gravity Spy machine-learning classifications: per-glitch class scores and physical trigger metadata |
| [`5911227`](https://doi.org/10.5281/zenodo.5911227) | Retired volunteer classifications (combined label) |
| [`13904422`](https://doi.org/10.5281/zenodo.13904422) | Individual volunteer classifications (raw votes) |
| [`1476551`](https://doi.org/10.5281/zenodo.1476551) / [`1486046`](https://doi.org/10.5281/zenodo.1486046) | Gravity Spy training set v1d1 (metadata file only) |
| [`1476156`](https://doi.org/10.5281/zenodo.1476156) | Gravity Spy training set v1d0 (metadata file only) |

About 2.7 GB in total; the training-set records are fetched with `--only` so
that their image archives are never downloaded. Nothing under `data/` is
tracked; it is all re-fetchable or regenerable.

**A note on label choice.** The combined label in `5911227` is derived partly
*from* the classifier posterior, so coverage measured against it is
optimistically biased. The analysis therefore derives ground truth from the
individual volunteer votes in `13904422`, which are independent of the model
under test. `cp_shift.py --truth` selects between the available label sources,
and the circularity of whichever is chosen is printed on every run.

### The cleaned table

`build_dataset.py` writes `data/analysis.pkl`. Two of its properties bias a
calibration/test comparison, and `clean_sample.py` removes both, writing
`data/analysis_clean.pkl`:

1. **Classifier training glitches.** The deposited O1/O2 scores come from the
   Gravity Spy CNN, which was trained on a public training set. A glitch the
   model was fitted to is not a fair test point, and if such glitches are
   unevenly spread across detectors or runs they move the comparison. Every
   glitch in the v1d1 or v1d0 training metadata is removed, with all of its
   re-uploads.
2. **Re-uploads.** Some glitches were uploaded more than once. The copies share
   `ifo` and `event_time` and have identical scores but separate votes. Left in,
   they double-count test points and can put one glitch on both sides of a
   split. One row is kept per (`ifo`, `event_time`): the copy with the most
   votes, ties broken by the smallest `gravityspy_id`. The rule depends on label
   quantity only, never on scores or coverage.

`--keep-training` and `--keep-reuploads` skip one step, for attributing a change
to one cleaning step at a time.

**Every analysis script takes `--data`** (`label_model.py`, which builds the
Dawid–Skene labels from the raw votes, calls it `--analysis`;
`rev_E3a_report.py` reads only the CSVs of the `weighted_cp.py` grid, and
`check_C4_seedhalf.py` only those of stage 20). The
default is `data/analysis.pkl` (the uncleaned table; `baselines.py` and the
`check_*.py` scripts default to the cleaned one), so the cleaned-table runs pass
`--data data/analysis_clean.pkl` explicitly. The Dawid–Skene labels in `data/ds_labels.pkl` are joined by
`gravityspy_id`, so the same file serves both tables. Scripts that rebuild the agreement subset check its row count
against the value expected for the table named by `--data` and stop on a
mismatch; `--expect-rows` overrides it.

## Requirements

Python 3.9+ and:

```
numpy  pandas  scipy  scikit-learn  matplotlib  tables
```

`tables` (PyTables) is needed to read the HDF5 release. Downloads go through
`curl`, so no Python TLS certificate configuration is required.

```sh
pip install numpy pandas scipy scikit-learn matplotlib tables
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

The order matters for the cleaned-table stages:

1. **Fetch and build** (stages 1–2): the Zenodo releases and `data/analysis.pkl`.
2. **Uncleaned-table analyses** (stages 3–15) on `data/analysis.pkl`. Stage 12 writes
   `results/*_agree_ci.csv`, which `training_overlap.py` checks itself against.
3. **Training set and cleaning** (stage 16): fetch the training metadata, run
   `training_overlap.py`, then `clean_sample.py`.
4. **Cleaned-table analyses** (stages 17–27), all on `data/analysis_clean.pkl`:
   `conventions.py`, `multiplicity.py`, `o3_validity.py` then
   `rev_E2V_verify.py` (which reads its day table), `transfer_curve.py` with
   `target_first`, the `weighted_cp.py` grid then `rev_E3a_report.py`,
   `weighted_sensitivity.py`, `transfer_curve.py` then
   `weighted_augmentation.py` per axis and `--report`, `aci.py` per seed then
   `--aggregate`, `transfer_curve.py` then `baselines.py`,
   `label_diagnostics.py`, and `selection.py`. Several cross-check their
   numbers against a `cp_shift.py` run on the same table, which `run_all.sh`
   writes to `results/clean_ref/` first.
5. **Verification checks** (stages 28–33): the `check_*.py` scripts.
   `check_C4_seedhalf.py` reads stage 20's outputs and
   `check_C5a_uncertified.py` stage 21's.

Every script takes `--help`. Results are written to `results/` as CSV, figures
to the working directory (uncleaned-table stages) or `figs_rev/` (cleaned-table
stages).

## Conventions the code enforces

Deliberate choices, worth knowing before reading any output:

- **Quantiles are never clamped.** When a class has too few calibration points
  for the requested level — `ceil((n_k+1)(1-alpha)) > n_k`, i.e. fewer than 9
  points at alpha = 0.1 — no finite threshold exists. Nothing is silently
  dropped and no such class is given the maximum score.
- **Four conventions for a class with no finite threshold**, always named, and
  never compared across:
  - **(I) infinite threshold** — the primary convention. The class gets
    threshold +∞, so it is in every prediction set and its test points are
    covered. This is the standard split-conformal reading and what weighted
    conformal prediction does when a weighted quantile cannot be attained.
  - **(R) refusal counted as a miss** — the class is never in a set and its
    test points count as misses (`marginal_all` in the older outputs).
  - **(S) served only** — the (R) sets, with those test points dropped from the
    denominator (`marginal` in the older outputs). Reference only, always
    labelled, never used to compare methods.
  - **(A) abstention** — a rule a pipeline can actually implement: abstain
    (route to review) whenever the classifier's top label has no threshold, and
    measure coverage on the points kept.

  Any comparison between two methods uses one convention on both sides.
- **Set size is certified + uncertified.** Certified labels are in the set
  through a finite threshold; uncertified labels are there only because their
  threshold is +∞ under (I). Under (R) the set is the certified part alone.
- **Effective sample size gates weighted results.** Under reweighting, a raw
  class count is not a valid support criterion, so per-class Kish ESS is
  computed and reported, and `--min-class-ess` excludes classes below a floor.
- **Cross-fitting shuffles.** The released data is ordered by observing run, so
  unshuffled *K*-fold assigns whole runs to folds and turns every out-of-fold
  prediction into an extrapolation across runs rather than an out-of-sample
  one. `--no-cv-shuffle` reproduces that behaviour for comparison; it is not
  the default.
- **`q_value` is left out of the cleaned-table density-ratio and propensity
  models.** It carries a missing-value sentinel (1e20) that a domain
  classifier can exploit; `--exclude-phys` controls it.
- **Nothing is dropped silently.** Row counts are audited at every stage and
  written to `results/build_audit.csv` and `results/rev_clean_audit.csv`.

Seeds are explicit (`--seed`, default 0) and recorded in every output file.

## License

See [`LICENSE`](LICENSE).

[gs]: https://www.zooniverse.org/projects/zooniverse/gravity-spy
