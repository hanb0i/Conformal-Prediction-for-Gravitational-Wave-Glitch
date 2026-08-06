#!/usr/bin/env bash
# Full reproduction. Seed 0 unless stated. Downloads are MD5-verified;
# re-running skips files already verified.
set -euo pipefail
cd "$(dirname "$0")"

echo "=== 1. fetch (Zenodo, checksum-verified) ==="
python3 fetch_data.py --record 5649212  --dest data/ml
python3 fetch_data.py --record 5911227  --dest data/retired
python3 fetch_data.py --record 13904422 --dest data/volunteer

echo "=== 2. build analysis table ==="
python3 build_dataset.py

echo "=== 3. headline: non-circular volunteer labels, all four shift axes ==="
python3 cp_shift.py --truth vol --bootstrap 1000 --bootstrap-mode both --seed 0

echo "=== 4. label-quality matched (parity across detectors) ==="
python3 cp_shift.py --truth vol --min-votes 5 --min-frac 0.8 --bootstrap 500 --bootstrap-mode both \
    --seed 0 --tag mf0.8 --out coverage_shift_matched.png
python3 cp_shift.py --truth vol --min-votes 5 --min-frac 1.0 --bootstrap 500 --bootstrap-mode both \
    --seed 0 --tag mf1.0 --out /tmp/mf1.png

echo "=== 5. robustness: alpha, measure, seeds, label thresholds, circularity ==="
for a in 0.05 0.2; do
    python3 cp_shift.py --truth vol --alpha "$a" --seed 0 \
        --tag "a$a" --out "/tmp/a$a.png"
done
python3 cp_shift.py --truth vol --measure aps --bootstrap 200 --seed 0 \
    --tag aps --out /tmp/aps.png
for s in 1 2 3; do
    python3 cp_shift.py --truth vol --seed "$s" --tag "seed$s" --out "/tmp/s$s.png"
done
for mv in 1 5 10; do
    python3 cp_shift.py --truth vol --min-votes "$mv" --seed 0 \
        --tag "mv$mv" --out "/tmp/mv$mv.png"
done
python3 cp_shift.py --truth vol --min-votes 2 --drop-vote-ties --seed 0 \
    --tag noties --out /tmp/noties.png
python3 cp_shift.py --truth final --bootstrap 500 --seed 0 \
    --tag final --out coverage_shift_final.png
python3 cp_shift.py --truth ml --seed 0 --tag mlcheck --out /tmp/plumbing.png

echo "=== 6. calibration transfer curves (Figure 2 + generalisation) ==="
python3 transfer_curve.py --min-votes 5 --min-frac 0.8 --seeds 5 \
    --tag matched --out transfer_curve.png
python3 transfer_curve.py --min-votes 5 --min-frac 0.8 --seeds 5 \
    --measure aps --tag aps --out transfer_curve_aps.png
python3 transfer_curve.py --min-votes 5 --min-frac 0.8 --seeds 5 \
    --source L1 --target H1 --tag reverse --out transfer_curve_reverse.png

echo "=== 7. shift mechanism / label-free diagnostic (Figure 3) ==="
python3 diagnostics.py --min-votes 5 --min-frac 0.8 --tag matched \
    --out shift_diagnostic.png

echo
echo "done. see results/ and:"
echo "  coverage_shift_agree.png    Fig 1  per-class coverage on the subset"
echo "                                     where plurality and Dawid-Skene"
echo "                                     agree on the label"
echo "  coverage_shift_matched.png  Fig 1b plurality labels only"
echo "  coverage_shift.png          Fig 1a unmatched; inflated by label noise"
echo "                                     label quality is not matched"
echo "  transfer_curve.png          Fig 2  how many target labels are needed"
echo "  shift_diagnostic.png        Fig 3  what predicts the drop"

echo "=== 8. weighted conformal prediction (does the principled fix work?) ==="
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --tag matched \
    --plot weighted_cp.png
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --source L1 --target H1 \
    --tag reverse
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --measure aps --tag aps

echo "=== 9. is the weighted-CP failure about the method or about the features? ==="
# The domain classifier originally saw only the 22 log-scores. The CSVs also
# carry seven physical covariates. Sweeping features x classifier separates
# "the ratio was inestimable" from "the ratio is fine and the method still
# fails". --features scores --clf logistic
# reproduces stage 8 exactly and is the regression check.
# NOTE: --no-cv-shuffle reproduces the superseded run-blocked folds;
# the default shuffled folds are the correct ones. Both are run so the size of
# that bug stays documented rather than just asserted.
for f in scores physical both; do
    for c in logistic gbm; do
        python3 weighted_cp.py --min-votes 5 --min-frac 0.8 \
            --features "$f" --clf "$c" --tag "cvfix_${f}_${c}"
        python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --no-cv-shuffle \
            --features "$f" --clf "$c" --tag "legacy_${f}_${c}"
    done
done
# q_value is sentinel-valued (1e20) on 53-58% of L1 O1/O2 rows and nowhere in
# H1, so confirm it is not what separates the detectors.
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --features both --clf gbm \
    --exclude-phys q_value --tag phys_both_gbm_noq
# Direction check. NOTE: the reverse-direction FAILURE reported in earlier
# drafts was an artifact of the blocked-fold bug and a 39-point calibration
# class; both are corrected here.
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --features both --clf gbm \
    --source L1 --target H1 --tag cvfix_both_gbm_reverse

echo "=== 9b. efficiency at MATCHED coverage ==="
# Weighted CP over-covers, and set size grows with coverage, so the fair
# comparison runs the oracle at the alpha that reproduces the weighted
# method's realised marginal rather than at nominal.
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --seed 0 \
    --features both --clf gbm --alpha 0.064 --tag eff_matched

echo "=== 10. is the drop an artifact of WHICH glitches got labelled? ==="
# H1 and L1 are selected into the analysis at different rates, so calibration
# and test are conditioned on different events. Two lines of evidence: an
# assumption-free selection-strength sweep, and IPW to the full glitch
# population (assumes MAR).
python3 selection.py --min-votes 5 --min-frac 0.8 --seed 0 --tag matched
# The corrected marginal is specification-dependent, so report all four.
for f in scores physical both; do
    for c in logistic gbm; do
        python3 selection.py --min-votes 5 --min-frac 0.8 --seed 0 \
            --features "$f" --clf "$c" --tag "cvfix_${f}_${c}"
    done
done

echo "=== 11. Dawid-Skene label model (does better aggregation fix selection?) ==="
# Reports whether the selection gap narrows at matched retention.
# Run anyway: it produces the threshold sweep showing the current filter is
# dominated on both data volume and balance (15.3), establishes that the
# workflow tiers censor the label menu (15.4), and is what revealed that the
# volunteer-only-class exclusion is detector-dependent (15.5).
python3 label_model.py --seed 0

echo "=== 12. label robustness (Dawid-Skene) and clean-run restriction ==="
# --ds-conf is NOT optional: without a confidence floor the DS model emits
# low-confidence relabellings that produce spurious per-class results.
python3 cp_shift.py --truth vol --min-votes 5 --min-frac 0.8 --runs O1,O2 \
    --seed 0 --tag clean_vol --out /tmp/cv.png
python3 cp_shift.py --truth ds --ds-conf 0.7 --min-votes 5 --min-frac 0.8 \
    --seed 0 --tag ds_c0.7 --out /tmp/ds.png
python3 cp_shift.py --truth ds --ds-conf 0.7 --min-votes 5 --min-frac 0.8 \
    --runs O1,O2 --seed 0 --tag clean_ds --out /tmp/cds.png
# The conservative headline: only glitches where plurality and DS agree.
python3 cp_shift.py --truth agree --min-votes 5 --min-frac 0.8 \
    --bootstrap 500 --bootstrap-mode both --seed 0 --tag agree_ci \
    --out coverage_shift_agree.png
python3 cp_shift.py --truth agree --min-votes 5 --min-frac 0.8 --runs O1,O2 \
    --seed 0 --tag agree_o1o2 --out /tmp/ao.png
# Label check on the contribution: does the transfer result depend on the
# label-aggregation scheme?
python3 transfer_curve.py --truth agree --min-votes 5 --min-frac 0.8 --seeds 5 \
    --tag agree --out transfer_curve_agree.png

echo "=== 14. open-item closeout: alpha sweep, temporal axis, APS, selection ==="
# Transfer curve generalisation: every alpha, both directions, both
# temporal axes. --axis run sweeps the temporal axis.
for a in 0.05 0.2; do
    python3 transfer_curve.py --truth agree --min-votes 5 --min-frac 0.8 \
        --seeds 5 --alpha "$a" --tag "agree_a$a" --out "/tmp/tc_a$a.png"
done
python3 transfer_curve.py --truth agree --min-votes 5 --min-frac 0.8 --seeds 5 \
    --axis run --source O3a --target O3b --tag agree_o3a_o3b --out /tmp/tct.png
python3 transfer_curve.py --truth agree --min-votes 5 --min-frac 0.8 --seeds 5 \
    --axis run --source O1 --target O2 --tag agree_o1_o2 --out /tmp/tct2.png
python3 transfer_curve.py --truth agree --min-votes 5 --min-frac 0.8 --seeds 5 \
    --source L1 --target H1 --tag agree_reverse --out /tmp/tcr.png
# Efficiency argument under APS, corrected cross-fitting.
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --seed 0 \
    --features both --clf gbm --measure aps --tag cvfix_aps

echo "=== 15. paper figures (single-column, sized for print) ==="
python3 paper_figures.py
