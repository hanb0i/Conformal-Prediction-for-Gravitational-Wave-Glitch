#!/usr/bin/env bash
# Full reproduction. Seed 0 unless stated. Downloads are MD5-verified;
# re-running skips files already verified.
#
# Stage 13 was retired and its number is not reused. Stages 1-15 are the analysis on the uncleaned table data/analysis.pkl.
# Stages 16-27 are the cleaned-table stages: stage 16 builds the cleaned table
# data/analysis_clean.pkl (classifier training glitches removed, re-uploads
# collapsed) and every later stage runs on it. Several cleaned-table stages
# take tens of minutes. Stages 28-33 re-run the verification checks on the
# cleaned-table results, and stages 34-40 add the later sensitivity analyses
# and the supporting scripts used for manuscript statements.
set -euo pipefail
cd "$(dirname "$0")"

# The cleaned-table runs used two threads per BLAS/OpenMP pool.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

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

echo "=== 8. weighted conformal prediction ==="
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --tag matched \
    --plot weighted_cp.png
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --source L1 --target H1 \
    --tag reverse
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --measure aps --tag aps

echo "=== 9. does the weighted-CP result depend on the method or on the features? ==="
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
# q_value carries a 1e20 missing-value code, so confirm it is not what
# separates the detectors.
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --features both --clf gbm \
    --exclude-phys q_value --tag phys_both_gbm_noq
# Direction check: the reverse direction, with the corrected folds.
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --features both --clf gbm \
    --source L1 --target H1 --tag cvfix_both_gbm_reverse

echo "=== 9b. efficiency at MATCHED coverage ==="
# Set size grows with coverage, so the fair comparison runs the oracle at the
# alpha that reproduces the weighted method's realised marginal rather than
# at nominal.
python3 weighted_cp.py --min-votes 5 --min-frac 0.8 --seed 0 \
    --features both --clf gbm --alpha 0.064 --tag eff_matched

echo "=== 10. is the drop an artifact of WHICH glitches got labelled? ==="
# H1 and L1 are selected into the analysis at different rates, so calibration
# and test are conditioned on different events. Two lines of evidence: an
# assumption-free selection-strength sweep, and IPW to the full glitch
# population (assumes MAR).
python3 selection.py --min-votes 5 --min-frac 0.8 --seed 0 --tag matched
# Report every propensity specification.
for f in scores physical both; do
    for c in logistic gbm; do
        python3 selection.py --min-votes 5 --min-frac 0.8 --seed 0 \
            --features "$f" --clf "$c" --tag "cvfix_${f}_${c}"
    done
done

echo "=== 11. Dawid-Skene label model (does better aggregation fix selection?) ==="
# Reports whether the selection gap narrows at matched retention. Also writes
# the label-filter threshold sweep, the label menus of the workflow tiers and
# the volunteer-only-class exclusion by detector.
python3 label_model.py --seed 0

echo "=== 12. label robustness (Dawid-Skene) and clean-run restriction ==="
# --ds-conf sets a floor on the DS posterior, so low-confidence relabellings
# are not used as labels.
python3 cp_shift.py --truth vol --min-votes 5 --min-frac 0.8 --runs O1,O2 \
    --seed 0 --tag clean_vol --out /tmp/cv.png
python3 cp_shift.py --truth ds --ds-conf 0.7 --min-votes 5 --min-frac 0.8 \
    --seed 0 --tag ds_c0.7 --out /tmp/ds.png
python3 cp_shift.py --truth ds --ds-conf 0.7 --min-votes 5 --min-frac 0.8 \
    --runs O1,O2 --seed 0 --tag clean_ds --out /tmp/cds.png
# The agreement subset: only glitches where plurality and DS agree.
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
# paper_figures.py is manuscript tooling and stays local with the manuscript,
# so a public checkout skips this stage.
if [ -f paper_figures.py ]; then
    python3 paper_figures.py
else
    echo "(paper_figures.py not present; skipped)"
fi

# =============================================================================
# Stages 16-27. Every number from here on is on the cleaned table.
# cp_shift.py reference runs, used only for cross-checks, go to $REF.
# =============================================================================
CLEAN=data/analysis_clean.pkl
REF=results/clean_ref
mkdir -p "$REF" figs_rev

echo "=== 16. classifier training set: overlap, then the cleaned table ==="
# Training-set metadata only (the image archives are several GB), MD5-verified.
# 1476551 and 1486046 are two versions of the same v1d1 record.
python3 fetch_data.py --record 1476551 --dest data/training/v1d1 \
    --only trainingset_v1d1_metadata.csv --max-bytes 50000000
python3 fetch_data.py --record 1486046 --dest data/training/v1d1 \
    --only trainingset_v1d1_metadata.csv --max-bytes 50000000
python3 fetch_data.py --record 1476156 --dest data/training/v1d0 \
    --only trainingset_v1d0_metadata.csv --max-bytes 50000000
# Which model produced the scores, and how the training set overlaps each
# side of each shift. Runs on the uncleaned table and checks its baseline
# against stage 12's results/*_agree_ci.csv.
python3 -I training_overlap.py --bootstrap 500 --seed 0
# data/analysis_clean.pkl and results/rev_clean_audit.csv
python3 clean_sample.py

echo "=== 17. unattainable-threshold conventions, Table 1, exchangeable null ==="
python3 cp_shift.py --data "$CLEAN" --truth agree --min-votes 5 --min-frac 0.8 \
    --bootstrap 1000 --seed 0 --alpha 0.1 --tag C1chk --results "$REF" \
    --out "$REF/C1chk.png"
python3 conventions.py --data "$CLEAN" --bootstrap 1000 --seed 0 --tag C1 \
    --check-dir "$REF" --check-tag C1chk
python3 conventions.py --data "$CLEAN" --tag C1 --figure-only
# The uncleaned table at the same number of replicates, so that a change can
# be attributed to the data rather than to the bootstrap.
python3 conventions.py --data data/analysis.pkl --bootstrap 1000 --seed 0 \
    --tag C1_firstround --skip-audit
# One cleaning step at a time (point estimates only).
python3 clean_sample.py --data data/analysis.pkl --keep-reuploads \
    --out data/analysis_trainonly.pkl --results "$REF/audit_tr"
python3 clean_sample.py --data data/analysis.pkl --keep-training \
    --out data/analysis_reuponly.pkl --results "$REF/audit_ru"
python3 conventions.py --data data/analysis_trainonly.pkl --expect-rows 164035 \
    --bootstrap 0 --null-seeds 0 --seed 0 --tag C1_trainonly
python3 conventions.py --data data/analysis_reuponly.pkl --expect-rows 153394 \
    --bootstrap 0 --null-seeds 0 --seed 0 --tag C1_reuponly

echo "=== 18. multiplicity-corrected per-class intervals ==="
# The comparison with the earlier uncleaned-table file is made only when that
# file exists.
CMP_C2=""
if [ -f results/rev_E5_multiplicity_perclass.csv ]; then
    CMP_C2="--compare-to results/rev_E5_multiplicity_perclass.csv"
fi
python3 -u multiplicity.py --data "$CLEAN" --bootstrap 20000 --seed 0 \
    --drop Koi_Fish --prefix rev_C2_multiplicity --table1-dir "" $CMP_C2 \
    --fig figs_rev/C2_multiplicity.png
# Family sensitivity: the three-class exclusion (Koi_Fish, Extremely_Loud,
# 1080Lines).
python3 -u multiplicity.py --data "$CLEAN" --bootstrap 20000 --seed 0 \
    --prefix rev_C2_multiplicity --tag drop3 --table1-dir "" $CMP_C2 \
    --fig figs_rev/C2_multiplicity_drop3.png
# Monte Carlo check: an independent bootstrap stream.
python3 -u multiplicity.py --data "$CLEAN" --bootstrap 20000 --seed 1 \
    --drop Koi_Fish --prefix rev_C2_multiplicity --tag seed1 --table1-dir "" \
    --fig ""

echo "=== 19. O3 score validity, and an independent re-implementation ==="
python3 -u o3_validity.py --data "$CLEAN" --prefix rev_C3 --fig-prefix C3 \
    --bootstrap 500 --seed 0
python3 -u rev_E2V_verify.py --data "$CLEAN" \
    --e2-regime-days results/rev_C3_regime_days.csv \
    --prefix rev_C3_verify --compare-data data/analysis.pkl --seed 0

echo "=== 20. target-label budget: augmented, target-only, target-first ==="
TC="--data $CLEAN --expect-rows 150661 --truth agree --min-votes 5 --min-frac 0.8 --seed 0 --seeds 10 --strategies augmented target_only target_first --extended --prefix rev_C4_tc_"
python3 transfer_curve.py $TC --tag h1l1_a0.1    --out figs_rev/C4_tc_h1l1_a0.1.png
python3 transfer_curve.py $TC --tag h1l1_a0.05   --out figs_rev/C4_tc_h1l1_a0.05.png --alpha 0.05
python3 transfer_curve.py $TC --tag h1l1_a0.2    --out figs_rev/C4_tc_h1l1_a0.2.png  --alpha 0.2
python3 transfer_curve.py $TC --tag l1h1_a0.1    --out figs_rev/C4_tc_l1h1_a0.1.png  --source L1 --target H1
python3 transfer_curve.py $TC --tag o3a_o3b_a0.1 --out figs_rev/C4_tc_o3a_o3b_a0.1.png --axis run --source O3a --target O3b
python3 transfer_curve.py $TC --tag o1_o2_a0.1   --out figs_rev/C4_tc_o1_o2_a0.1.png --axis run --source O1 --target O2
python3 transfer_curve.py \
    --collect results/rev_C4_tc_h1l1_a0.1.csv results/rev_C4_tc_h1l1_a0.05.csv \
              results/rev_C4_tc_h1l1_a0.2.csv results/rev_C4_tc_l1h1_a0.1.csv \
              results/rev_C4_tc_o3a_o3b_a0.1.csv results/rev_C4_tc_o1_o2_a0.1.csv \
    --collect-names "H1->L1 a0.1" "H1->L1 a0.05" "H1->L1 a0.2" "L1->H1 a0.1" \
                    "O3a->O3b a0.1" "O1->O2 a0.1" \
    --collect-out results/rev_C4_transfer_summary.csv \
    --collect-fig figs_rev/C4_transfer_conventions.png \
    --collect-budget-out results/rev_C4_budget_summary.csv \
    --collect-table-out results/rev_C4_budget_table.csv \
    --collect-headline-out results/rev_C4_headline.csv \
    --budget-fig figs_rev/C4_label_budget_h1l1_a0.1.png \
    --budget-fig-settings "H1->L1 a0.1"

echo "=== 21. weighted conformal prediction on all four axes ==="
# --overwrite only lets a rerun of this script replace this stage's own files.
for spec in "ifo H1 L1 h1l1" "ifo L1 H1 l1h1" "run O3a O3b o3ao3b" "run O1 O2 o1o2"; do
    read -r AX SRC TGT KEY <<< "$spec"
    for fc in scores/gbm both/gbm physical/gbm scores/logistic; do
        F="${fc%/*}"; C="${fc#*/}"
        python3 weighted_cp.py --data "$CLEAN" --truth agree \
            --expect-rows 150661 --axis "$AX" --source "$SRC" --target "$TGT" \
            --features "$F" --clf "$C" --exclude-phys q_value --unattainable both \
            --seed 0 --out-prefix rev_C5a_run --tag "${KEY}_${F}_${C}_s0" --overwrite
    done
    for seed in 1 2; do
        for F in scores both; do
            python3 weighted_cp.py --data "$CLEAN" --truth agree \
                --expect-rows 150661 --axis "$AX" --source "$SRC" --target "$TGT" \
                --features "$F" --clf gbm --exclude-phys q_value --unattainable both \
                --seed "$seed" --out-prefix rev_C5a_run \
                --tag "${KEY}_${F}_gbm_s${seed}" --overwrite
        done
    done
done
python3 cp_shift.py --data "$CLEAN" --truth agree --min-votes 5 --min-frac 0.8 \
    --results "$REF" --tag clean --out "$REF/clean.png"
# The comparison with the earlier uncleaned-table grid is made only when it is
# on disk.
CMP_C5A=""
if ls results/rev_E3a_run_*.csv >/dev/null 2>&1 \
        && ls results/rev_E3a_verify_run_*.csv >/dev/null 2>&1; then
    CMP_C5A="--compare-prefix rev_E3a_run --compare-exact-prefix rev_E3a_verify_run"
fi
python3 rev_E3a_report.py --prefix rev_C5a_run --out rev_C5a --fig-prefix C5a \
    --title-note "clean agreement subset, q_value excluded" \
    --cp-shift-ref "$REF/summary_clean.csv" \
    --c5a --c5a-markdown "$REF/C5a_tables.md" $CMP_C5A

echo "=== 22. weighted CP: density-ratio sensitivity and known-ratio check ==="
python3 weighted_sensitivity.py --part sens --data "$CLEAN" --prefix rev_C5b \
    --exclude-phys q_value --headline-exclude Koi_Fish --boot 500 --seed 0
python3 weighted_sensitivity.py --part synth --data "$CLEAN" --prefix rev_C5b \
    --exclude-phys q_value --design onesided --reps 20 --seed 0
python3 weighted_sensitivity.py --part synth --data "$CLEAN" --prefix rev_C5b \
    --exclude-phys q_value --design twosided --reps 20 --betas 0,0.5,1,1.5,2,3 \
    --seed 0
python3 weighted_sensitivity.py --part synth --data "$CLEAN" --prefix rev_C5b \
    --exclude-phys q_value --design onesided --no-estimate --reps 500 --seed 0
python3 weighted_sensitivity.py --part synth --data "$CLEAN" --prefix rev_C5b \
    --exclude-phys q_value --design twosided --no-estimate --reps 500 \
    --betas 0,0.5,1,1.5,2,3 --seed 0
python3 weighted_sensitivity.py --part plot_sens --prefix rev_C5b

echo "=== 23. weighted augmentation: the fair 'use both' comparator ==="
for spec in "ifo H1 L1 h1_l1" "ifo L1 H1 l1_h1" "run O3a O3b o3a_o3b" "run O1 O2 o1_o2"; do
    read -r AX SRC TGT KEY <<< "$spec"
    # reference transfer curve on the same splits
    python3 transfer_curve.py --data "$CLEAN" --truth agree --min-votes 5 \
        --min-frac 0.8 --axis "$AX" --source "$SRC" --target "$TGT" --seeds 5 \
        --seed 0 --alpha 0.1 --extended --expect-rows 150661 \
        --prefix rev_C6_tcx_ --tag "$KEY" --out "$REF/tcx_$KEY.png"
    python3 weighted_augmentation.py --data "$CLEAN" --axis-pair "$KEY" \
        --prefix rev_C6_ --exclude-phys q_value --features both --clf gbm \
        --ref-csv "results/rev_C6_tcx_$KEY.csv" --overwrite
    # scores-only domain classifier (sensitivity)
    python3 weighted_augmentation.py --data "$CLEAN" --axis-pair "$KEY" \
        --prefix rev_C6_ --features scores --clf gbm --tag scores \
        --ref-csv "results/rev_C6_tcx_$KEY.csv" --overwrite
done
python3 weighted_augmentation.py --report --prefix rev_C6_

echo "=== 24. adaptive conformal inference (online baseline) ==="
python3 cp_shift.py --data "$CLEAN" --truth agree --min-votes 5 --min-frac 0.8 \
    --tag agree_clean --results "$REF" --out "$REF/agree_clean.png"
python3 aci.py --data "$CLEAN" --tag C7 --seed 0 \
    --ref-results "$REF" --ref-tag agree_clean
for s in 1 2 3 4; do
    python3 aci.py --data "$CLEAN" --tag "C7_seed$s" --seed "$s" \
        --ref-results "$REF" --ref-tag agree_clean --null-seeds 0 --no-plots
done
python3 aci.py --aggregate C7,C7_seed1,C7_seed2,C7_seed3,C7_seed4 --tag C7

echo "=== 25. label-shift and clustered conformal prediction ==="
python3 transfer_curve.py --data "$CLEAN" --truth agree --min-votes 5 --min-frac 0.8 \
    --axis ifo --source H1 --target L1 --tag agree --prefix rev_C8_tc_ \
    --expect-rows 150661 --out "$REF/c8_h1l1.png"
python3 transfer_curve.py --data "$CLEAN" --truth agree --min-votes 5 --min-frac 0.8 \
    --axis ifo --source L1 --target H1 --tag agree_reverse --prefix rev_C8_tc_ \
    --expect-rows 150661 --out "$REF/c8_l1h1.png"
python3 transfer_curve.py --data "$CLEAN" --truth agree --min-votes 5 --min-frac 0.8 \
    --axis run --source O1 --target O2 --tag agree_o1_o2 --prefix rev_C8_tc_ \
    --expect-rows 150661 --out "$REF/c8_o1o2.png"
python3 baselines.py --data "$CLEAN" --out-tag C8 --tc-prefix rev_C8_tc_ \
    --part all --seed 0 --bootstrap 200

echo "=== 26. label provenance: 1080Lines, ML routing, label noise, volunteer drift ==="
# --votes-cache only stores six parsed vote columns; it changes no result.
python3 label_diagnostics.py --data "$CLEAN" --prefix C9 --seed 0 --bootstrap 500 \
    --votes-cache data/votes_compact.pkl --overwrite
python3 cp_shift.py --data "$CLEAN" --truth agree --min-votes 5 --min-frac 0.8 \
    --bootstrap 500 --bootstrap-mode both --seed 0 --results "$REF" \
    --tag _clean_ci --out "$REF/clean_ci.png"
cp "$REF/summary__clean_ci.csv" results/rev_C9_cpshift_crosscheck_summary.csv

echo "=== 27. annotation selection: inverse-propensity reweighting ==="
python3 selection.py --data "$CLEAN" --truth agree --grid --boot 500 --seed 0 \
    --prefix rev_C10
for s in 1 2; do
    python3 -u selection.py --data "$CLEAN" --truth agree --grid --seed "$s" \
        --prefix "rev_C10_seed$s"
done
python3 -u selection.py --data "$CLEAN" --truth vol --grid --seed 0 \
    --prefix rev_C10_vol
python3 -u selection.py --data "$CLEAN" --truth agree --grid --by-run --seed 0 \
    --prefix rev_C10_byrun

# =============================================================================
# Verification checks (stages 28-33), on the cleaned table. Each writes one
# results/rev_C*V_*.csv (stage 30 two rev_C5a_uncertified_*.csv); stages 29
# and 30 read the outputs of stages 20 and 21.
# =============================================================================

echo "=== 28. bootstrap frequency of each class being the worst (C2) ==="
python3 check_C2_argmin.py --data "$CLEAN" --boot 2000 --seed 12345 --overwrite

echo "=== 29. target-label budgets per half of the seeds (C4) ==="
python3 check_C4_seedhalf.py --results results --overwrite

echo "=== 30. which classes the uncertified weighted-CP labels belong to (C5a) ==="
python3 check_C5a_uncertified.py --data "$CLEAN" --results results --overwrite

echo "=== 31. paired bootstrap, weighted minus unweighted coverage (C5b) ==="
python3 check_C5b_paired_boot.py --data "$CLEAN" --boot 500 --seed 0 --overwrite

echo "=== 32. class-mix reference for within-run drift (C7) ==="
python3 check_C7_drift_classmix.py --data "$CLEAN" --perms 200 --seed 4242 --overwrite

echo "=== 33. week-block permutation nulls and minimum test (C8) ==="
# Unmatched iid and block nulls (seed), then a size-matched block null, the
# selection-corrected week-block minimum test and the extra cells (seed-new).
python3 check_C8_blockperm.py --data "$CLEAN" --perms 1000 --min-perms 10000 \
    --seed 11 --seed-new 2024 --overwrite

echo "=== 34. week-block simultaneous bands (C9) ==="
python3 check_C9_blockband.py --data "$CLEAN" --boot 20000 --seed 0 --overwrite

echo "=== 35. ACI worst-class null on the observed statistic's class set ==="
python3 aci.py --data "$CLEAN" --tag C7_matched --seed 0 --budgets "" \
    --drift-perms 0 --null-only --null-classes stream --no-plots --ref-results ""

echo "=== 36. clustered conformal prediction over several streams ==="
python3 baselines.py --data "$CLEAN" --out-tag C8b --tc-prefix rev_C8_tc_ \
    --part clustered --seed 0 --streams 8

echo "=== 37. eligibility-threshold grid, reverse shifts, Dawid-Skene variants ==="
python3 check_C11_eligibility.py --data "$CLEAN"

echo "=== 38. O3 score-version decomposition (day- and glitch-level labels) ==="
python3 -u version_decomp.py --data "$CLEAN" --boot 10000 --seed 0 --overwrite

echo "=== 39. supporting tables: class run mix, pooled-threshold run split, Soni comparison ==="
# These write results/rev_C3_*.csv and replace any earlier copy. They read
# the outputs of stage 19 (rev_C3_donly_changepoint.csv).
python3 class_run_mix.py
python3 whistle_run_decomp.py
python3 o3_soni_counts.py

echo "=== 40. Power_Line coverage by run and menu era ==="
python3 -u check_powerline_era.py
# rev_C3V_check.py (the de-duplication cross-check against the first-round
# table) is manuscript tooling kept outside this script: it compares against
# earlier outputs that are not part of a fresh checkout.

echo
echo "done. see results/ and:"
echo "  coverage_shift_agree.png    uncleaned table: per-class coverage on the"
echo "                              subset where plurality and Dawid-Skene"
echo "                              agree on the label"
echo "  coverage_shift_matched.png  uncleaned table: plurality labels only"
echo "  coverage_shift.png          uncleaned table: label quality not matched"
echo "  transfer_curve.png          uncleaned table: target labels needed"
echo "  shift_diagnostic.png        uncleaned table: label-free diagnostic"
echo "  results/rev_C*_*.csv        cleaned table (stages 17-39; stage 40 prints to stdout)"
echo "  figs_rev/C*_*.{png,pdf}     cleaned-table figures"
