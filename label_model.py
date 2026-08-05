"""
A Dawid-Skene label model for the Gravity Spy volunteer vote stream.

WHY
---
The analysis table's truth label is a naive plurality over volunteer votes,
hardened by a quality filter (`vol_votes >= 5` AND `vol_frac >= 0.8`). That
filter selects very unevenly across detectors -- 37.7% of H1 glitches survive
against 20.2% of L1 -- so the calibration set and the test set of the headline
H1 -> L1 experiment are conditioned on different events. A propensity model
predicts inclusion at 0.82-0.86 accuracy (selection.py, FINDINGS 14), so the
selection is far from random.

A plurality also throws away two things the vote stream plainly contains:

  1. VOLUNTEERS DIFFER. 60,206 of them, median 22 votes each, the top 1%
     casting 38% of all votes. A plurality weights them identically.

  2. THE LABEL MENU IS NOT CONSTANT. This is the big one, and it is a
     structural fact of the Gravity Spy interface rather than a modelling
     nicety. The 8 `Workflow` tiers offer DIFFERENT SETS OF CLASSES, measured
     from the data itself:

         workflow 1610   3 classes with >=100 votes   (Blip, Whistle, NOTA)
         workflow 1934   6
         workflow 1935  10
         workflow 2360  22        workflow 7765  15
         workflow 2117  22        workflow 7766  27
                                  workflow 7767  27

     A Level-1 volunteer looking at a Scattered_Light glitch CANNOT vote
     Scattered_Light; the option is not on their screen. They vote Blip or
     None_of_the_Above. A plurality reads those votes as evidence for Blip.
     Roughly half the vote stream (1610 + 1934 = 4.25M of 10.4M votes) comes
     from menus of six classes or fewer, so this is not a corner case: it is a
     systematic, structured corruption of the plurality label.

  A label model that knows the menu can read a Level-1 "Blip" as the weak
  evidence it is, and can therefore extract a usable label from glitches the
  hard filter throws away. That is the mechanism by which this is expected to
  narrow the H1/L1 selection gap -- if it does. It may not, and that would be
  a real result; nothing here is tuned toward the favourable answer.

THE MODEL
---------
Latent true class z_i in {1..27} per glitch (the 22 scoreable classes plus the
five volunteer-only morphologies CROWN, HIGHFREQUENCYBURST, LOWFREQUENCYBLIP,
PIZZICATO, 70HZLINE -- a volunteer voting CROWN is informative about what the
glitch is NOT, so they are modelled, not dropped).

    z_i ~ Categorical(pi)
    vote j on glitch i by user u in workflow w:
        P(v_j = c | z_i = k) = lambda_u * M_w(k, c) + (1 - lambda_u) * s_w(c)

    M_w   27 x 27 confusion matrix for workflow tier w -- what an ATTENTIVE
          volunteer in that tier answers given the truth. Rows are supported
          only on that tier's observed menu; cells outside it are exactly zero,
          never smoothed, because the option did not exist.
    s_w   the tier's marginal response distribution -- what an INATTENTIVE
          volunteer answers, ignoring the image.
    lambda_u  in [0,1], user u's probability of being attentive. One scalar
          per volunteer.

WHY THIS PARAMETERISATION
-------------------------
Full Dawid-Skene is a 27x27 matrix per user: 729 x 60,206 = 43.9M parameters
against 10.4M votes, i.e. four parameters per observation. It cannot be fitted;
it would memorise the long tail (half the volunteers cast fewer than 22 votes).

This is the spammer/hammer reduction (Raykar & Yu 2012; cf. Karger, Oh & Shah
2011) with the pooled matrix made per-tier:

    27 x 27 x 8   confusion matrices     5,832 nominal, 3,834 after the menu
                                         mask removes structurally impossible
                                         responses (142 allowed tier-class
                                         cells, not 8 x 27 = 216)
    27 x 8        spammer distributions    142 after the same mask
    60,202        user abilities        60,202   (60,206 in the raw file; 4
                                         voted only on malformed subject ids)
                                       -------
                                        64,178 parameters, 9.96M modelled votes

155 observations per parameter, and the only per-user quantity is a single
scalar that a handful of votes can inform. The per-tier split is the part that
buys the modelling power -- it is where the menu restriction lives -- and it
costs almost nothing because each tier has 191k-2.7M votes behind it.

The alternative reductions (per-user matrices above a vote threshold, Dirichlet
shrinkage below) were rejected because they do not represent the menu
restriction at all, and the menu is the dominant structure in this data.

PRIORS (fixed before EM, never re-estimated, so the EM objective is a fixed
function and monotonicity is a real check rather than a tautology):

    lambda_u ~ Beta(1 + 2.5, 1 + 2.5)      MAP: (sum rho + 2.5)/(n_u + 5)
    M_w(k, .) ~ Dirichlet(1 + 0.5) on the menu       (Jeffreys)
    s_w(.)    ~ Dirichlet(1 + 0.5) on the menu
    pi        ~ Dirichlet(1 + 0.5)

The Beta prior mean is 0.5: a priori a volunteer is as likely inattentive as
attentive. That is the agnostic choice, made before looking at any fit, and it
is the hierarchical shrinkage the tail of one-vote users needs. Its strength,
5 pseudo-votes, is a fifth of the median user's vote count.

ASSUMPTIONS, AND WHERE THEY ARE VIOLATED
----------------------------------------
 * Votes are conditionally independent given z_i. Violated by REPEAT VISITS:
   309,815 (glitch, user) pairs carry more than one classification event. The
   same person's second look is not an independent opinion -- 71% of repeat
   pairs agree. Only the first event per (glitch, user) is kept, by
   Classification_id order, dropping 434,691 rows (4.2% of the stream). This
   is the ONLY place data is discarded, and the count is printed on every run.
 * One label per classification event. Violated by MULTI-SELECT: 57,890
   classification events carry more than one Classification row (120,413 rows;
   one event has all 27 ticked). These are one judgement, not several. Each
   row of an n-label event is given weight 1/n so the event contributes weight
   1 in total. Nothing is discarded.
 * NO SUBSAMPLING ANYWHERE. All 9,963,091 surviving vote rows over all 800,871
   subjects and 60,202 users enter every EM iteration.
 * The class prior pi is GLOBAL by default, not per detector. This is
   deliberate: fitting pi per detector would bake the H1/L1 prior shift into
   the labels, and that shift is one of the things the paper measures.
   Per-detector prevalence is then an OUTPUT (the mean posterior within a
   detector), never an input.
   THE COST IS REAL AND MUST BE READ WITH SECTION 5. A global pi pulls every
   weakly-voted glitch toward the POOLED prevalence, which mechanically
   attenuates any measured prior difference between detectors. `1080Lines` is
   ~10.7% of H1 and 0.07% of L1 under plurality; a global prior will push L1
   glitches with thin evidence toward it. `--prior-groups ifo` fits pi
   separately for H1, L1 and the subjects absent from analysis.pkl, and is run
   as a sensitivity so the regularisation artefact can be told apart from a
   genuine change in the picture. Neither fit is "the answer"; the pair
   brackets it.

The weighted objective maximised is

    F = sum_i log sum_k pi_k prod_j theta_j(k)^{w_j}  +  log priors

and EM on it is monotone; the code asserts that at every iteration.

Output
------
data/ds_labels.pkl, keyed by gravityspy_id, one row per subject in the vote
stream. Never touches data/analysis.pkl, which is read-only here.

Usage:
    python3 label_model.py --seed 0
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from cp_shift import CLASSES_22

# The five volunteer-proposed morphologies with no column in the 22-class score
# matrix. Modelled here (they carry information about what a glitch is not) but
# flagged in the output as non-scoreable. See label_mapping.md 3.1.
VOL_ONLY_CLASSES = ["CROWN", "HIGHFREQUENCYBURST", "LOWFREQUENCYBLIP",
                    "PIZZICATO", "70HZLINE"]
CLASSES_27 = list(CLASSES_22) + VOL_ONLY_CLASSES

REQUIRED_COLS = ["Classification_id", "Subject_id", "User_hash",
                 "Anonymous_user", "Workflow", "Workflow_version",
                 "Timestamp", "Classification"]

# Priors. Fixed constants, set here and not touched again.
ALPHA_LAMBDA = 2.5      # Beta(1+a, 1+b) pseudo-counts, mean 0.5, strength 5
BETA_LAMBDA = 2.5
ALPHA_M = 0.5           # Jeffreys Dirichlet on confusion-matrix rows
ALPHA_S = 0.5           # Jeffreys Dirichlet on spammer distributions
ALPHA_PI = 0.5          # Jeffreys Dirichlet on the class prior

LAMBDA_INIT = 0.8       # every user starts moderately attentive


def note(k, v):
    print(f"  {k:52s} {v:>14,}" if isinstance(v, (int, np.integer))
          else f"  {k:52s} {v:>14}")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_votes(path, cache):
    """
    Read the raw classification stream, verifying every column we rely on.

    No column is substituted for another and no row is dropped here. The cache
    is a byte-for-byte pickle of the parsed CSV; it exists only because bz2
    decompression of 10.4M rows costs ~4 minutes and this script is meant to be
    re-run.
    """
    if cache and os.path.exists(cache):
        vol = pd.read_pickle(cache)
        print(f"loaded parsed cache {cache}  {len(vol):,} rows")
    else:
        t = time.time()
        vol = pd.read_csv(path, low_memory=False)
        print(f"read {path}  {len(vol):,} rows in {time.time()-t:.1f}s")
        if cache:
            vol.to_pickle(cache)
            print(f"cached to {cache}")

    missing = [c for c in REQUIRED_COLS if c not in vol.columns]
    if missing:
        sys.exit(f"volunteer CSV missing columns {missing}; it has "
                 f"{list(vol.columns)}. Refusing to guess. Stopping.")
    nulls = vol[REQUIRED_COLS].isna().sum()
    if nulls.any():
        sys.exit(f"null values in required columns:\n{nulls[nulls > 0]}\n"
                 "Stopping.")
    return vol


def prepare(vol, args):
    """
    Turn the raw stream into integer codes plus per-vote weights.

    Every filtering step is counted and printed. Returns the coded arrays, the
    per-subject/user/workflow lookups, and the audit dict.
    """
    audit = {}
    print("\nVote-stream preparation (every drop counted):")
    audit["rows_raw"] = len(vol)
    note("rows_raw", len(vol))

    # --- Subject_id must be the 10-character gravityspy_id.
    sid = vol.Subject_id.astype(str)
    ok = sid.str.len() == 10
    bad_len = sid[~ok].str.len().value_counts().to_dict()
    audit["rows_malformed_subject_id"] = int((~ok).sum())
    note("rows_dropped_malformed_subject_id", int((~ok).sum()))
    print(f"    their Subject_id lengths: {bad_len}")
    vol = vol[ok].copy()
    vol["Subject_id"] = sid[ok]

    # --- Classification must be inside the 27-label vote taxonomy. If a label
    # turns up that we do not model, stop: silently folding it into an
    # existing class would be a scientific claim, not a data-cleaning step.
    seen = set(vol.Classification.unique())
    unknown = sorted(seen - set(CLASSES_27))
    if unknown:
        sys.exit(f"vote stream contains labels outside CLASSES_27: {unknown}. "
                 "Refusing to merge or drop them silently. Stopping.")
    absent = sorted(set(CLASSES_27) - seen)
    if absent:
        sys.exit(f"classes in CLASSES_27 with zero votes: {absent}. The label "
                 "space does not match the data. Stopping.")
    note("distinct_classes_in_stream", len(seen))

    # --- Workflow tiers.
    wf_ids = sorted(vol.Workflow.unique().tolist())
    audit["n_workflows"] = len(wf_ids)
    note("distinct_workflows", len(wf_ids))

    # --- MULTI-SELECT. One Classification_id spanning several rows is one
    # judgement with several boxes ticked, not several votes. Each row gets
    # weight 1/n so the event contributes 1.
    ev_size = vol.groupby("Classification_id").Classification.transform("size")
    n_multi_rows = int((ev_size > 1).sum())
    n_multi_ev = int((ev_size > 1).groupby(vol.Classification_id).any().sum())
    audit["multi_label_events"] = n_multi_ev
    audit["multi_label_rows"] = n_multi_rows
    note("multi_label_classification_events", n_multi_ev)
    note("rows_in_multi_label_events", n_multi_rows)
    note("max_labels_in_one_event", int(ev_size.max()))
    vol["wt"] = 1.0 / ev_size.to_numpy(float)

    # --- REPEAT VISITS. Keep the first classification EVENT per
    # (Subject_id, User_hash), ordered by Classification_id. All rows of that
    # event survive (a multi-select event keeps all its ticked boxes).
    first_ev = (vol.sort_values("Classification_id")
                   .drop_duplicates(subset=["Subject_id", "User_hash"],
                                    keep="first")
                   .Classification_id)
    keep = vol.Classification_id.isin(set(first_ev))
    n_rep_rows = int((~keep).sum())
    audit["rows_dropped_repeat_visit"] = n_rep_rows
    note("rows_dropped_repeat_visit_same_user_same_glitch", n_rep_rows)
    vol = vol[keep].copy()
    note("rows_kept_for_modelling", len(vol))
    audit["rows_modelled"] = len(vol)
    audit["weight_total"] = float(vol.wt.sum())
    note("total_vote_weight (= classification events)",
         round(float(vol.wt.sum()), 1))

    # --- integer codes
    subj = pd.Index(np.sort(vol.Subject_id.unique()), name="gravityspy_id")
    users = pd.Index(np.sort(vol.User_hash.unique()))
    cls = pd.Index(CLASSES_27)
    wfs = pd.Index(wf_ids)

    sidx = subj.get_indexer(vol.Subject_id).astype(np.int32)
    uidx = users.get_indexer(vol.User_hash).astype(np.int32)
    cidx = cls.get_indexer(vol.Classification).astype(np.int16)
    widx = wfs.get_indexer(vol.Workflow).astype(np.int16)
    for name, a in [("subject", sidx), ("user", uidx), ("class", cidx),
                    ("workflow", widx)]:
        if (a < 0).any():
            sys.exit(f"{name} code lookup failed for {(a < 0).sum()} rows. "
                     "Stopping.")

    note("distinct_subjects", len(subj))
    note("distinct_users", len(users))

    # sorting by subject makes the bincounts cache-friendly
    order = np.argsort(sidx, kind="stable")
    sidx, uidx, cidx, widx = sidx[order], uidx[order], cidx[order], widx[order]
    wt = vol.wt.to_numpy(np.float64)[order]
    wf_of_row = vol.Workflow.to_numpy()[order]
    cls_of_row = vol.Classification.to_numpy()[order]

    return dict(sidx=sidx, uidx=uidx, cidx=cidx, widx=widx, wt=wt,
                subj=subj, users=users, wfs=wfs,
                wf_of_row=wf_of_row, cls_of_row=cls_of_row,
                audit=audit)


def workflow_menus(d):
    """
    The observed label menu of each workflow tier.

    A (tier, class) cell with zero observed votes is treated as structurally
    impossible -- the option was not on the screen -- and is held at exactly
    zero throughout, never smoothed. This is read off the data, not assumed.
    """
    W, K = len(d["wfs"]), len(CLASSES_27)
    cnt = np.zeros((W, K))
    np.add.at(cnt, (d["widx"].astype(int), d["cidx"].astype(int)), d["wt"])
    allowed = cnt > 0
    print("\nWorkflow label menus (classes with any observed vote):")
    tab = pd.DataFrame({
        "workflow": d["wfs"],
        "menu_size": allowed.sum(axis=1),
        "menu_size_ge100_votes": (cnt >= 100).sum(axis=1),
        "vote_weight": cnt.sum(axis=1).round(0).astype(int),
    })
    print(tab.to_string(index=False))
    return allowed, cnt


def workflow_ladder(vol_raw, wfs):
    """
    Recover the tier ORDER empirically rather than assuming it from the id.

    Gravity Spy promotes volunteers up a ladder of workflows. For every user
    who worked in more than one, rank their workflows by the timestamp of
    their first vote there; the mean rank orders the ladder.
    """
    ts = pd.to_datetime(vol_raw.Timestamp.str.replace(" UTC", "", regex=False),
                        format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if ts.isna().any():
        sys.exit(f"{int(ts.isna().sum())} unparseable Timestamps. Stopping.")
    f = (pd.DataFrame({"u": vol_raw.User_hash, "w": vol_raw.Workflow, "t": ts})
           .groupby(["u", "w"], sort=False).t.min().reset_index())
    f["rank"] = f.groupby("u").t.rank(method="dense")
    n = f.groupby("u").size()
    f = f[f.u.isin(set(n[n > 1].index))]
    lad = (f.groupby("w")["rank"].agg(mean_entry_rank="mean", n_users="size")
             .reindex(wfs))
    lad["ladder_position"] = lad.mean_entry_rank.rank(method="dense")
    print("\nWorkflow ladder recovered from user promotion order "
          "(mean rank of first vote, users active in >1 tier):")
    print(lad.round(3).to_string())
    return lad


# --------------------------------------------------------------------------
# EM
# --------------------------------------------------------------------------

def estep_loglik(M_flat, s_flat, lam_row, wcidx, sidx, wt, n_sub, K):
    """
    L[i, k] = sum_j w_j log theta_j(k), accumulated per subject.

    Done one class at a time: the per-vote arrays are 10.4M long, so a dense
    (votes x 27) block would be 2.2 GB. 27 gathers plus 27 bincounts is both
    smaller and faster.
    """
    L = np.zeros((n_sub, K))
    oml = 1.0 - lam_row
    s_row = s_flat[wcidx]
    for k in range(K):
        th = lam_row * M_flat[k][wcidx] + oml * s_row
        np.log(th, out=th)
        th *= wt
        L[:, k] = np.bincount(sidx, weights=th, minlength=n_sub)
    return L


def estats(M_flat, s_flat, lam_row, wcidx, sidx, wt, q, K, n_wc):
    """
    The two expected sufficient statistics that need the JOINT posterior over
    (z_i, t_j), where t_j is the latent attentive/inattentive indicator.

    Getting this wrong is the easy mistake, and an earlier version of this file
    made it: the confusion-matrix statistic is

        E[1(z_i = k) 1(t_j = attentive)]  =  q_i(k) * r_j(k)

    with r_j(k) = P(t_j = att | z_i = k) = lam_u M_w(k, v_j) / theta_j(k). It
    is NOT q_i(k) * rho_j, where rho_j = sum_k' q_i(k') r_j(k') has already
    been marginalised over the class. Substituting rho_j there breaks the EM
    lower bound and the objective then oscillates -- which is exactly what the
    monotonicity check reported before this was fixed.

    rho_j itself IS the right statistic for lambda_u and for the inattentive
    response distribution s_w, since neither is indexed by k.

    Returns (rho, Mstat) with Mstat[k, wc] = sum over votes of
    w_j q_i(k) r_j(k).
    """
    rho = np.zeros(len(wcidx))
    Mstat = np.zeros((K, n_wc))
    oml_s = (1.0 - lam_row) * s_flat[wcidx]
    for k in range(K):
        a = lam_row * M_flat[k][wcidx]
        r = a / (a + oml_s)
        qr = q[sidx, k] * r
        rho += qr
        Mstat[k] = np.bincount(wcidx, weights=wt * qr, minlength=n_wc)
    return rho, Mstat


def run_em(d, allowed, cnt, args, gidx, gnames):
    """
    MAP-EM. Returns (q, pi, M, s, lam, history).

    `gidx` assigns each subject to a prior group; with --prior-groups global
    there is one group, so pi is the usual single class prior.

    The objective is fixed (all priors are constants), so the log-posterior
    must be non-decreasing at every step. That is asserted, not hoped for.
    """
    K, W = len(CLASSES_27), len(d["wfs"])
    G = len(gnames)
    sidx, cidx, widx, uidx, wt = (d["sidx"], d["cidx"], d["widx"], d["uidx"],
                                  d["wt"])
    n_sub, n_usr = len(d["subj"]), len(d["users"])
    rng = np.random.default_rng(args.seed)

    # flat (workflow, class) code so the per-vote gather is one indexing op
    wcidx = (widx.astype(np.int32) * K + cidx.astype(np.int32))
    allowed_flat = allowed.reshape(-1)                      # (W*K,)
    n_wc = W * K

    # --- initialisation: soft vote counts, jittered by the seed to break ties
    q = np.zeros((n_sub, K))
    np.add.at(q, (sidx.astype(int), cidx.astype(int)), wt)
    pi0 = cnt.sum(axis=0)
    pi0 = pi0 / pi0.sum()
    q += 0.1 * pi0[None, :]
    q += rng.uniform(0, 1e-6, size=q.shape)
    q /= q.sum(axis=1, keepdims=True)

    lam = np.full(n_usr, LAMBDA_INIT)
    M = np.zeros((K, n_wc))
    s = np.zeros(n_wc)

    # constant part of the log-posterior from the priors (dropped normalisers
    # are constants; only the parameter-dependent terms matter for monotonicity)
    n_allowed = int(allowed_flat.sum())
    print(f"\nEM: {n_sub:,} subjects x {K} classes, {len(sidx):,} votes, "
          f"{n_usr:,} users, {n_allowed:,} allowed (workflow, class) cells "
          f"[{K * n_allowed:,} confusion-matrix parameters after masking]")
    print(f"seed {args.seed}, max_iter {args.max_iter}, tol {args.tol:g}")

    def mstep(q_, rho_, Mstat):
        Ngk = np.zeros((G, K))
        np.add.at(Ngk, gidx, q_)
        pi_ = (Ngk + ALPHA_PI) / (Ngk.sum(axis=1, keepdims=True)
                                  + K * ALPHA_PI)

        wr = wt * rho_
        num = np.bincount(uidx, weights=wr, minlength=n_usr)
        den = np.bincount(uidx, weights=wt, minlength=n_usr)
        lam_ = (num + ALPHA_LAMBDA) / (den + ALPHA_LAMBDA + BETA_LAMBDA)

        M_ = np.where(allowed_flat[None, :], Mstat + ALPHA_M, 0.0)
        Mv = M_.reshape(K, W, K)
        Mv /= Mv.sum(axis=2, keepdims=True)

        s_ = np.bincount(wcidx, weights=wt * (1.0 - rho_), minlength=n_wc)
        s_ = np.where(allowed_flat, s_ + ALPHA_S, 0.0)
        sv = s_.reshape(W, K)
        sv /= sv.sum(axis=1, keepdims=True)
        return pi_, Mv.reshape(K, n_wc), s_.reshape(-1), lam_

    def log_prior(pi_, M_, s_, lam_):
        a = allowed_flat
        return (ALPHA_PI * np.log(pi_).sum()
                + ALPHA_M * np.log(M_[:, a]).sum()
                + ALPHA_S * np.log(s_[a]).sum()
                + ALPHA_LAMBDA * np.log(lam_).sum()
                + BETA_LAMBDA * np.log1p(-lam_).sum())

    # First M-step from the initial q. There are no parameters yet, so there is
    # nothing to compute r_j(k) from: every vote is provisionally attentive
    # with probability LAMBDA_INIT regardless of class. This is initialisation,
    # not an EM step, so monotonicity is only checked from iteration 2 on.
    Mstat0 = np.zeros((K, n_wc))
    for k in range(K):
        Mstat0[k] = np.bincount(wcidx, weights=wt * LAMBDA_INIT * q[sidx, k],
                                minlength=n_wc)
    pi, M, s, lam = mstep(q, np.full(len(sidx), LAMBDA_INIT), Mstat0)
    del Mstat0

    hist, prev = [], -np.inf
    t0 = time.time()
    converged, violations = False, []
    for it in range(1, args.max_iter + 1):
        lam_row = lam[uidx]
        L = estep_loglik(M, s, lam_row, wcidx, sidx, wt, n_sub, K)
        Lq = L + np.log(pi)[gidx]
        mx = Lq.max(axis=1, keepdims=True)
        ex = np.exp(Lq - mx)
        Z = ex.sum(axis=1, keepdims=True)
        ll = float((mx[:, 0] + np.log(Z[:, 0])).sum())
        obj = ll + log_prior(pi, M, s, lam)
        q = ex / Z

        d_obj = obj - prev
        if it > 1 and d_obj < -abs(obj) * 1e-12 - 1e-6:
            violations.append((it, d_obj))
        hist.append({"iter": it, "loglik": ll, "objective": obj,
                     "delta": d_obj if it > 1 else np.nan,
                     "elapsed_s": time.time() - t0})
        if it % 5 == 1 or it <= 3:
            print(f"  iter {it:4d}  loglik {ll:>18,.2f}  obj {obj:>18,.2f}  "
                  f"delta {d_obj:>14,.4f}  {time.time()-t0:6.1f}s")
        if it > 1 and abs(d_obj) < args.tol * abs(obj):
            converged = True
            print(f"  iter {it:4d}  loglik {ll:>18,.2f}  obj {obj:>18,.2f}  "
                  f"delta {d_obj:>14,.4f}  {time.time()-t0:6.1f}s  CONVERGED")
            break
        prev = obj

        rho, Mstat = estats(M, s, lam_row, wcidx, sidx, wt, q, K, n_wc)
        pi, M, s, lam = mstep(q, rho, Mstat)

    wall = time.time() - t0
    print(f"\nEM finished: {len(hist)} iterations, converged={converged}, "
          f"wall {wall:.1f}s ({wall/len(hist):.2f}s/iter)")
    if violations:
        print(f"  *** OBJECTIVE DECREASED at {len(violations)} iterations: "
              f"{violations[:10]} -- THIS INDICATES AN IMPLEMENTATION ERROR")
    else:
        print("  objective non-decreasing at every iteration (checked)")
    if not converged:
        print(f"  *** did NOT converge to tol {args.tol:g} within "
              f"{args.max_iter} iterations; last delta "
              f"{hist[-1]['delta']:,.6f}")

    # final responsibilities at the converged parameters, for reporting
    rho, _ = estats(M, s, lam[uidx], wcidx, sidx, wt, q, K, n_wc)
    return q, pi, M.reshape(K, W, K), s.reshape(W, K), lam, rho, \
        pd.DataFrame(hist), converged, wall, violations


# --------------------------------------------------------------------------
# Assembly and evaluation
# --------------------------------------------------------------------------

def plurality(d):
    """Naive plurality on the SAME deduplicated stream, for a like-for-like
    comparison. Ties break alphabetically-last, matching build_dataset.py."""
    K = len(CLASSES_27)
    n_sub = len(d["subj"])
    C = np.zeros((n_sub, K))
    np.add.at(C, (d["sidx"].astype(int), d["cidx"].astype(int)), d["wt"])
    tot = C.sum(axis=1)
    # reverse the class axis so argmax's first-index tie-break becomes the
    # alphabetically-last class among CLASSES_27 sorted names
    names = np.array(CLASSES_27)
    order = np.argsort(names)
    Cs = C[:, order][:, ::-1]
    am = Cs.argmax(axis=1)
    lab = names[order][::-1][am]
    top = Cs[np.arange(n_sub), am]
    return lab, tot, top / np.maximum(tot, 1e-12), C


def build_output(d, q, plur_lab, plur_tot, plur_frac, C, ana):
    K = len(CLASSES_27)
    names = np.array(CLASSES_27)
    am = q.argmax(axis=1)
    conf = q[np.arange(len(q)), am]

    is22 = np.array([c in set(CLASSES_22) for c in CLASSES_27])
    q22 = q[:, is22]
    am22_local = q22.argmax(axis=1)
    names22 = names[is22]
    conf22 = q22[np.arange(len(q22)), am22_local]
    mass22 = q22.sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(q * np.log(np.clip(q, 1e-300, None))).sum(axis=1)

    out = pd.DataFrame({
        "gravityspy_id": d["subj"].to_numpy(),
        "ds_label": names[am],
        "ds_conf": conf,
        "ds_scoreable": is22[am],
        "ds_label22": names22[am22_local],
        "ds_conf22": conf22,
        "ds_mass22": mass22,
        "ds_entropy": ent,
        "n_events": plur_tot,
        "n_rows": np.bincount(d["sidx"], minlength=len(d["subj"])),
        "plurality_label": plur_lab,
        "plurality_frac": plur_frac,
    })
    for j, c in enumerate(CLASSES_27):
        out[f"p_{c}"] = q[:, j].astype(np.float32)

    # attach ifo / run / the pipeline's own vol_* columns, read-only
    keep = ["gravityspy_id", "ifo", "run", "vol_label", "vol_votes",
            "vol_frac", "ml_label"]
    out = out.merge(ana[keep], on="gravityspy_id", how="left")
    out["in_analysis"] = out.ifo.notna()

    # Store the label columns as categoricals over ONE shared vocabulary. Not
    # cosmetic: ml_label carries the two O3-only classes (Fast_Scattering,
    # Blip_Low_Frequency) that the vote taxonomy does not, and pandas refuses
    # to compare categoricals whose category sets differ, so per-column
    # categories would silently make `ds_label == ml_label` an error rather
    # than an answer.
    labcols = ["ds_label", "ds_label22", "plurality_label", "vol_label",
               "ml_label"]
    vocab = list(CLASSES_27)
    for c in labcols:
        vocab += [v for v in pd.unique(out[c].dropna()) if v not in vocab]
    dt = pd.CategoricalDtype(categories=vocab)
    for c in labcols:
        out[c] = out[c].astype(dt)
    for c in ["ifo", "run"]:
        out[c] = out[c].astype("category")
    return out


def rule(title):
    print(f"\n{'='*78}\n{title}\n{'='*78}")


def report_fit(M, s, lam, rho, d, allowed, cnt, lad, args, res):
    """0. Did the model fit anything sensible?"""
    rule("0. MODEL FIT")
    K, W = len(CLASSES_27), len(d["wfs"])
    rows = []
    for w in range(W):
        menu = allowed[w]
        # diagonal accuracy of the ATTENTIVE component, restricted to the true
        # classes this tier can actually name. Tiers with small menus are
        # trivially advantaged; menu_size is printed alongside for that reason.
        diag = np.array([M[k, w, k] for k in range(K)])
        rows.append({
            "workflow": d["wfs"][w],
            "ladder_pos": lad.ladder_position.iloc[w],
            "menu_size": int(menu.sum()),
            "vote_weight": float(cnt[w].sum()),
            "mean_diag_on_menu": float(diag[menu].mean()),
            "mean_diag_all_27": float(diag.mean()),
            "mean_rho_attentive": float(np.average(
                rho[d["widx"] == w], weights=d["wt"][d["widx"] == w])),
        })
    t = pd.DataFrame(rows).sort_values("ladder_pos")
    print("Per-workflow confusion matrix, attentive component M_w:")
    print("(mean_diag_on_menu is NOT comparable across tiers -- a 3-class menu")
    print(" is trivially easier than a 27-class one. menu_size shown for that.)")
    print(t.round(4).to_string(index=False))
    t.to_csv(os.path.join(args.results, f"{args.tag}_workflow_fit.csv"),
             index=False)
    res["workflow_fit"] = t


def report_agreement(out, args, res):
    """1. DS argmax versus naive plurality."""
    rule("1. AGREEMENT: DS ARGMAX vs NAIVE PLURALITY")
    n = len(out)
    ag_all = float((out.ds_label == out.plurality_label).mean())
    print(f"all {n:,} vote-stream subjects (plurality recomputed on the same "
          f"deduplicated stream):")
    print(f"  DS argmax == recomputed plurality      {ag_all:.4f}")

    ina = out[out.in_analysis]
    ag_vol = float((ina.ds_label == ina.vol_label).mean())
    ag_pl = float((ina.ds_label == ina.plurality_label).mean())
    pl_vol = float((ina.plurality_label == ina.vol_label).mean())
    print(f"\n{len(ina):,} subjects present in analysis.pkl:")
    print(f"  DS argmax == vol_label (pipeline's)    {ag_vol:.4f}")
    print(f"  DS argmax == recomputed plurality      {ag_pl:.4f}")
    print(f"  recomputed plurality == vol_label      {pl_vol:.4f}   "
          "(differs only through the repeat-visit / multi-select handling)")

    filt = (ina.vol_label.isin(CLASSES_22) & (ina.vol_votes >= args.min_votes)
            & (ina.vol_frac >= args.min_frac))
    f = ina[filt]
    ag_f = float((f.ds_label == f.vol_label).mean())
    print(f"\n{len(f):,} subjects passing the current mv{args.min_votes}/"
          f"mf{args.min_frac} filter:")
    print(f"  DS argmax == vol_label                 {ag_f:.4f}")
    for ifo in ["H1", "L1"]:
        g = f[f.ifo == ifo]
        print(f"    {ifo}: {len(g):>7,} subjects, agreement "
              f"{float((g.ds_label == g.vol_label).mean()):.4f}")

    # where they disagree
    dis = ina[ina.ds_label != ina.vol_label]
    print(f"\nDisagreements on analysis subjects: {len(dis):,} "
          f"({100*len(dis)/len(ina):.2f}%). Top 20 plurality -> DS moves:")
    tr = (dis.groupby(["vol_label", "ds_label"], observed=True).size()
             .rename("n").reset_index().sort_values("n", ascending=False))
    print(tr.head(20).to_string(index=False))
    tr.to_csv(os.path.join(args.results, f"{args.tag}_disagreement_pairs.csv"),
              index=False)

    print("\nDisagreement rate by number of classification events:")
    bins = [0, 1, 2, 4, 9, 19, 10 ** 9]
    lbl = ["1", "2", "3-4", "5-9", "10-19", "20+"]
    ina = ina.copy()
    ina["vbin"] = pd.cut(ina.n_events, bins=bins, labels=lbl)
    b = ina.groupby("vbin", observed=True).apply(
        lambda g: pd.Series({
            "n": len(g),
            "disagree": float((g.ds_label != g.vol_label).mean()),
            "mean_ds_conf": float(g.ds_conf.mean()),
            "mean_plur_frac": float(g.plurality_frac.mean())}),
        include_groups=False)
    print(b.round(4).to_string())

    print("\nDisagreement rate by the highest workflow tier that saw the "
          "glitch:")
    tb = ina.groupby("max_ladder_pos", observed=True).apply(
        lambda g: pd.Series({
            "n": len(g),
            "disagree": float((g.ds_label != g.vol_label).mean()),
            "mean_ds_conf": float(g.ds_conf.mean()),
            "mean_plur_frac": float(g.plurality_frac.mean())}),
        include_groups=False)
    print(tb.round(4).to_string())
    b.to_csv(os.path.join(args.results, f"{args.tag}_disagree_by_votes.csv"))
    tb.to_csv(os.path.join(args.results, f"{args.tag}_disagree_by_tier.csv"))
    res["agreement"] = {"all": ag_all, "in_analysis_vs_vol": ag_vol,
                        "filtered_vs_vol": ag_f}


def report_external(out, args, res):
    """
    1b. An external, non-circular-ish reference: the ML classifier's label.

    CAVEAT, and it is not a small one. The Gravity Spy CNN was TRAINED on
    Gravity Spy volunteer labels, so agreement with `ml_label` is not an
    unbiased measure of label quality -- it is partly a measure of agreement
    with whatever the training pipeline did. It is reported because it is the
    only independent opinion in the data, and because the interesting quantity
    is a DIFFERENCE (does DS agree with it better than plurality does, at the
    SAME glitches?), where the shared bias largely cancels. It is evidence,
    not proof, and no conclusion here rests on it alone.
    """
    rule("1b. AGREEMENT WITH THE ML LABEL (weak external reference)")
    ina = out[out.in_analysis].copy()
    m = ina.ml_label.isin(CLASSES_22)
    ina = ina[m]
    rows = []
    for name, sel in [("all analysis glitches", ina.index),
                      ("passing mv/mf filter",
                       ina.index[ina.vol_label.isin(CLASSES_22)
                                 & (ina.vol_votes >= args.min_votes)
                                 & (ina.vol_frac >= args.min_frac)]),
                      ("failing mv/mf filter",
                       ina.index[~(ina.vol_label.isin(CLASSES_22)
                                   & (ina.vol_votes >= args.min_votes)
                                   & (ina.vol_frac >= args.min_frac))])]:
        g = ina.loc[sel]
        if not len(g):
            continue
        rows.append({"subset": name, "n": len(g),
                     "plurality==ml_label": float(
                         (g.vol_label == g.ml_label).mean()),
                     "ds_argmax==ml_label": float(
                         (g.ds_label == g.ml_label).mean()),
                     "ds_label22==ml_label": float(
                         (g.ds_label22 == g.ml_label).mean())})
    for ifo in ["H1", "L1"]:
        g = ina[ina.ifo == ifo]
        rows.append({"subset": f"all, {ifo}", "n": len(g),
                     "plurality==ml_label": float(
                         (g.vol_label == g.ml_label).mean()),
                     "ds_argmax==ml_label": float(
                         (g.ds_label == g.ml_label).mean()),
                     "ds_label22==ml_label": float(
                         (g.ds_label22 == g.ml_label).mean())})
    t = pd.DataFrame(rows)
    print("restricted to glitches whose ml_label is inside the 22 classes:")
    print(t.round(4).to_string(index=False))
    t.to_csv(os.path.join(args.results, f"{args.tag}_ml_agreement.csv"),
             index=False)
    res["ml_agreement"] = t


def report_selection(out, ana, args, res):
    """2. THE HEADLINE. Does a soft label narrow the H1/L1 selection gap?"""
    rule("2. SELECTION DIFFERENTIAL (headline)")
    tot = ana.groupby("ifo", observed=True).size()
    print("denominator = every glitch in analysis.pkl, including those with "
          "no volunteer vote at all:")
    print(tot.to_string())

    ina = out[out.in_analysis]
    base = ina[ina.vol_label.isin(CLASSES_22) & (ina.vol_votes >= args.min_votes)
               & (ina.vol_frac >= args.min_frac)]
    bn = base.groupby("ifo", observed=True).size().reindex(tot.index).fillna(0)
    bh, bl = bn["H1"] / tot["H1"], bn["L1"] / tot["L1"]
    print(f"\ncurrent filter mv{args.min_votes}/mf{args.min_frac}: "
          f"H1 {bn['H1']:,.0f} ({100*bh:.2f}%)  "
          f"L1 {bn['L1']:,.0f} ({100*bl:.2f}%)  "
          f"ratio {bh/bl:.3f}x  total {int(bn.sum()):,}")

    grids = [0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
             0.99]
    for crit, cname, label in [
        ("ds_conf", "ds_scoreable",
         "A. argmax over all 27 is scoreable AND its posterior >= tau"),
        ("ds_conf22", None,
         "B. best scoreable class, its posterior (over 27) >= tau")]:
        print(f"\n{label}")
        rows = []
        for tau in grids:
            m = out[crit] >= tau
            if cname:
                m &= out[cname]
            k = ina[m.loc[ina.index]]
            kn = k.groupby("ifo", observed=True).size().reindex(tot.index).fillna(0)
            h, l = kn["H1"] / tot["H1"], kn["L1"] / tot["L1"]
            rows.append({"tau": tau, "n_H1": int(kn["H1"]),
                         "pct_H1": 100 * h, "n_L1": int(kn["L1"]),
                         "pct_L1": 100 * l,
                         "ratio_H1_over_L1": h / l if l > 0 else np.nan,
                         "n_total": int(kn.sum())})
        t = pd.DataFrame(rows)
        print(t.round(4).to_string(index=False))
        t.to_csv(os.path.join(args.results,
                              f"{args.tag}_selection_sweep_{crit}.csv"),
                 index=False)
        res[f"sweep_{crit}"] = t

        # matched point: the tau at which H1 retention equals the current
        # filter's. NOT a search for a favourable number -- the criterion is
        # fixed in advance (match H1's count exactly) and whatever L1 does at
        # that tau is the answer. Found in closed form as an order statistic of
        # the H1 confidences, so there is no grid to shop around on.
        elig = ina[ina[cname]] if cname else ina
        h1c = np.sort(elig.loc[elig.ifo == "H1", crit].to_numpy(float))[::-1]
        target = int(bn["H1"])
        if target > len(h1c):
            sys.exit(f"cannot match H1: only {len(h1c):,} eligible H1 "
                     f"glitches but the filter keeps {target:,}. Stopping.")
        tau = float(h1c[target - 1])
        m = out[crit] >= tau
        if cname:
            m &= out[cname]
        k = ina[m.loc[ina.index]]
        kn = k.groupby("ifo", observed=True).size().reindex(tot.index).fillna(0)
        h, l = kn["H1"] / tot["H1"], kn["L1"] / tot["L1"]
        print(f"\n  H1-MATCHED POINT tau = {tau:.3f}:")
        print(f"    H1 {int(kn['H1']):,} ({100*h:.2f}%)  vs filter "
              f"{int(bn['H1']):,} ({100*bh:.2f}%)")
        print(f"    L1 {int(kn['L1']):,} ({100*l:.2f}%)  vs filter "
              f"{int(bn['L1']):,} ({100*bl:.2f}%)")
        print(f"    ratio {h/l:.3f}x  vs filter {bh/bl:.3f}x   "
              f"[{'NARROWS' if h/l < bh/bl else 'DOES NOT NARROW'} the gap]")
        print(f"    total kept {int(kn.sum()):,} vs {int(bn.sum()):,} "
              f"({kn.sum()/bn.sum():.2f}x)")
        res[f"matched_{crit}"] = {"tau": tau, "pct_H1": 100 * h,
                                  "pct_L1": 100 * l, "ratio": h / l,
                                  "n_total": int(kn.sum()),
                                  "filter_ratio": bh / bl,
                                  "filter_total": int(bn.sum())}
    res["baseline"] = {"pct_H1": 100 * bh, "pct_L1": 100 * bl,
                       "ratio": bh / bl, "n_total": int(bn.sum())}


def report_quality(out, args, res):
    """3. Is label confidence still worse at L1 than H1?"""
    rule("3. LABEL QUALITY PARITY")
    ina = out[out.in_analysis].copy()
    v2 = ina[ina.n_events >= 2]
    print("mean plurality agreement (the reason the filter exists) and mean "
          "DS posterior confidence, over analysis glitches with >=2 events:")
    t = v2.groupby("ifo", observed=True).apply(lambda g: pd.Series({
        "n": len(g),
        "mean_plurality_frac": float(g.plurality_frac.mean()),
        "mean_ds_conf": float(g.ds_conf.mean()),
        "median_ds_conf": float(g.ds_conf.median()),
        "mean_ds_mass22": float(g.ds_mass22.mean()),
        "frac_ds_conf_ge_0.9": float((g.ds_conf >= 0.9).mean()),
        "mean_n_events": float(g.n_events.mean()),
    }), include_groups=False)
    print(t.round(4).to_string())
    t.to_csv(os.path.join(args.results, f"{args.tag}_quality_by_ifo.csv"))

    t2 = v2.groupby(["ifo", "run"], observed=True).apply(lambda g: pd.Series({
        "n": len(g),
        "mean_plurality_frac": float(g.plurality_frac.mean()),
        "mean_ds_conf": float(g.ds_conf.mean()),
        "mean_ds_mass22": float(g.ds_mass22.mean()),
        "mean_n_events": float(g.n_events.mean()),
        "mean_max_tier": float(g.max_ladder_pos.mean()),
    }), include_groups=False)
    print("\nby detector x run:")
    print(t2.round(4).to_string())
    t2.to_csv(os.path.join(args.results, f"{args.tag}_quality_by_ifo_run.csv"))
    res["quality"] = t


def report_users(lam, rho, d, lad, args, res):
    """4. Sanity-check the user model."""
    rule("4. USER ABILITY MODEL")
    n_usr = len(d["users"])
    nv = np.bincount(d["uidx"], weights=d["wt"], minlength=n_usr)
    print(f"{n_usr:,} users. Estimated attentiveness lambda_u:")
    qs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    print("  quantiles " + "  ".join(
        f"p{p}={np.percentile(lam, p):.3f}" for p in qs))
    print(f"  mean {lam.mean():.4f}   vote-weighted mean "
          f"{np.average(lam, weights=nv):.4f}")
    print(f"  fraction below 0.2 (near-spammers) {float((lam < 0.2).mean()):.4f}"
          f"   above 0.8 {float((lam > 0.8).mean()):.4f}")

    from scipy.stats import spearmanr
    r_all = spearmanr(lam, nv)
    big = nv >= 10
    r_big = spearmanr(lam[big], nv[big])
    print(f"\n  Spearman(lambda, n_votes) all users     {r_all.statistic:+.4f} "
          f"(p={r_all.pvalue:.2g})")
    print(f"  Spearman(lambda, n_votes) n_votes >= 10 {r_big.statistic:+.4f} "
          f"(p={r_big.pvalue:.2g})  n={int(big.sum()):,}")
    print("  (users with few votes are shrunk toward the Beta(3.5,3.5) prior "
          "mean 0.5, so a positive correlation is expected by construction; "
          "the >=10 row is the one to read.)")

    print("\n  lambda by vote-count decile (users with >= 10 votes):")
    dec = pd.qcut(nv[big], 10, labels=False, duplicates="drop")
    dt = pd.DataFrame({"decile": dec, "lam": lam[big], "nv": nv[big]}) \
        .groupby("decile").agg(n_users=("lam", "size"),
                               median_votes=("nv", "median"),
                               mean_lambda=("lam", "mean"))
    print(dt.round(4).to_string())

    # ability by the top ladder tier the user ever reached
    lp = lad.ladder_position.to_numpy()
    row_pos = lp[d["widx"]]
    top_pos = np.zeros(n_usr)
    np.maximum.at(top_pos, d["uidx"], row_pos)
    ut = pd.DataFrame({"top_tier": top_pos, "lam": lam, "nv": nv})
    g = ut.groupby("top_tier").agg(n_users=("lam", "size"),
                                   median_votes=("nv", "median"),
                                   mean_lambda=("lam", "mean"),
                                   median_lambda=("lam", "median"))
    print("\n  lambda by the highest ladder position the user ever reached:")
    print(g.round(4).to_string())
    r_t = spearmanr(top_pos, lam)
    print(f"  Spearman(top ladder position, lambda) {r_t.statistic:+.4f} "
          f"(p={r_t.pvalue:.2g})")
    mono = g.mean_lambda.is_monotonic_increasing
    print(f"  tiers order monotonically in mean lambda: {mono}"
          + ("" if mono else "   <-- THEY DO NOT. See the table above."))
    g.to_csv(os.path.join(args.results, f"{args.tag}_ability_by_tier.csv"))
    dt.to_csv(os.path.join(args.results, f"{args.tag}_ability_by_decile.csv"))
    res["ability_by_tier"] = g
    res["lambda_tier_monotone"] = bool(mono)


def report_prior(out, pi, gnames, args, res):
    """5. Class prevalence, DS versus naive, by detector."""
    rule("5. CLASS PRIOR")
    print("READ WITH CARE. With --prior-groups global the fitted pi is pooled "
          "over both detectors,\nso every thinly-voted glitch is pulled toward "
          "the POOLED prevalence. That mechanically\nshrinks any measured "
          "H1/L1 prior difference. The --prior-groups ifo run is the "
          "sensitivity.")
    print(f"  this run: --prior-groups {args.prior_groups}, groups {gnames}")
    ina = out[out.in_analysis]
    v2 = ina[ina.n_events >= 2]
    pcols = [f"p_{c}" for c in CLASSES_27]
    rows = {}
    for ifo in ["H1", "L1"]:
        g = v2[v2.ifo == ifo]
        rows[f"{ifo}_DS_soft"] = 100 * g[pcols].to_numpy(float).mean(axis=0)
        vc = g.vol_label.value_counts(normalize=True).reindex(CLASSES_27)
        rows[f"{ifo}_naive"] = 100 * vc.fillna(0).to_numpy()
    t = pd.DataFrame(rows, index=CLASSES_27)
    for gi, gn in enumerate(gnames):
        t[f"fitted_pi_{gn}"] = 100 * pi[gi]
    t["H1_over_L1_DS"] = t.H1_DS_soft / t.L1_DS_soft.replace(0, np.nan)
    t["H1_over_L1_naive"] = t.H1_naive / t.L1_naive.replace(0, np.nan)
    t = t.sort_values("H1_DS_soft", ascending=False)
    print(f"percent of each detector's glitches (>=2 events, n_H1="
          f"{int((v2.ifo == 'H1').sum()):,}, n_L1="
          f"{int((v2.ifo == 'L1').sum()):,}).\n"
          "DS_soft = mean posterior; naive = share of vol_label pluralities.")
    print(t.round(3).to_string())
    t.to_csv(os.path.join(args.results, f"{args.tag}_class_prior.csv"))
    res["prior"] = t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", default="data/volunteer/classifications.csv.bz2")
    ap.add_argument("--cache", default="data/_votes_cache.pkl",
                    help="parsed-CSV cache; '' to disable")
    ap.add_argument("--analysis", default="data/analysis.pkl",
                    help="READ ONLY: for ifo/run and the existing vol_* cols")
    ap.add_argument("--out", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default="ds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--tol", type=float, default=1e-9,
                    help="relative change in the log-posterior")
    ap.add_argument("--min-votes", type=int, default=5,
                    help="the existing filter, for comparison only")
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--prior-groups", default="global",
                    choices=["global", "ifo"],
                    help="'global' fits one class prior over all subjects; "
                         "'ifo' fits one per detector (plus one for subjects "
                         "absent from analysis.pkl). See the module docstring "
                         "and section 5 -- 'global' regularises toward the "
                         "pooled prevalence and attenuates prior shift, 'ifo' "
                         "assumes it.")
    args = ap.parse_args()

    os.makedirs(args.results, exist_ok=True)
    t_start = time.time()
    print(f"seed {args.seed}")

    vol_raw = load_votes(args.votes, args.cache or None)
    lad = workflow_ladder(vol_raw, sorted(vol_raw.Workflow.unique()))
    d = prepare(vol_raw, args)
    del vol_raw
    allowed, cnt = workflow_menus(d)

    ana = pd.read_pickle(args.analysis)
    if ana.gravityspy_id.duplicated().any():
        sys.exit("analysis.pkl has duplicated gravityspy_id. Stopping.")

    # prior groups
    if args.prior_groups == "global":
        gnames = ["all"]
        gidx = np.zeros(len(d["subj"]), dtype=np.int64)
    elif args.prior_groups == "ifo":
        ifo = (pd.Series(d["subj"]).map(
            ana.set_index("gravityspy_id").ifo).fillna("absent"))
        gnames = sorted(ifo.unique())
        gidx = pd.Index(gnames).get_indexer(ifo).astype(np.int64)
    else:
        sys.exit(f"unknown --prior-groups {args.prior_groups}. Stopping.")
    print(f"\nclass prior fitted per group: {gnames} "
          f"(sizes {np.bincount(gidx).tolist()})")

    (q, pi, M, s, lam, rho, hist, converged, wall,
     violations) = run_em(d, allowed, cnt, args, gidx, gnames)
    hist.to_csv(os.path.join(args.results, f"{args.tag}_em_trace.csv"),
                index=False)

    plur_lab, plur_tot, plur_frac, C = plurality(d)
    out = build_output(d, q, plur_lab, plur_tot, plur_frac, C, ana)

    # highest / mean workflow-ladder position among the glitch's voters, used
    # to ask whether DS-vs-plurality disagreements sit where the label menu
    # was most restrictive
    lp = lad.ladder_position.to_numpy()
    row_pos = lp[d["widx"]]
    n_sub = len(d["subj"])
    mx = np.zeros(n_sub)
    np.maximum.at(mx, d["sidx"], row_pos)
    sw = np.bincount(d["sidx"], weights=row_pos * d["wt"], minlength=n_sub)
    tw = np.bincount(d["sidx"], weights=d["wt"], minlength=n_sub)
    out["max_ladder_pos"] = mx
    out["mean_ladder_pos"] = sw / np.maximum(tw, 1e-12)

    # ---------------- reporting ----------------
    res = {}
    report_fit(M, s, lam, rho, d, allowed, cnt, lad, args, res)
    report_agreement(out, args, res)
    report_external(out, args, res)
    report_selection(out, ana, args, res)
    report_quality(out, args, res)
    report_users(lam, rho, d, lad, args, res)
    report_prior(out, pi, gnames, args, res)

    rule("RUN SUMMARY")
    summary = {
        "seed": args.seed,
        "prior_groups": args.prior_groups,
        "em_iterations": len(hist),
        "em_converged": converged,
        "em_wall_seconds": round(wall, 1),
        "em_objective_violations": len(violations),
        "final_objective": hist.objective.iloc[-1],
        "final_loglik": hist.loglik.iloc[-1],
        "votes_raw": d["audit"]["rows_raw"],
        "votes_modelled": d["audit"]["rows_modelled"],
        "rows_dropped_repeat_visit": d["audit"]["rows_dropped_repeat_visit"],
        "rows_malformed_subject_id": d["audit"]["rows_malformed_subject_id"],
        "multi_label_events": d["audit"]["multi_label_events"],
        "subjects": len(d["subj"]),
        "users": len(d["users"]),
        "subsampled": False,
        "baseline_pct_H1": res["baseline"]["pct_H1"],
        "baseline_pct_L1": res["baseline"]["pct_L1"],
        "baseline_ratio": res["baseline"]["ratio"],
        "matched_tau": res["matched_ds_conf"]["tau"],
        "matched_pct_H1": res["matched_ds_conf"]["pct_H1"],
        "matched_pct_L1": res["matched_ds_conf"]["pct_L1"],
        "matched_ratio": res["matched_ds_conf"]["ratio"],
        "lambda_tier_monotone": res["lambda_tier_monotone"],
    }
    for k, v in summary.items():
        print(f"  {k:34s} {v}")
    pd.Series(summary).rename("value").to_csv(
        os.path.join(args.results, f"{args.tag}_summary.csv"))
    pd.Series(d["audit"]).rename("value").to_csv(
        os.path.join(args.results, f"{args.tag}_vote_audit.csv"))

    out.to_pickle(args.out)
    print(f"\nWrote {args.out}  {len(out):,} rows x {len(out.columns)} cols "
          f"({os.path.getsize(args.out)/1e6:.1f} MB)")
    print(f"total wall {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
