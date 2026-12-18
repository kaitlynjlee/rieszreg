"""Pilot: does each candidate DGP order the methods the way AIMS.md predicts?

The measure is the RMSE of alpha-hat against alpha0 on a fixed test set of
20,000 fresh draws from the DGP, so it estimates the L2(P) error of alpha-hat,
which is what the Riesz loss targets. For a binary treatment, A is integrated
out exactly given X, using alpha-hat(1, x), alpha-hat(0, x) and pi(x), so the
only Monte Carlo noise in the measure comes from X. It is also reported on the
weak-overlap rows of the test set alone: min(pi, 1 - pi) < 0.05 for the ATE,
pi < 0.05 for the TSM, |alpha0| > 3 for the shift.

The one-step estimator uses sample splitting: every nuisance is tuned and
fit on a training sample of n, and psi-hat = mean[m(mu-hat) + alpha-hat
(Y - mu-hat)] is computed on an independent estimation sample of n, with an
influence-function SE and a 95% Wald interval. One XGBoost outcome regression
per replicate (the task "outcome") is shared by every alpha-hat, so a
method's gap to the oracle, which plugs in alpha0, is the cost of estimating
alpha alone. The true psi0 is exact for a binary treatment and a 4M-draw
Monte Carlo integral otherwise (dgp.true_psi).

This is the design of results/pilot_cv5, and its training and estimation
samples are the same, so the replicates pair. results/pilot_cf5 used 5-fold
cross-fitting on the training sample alone instead (psi-hat averaged over
all n out-of-fold predictions, nuisances tuned inside each fold), at about
4-5 times the cost; its record label is "crossfit5".

Blocks (see dgp.py for the DGPs):
  ate        ATE at n = 1000, claims 1 and 2. Plug-ins (XGBoost and main-terms
             logistic regression, each unclipped and clipped at 0.01 and 0.05)
             and five Riesz learners.
  tsm        TSM at A = 1, n in {250, 1000, 4000}, claim 3. rieszboost with the
             squared, the KL and the bounded squared loss (alpha-hat in
             (0, BSQ_HI)), all three added or kept on 2026-12-16. Before that
             the block also ran the XGBoost plug-in, riesznet, krrr,
             forestriesz and classif_aug (split_v3 reps 0-99).
  tsm_align  TSM at A = 1, n = 1000, on the weak-overlap alignment ladder: claim 3
             where psi-hat depends on alpha-hat.
  shift      Additive shift by 0.5, n = 1000, claim 1. The classification density
             ratio (unclipped and clipped at 0.01 and 0.05) and three Riesz
             learners.
  att        ATT at n = 1000, on the ATE block's DGPs outside the alignment
             ladder, with the ATE block's methods.
  localshift LASE of the shift by 0.5 among units with A < 0 (dgp.THRESHOLD),
             n = 1000, with the shift block's methods.
The ATT and the LASE are ratios: the package fits the representer of the
numerator, and the one-step estimator divides by the mean of the
denominator (see load_psi). steps10 is an ATE and ATT DGP meant for
rieszboost (see dgp._steps10).
The ATE block has two forests: AugForestRieszRegressor (augforestriesz), the
package's recommended forest, and ForestRieszRegressor (forestriesz), the
ForestRiesz of Chernozhukov et al. (2022). Results up to 2026-10-21 also had
a plug-in tuned on the Riesz loss (plugin_xgb_rl); its result files are
still on disk but no block lists it, so the summary ignores them.

Every block also has classif_aug, the generic classification method
(fit_classif_aug): one XGBoost classifier on the package's augmented rows
separates observed points from positive- and negative-weight generated
points, and alpha-hat = (p+ - p-) / p0. It needs nothing estimand-specific,
so it is the comparator for "a generic density-ratio estimate of alpha0",
next to each block's estimand-specific plug-in. It gets the same capped
variants as the Riesz learners, and is reported capped.

Every Riesz learner also gets clipped variants, <method>_clip01 and
<method>_clip05: |alpha-hat| capped at the largest |alpha-hat| a plug-in
can reach when its probability is clipped to [c, 1 - c], 1 / c for a binary
treatment (see _clip_alpha). The fit and its tuning are unchanged; only the
predictions are clipped. For Riesz tasks run before these variants existed,
the summary derives them for psi-hat from the stored alpha-hat; their
alpha-hat RMSE needs a rerun.

For every alpha-hat the summary also reports, on the estimation sample:
  * the remainder mean[(alpha-hat - alpha0)(mu0 - mu-hat)], which is the bias
    of the one-step estimator given the fits, overall and the part from the 10%
    of units with the largest |alpha0|;
  * the semi-oracle: the one-step estimator with the true mu and that
    alpha-hat. Its bias is zero, so it shows each alpha-hat's variance cost
    alone.

Tuning, the same for every learner: 5-fold cross-validation on the
training sample. Each setting is fit on four folds and scored on the fifth,
and the setting with the smallest mean held-out loss is refit on the whole
training sample. The estimation sample plays no part in it.
The loss is the squared Riesz loss for Riesz learners (`score`), log loss
for the classifiers, and squared error for the outcome and exposure models.
XGBoost early-stops on the held-out fold, and the refit uses the mean
stopping iteration. The earlier results (results/pilot) tuned on a single
20% split, which picked noisy winners from large grids. The datasets are the
same, so the two sets of results pair replicate by replicate.

Each (block, dgp, n, rep, method) is one task and writes one JSON file,
plus one .npz of its predictions on the estimation sample, so a rerun fills
only the gaps. Results go to $RIESZ_SIM_OUT/split_v3
(default: results/split_v3), the DGPs of 2026-11-30 (dgp.OUTCOME_VERSION 3:
no doubled logits, mu half linear). Every task of the run is new, since the
logits changed as well as mu. Set RIESZ_SIM_RUN=split_p15 to summarize the
first 15-covariate run (doubled logits, 2026-11-07), =final_split for the
5-covariate final run (dgp.py before 2026-11-07), =pilot_cf5 for the
cross-fitting pilot, or =pilot_cv5 for the earlier split pilot.

Usage:
  python pilot.py run --blocks ate tsm shift --reps 0:20 --jobs 9
  python pilot.py run --reps 0:50 --shard 3/8 --jobs 32   # one of 8 array tasks
  python pilot.py run --refit --reps 0:200 --jobs 9    # add new variants to finished Riesz tasks
  python pilot.py summarize
  python pilot.py summarize --compare results/pilot_cv5   # also pair with the sample-splitting run
"""

from __future__ import annotations

import _env  # noqa: F401  (threads and import paths; must precede numpy)

import argparse
import itertools
import json
import os
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import dgp as D

HERE = Path(__file__).resolve().parent
# Set RIESZ_SIM_OUT to put results elsewhere, e.g. cluster scratch storage, and
# RIESZ_SIM_RUN to summarize an earlier run (split_p15, final_split, pilot_cf5, pilot_cv5). The
# default is the current design's run, so its results never mix with another design's.
OUT = Path(os.environ.get("RIESZ_SIM_OUT", HERE / "results")) / os.environ.get("RIESZ_SIM_RUN", "split_v3")
BASE_SEED = 20261020
SEED = 0
N_TEST = 20_000
VALID_FRAC = 0.2   # the learners' own early-stopping split, inside each fit
K = 5              # tuning folds

BLOCKS = {
    "ate": dict(
        estimand="ATE", ns=[1000],
        dgps=["overlap_g05", "overlap_g1", "overlap_g2", "overlap_g3", "tail_feature",
              "bulk_feature", "logistic", "smooth", "step", "sparse50", "additive", "interaction",
              "steps10", "hard_unshared_1", "mix33_1", "mix67_1", "hard_shared_1",
              "hard_unshared_2", "mix33_2", "mix67_2", "hard_shared_2"],
        methods=["plugin_xgb", "plugin_logit", "rieszboost", "riesznet", "krrr", "riesztree",
                 "augforestriesz", "forestriesz", "classif_aug"]),
    "tsm": dict(
        estimand="TSM", ns=[250, 1000, 4000],
        dgps=["additive", "additive_g2", "interaction"],
        # Only the loss ladder from 2026-12-16 on. split_v3's reps 0-99 also hold
        # plugin_xgb, riesznet, krrr, forestriesz and classif_aug.
        methods=["rieszboost", "rieszboost_kl", "rieszboost_bsq"]),
    "tsm_align": dict(
        estimand="TSM", ns=[1000],
        dgps=["hard_unshared_2", "mix33_2", "mix67_2", "hard_shared_2"],
        methods=["plugin_xgb", "rieszboost", "rieszboost_kl", "classif_aug"]),
    "shift": dict(
        estimand="SHIFT", ns=[1000],
        dgps=list(D.SHIFT),
        methods=["plugin_classif", "rieszboost", "riesznet", "krrr", "classif_aug"]),
    "att": dict(
        estimand="ATT", ns=[1000],
        dgps=["overlap_g05", "overlap_g1", "overlap_g2", "overlap_g3", "tail_feature",
              "bulk_feature", "logistic", "smooth", "step", "sparse50", "additive", "interaction",
              "steps10"],
        methods=["plugin_xgb", "plugin_logit", "rieszboost", "riesznet", "krrr", "riesztree",
                 "augforestriesz", "forestriesz", "classif_aug"]),
    "localshift": dict(
        estimand="LOCALSHIFT", ns=[1000],
        dgps=list(D.SHIFT),
        methods=["plugin_classif", "rieszboost", "riesznet", "krrr", "classif_aug"]),
    # Claim 4 (PLAN.md): a Riesz super learner against a plug-in super learner
    # with the same four learner families (superlearner.py). The datasets are
    # the ATE block's overlap_g1 replicates (sample_data ignores the block).
    "sl": dict(
        estimand="ATE", ns=[1000],
        dgps=["overlap_g1"],
        methods=["riesz_sl", "plugin_sl", "outcome_sl"]),
    # The same comparison for the other estimands (added 2026-12-17): the ATT
    # on the ATE's datasets, the shift and LASE on shift_skew's (one dataset
    # per replicate for both). The shifts first ran on shift_gauss (100-rep
    # pilot, results/claim4), where the log density ratio is linear in a and
    # m(x), so the kernel logistic plug-in is close to the true model; the
    # user chose shift_skew instead on 2026-12-17: its gamma noise has a lower
    # edge, so r = 0 (alpha0 = -1, log r = -inf) for 16% of units, which no
    # smooth log-odds fit can produce.
    "sl_att": dict(
        estimand="ATT", ns=[1000],
        dgps=["overlap_g1"],
        methods=["riesz_sl", "plugin_sl", "outcome_sl"]),
    "sl_shift": dict(
        estimand="SHIFT", ns=[1000],
        dgps=["shift_skew"],
        methods=["riesz_sl", "plugin_sl", "outcome_sl"]),
    "sl_localshift": dict(
        estimand="LOCALSHIFT", ns=[1000],
        dgps=["shift_skew"],
        methods=["riesz_sl", "plugin_sl", "outcome_sl"]),
}
SL_METHODS = ("riesz_sl", "plugin_sl")
# Outcome models: "outcome" (tuned XGBoost, every block) and "outcome_sl" (the
# claim-4 outcome super learner, added 2026-12-18 at the user's request). A
# block lists "outcome_sl" among its methods to get it; load_psi then scores
# each super learner's alpha-hat with both, the second as variant "<v>+osl".
OUTCOME_METHODS = ("outcome", "outcome_sl")
# Estimands with a continuous exposure: alpha-hat is evaluated at the observed
# (A, X), not as the pair (alpha-hat(1, x), alpha-hat(0, x)).
CONTINUOUS = ("SHIFT", "LOCALSHIFT")


def _grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


# Grids. The first two replicates put riesznet's learning rate, riesztree's
# leaf count and XGBoost's learning rate on an edge, and rieszboost split
# between the edges of depth and the L2 penalty, so those grids were widened
# before the pilot. Each Riesz learner's fixed settings follow ../lee_schuler_10cov: the
# L2 leaf penalty and subsample of rieszboost_l2, which damp the drift of
# alpha-hat where one arm is missing. Learning rates are fixed where early
# stopping already trades them against the number of trees or epochs.
#
# Second move, after the 50-replicate pilot (shares of fits at the low / high
# edge, pooled over blocks):
#   * XGBoost, every use (outcome, propensity, classifier): learning rate 0.3,
#     the top, in 35-68%; outcome depth 5, the top, in 27-64%. Learning rate
#     {0.03, 0.1, 0.3} -> {0.03, 0.1, 0.3, 1.0}; depth {1, 2, 3, 5} -> {1, 2, 3, 5, 8}.
#   * rieszboost: L2 penalty 1 in 23-36% and 100 in 44-51%, both edges;
#     depth 7, the top, in 13-23%. Penalty -> {0, 1, 10, 100, 1000} (0 is a
#     hard limit); depth -> {1, 2, 3, 5, 8}.
#   * riesznet: learning rate 1e-3 in 27-32% and 1e-2 in 34-45%, both edges.
#     -> {3e-4, 1e-3, 3e-3, 1e-2, 3e-2}.
#   * krrr: length scale 2x median, the top, in 48%. -> {0.25, ..., 8}.
#   * riesztree: 4 leaves, the bottom, in 100%. That was a tie, not an edge:
#     max_leaf_nodes did nothing under depthwise growth (see _riesztree).
#     Now leafwise, {3, ..., 64} leaves x minimum leaf size {5, 20, 50}.
#   * ForestRiesz: leaf size 5, the bottom, in 37%. -> {1, 2, 5, ..., 100}
#     (1 is a hard limit).
# Third move, after the 5-fold CV run (results/pilot_cv5; share of fits at each
# edge, by block):
#   * riesztree: minimum leaf 50, the top, in 66% (ATE). -> {5, 20, 50, 100, 200};
#     64 leaves chosen in 1%, dropped.
#   * rieszboost: L2 penalty 1000, the top, in 28-43% (rieszboost_kl 27-40%);
#     1 chosen in 6-11%. -> {0, 10, 100, 1000, 10000}, same size (0 is a hard limit).
#   * krrr: length scale 0.25x median, the bottom, in 18% (ATE); 8x in 0-1% (ATE)
#     but 2x in 52% (shift). -> {0.125, ..., 8}: one step down, 8 kept.
#   * riesznet: learning rate 3e-4, the bottom, in 17% (ATE) and 29% (shift).
#     -> {1e-4, ..., 3e-2}.
#   * AugForestRieszRegressor is new to the pilot. Its default minimum leaf
#     is 50 ("leaves of a few rows give very noisy alpha-hat"); the grid
#     spans 5 to 200 around it, the range ForestRiesz and riesztree used.
#     100 trees, bootstrap and every feature at each split (max_features =
#     1.0), its defaults, are fixed. ForestRiesz keeps its grid: it picked
#     1 (a hard limit) in 15% and 100 in 5%.
# Fourth move, for the final run, after pilot_cf5 (share of fits at each edge,
# by block; an edge counts at 15% or more):
#   * rieszboost: L2 penalty 10^4, the top, in 19% (shift), 9-11% elsewhere.
#     -> {0, 10, ..., 10^5}; 0 is a hard limit. The grid grows from 25 to 30
#     settings: depth 1 is a hard limit and is chosen in 26% (ATE), and
#     depth 8 can't go (depth 5, below it, in 43% for the TSM).
#   * riesznet: learning rate 1e-4, the bottom, in 19-20% (ATE, ATT); 3e-2, the
#     top, in 25% (LASE). -> {3e-5, ..., 1e-1}, both ends.
#   * riesztree: 3 leaves, the bottom, in 17% and minimum leaf 5, the bottom,
#     in 16% (ATT). Leaves -> {2, ..., 24} (2 is a hard limit; 32 was chosen
#     in at most 2%); minimum leaf -> {2, 5, ..., 200}.
#   * XGBoost's learning rate 1, the top, in 21-22% (propensity, ATT and TSM)
#     is exempt: XGBoost caps it at 1. Depth 1 is a hard limit too.
# Fifth move, 2026-11-07: rieszboost now tunes its learning rate, {0.05, 0.2},
#   as the XGBoost plug-ins do (theirs kept picking the top of its grid). L2
#   penalties 10^5 and 10^4 were chosen in 0% and 9% of final_split fits,
#   dropped (10^3, now the top, was chosen in 25%: check it in the pilot).
#   40 settings, but the 0.2 fits stop in about a quarter of the rounds, so the
#   cost is below the old 30. Depth 8 -> 7 (8 was chosen in 4%; depth 1, a hard
#   limit, in 13% of final_split fits and 26% in the ATE block of pilot_cf5, kept).
# Sixth move, 2026-11-30, with the half-linear mu (dgp.OUTCOME_VERSION 3):
#   the outcome model's learning rate 0.03, the bottom, in 15-35% of fits (100
#   replicates of the ATE outcome model on four DGPs; 1-7% under the old mu).
#   The outcome model gets its own grid, "xgb_outcome", {0.01, ..., 1.0}; the
#   propensity, classif_aug and plugin_classif keep "xgb", where 0.01 was
#   never chosen (0 of 12 fits in a timing check). The edge may be a near-tie
#   rather than a sign of a better setting below: in 6 outcome fits the best
#   CV MSE at each rate from 0.01 to 0.3 differed by 1-2%, 0.01 won once (by
#   0.4%, mu-hat RMSE 0.829 -> 0.826), and 1.0 was clearly worse. Check the
#   stored scores in the pilot. The tuning fits' tree cap goes from 2000 to
#   4000 (XGB_MAX_TREES): at 0.03 they stopped at up to about 860 trees, so
#   0.01 needs up to about 2600 (the cap costs nothing where early stopping
#   ends a fit first). The outcome task takes about 2.5 times as long; it was
#   12% of split_p15's 464 core-hours for 100 replicates, so the same pilot
#   costs about 550.
XGB_MAX_TREES = 4000
GRIDS = {
    "xgb": _grid(max_depth=[1, 2, 3, 5, 8], learning_rate=[0.03, 0.1, 0.3, 1.0]),
    "xgb_outcome": _grid(max_depth=[1, 2, 3, 5, 8], learning_rate=[0.01, 0.03, 0.1, 0.3, 1.0]),
    "rieszboost": _grid(max_depth=[1, 2, 3, 5, 7], reg_lambda=[0.0, 10.0, 100.0, 1000.0],
                        learning_rate=[0.05, 0.2]),
    "riesznet": _grid(learning_rate=[3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]),
    "krrr": _grid(length_scale_mult=[0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]),
    "riesztree": _grid(max_leaf_nodes=[2, 3, 4, 6, 8, 12, 16, 24], min_samples_leaf=[2, 5, 20, 50, 100, 200]),
    "augforestriesz": _grid(min_samples_leaf=[5, 10, 20, 50, 100, 200]),
    "forestriesz": _grid(min_samples_leaf=[1, 2, 5, 10, 20, 50, 100]),
}
GRIDS["rieszboost_kl"] = GRIDS["rieszboost"]
GRIDS["rieszboost_bsq"] = GRIDS["rieszboost"]
# Grids moved for one estimand by the edge rule. Additive shift, rieszboost
# (claim-4 pilot, sl_shift, 2026-12-17): learning rate 0.2, the top, in 64% of
# fits with the risk still falling by 7 SE of one fit's CV risk, and lambda =
# 1000, the top, in 58% with a fall of 1.1 SE. The learning rates shift up one
# step (0.05, never better there, out; 0.8 in) and lambda gains 10000.
# split_v3's shift block (done before) used GRIDS["rieszboost"].
GRIDS_BY_ESTIMAND = {
    ("rieszboost", "SHIFT"): _grid(max_depth=[1, 2, 3, 5, 7], reg_lambda=[0.0, 10.0, 100.0, 1000.0, 10000.0],
                                   learning_rate=[0.2, 0.8]),
}


def grid_for(method, estimand):
    return GRIDS_BY_ESTIMAND.get((method, estimand), GRIDS[method])


# ------------------------------------------------------------- data ---

def sample_data(dgp_name, n, rep):
    """The training sample, its tuning folds, and a second set of folds that
    only pilot_cf5's nested tuning used. The sample and the tuning folds are
    those of results/pilot_cv5 (the 20% split of results/pilot is still
    drawn, to keep the random stream in place)."""
    rng = np.random.default_rng([BASE_SEED, zlib.crc32(dgp_name.encode()), n, rep])
    d = D.DGPS[dgp_name].draw(n, rng)
    rng.random(n)
    cf = rng.permutation(np.arange(n) % K)
    inner = rng.permutation(np.arange(n) % K)
    return d, cf, inner


def est_data(dgp_name, n, rep):
    """The estimation sample: n fresh draws, independent of the training
    sample, on which the one-step estimator is evaluated (as in pilot_cv5)."""
    return D.DGPS[dgp_name].draw(n, np.random.default_rng([BASE_SEED, zlib.crc32(dgp_name.encode()), n, rep, 1]))


def _tune(grid, fit_score):
    """K-fold CV over a grid. fit_score(setting, fit_rows, held_rows) returns
    (held-out score, higher is better; anything to keep, e.g. an early-stopping
    iteration). Returns the best setting, every setting's mean score, and the
    best setting's per-fold extras."""
    scores, extras = [], []
    for s in grid:
        res = [fit_score(s, k) for k in range(K)]
        scores.append(float(np.mean([r[0] for r in res])))
        extras.append([r[1] for r in res])
    i = int(np.argmax(scores))
    return grid[i], scores, extras[i]


def test_data(dgp_name, estimand):
    """Fixed per DGP, so every replicate and method is scored on the same rows."""
    g = D.DGPS[dgp_name]
    d = g.draw(N_TEST, np.random.default_rng([BASE_SEED, zlib.crc32(dgp_name.encode()), 0, 10**6]))
    X, a = d[g.covariates].to_numpy(), d["A"].to_numpy()
    alpha0 = g.true_alpha(estimand, a, X)
    if estimand in CONTINUOUS:
        return d, alpha0, np.abs(alpha0) > 3, None
    pi = g.propensity(X)
    # Where alpha0 is large: both tails for the ATE, pi near 1 for the ATT
    # (alpha0(0, x) = -pi / (1 - pi)), pi near 0 for the TSM.
    weak = (np.minimum(pi, 1 - pi) if estimand == "ATE" else 1 - pi if estimand == "ATT" else pi) < 0.05
    return d, alpha0, weak, pi


def _estimand(estimand, covs):
    from rieszreg import ATE, ATT, TSM, AdditiveShift, LocalShift
    if estimand == "ATE":
        return ATE(treatment="A", covariates=tuple(covs))
    if estimand == "ATT":
        return ATT(treatment="A", covariates=tuple(covs))
    if estimand == "TSM":
        return TSM(level=1.0, treatment="A", covariates=tuple(covs))
    if estimand == "LOCALSHIFT":
        return LocalShift(delta=D.DELTA, threshold=D.THRESHOLD, treatment="A", covariates=tuple(covs))
    return AdditiveShift(delta=D.DELTA, treatment="A", covariates=tuple(covs))


# --------------------------------------------------------- learners ---
# A Riesz learner is make(estimand, covs, n_train, train, **setting) -> unfitted estimator.

# The upper bound of rieszboost_bsq's alpha-hat, used on the TSM only: the cap of
# the TSM's reference plug-in, 1 / 0.01 (_alpha_cap("TSM", 0.01)). The TSM's
# alpha0 = A / pi lies in [0, inf), and above 100 on 1.2% of additive_g2's
# covariate law (pi < 0.01), none of additive's or interaction's.
BSQ_HI = 100.0


def _rieszboost(loss):
    """rieszboost with the squared loss (identity link), the KL loss (exp link,
    alpha-hat > 0), or the bounded squared loss (squared loss through a scaled
    sigmoid link, alpha-hat in (0, BSQ_HI)); the three are the TSM's loss ladder."""
    def make(est, covs, train, max_depth, reg_lambda, learning_rate):
        from rieszboost import RieszBooster
        from rieszreg import BoundedSquaredLoss, KLLoss, SquaredLoss
        lossf = {"squared": SquaredLoss, "kl": KLLoss,
                 "bsq": lambda: BoundedSquaredLoss(lo=0.0, hi=BSQ_HI)}[loss]()
        return RieszBooster(estimand=est, loss=lossf,
                            n_estimators=3000, learning_rate=learning_rate, max_depth=max_depth,
                            reg_lambda=reg_lambda, subsample=0.8, early_stopping_rounds=50,
                            validation_fraction=VALID_FRAC, n_jobs=1, random_state=SEED)
    return make


def _riesznet(est, covs, train, learning_rate):
    from riesznet import RieszNet
    return RieszNet(estimand=est, hidden_sizes=(64, 64), activation="elu", learning_rate=learning_rate,
                    weight_decay=1e-3, epochs=300, batch_size=64, early_stopping_rounds=10,
                    validation_fraction=VALID_FRAC, snapshot_epochs=[], n_jobs=1, random_state=SEED)


def _median_distance(train, covs):
    Z = train[["A"] + covs].to_numpy()[:500]
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    return float(np.median(d[np.triu_indices(len(Z), 1)]))


def _krrr(est, covs, train, length_scale_mult):
    from krrr import Gaussian, KernelRieszRegressor
    return KernelRieszRegressor(estimand=est, kernel=Gaussian(length_scale=length_scale_mult * _median_distance(train, covs)),
                                validation_fraction=VALID_FRAC, random_state=SEED)


def _riesztree(est, covs, train, max_leaf_nodes, min_samples_leaf):
    # Leafwise growth: under the default depthwise policy riesztree ignores
    # max_leaf_nodes (as documented), so with max_depth=None every setting of
    # the v1 and v2 grids grew the same full tree, and the "edge" CV kept
    # choosing was the first of a tie.
    from riesztree import RieszTreeRegressor
    return RieszTreeRegressor(estimand=est, growth_policy="leafwise", max_depth=None,
                              max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                              random_state=SEED)


def _augforestriesz(est, covs, train, min_samples_leaf):
    from forestriesz import AugForestRieszRegressor
    return AugForestRieszRegressor(estimand=est, min_samples_leaf=min_samples_leaf, n_jobs=1, random_state=SEED)


def _forestriesz(est, covs, train, min_samples_leaf):
    # The published ForestRiesz (EconML GRF on the original rows, treatment-
    # indicator sieve, splits on covariates), with its published defaults.
    from forestriesz import ForestRieszRegressor
    return ForestRieszRegressor(estimand=est, min_samples_leaf=min_samples_leaf, n_jobs=1, random_state=SEED)


RIESZ = {"rieszboost": _rieszboost("squared"), "rieszboost_kl": _rieszboost("kl"),
         "rieszboost_bsq": _rieszboost("bsq"), "riesznet": _riesznet,
         "krrr": _krrr, "riesztree": _riesztree, "augforestriesz": _augforestriesz,
         "forestriesz": _forestriesz}


# A fit function takes (method, estimand, train, folds, covs, tuned=None) and
# returns (predict, selected setting, CV score of every setting, tuned). It
# tunes over folds unless tuned, the last item of an earlier call's return,
# is given; then it only fits. predict(df) maps each variant to alpha-hat at
# (A, X) for a shift, and to (alpha-hat(1, x), alpha-hat(0, x)) for a binary
# treatment.

def fit_riesz(method, estimand, train, folds, covs, tuned=None):
    cols = ["A"] + covs
    est = _estimand(estimand, covs)

    def fit_score(s, k):
        part = train[folds != k]
        m = RIESZ[method](est, covs, part, **s).fit(part[cols])
        return float(m.score(train[folds == k][cols])), None
    if tuned is None:
        best, scores, _ = _tune(grid_for(method, estimand), fit_score)
    else:
        best, scores = tuned, None
    m = RIESZ[method](est, covs, train, **best).fit(train[cols])

    def predict(df):
        Z = df[cols]
        if estimand in CONTINUOUS:
            alpha = m.predict(Z)
        else:
            alpha = (m.predict(Z.assign(A=1.0)), m.predict(Z.assign(A=0.0)))
        out = {method: alpha}
        for c in CLIPS:
            out[f"{method}_clip{str(c)[2:]}"] = _clip_alpha(estimand, alpha, c)
        return out
    return predict, best, scores, best


CLIPS = (0.01, 0.05)


def _alpha_cap(estimand, c):
    """The largest |alpha-hat| of a plug-in whose probability is clipped to
    [c, 1 - c]: 1 / c for the ATE and TSM, (1 - c) / c for the ATT (pi / (1 -
    pi)) and the LASE (the odds itself, for t <= a < t + delta), and
    (1 - c) / c - 1 for the shift classifier (100, 99 and 98 at c = 0.01)."""
    if estimand == "SHIFT":
        return (1 - c) / c - 1.0
    return (1 - c) / c if estimand in ("ATT", "LOCALSHIFT") else 1.0 / c


def _clip_alpha(estimand, alpha, c):
    """A Riesz learner's alpha-hat with |alpha-hat| capped at the plug-in's cap
    at c. The cap catches the drift where an arm is missing (alpha-hat(1, x)
    to +inf, alpha-hat(0, x) to -inf). Unlike a full clip to the plug-in's
    range, it does not raise alpha-hat(1, x) to 1 / (1 - c) or set the TSM's
    alpha-hat(0, x) to 0. On results/pilot_cv5 that inner bound was active on
    up to 55% of rows, and it made psi-hat resolved worse in 9 of 138 cells
    (the shared-feature rungs) and better in none. The cap alone was never
    resolved worse.
    The cap is the same for both arms, so it applies to alpha-hat at the
    observed (A, X) as it is."""
    cap = _alpha_cap(estimand, c)
    if estimand in CONTINUOUS:
        return np.clip(alpha, -cap, cap)
    return tuple(np.clip(v, -cap, cap) for v in alpha)


def _xgb_tuned(make, X, y, folds, score, tuned=None, grid="xgb"):
    """Tune an XGBoost model by K-fold CV over GRIDS[grid], early-stopping on
    the held-out fold; fit on everything with the mean stopping iteration of
    the best setting.
    score(y_true, model, X_held) is higher-is-better. With tuned = (best,
    n_trees) from an earlier call, skip the tuning and only fit. Returns the
    model, the setting, every setting's CV score and tuned."""
    if tuned is None:
        def fit_score(s, k):
            f, h = folds != k, folds == k
            m = make(n_estimators=XGB_MAX_TREES, early_stopping_rounds=20, **s)
            m.fit(X[f], y[f], eval_set=[(X[h], y[h])], verbose=False)
            return score(y[h], m, X[h]), m.best_iteration + 1
        best, scores, iters = _tune(GRIDS[grid], fit_score)
        tuned = (best, int(round(np.mean(iters))))
    else:
        scores = None
    best, n_trees = tuned
    return make(n_estimators=n_trees, **best).fit(X, y), best, scores, tuned


def _neg_log_loss(y, m, X):
    from sklearn.metrics import log_loss
    return -log_loss(y, m.predict_proba(X)[:, 1], labels=[0, 1])


def _xgb_propensity(train, folds, covs, tuned=None):
    import xgboost as xgb

    def make(**kw):
        return xgb.XGBClassifier(n_jobs=1, random_state=SEED, **kw)
    return _xgb_tuned(make, train[covs], train["A"], folds, _neg_log_loss, tuned)


def _plugin_alpha(estimand, pi):
    """(alpha(1, x), alpha(0, x)) implied by a propensity score."""
    if estimand == "ATE":
        return 1 / pi, -1 / (1 - pi)
    if estimand == "ATT":
        return np.ones_like(pi), -pi / (1 - pi)
    return 1 / pi, np.zeros_like(pi)


def fit_plugin_binary(method, estimand, train, folds, covs, tuned=None):
    if method == "plugin_xgb":
        m, best, scores, tuned = _xgb_propensity(train, folds, covs, tuned)
    else:
        from sklearn.linear_model import LogisticRegression
        m, best, scores = LogisticRegression(C=1e6, max_iter=2000).fit(train[covs], train["A"]), {}, []

    def predict(df):
        pi = m.predict_proba(df[covs])[:, 1]
        out = {method: _plugin_alpha(estimand, np.clip(pi, 1e-12, 1 - 1e-12))}
        for c in CLIPS:
            out[f"{method}_clip{str(c)[2:]}"] = _plugin_alpha(estimand, np.clip(pi, c, 1 - c))
        return out
    return predict, best, scores, tuned


def fit_plugin_classif(method, estimand, train, folds, covs, tuned=None):
    """Density ratio by classification, as in ../lee_schuler_10cov_shift: an
    XGBoost classifier of observed rows (A, X), labelled 1, against shifted rows
    (A + delta, X), labelled 0. The classes are balanced, so the odds
    (1 - p) / p estimate r(a, x) = p(a - delta | x) / p(a | x), and alpha =
    r - 1 (for the LASE, 1(a < t + delta) r - 1(a < t); see dgp.ShiftDGP).
    The folds are by unit, so both rows of a unit fall in the same fold.
    Tuned by held-out log loss, with p-hat also clipped to [c, 1 - c] as for
    the propensity plug-in."""
    import xgboost as xgb
    cols = ["A"] + covs
    Z = train[cols]
    X = pd.concat([Z, Z.assign(A=Z["A"] + D.DELTA)], ignore_index=True)
    y = np.r_[np.ones(len(Z)), np.zeros(len(Z))]

    def make(**kw):
        return xgb.XGBClassifier(n_jobs=1, random_state=SEED, **kw)
    m, best, scores, tuned = _xgb_tuned(make, X, y, None if folds is None else np.r_[folds, folds],
                                        _neg_log_loss, tuned)

    def predict(df):
        p = m.predict_proba(df[cols])[:, 1]
        a = df["A"].to_numpy()

        def alpha(r):
            return r - 1.0 if estimand == "SHIFT" else (a < D.THRESHOLD + D.DELTA) * r - (a < D.THRESHOLD)
        out = {method: alpha((1 - p) / np.clip(p, 1e-12, None))}
        for c in CLIPS:
            q = np.clip(p, c, 1 - c)
            out[f"{method}_clip{str(c)[2:]}"] = alpha((1 - q) / q)
        return out
    return predict, best, scores, tuned


def _classif_aug_pools(estimand, df, covs):
    """The three pools of the generic classification method, from the
    package's own augmentation of df (so any finite-evaluation estimand works
    unchanged). est.augment emits, per unit, the observed point W_i
    (is_original = 1) and each generated point a_j(O_i) with coefficient
    c_j(O_i) = -potential_deriv_coef; a generated point equal to W_i shares its
    row, and duplicate points within a unit have their coefficients summed.
    Each augmented row becomes up to two classifier rows:
      class 0, weight 1         if it is the observed point;
      class 1, weight c         if c > 0  (the positive pool, density q+);
      class 2, weight |c|       if c < 0  (the negative pool, density q-).
    Returns (features, label, weight, unit index)."""
    aug = _estimand(estimand, covs).augment(df[["A"] + covs].to_numpy())
    c = -aug.potential_deriv_coef
    parts = [(aug.is_original > 0, 0, np.ones(len(c))), (c > 0, 1, c), (c < 0, 2, -c)]
    F = np.vstack([aug.features[m] for m, _, _ in parts])
    y = np.concatenate([np.full(m.sum(), k) for m, k, _ in parts])
    w = np.concatenate([wt[m] for m, _, wt in parts])
    unit = np.concatenate([aug.origin_index[m] for m, _, _ in parts])
    return pd.DataFrame(F, columns=["A"] + covs), y, w, unit


def fit_classif_aug(method, estimand, train, folds, covs, tuned=None):
    """The generic classification method: alpha0 = dQ/dP_W, with Q(B) =
    E[sum_j c_j(O) 1{a_j(O) in B}], estimated as a ratio of class
    probabilities. One XGBoost classifier separates the observed points
    (class 0) from the generated points with positive weights (class 1) and
    with negative weights (class 2), each generated row carrying sample
    weight |c_j(O_i)| (_classif_aug_pools). The weights are raw, not
    balanced: each pool's total weight is then n Q+(W), n Q-(W) and n, so
    the Bayes posteriors are proportional to q+, q- and p_W and

        alpha-hat = (p1 - p2) / p0

    with no prior correction. An estimand whose weights are all positive
    (the TSM) has no class 2, and the classifier is binary.

    Nothing is estimand-specific: the same code covers the ATE, ATT, TSM,
    shift and LASE through est.augment. In particular, an identity term
    (a_j(o) = w, as -alpha(A, X) in the shift) is not subtracted analytically:
    its pool has the law of W, and the classifier has to learn p2 = p0.

    Tuning is the plug-ins': the XGBoost grid, 5-fold CV with early stopping
    on the held-out fold, scored by held-out weighted log loss, and a refit
    on all units with the mean stopping iteration. The folds are by unit, so
    a unit's observed and generated rows fall in the same fold. The variants
    cap |alpha-hat| exactly as for the Riesz learners (_clip_alpha)."""
    import xgboost as xgb
    from sklearn.metrics import log_loss
    cols = ["A"] + covs
    X, y, w, unit = _classif_aug_pools(estimand, train, covs)
    classes = np.unique(y)              # [0, 1, 2], or [0, 1] when no weight is negative
    yk = np.searchsorted(classes, y)    # XGBoost wants labels 0..K-1

    def make(**kw):
        return xgb.XGBClassifier(n_jobs=1, random_state=SEED, **kw)

    if tuned is None:
        f_unit = folds[unit]

        def fit_score(s, k):
            f, h = f_unit != k, f_unit == k
            m = make(n_estimators=XGB_MAX_TREES, early_stopping_rounds=20, **s)
            m.fit(X[f], yk[f], sample_weight=w[f], eval_set=[(X[h], yk[h])],
                  sample_weight_eval_set=[w[h]], verbose=False)
            score = -log_loss(yk[h], m.predict_proba(X[h]), sample_weight=w[h], labels=np.arange(len(classes)))
            return score, m.best_iteration + 1
        best, scores, iters = _tune(GRIDS["xgb"], fit_score)
        tuned = (best, int(round(np.mean(iters))))
    else:
        scores = None
    best, n_trees = tuned
    m = make(n_estimators=n_trees, **best).fit(X, yk, sample_weight=w)

    def alpha_at(Z):
        p = m.predict_proba(Z[cols])
        num = p[:, 1] - (p[:, 2] if len(classes) == 3 else 0.0)
        return num / np.clip(p[:, 0], 1e-12, None)

    def predict(df):
        Z = df[cols]
        alpha = alpha_at(Z) if estimand in CONTINUOUS else (alpha_at(Z.assign(A=1.0)), alpha_at(Z.assign(A=0.0)))
        out = {method: alpha}
        for c in CLIPS:
            out[f"{method}_clip{str(c)[2:]}"] = _clip_alpha(estimand, alpha, c)
        return out
    return predict, best, scores, tuned


def fit_outcome(estimand, train, folds, covs, tuned=None):
    """The outcome regression mu-hat(a, x), shared by every alpha-hat in a
    replicate: XGBoost on (A, X), tuned by held-out squared error. Returns
    predict(df) -> (mu-hat(A, X), m(mu-hat)(X)), the second being
    mu-hat(1, X) - mu-hat(0, X) for the ATE, mu-hat(1, X) for the TSM,
    mu-hat(A + delta, X) - mu-hat(A, X) for the shift, and those times A (ATT)
    or 1(A < t) (LASE) for the ratio estimands' numerators."""
    import xgboost as xgb
    cols = ["A"] + covs

    def make(**kw):
        return xgb.XGBRegressor(n_jobs=1, random_state=SEED, **kw)

    def neg_mse(y, m, X):
        return -float(np.mean((np.asarray(y) - m.predict(X)) ** 2))
    m, best, scores, tuned = _xgb_tuned(make, train[cols], train["Y"], folds, neg_mse, tuned,
                                        grid="xgb_outcome")

    def predict(df):
        return outcome_functional(estimand, m.predict, df[cols])
    return predict, best, scores, tuned


def outcome_functional(estimand, f, Z):
    """(mu-hat(A, X), m(mu-hat)(X)) at Z's rows for an outcome model f(Z)."""
    mu = f(Z)
    if estimand == "ATE":
        return mu, f(Z.assign(A=1.0)) - f(Z.assign(A=0.0))
    if estimand == "TSM":
        return mu, f(Z.assign(A=1.0))
    if estimand == "ATT":
        return mu, Z["A"].to_numpy() * (f(Z.assign(A=1.0)) - f(Z.assign(A=0.0)))
    if estimand == "LOCALSHIFT":
        return mu, (Z["A"].to_numpy() < D.THRESHOLD) * (f(Z.assign(A=Z["A"] + D.DELTA)) - mu)
    return mu, f(Z.assign(A=Z["A"] + D.DELTA)) - mu


# ------------------------------------------------------------- tasks ---

def task_path(block, dgp_name, n, rep, method):
    return OUT / block / dgp_name / f"n{n}" / f"rep{rep:03d}_{method}.json"


def _done(task):
    """A task is done when its result file exists. An outcome task from before
    mu0 was stored (needed for the remainder and the semi-oracle), or fit to
    another outcome than dgp.py's (its stored OUTCOME_VERSION or sigma differs;
    tasks from before they were stored had version 1 and sigma 1), is redone.
    Y is drawn after X and A, so the Riesz tasks do not depend on mu."""
    path = task_path(*task)
    if not path.exists():
        return False
    if task[4] in OUTCOME_METHODS:
        npz = path.with_suffix(".npz")
        if not npz.exists():
            return False
        z = np.load(npz)
        stored = (int(z["outcome_version"]) if "outcome_version" in z.files else 1,
                  float(z["sigma"]) if "sigma" in z.files else 1.0)
        return "mu0" in z.files and stored == (D.OUTCOME_VERSION, D.SIGMA)
    return True


def _mkdir(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _outcome_task(estimand, dgp_name, train, folds, est, covs, method="outcome", xgb_tuned=None):
    """Tune and fit mu-hat on the training sample; store on the estimation
    sample what the one-step estimator and the oracle need: mu-hat, m(mu-hat)
    and the truth. method "outcome" is the tuned XGBoost every block uses;
    "outcome_sl" is the outcome super learner of the claim-4 blocks
    (superlearner.fit_outcome_sl). Returns (record fields, arrays)."""
    g = D.DGPS[dgp_name]
    if method == "outcome_sl":
        from superlearner import fit_outcome_sl
        predict, info = fit_outcome_sl(estimand, train, folds, covs, xgb_tuned)
    else:
        predict, best, scores, tuned = fit_outcome(estimand, train, folds, covs)
    mu, m_mu = predict(est)
    X, a = est[covs].to_numpy(), est["A"].to_numpy()
    mu0, m0 = D._mu(a, X), D.m_mu0(estimand, a, X)
    arrays = {"y": est["Y"].to_numpy(), "mu": mu, "m_mu": m_mu, "alpha0": g.true_alpha(estimand, a, X),
              "mu0": mu0, "m_mu0": m0, "w": D.denominator(estimand, a),
              "sigma": np.array(g.sigma), "outcome_version": np.array(D.OUTCOME_VERSION)}
    fields = {"rows": [], "rmse_mu": float(np.sqrt(np.mean((mu - mu0) ** 2))),
              "rmse_m_mu": float(np.sqrt(np.mean((m_mu - m0) ** 2)))}
    if method == "outcome_sl":
        fields.update(info)
    else:
        fields.update(best=best, n_trees=tuned[1], grid=GRIDS["xgb_outcome"], scores=scores)
    return fields, arrays


def _alpha_rows(alphas, dgp_name, estimand, test, covs, alpha0, weak, pi):
    """Test-set error of each alpha-hat variant: {variant: {rmse, rmse_weak,
    max_abs_alpha_hat}}. For a binary treatment A is integrated out given X:
    E[(alpha-hat - alpha0)^2 | X]."""
    out = {}
    for v, a in alphas.items():
        if pi is None:
            sq, big = (a - alpha0) ** 2, np.abs(a).max()
        else:
            g, X = D.DGPS[dgp_name], test[covs].to_numpy()
            e1 = a[0] - g.true_alpha(estimand, np.ones(len(X)), X)
            e0 = a[1] - g.true_alpha(estimand, np.zeros(len(X)), X)
            sq, big = pi * e1**2 + (1 - pi) * e0**2, max(np.abs(a[0]).max(), np.abs(a[1]).max())
        out[v] = {"rmse": float(np.sqrt(sq.mean())),
                  "rmse_weak": float(np.sqrt(sq[weak].mean())) if weak.any() else None,
                  "max_abs_alpha_hat": float(big)}
    return out


def run_task(block, dgp_name, n, rep, method, refit=False):
    """refit: reuse the setting a finished Riesz task chose by CV, refit it and
    rewrite its results with every current variant (e.g. the clipped ones).
    The record keeps the tuning's grid, scores and seconds."""
    path = task_path(block, dgp_name, n, rep, method)
    estimand = BLOCKS[block]["estimand"]
    t0 = time.time()
    old = json.loads(path.read_text()) if refit else None
    try:
        train, folds, _ = sample_data(dgp_name, n, rep)
        est = est_data(dgp_name, n, rep)
        covs = D.DGPS[dgp_name].covariates
        if method in OUTCOME_METHODS:
            # The outcome super learner reuses the XGBoost setting that the
            # block's own outcome task chose on the same data, folds and grid.
            xp = task_path(block, dgp_name, n, rep, "outcome")
            xr = json.loads(xp.read_text()) if method == "outcome_sl" and xp.exists() else {}
            xgb_tuned = (xr["best"], xr["n_trees"]) if "n_trees" in xr else None
            fields, arrays = _outcome_task(estimand, dgp_name, train, folds, est, covs, method, xgb_tuned)
            np.savez(_mkdir(path).with_suffix(".npz"), **arrays)
            rec = {"block": block, "dgp": dgp_name, "n": n, "rep": rep, "method": method, **fields,
                   "design": "split", "seconds": time.time() - t0}
            path.write_text(json.dumps(rec))
            return path, False, rec["seconds"]
        test, alpha0, weak, pi = test_data(dgp_name, estimand)
        if method in SL_METHODS:
            from superlearner import fit_sl as fit
        else:
            fit = (fit_riesz if method in RIESZ else fit_classif_aug if method == "classif_aug" else
                   fit_plugin_classif if method == "plugin_classif" else fit_plugin_binary)
        # A refit (--refit) reuses the setting a finished task chose.
        predict, best, scores, tuned = fit(method, estimand, train, folds, covs, old["best"] if old else None)
        if old:
            scores = old["scores"]
        # alpha-hat at the observed (A, X) of the estimation sample, for the one-step estimator.
        a_est = est["A"].to_numpy()
        on_est = {v: (a if estimand in CONTINUOUS else a_est * a[0] + (1 - a_est) * a[1])
                  for v, a in predict(est).items()}
        np.savez(_mkdir(path).with_suffix(".npz"), **on_est)
        rows = [{"variant": v, **r} for v, r in
                _alpha_rows(predict(test), dgp_name, estimand, test, covs, alpha0, weak, pi).items()]
        rec = {"block": block, "dgp": dgp_name, "n": n, "rep": rep, "method": method, "rows": rows,
               "best": best, "grid": None if method in SL_METHODS else GRIDS["xgb"] if method.startswith("plugin_") or method == "classif_aug" else grid_for(method, estimand),
               "scores": scores, "seconds": time.time() - t0}
        if not old and isinstance(tuned, tuple):  # an XGBoost plug-in or classif_aug: (setting, number of trees)
            rec["n_trees"] = tuned[1]
        if method in SL_METHODS:  # each member's setting, CV scores, weight and seconds
            rec.update(tuned)
        if old:
            rec.update(grid=old["grid"], seconds=old["seconds"], refit_seconds=time.time() - t0,
                       refit_of={r["variant"]: r["rmse"] for r in old["rows"]})
    except Exception:
        rec = {"block": block, "dgp": dgp_name, "n": n, "rep": rep, "method": method,
               "error": traceback.format_exc(), "seconds": time.time() - t0}
        if old:  # keep the finished task's record
            print(f"refit failed, kept the old record: {path}\n{rec['error']}", flush=True)
            return path, True, rec["seconds"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return path, "error" in rec, rec["seconds"]


# Rough relative cost, so the slowest tasks start first.
COST = {"riesz_sl": 40, "plugin_sl": 10, "outcome_sl": 12, "classif_aug": 3, "riesznet": 10, "rieszboost": 6, "rieszboost_kl": 6, "rieszboost_bsq": 6, "augforestriesz": 3, "forestriesz": 3, "krrr": 3, "outcome": 2}


def cmd_run(args):
    lo, hi = map(int, args.reps.split(":"))
    tasks = [(b, g, n, r, m) for b in args.blocks for g in BLOCKS[b]["dgps"] for n in BLOCKS[b]["ns"]
             for r in range(lo, hi) for m in ["outcome"] + BLOCKS[b]["methods"]
             if (not args.methods or m in args.methods) and (not args.dgps or g in args.dgps)]
    if args.shard:
        # A fixed slice for one array task: the same task lands in the same
        # shard on every submission, whatever the other arguments.
        k, n_shards = map(int, args.shard.split("/"))
        tasks = [t for t in tasks if zlib.crc32(repr(t).encode()) % n_shards == k]
    if args.refit:
        # Finished Riesz tasks whose results predate a variant (e.g. the clipped ones).
        def stale(t):
            if t[4] not in RIESZ or not _done(t):
                return False
            rec = json.loads(task_path(*t).read_text())
            return "error" not in rec and f"{t[4]}_clip01" not in {r["variant"] for r in rec["rows"]}
        tasks = [t for t in tasks if stale(t)]
    else:
        tasks = [t for t in tasks if args.overwrite or not _done(t)]
    tasks.sort(key=lambda t: -COST.get(t[4], 1) * t[2])
    print(f"{len(tasks)} {'refit ' if args.refit else ''}tasks on {args.jobs} processes", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for fut in as_completed([pool.submit(run_task, *t, refit=args.refit) for t in tasks]):
            path, err, sec = fut.result()
            done += 1
            if err or done % 20 == 0 or done == len(tasks):
                print(f"[{done}/{len(tasks)} {time.time() - t0:6.0f}s] {'ERROR ' if err else ''}"
                      f"{path.relative_to(OUT)} {sec:.0f}s", flush=True)


# --------------------------------------------------------- summaries ---

def load():
    # Only methods still in a block, so a dropped method's old files are ignored.
    recs = [r for r in (json.loads(p.read_text()) for p in OUT.rglob("*.json"))
            if r["method"] in ["outcome"] + BLOCKS[r["block"]]["methods"]]
    errs = [r for r in recs if "error" in r]
    rows = [{**{k: r[k] for k in ("block", "dgp", "n", "rep", "method", "seconds")}, **row}
            for r in recs if "error" not in r for row in r["rows"]]
    return pd.DataFrame(rows), recs, errs


def _mean_mcse(x):
    x = x.dropna()
    return f"{x.mean():.3f} ({x.std(ddof=1) / np.sqrt(len(x)):.3f})" if len(x) > 1 else f"{x.mean():.3f}"


def paired(df, a, b, col="rmse"):
    """Mean of rmse[a] - rmse[b] over replicates, its Monte Carlo SE, and z."""
    w = df.pivot_table(index="rep", columns="variant", values=col)
    if a not in w or b not in w:
        return None
    d = (w[a] - w[b]).dropna()
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)


# The contrasts AIMS.md makes predictions about, as (block, a, b): rmse[a] -
# rmse[b], negative when a is better.
RIESZ_ATE = ["rieszboost", "riesznet", "krrr", "riesztree", "augforestriesz", "forestriesz"]


# The cap each Riesz learner is reported with: the clipping level of the
# block's reference plug-in (the XGBoost propensity clipped at 0.01 for the
# ATE and TSM, at 0.05 for the ATT; 0.05 for the shift and the LASE).
# classif_aug's alpha-hat is a ratio of probabilities with no clip of its
# own, so it is capped the same way (CAPPED).
CAPPED = (*RIESZ, "classif_aug")
CAP = {"ate": "01", "tsm": "01", "tsm_align": "01", "att": "05", "shift": "05", "localshift": "05", "sl": "01",
       "sl_att": "05", "sl_shift": "05", "sl_localshift": "05"}


def headline(m, block):
    """The variant a Riesz learner is reported by: its |alpha-hat| capped at
    the bound of the block's reference plug-in (CAP). Uncapped, the few
    replicates where alpha-hat drifts dominate every mean: riesznet in most
    blocks (AIMS.md section 6), rieszboost on the ATT and the shift (final_split,
    2026-10-28). The user chose this rule on 2026-10-28; before, only riesznet
    was capped. classif_aug is capped too (CAPPED). Other methods are
    returned as they are."""
    return f"{m}_clip{CAP[block]}" if m in CAPPED else m


CONTRASTS = list(dict.fromkeys(
    [("ate", headline(m, "ate"), "plugin_xgb_clip01") for m in RIESZ_ATE]
    + [("ate", "plugin_logit", "plugin_xgb_clip01")]
    # Clipping alpha-hat, against the same learner unclipped and against the
    # plug-in clipped to the same bounds.
    + [(b, f"{m}_clip{c}", ref)
       for b, ms in [("ate", RIESZ_ATE), ("tsm", ["rieszboost", "rieszboost_kl"]), ("tsm_align", ["rieszboost", "rieszboost_kl"])]
       for m in ms for c in ("01", "05") for ref in (m, f"plugin_xgb_clip{c}")]
    + [("shift", f"{m}_clip{c}", ref) for m in ("rieszboost", "riesznet", "krrr") for c in ("01", "05")
       for ref in (m, f"plugin_classif_clip{c}")]
    + [("tsm", headline(m, "tsm"), "plugin_xgb_clip01") for m in ("riesznet", "krrr", "forestriesz")]
    + [(b, a, ref) for b in ("tsm", "tsm_align")
       for a, ref in [("rieszboost_kl", "rieszboost"), ("rieszboost_kl", "plugin_xgb_clip01"),
                      ("rieszboost", "plugin_xgb_clip01")]]
    # The bounded squared loss, against the other two losses and the plug-in.
    + [("tsm", "rieszboost_bsq", ref) for ref in ("rieszboost", "rieszboost_kl", "plugin_xgb_clip01")]
    + [("shift", headline(m, "shift"), ref) for ref in ("plugin_classif", "plugin_classif_clip05")
       for m in ("rieszboost", "riesznet", "krrr")]
    # The ratio estimands, against the same references as the ATE and the shift.
    + [("att", headline(m, "att"), "plugin_xgb_clip05") for m in RIESZ_ATE]
    + [("att", "plugin_logit", "plugin_xgb_clip05")]
    + [("localshift", headline(m, "localshift"), ref) for ref in ("plugin_classif", "plugin_classif_clip05")
       for m in ("rieszboost", "riesznet", "krrr")]
    # The generic classification method (classif_aug), capped, against the
    # block's reference plug-in: the estimand-specific propensity model for a
    # binary treatment, the binary shift classifier for the shift and LASE.
    + [(b, headline("classif_aug", b), ref) for b, ref in
       [("ate", "plugin_xgb_clip01"), ("att", "plugin_xgb_clip05"), ("tsm", "plugin_xgb_clip01"),
        ("tsm_align", "plugin_xgb_clip01"), ("shift", "plugin_classif"), ("shift", "plugin_classif_clip05"),
        ("localshift", "plugin_classif"), ("localshift", "plugin_classif_clip05")]]
))
# Only contrasts between methods the block still runs (the TSM dropped its
# plug-in and every learner but rieszboost on 2026-12-16).
CONTRASTS = [(b, x, y) for b, x, y in CONTRASTS
             if all(v.split("_clip")[0] in BLOCKS[b]["methods"] for v in (x, y))]


def contrast_table(df, col):
    out = []
    for block, a, b in CONTRASTS:
        sub = df[df.block == block]
        for (g, n), cell in sub.groupby(["dgp", "n"]):
            res = paired(cell, a, b, col)
            if res is None:
                continue
            mean, se, z, reps = res
            sd = se * np.sqrt(reps)
            out.append({"block": block, "dgp": g, "n": n, "contrast": f"{a} - {b}", "diff": mean, "MCSE": se,
                        "z": z, "reps": reps, "reps for |z|=3": int(np.ceil((3 * sd / mean) ** 2)) if mean and np.isfinite(sd) else None})
    out = pd.DataFrame(out)
    return out.astype({"reps for |z|=3": "Int64"}) if len(out) else out


def load_psi(recs):
    """One row per (replicate, alpha-hat variant): the one-step estimate
    psi-hat = mean[m(mu-hat) + alpha-hat (Y - mu-hat)] / mean[w] on the estimation sample,
    its influence-function SE, and its error. w is the denominator of a ratio
    estimand (A for the ATT, 1(A < t) for the LASE; dgp.denominator), and 1
    otherwise, so psi-hat is the numerator's one-step estimate over mean[w]
    and its influence function is (phi - psi-hat w) / mean[w]. The remainder,
    the semi-oracle and B below are divided by mean[w] the same way. The
    oracle plugs in alpha0 with the same mu-hat.

    With mu0 stored (outcome tasks from this version on), also:
      rem       mean[(alpha-hat - alpha0)(mu0 - mu-hat)], the bias of psi-hat
                given the fits (by the Riesz representation of m), estimated
                on the estimation sample;
      rem_tail  the part of rem from the 10% of units with the largest |alpha0|;
      *_semi    the semi-oracle: the same with mu-hat replaced by mu0, which
                has zero bias, so its spread is alpha-hat's variance cost alone;
      s, B, shrink, resid
                the split rem = s * B + mean[r e], with e = mu0 - mu-hat. s is
                the least-squares fit through the origin of alpha-hat - alpha0
                on -alpha0 (s > 0: alpha-hat shrunk toward zero), r the
                residual alpha-hat - alpha0 + s alpha0, and B = -mean[alpha0 e],
                which estimates E[m(mu-hat)] - psi0, the bias of the
                outcome-only plug-in. B is shared by every alpha-hat in a
                replicate; shrink = s * B and resid = mean[r e]."""
    keys = ("block", "dgp", "n", "rep")
    outcomes = {tuple(r[k] for k in keys): r for r in recs if r["method"] == "outcome" and "error" not in r}
    osl = {tuple(r[k] for k in keys) for r in recs if r["method"] == "outcome_sl" and "error" not in r}
    arrays, arrays_osl = {}, {}

    def one_step(key, variant, alpha, o=None):
        o = arrays[key] if o is None else o
        psi0 = D.true_psi(key[1], BLOCKS[key[0]]["estimand"])
        w = o["w"] if "w" in o else np.ones(len(o["y"]))
        wbar = w.mean()
        phi = o["m_mu"] + alpha * (o["y"] - o["mu"])
        psi = phi.mean() / wbar
        se = (phi - psi * w).std(ddof=1) / wbar / np.sqrt(len(phi))
        err = psi - psi0
        row = {**dict(zip(keys, key)), "variant": variant, "psi": psi, "se": se, "err": err,
               "sqerr": err**2, "cover": float(abs(err) <= 1.96 * se)}
        if "mu0" in o:
            a0, e = o["alpha0"], o["mu0"] - o["mu"]
            prod = (alpha - a0) * e
            tail = np.abs(a0) >= np.quantile(np.abs(a0), 0.9)
            phi_s = o["m_mu0"] + alpha * (o["y"] - o["mu0"])
            psi_s = phi_s.mean() / wbar
            se_s, err_s = (phi_s - psi_s * w).std(ddof=1) / wbar / np.sqrt(len(phi_s)), psi_s - psi0
            s, B = -np.sum((alpha - a0) * a0) / np.sum(a0**2), -np.mean(a0 * e) / wbar
            row.update(rem=prod.mean() / wbar, rem_tail=prod[tail].sum() / len(prod) / wbar, err_semi=err_s,
                       sqerr_semi=err_s**2, cover_semi=float(abs(err_s) <= 1.96 * se_s),
                       s=s, B=B, shrink=s * B, resid=np.mean((alpha - a0 + s * a0) * e) / wbar)
        return row

    rows = []
    for r in recs:
        key = tuple(r[k] for k in keys)
        if "error" in r or key not in outcomes:
            continue
        if key not in arrays:
            arrays[key] = dict(np.load(task_path(*key, "outcome").with_suffix(".npz")))
        if r["method"] == "outcome":
            rows.append(one_step(key, "oracle", arrays[key]["alpha0"]))
            continue
        if r["method"] == "outcome_sl":
            continue
        # The super learners' alpha-hat is scored with the outcome super
        # learner's mu-hat too, as "<variant>+osl" (and alpha0 as "oracle+osl").
        with_osl = r["method"] in SL_METHODS and key in osl
        if with_osl and key not in arrays_osl:
            arrays_osl[key] = dict(np.load(task_path(*key, "outcome_sl").with_suffix(".npz")))
            rows.append(one_step(key, "oracle+osl", arrays_osl[key]["alpha0"], arrays_osl[key]))
        a = dict(np.load(task_path(*key, r["method"]).with_suffix(".npz")))
        m = r["method"]
        if m in RIESZ and f"{m}_clip01" not in a:
            # A Riesz task run before the clipped variants existed: clip its
            # stored alpha-hat at the observed (A, X). Its alpha-hat RMSE on
            # the test set needs a rerun.
            cap = {c: _alpha_cap(BLOCKS[key[0]]["estimand"], c) for c in CLIPS}
            a.update({f"{m}_clip{str(c)[2:]}": np.clip(a[m], -cap[c], cap[c]) for c in CLIPS})
        rows.extend(one_step(key, v, alpha) for v, alpha in a.items())
        if with_osl:
            rows.extend(one_step(key, f"{v}+osl", alpha, arrays_osl[key]) for v, alpha in a.items())
    return pd.DataFrame(rows)


def psi_table(sub):
    """Bias, empirical SE, RMSE, mean SE over empirical SE, and 95% coverage
    of psi-hat, each a column block with methods side by side. Also two
    measures a few drifting replicates cannot dominate, as they do the RMSE
    (and a paired z, which then sits near -1 or 1): the median |error|, and
    the number of blow-ups, replicates whose error is further than 5 times
    the oracle's empirical SE from that method's median error in the same
    cell (so a steady bias is not counted)."""
    g = sub.groupby(["dgp", "n", "variant"])
    oracle_sd = sub[sub.variant == "oracle"].groupby(["dgp", "n"]).psi.std(ddof=1).rename("oracle_sd")
    med = g.err.median().rename("med")
    blow = (sub.join(oracle_sd, on=["dgp", "n"]).join(med, on=["dgp", "n", "variant"])
            .assign(b=lambda d: (d.err - d.med).abs() > 5 * d.oracle_sd))
    t = pd.DataFrame({
        "bias": g.err.mean(),
        "empSE": g.psi.std(ddof=1),
        "RMSE": np.sqrt(g.sqerr.mean()),
        "SE/empSE": g.se.mean() / g.psi.std(ddof=1),
        "cover": g.cover.mean(),
        "median |error|": g.err.apply(lambda e: e.abs().median()),
        "blow-ups (error > 5 oracle empSE from its median)": blow.groupby(["dgp", "n", "variant"]).b.sum(),
    })
    return t


def edge_table(recs):
    """Share of fits whose selected setting sits at the smallest or largest
    value of a tuned hyperparameter, by block and method. A task's record
    holds one selected setting per cross-fitting fold, and each counts as a fit."""
    def bests(r):
        return r["best"] if isinstance(r["best"], list) else [r["best"]]
    out = []
    for (block, method), grp in itertools.groupby(
            sorted((r for r in recs if "error" not in r and any(bests(r))), key=lambda r: (r["block"], r["method"])),
            key=lambda r: (r["block"], r["method"])):
        grp = list(grp)
        for hp in bests(grp[0])[0]:
            vals = sorted({s[hp] for s in grp[0]["grid"]})
            picks = [b[hp] for r in grp for b in bests(r)]
            out.append({"block": block, "method": method, "hyperparameter": hp, "grid": vals,
                        "share at low": np.mean([p == vals[0] for p in picks]),
                        "share at high": np.mean([p == vals[-1] for p in picks]), "fits": len(picks)})
    return pd.DataFrame(out)


def cmd_summarize(args):
    df, recs, errs = load()
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 40)
    print(f"{len(recs)} task files, {len(errs)} errors")
    for e in errs[:5]:
        print(e["block"], e["dgp"], e["n"], e["rep"], e["method"], e["error"].strip().splitlines()[-1])
    for block in BLOCKS:
        sub = df[df.block == block]
        if sub.empty:
            continue
        for col in ("rmse", "rmse_weak"):
            t = sub.groupby(["dgp", "n", "variant"])[col].apply(_mean_mcse).unstack("variant")
            t = t.reindex([g for g in BLOCKS[block]["dgps"] if g in t.index.get_level_values(0)], level=0)
            print(f"\n== {block}: mean {col} of alpha-hat (MCSE), replicates: "
                  f"{sub.groupby(['dgp', 'n']).rep.nunique().min()}-{sub.groupby(['dgp', 'n']).rep.nunique().max()}")
            print(t.to_string())
        # How often the cap on a Riesz learner's |alpha-hat| binds somewhere on the test set.
        raw = sub[sub.variant.isin(list(CAPPED))]
        if not raw.empty:
            est = BLOCKS[block]["estimand"]
            t = pd.DataFrame({f"cap {_alpha_cap(est, c):g} (clip{str(c)[2:]})":
                              raw.assign(b=raw.max_abs_alpha_hat > _alpha_cap(est, c)).groupby(["dgp", "n", "variant"]).b.mean()
                              for c in CLIPS})
            t = t.unstack("variant").reindex([g for g in BLOCKS[block]["dgps"] if g in t.index.get_level_values(0)], level=0)
            print(f"\n== {block}: share of Riesz and classif_aug fits whose |alpha-hat| exceeds the cap somewhere on the test set")
            print(t.to_string(float_format=lambda v: f"{v:.2f}"))
        print(f"\n== {block}: seconds per task")
        print(sub.drop_duplicates(["dgp", "n", "rep", "method"]).groupby(["method", "n"]).seconds.mean().round(1).to_string())
    for col in ("rmse", "rmse_weak"):
        print(f"\n== paired contrasts in {col} (negative: the first method is better)")
        print(contrast_table(df, col).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n== tuning grid edges")
    print(edge_table(recs).to_string(index=False))
    df.to_csv(OUT / "rows.csv", index=False)

    psi = load_psi(recs)
    if psi.empty:
        return
    out = pd.DataFrame([{k: r[k] for k in ("block", "dgp", "n", "rmse_mu", "rmse_m_mu")}
                        for r in recs if r["method"] == "outcome" and "error" not in r])
    print("\n== outcome regression: mean RMSE of mu-hat(A, X) and of m(mu-hat) against the truth")
    print(out.groupby(["block", "dgp", "n"]).mean().round(3).to_string())
    for block in BLOCKS:
        sub = psi[psi.block == block]
        if sub.empty:
            continue
        t = psi_table(sub)
        order = [g for g in BLOCKS[block]["dgps"] if g in t.index.get_level_values(0)]
        psi0 = ", ".join(f"{g} {D.true_psi(g, BLOCKS[block]['estimand']):.4f}" for g in BLOCKS[block]["dgps"])
        print(f"\n== {block}: one-step estimator, replicates: {sub.groupby(['dgp', 'n']).rep.nunique().min()}"
              f"\npsi0: {psi0}")
        for col in t.columns:
            w = t[col].unstack("variant").reindex(order, level=0)
            w = w[["oracle"] + [c for c in w.columns if c != "oracle"]]
            print(f"\n-- {col}")
            print(w.to_string(float_format=lambda v: f"{v:.3f}"))
        if "rem" in sub and sub.rem.notna().any():
            g = sub.dropna(subset=["rem"]).groupby(["dgp", "n", "variant"])
            r = pd.DataFrame({
                "remainder (bias given the fits)": g.rem.mean(),
                "share of remainder from top-10% |alpha0|": g.rem_tail.mean() / g.rem.mean(),
                "semi-oracle RMSE (true mu)": np.sqrt(g.sqerr_semi.mean()),
                "semi-oracle coverage": g.cover_semi.mean(),
                "shrinkage s": g.s.mean(),
                "shrinkage term s*B": g.shrink.mean(),
                "residual term mean[r e]": g.resid.mean(),
            })
            print(f"\n== {block}: remainder and semi-oracle, replicates: "
                  f"{sub.dropna(subset=['rem']).groupby(['dgp', 'n']).rep.nunique().min()}"
                  f"\nremainder = s*B + mean[r e] (see load_psi); B, the outcome-only plug-in's bias, by cell:")
            print(sub.dropna(subset=["rem"]).drop_duplicates(["dgp", "n", "rep"]).groupby(["dgp", "n"]).B.mean()
                  .reindex(order, level=0).to_string(float_format=lambda v: f"{v:.3f}"))
            for col in r.columns:
                w = r[col].unstack("variant").reindex(order, level=0)
                w = w[["oracle"] + [c for c in w.columns if c != "oracle"]]
                print(f"\n-- {col}")
                print(w.to_string(float_format=lambda v: f"{v:.3f}"))
            # B is shared within a replicate, so across methods a larger s should
            # mean a larger remainder when B > 0 and a smaller one when B < 0.
            v = r.index.get_level_values("variant")
            est = r[v.isin([headline(m, block) for m in CAPPED]) | (v.str.startswith("plugin_") & v.str.endswith("_clip01"))]
            print("\n-- across methods (Riesz learners, plug-ins clipped at 0.01), correlation of s with the remainder")
            print(est.groupby(level=["dgp", "n"]).apply(
                lambda c: np.corrcoef(c["shrinkage s"], c["remainder (bias given the fits)"])[0, 1])
                .reindex(order, level=0).to_string(float_format=lambda v: f"{v:.2f}"))
    print("\n== paired contrasts in squared error of psi-hat (negative: the first method is better)")
    print(contrast_table(psi, "sqerr").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    psi.to_csv(OUT / "psi.csv", index=False)
    if args.compare:
        compare(df, psi, Path(args.compare))


def _paired_change(w, a, b):
    """Mean of w[b] - w[a] over replicates and its paired z."""
    d = (w[b] - w[a]).dropna()
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() / se if se > 0 else np.nan


def compare(df, psi, ref):
    """Pair this run with an earlier one on the same datasets, e.g. results/pilot
    (single-split tuning), replicate by replicate. Reads the earlier run's
    rows.csv and psi.csv, written by its own summarize."""
    keys = ["block", "dgp", "n", "rep", "variant"]
    print(f"\n== comparison with {ref} (ref) on the same datasets")

    def design(out):
        p = next(out.rglob("rep000_outcome.json"), None)
        return json.loads(p.read_text()).get("design", "split") if p else None
    if design(OUT) != design(ref):
        print(f"designs differ ({design(OUT)} here, {design(ref)} in ref): the replicates pair by seed, "
              "and this run's sample is ref's training sample, but psi-hat is computed differently, "
              "so the data check is skipped")
    # The datasets must match: the estimation-sample outcomes, and the alpha-hat
    # of the untuned logistic plug-in, which depends on the training sample only.
    checked = bad = 0
    for p in sorted(OUT.rglob("rep00[0-4]_outcome.npz")) if design(OUT) == design(ref) else []:
        q = ref / p.relative_to(OUT)
        if not q.exists():
            continue
        checked += 1
        bad += not np.allclose(np.load(p)["y"], np.load(q)["y"], rtol=0, atol=1e-12)
        pl, ql = (x.with_name(x.name.replace("outcome", "plugin_logit")) for x in (p, q))
        if pl.exists() and ql.exists():
            a, b = np.load(pl), np.load(ql)
            bad += not all(np.allclose(a[k], b[k], rtol=0, atol=1e-10) for k in b.files)
    print(f"pairing check: {checked} replicate cells, {bad} that differ by more than 1e-10")

    rows = pd.read_csv(ref / "rows.csv")[keys + ["rmse"]].merge(df[keys + ["rmse"]], on=keys, suffixes=("_ref", ""))
    out = []
    for (b, v, g, n), c in rows.groupby(["block", "variant", "dgp", "n"]):
        ch, z = _paired_change(c.set_index("rep"), "rmse_ref", "rmse")
        out.append({"block": b, "variant": v, "dgp": g, "n": n, "ref": c.rmse_ref.mean(), "this run": c.rmse.mean(),
                    "change": ch, "z": z, "reps": len(c)})
    t = pd.DataFrame(out)
    t = t[~t.variant.str.endswith(("_clip05", "_clip01")) | (t.variant == "plugin_xgb_clip01")]
    print("\n-- alpha-hat RMSE, ref -> this run, paired (negative change: this run is better)")
    print(t.set_index(["block", "variant", "dgp", "n"]).to_string(float_format=lambda v: f"{v:.3f}"))
    # An untuned learner (the logistic plug-in) differs only by rounding, which a z would call resolved.
    real = t.change.abs() > 1e-9
    t["dir"] = np.where(real & (t.z <= -3), "better", np.where(real & (t.z >= 3), "worse", "unresolved"))
    print("\n-- cells by resolved change (|z| >= 3)")
    print(t.groupby(["variant", "dir"]).size().unstack(fill_value=0).to_string())

    p = pd.read_csv(ref / "psi.csv")[keys + ["sqerr", "err", "cover"]].merge(
        psi[keys + ["sqerr", "err", "cover"]], on=keys, suffixes=("_ref", ""))
    REF = "plugin_xgb_clip01"
    out = []
    for (b, g, n), c in p.groupby(["block", "dgp", "n"]):
        w = {col: c.pivot_table(index="rep", columns="variant", values=col) for col in ("sqerr_ref", "sqerr")}
        for v, cv in c.groupby("variant"):
            row = {"block": b, "dgp": g, "n": n, "variant": v,
                   "RMSE ref": np.sqrt(cv.sqerr_ref.mean()), "RMSE": np.sqrt(cv.sqerr.mean()),
                   "bias ref": cv.err_ref.mean(), "bias": cv.err.mean(),
                   "cover ref": cv.cover_ref.mean(), "cover": cv.cover.mean()}
            if REF in w["sqerr"] and v != REF:
                row["z ref"] = _paired_change(w["sqerr_ref"], REF, v)[1]
                row["z"] = _paired_change(w["sqerr"], REF, v)[1]
            out.append(row)
    print(f"\n-- psi-hat, ref -> this run; z is paired, on squared error, against {REF} (negative: better)")
    print(pd.DataFrame(out).set_index(["block", "dgp", "n", "variant"]).to_string(float_format=lambda v: f"{v:.3f}"))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--blocks", nargs="+", default=list(BLOCKS))
    r.add_argument("--dgps", nargs="*")
    r.add_argument("--methods", nargs="*")
    r.add_argument("--reps", default="0:20")
    r.add_argument("--jobs", type=int, default=9)
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--shard", help="K/N: run only the tasks in shard K of N (0-based), for a job array")
    r.add_argument("--refit", action="store_true",
                   help="refit finished Riesz tasks at their CV-chosen setting, to add newer variants")
    s = sp.add_parser("summarize")
    s.add_argument("--compare", help="an earlier run's results directory (e.g. results/pilot) to pair with")
    args = ap.parse_args()
    {"run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
