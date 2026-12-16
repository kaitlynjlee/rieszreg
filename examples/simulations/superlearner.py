"""Claim 4 (PLAN.md): a Riesz super learner against a plug-in super learner.

Both estimate the ATE's Riesz representer alpha0(a, x) = a / pi(x) - (1 - a) /
(1 - pi(x)) on pilot.py's datasets (block "sl": overlap_g1, n = 1000), and the
one-step estimator and its summaries are pilot.py's, with the same outcome
model. The two libraries hold one learner from each of the same four families
(PLAN.md, decision B: no linear learner on either side):

  family        riesz_sl (squared Riesz loss)   plugin_sl (propensity, log loss)
  boosting      rieszboost                      XGBoost classifier
  forest        forestriesz                     random forest (ForestRiesz's
                                                100 trees, 45% subsample,
                                                every feature at each split)
  kernel        krrr (Gaussian)                 kernel logistic regression
                                                (Gaussian, RKHS penalty)
  neural net    riesznet (64, 64, elu)          MLP classifier (64, 64, relu:
                                                scikit-learn has no elu)

Each learner is tuned by pilot.py's 5-fold CV on the training sample over its
grid (the Riesz learners and XGBoost by pilot.py's own fit functions). Its
out-of-fold predictions at the chosen setting come from refitting that setting
on each fold's other four folds, so every learner's held-out predictions are
honest in the same way (XGBoost's tuning fits early-stop on the held-out fold
itself, so those fits are not reused). The super learner's weights are the
convex combination of the out-of-fold predictions with the smallest CV loss:

  riesz_sl   mean[alpha_w(A, X)^2 - 2 (alpha_w(1, X) - alpha_w(0, X))], with
             alpha_w = sum_k w_k alpha_k and each alpha_k capped at 100
             (pilot.py's clip01, the ATE's reporting cap), a quadratic in w;
  plugin_sl  the log loss of pi_w = sum_k w_k pi_k.

The final fits are each chosen setting refit on the whole training sample,
combined with those weights. Variants written to the task's .npz:

  riesz_sl, riesz_sl_clip01, riesz_sl_clip05    the super learner, uncapped and
                                                capped as pilot.py caps a Riesz
                                                learner (the headline is clip01)
  riesz_dsl_clip01                              discrete super learner: the
                                                learner with the smallest CV loss
  rsl_<learner>_clip01                          each library member alone
  plugin_sl, plugin_sl_clip01, plugin_sl_clip05 pi_w with pi clipped to [c, 1 - c]
  plugin_dsl_clip01, psl_<learner>_clip01       as for riesz_sl

Usage (through pilot.py, which runs the outcome task too):
  python pilot.py run --blocks sl --reps 0:2 --jobs 3
  python superlearner.py summarize
"""

from __future__ import annotations

import _env  # noqa: F401  (threads and import paths; must precede numpy)

import sys
import warnings

import numpy as np

import pilot as P

RIESZ_LIB = ["rieszboost", "forestriesz", "krrr", "riesznet"]
PLUGIN_LIB = ["xgb", "rf", "klr", "mlp"]
EPS = 1e-6

# Plug-in grids: the same hyperparameter and values as the matching Riesz
# learner where there is one (forest leaf size, kernel length scale, net
# learning rate); kernel logistic regression also tunes its penalty, which
# krrr picks on its internal validation split along its lambda path. The
# penalty grid was {1e-4, ..., 1e-1} in the 2-replicate smoke test, where 1e-4,
# the bottom, was chosen in both fits; shifted down two steps.
PLUGIN_GRIDS = {
    "rf": P.GRIDS["forestriesz"],
    "klr": P._grid(length_scale_mult=[s["length_scale_mult"] for s in P.GRIDS["krrr"]], lam=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2]),
    "mlp": P.GRIDS["riesznet"],
}


# ------------------------------------------------------- plug-in learners ---

class KernelLogistic:
    """Kernel logistic regression: f(x) = sum_i beta_i k(x, x_i) + b, fit by
    minimizing mean[softplus(f) - a f] + lam beta' K beta with L-BFGS.
    Gaussian kernel exp(-|x - x'|^2 / (2 l^2)) on the covariates."""

    def __init__(self, length_scale, lam):
        self.length_scale, self.lam = length_scale, lam

    def _k(self, X, Y):
        d2 = (X**2).sum(1)[:, None] + (Y**2).sum(1)[None, :] - 2 * X @ Y.T
        return np.exp(-np.maximum(d2, 0) / (2 * self.length_scale**2))

    def fit(self, X, a):
        from scipy.optimize import minimize
        X, a = np.asarray(X, float), np.asarray(a, float)
        K, n = self._k(X, X), len(a)

        def obj(theta):
            beta, b = theta[:-1], theta[-1]
            Kb = K @ beta
            f = Kb + b
            r = 1 / (1 + np.exp(-f)) - a
            val = np.mean(np.logaddexp(0, f) - a * f) + self.lam * beta @ Kb
            grad = np.append(K @ r / n + 2 * self.lam * Kb, r.mean())
            return val, grad
        res = minimize(obj, np.zeros(n + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.X_, self.beta_, self.b_ = X, res.x[:-1], res.x[-1]
        return self

    def predict_proba(self, X):
        f = self._k(np.asarray(X, float), self.X_) @ self.beta_ + self.b_
        p = 1 / (1 + np.exp(-f))
        return np.column_stack([1 - p, p])


def _median_distance(X):
    Z = np.asarray(X, float)[:500]
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    return float(np.median(d[np.triu_indices(len(Z), 1)]))


def _make_plugin(name, train, covs, s):
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, max_samples=0.45, max_features=None, min_samples_split=10,
                                      min_samples_leaf=s["min_samples_leaf"], n_jobs=1, random_state=P.SEED)
    if name == "klr":
        return KernelLogistic(s["length_scale_mult"] * _median_distance(train[covs]), s["lam"])
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(64, 64), activation="relu", alpha=1e-3, batch_size=64,
                             learning_rate_init=s["learning_rate"], max_iter=300, early_stopping=True,
                             validation_fraction=P.VALID_FRAC, n_iter_no_change=10, random_state=P.SEED)
    raise ValueError(name)


def _log_loss(a, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(a * np.log(p) + (1 - a) * np.log(1 - p)))


def _plugin_member(name, train, folds, covs):
    """Tune one propensity learner; return (pi-hat on the training rows out of
    fold, final fit's predict_proba, chosen setting, every setting's CV score)."""
    X, a = train[covs], train["A"].to_numpy()
    oof = np.empty(len(a))
    if name == "xgb":
        _, best, scores, tuned = P._xgb_propensity(train, folds, covs)
        for k in range(P.K):
            f, h = folds != k, folds == k
            m_k, *_ = P._xgb_propensity(train[f], None, covs, tuned)
            oof[h] = m_k.predict_proba(X[h])[:, 1]
        final, *_ = P._xgb_propensity(train, None, covs, tuned)
        return oof, lambda df: final.predict_proba(df[covs])[:, 1], {**best, "n_trees": tuned[1]}, scores
    grid, held = PLUGIN_GRIDS[name], {}

    def fit_score(s, k):
        f, h = folds != k, folds == k
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = _make_plugin(name, train[f], covs, s).fit(X[f], a[f]).predict_proba(X[h])[:, 1]
        held[(grid.index(s), k)] = p
        return -_log_loss(a[h], p), None
    best, scores, _ = P._tune(grid, fit_score)
    i = grid.index(best)
    for k in range(P.K):
        oof[folds == k] = held[(i, k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final = _make_plugin(name, train, covs, best).fit(X, a)
    return oof, lambda df: final.predict_proba(df[covs])[:, 1], best, scores


# ---------------------------------------------------------- the weights ---

def _simplex_min(fun, k):
    """argmin of a smooth convex fun over the probability simplex in R^k."""
    from scipy.optimize import minimize
    res = minimize(fun, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def riesz_weights(a, a1, a0):
    """Convex weights minimizing the squared Riesz loss of the ATE.
    a1, a0: (n, k) out-of-fold alpha-hat(1, x), alpha-hat(0, x) of k learners."""
    obs = a[:, None] * a1 + (1 - a[:, None]) * a0
    G, b = obs.T @ obs / len(a), (a1 - a0).mean(0)
    risk = np.diag(G) - 2 * b
    w = _simplex_min(lambda w: w @ G @ w - 2 * b @ w, len(b))
    return w, risk


def plugin_weights(a, p):
    """Convex weights minimizing the log loss of sum_k w_k p_k; p: (n, k)."""
    risk = np.array([_log_loss(a, p[:, j]) for j in range(p.shape[1])])
    return _simplex_min(lambda w: _log_loss(a, p @ w), p.shape[1]), risk


# --------------------------------------------------------- the methods ---

def fit_sl(method, estimand, train, folds, covs, tuned=None):
    """pilot.py's fit interface for "riesz_sl" and "plugin_sl". Returns
    (predict, best, scores, extra), where extra holds what the record keeps
    about each member: setting, CV scores, CV loss at its setting, weight,
    seconds."""
    import time
    assert estimand == "ATE" and tuned is None
    a = train["A"].to_numpy()
    info, preds = {}, {}
    if method == "riesz_sl":
        a1, a0 = [], []
        for m in RIESZ_LIB:
            t0 = time.time()
            predict, best, scores, _ = P.fit_riesz(m, estimand, train, folds, covs)
            o1, o0 = np.empty(len(a)), np.empty(len(a))
            for k in range(P.K):
                f, h = folds != k, folds == k
                pk, *_ = P.fit_riesz(m, estimand, train[f], folds[f], covs, tuned=best)
                o1[h], o0[h] = pk(train[h])[f"{m}_clip01"]
            a1.append(o1)
            a0.append(o0)
            preds[m] = predict
            info[m] = {"best": best, "scores": scores, "seconds": time.time() - t0}
        w, risk = riesz_weights(a, np.column_stack(a1), np.column_stack(a0))
    else:
        cols = []
        for m in PLUGIN_LIB:
            t0 = time.time()
            oof, predict, best, scores = _plugin_member(m, train, folds, covs)
            cols.append(oof)
            preds[m] = predict
            info[m] = {"best": best, "scores": scores, "seconds": time.time() - t0}
        w, risk = plugin_weights(a, np.column_stack(cols))
    lib = list(info)
    for j, m in enumerate(lib):
        info[m].update(weight=float(w[j]), cv_risk=float(risk[j]))
    discrete = lib[int(np.argmin(risk))]

    def predict(df):
        out = {}
        if method == "riesz_sl":
            members = {m: preds[m](df)[m] for m in lib}
            sl = tuple(sum(w[j] * members[m][i] for j, m in enumerate(lib)) for i in (0, 1))
            out["riesz_sl"] = sl
            for c in P.CLIPS:
                out[f"riesz_sl_clip{str(c)[2:]}"] = P._clip_alpha(estimand, sl, c)
            out["riesz_dsl_clip01"] = P._clip_alpha(estimand, members[discrete], 0.01)
            for m in lib:
                out[f"rsl_{m}_clip01"] = P._clip_alpha(estimand, members[m], 0.01)
        else:
            members = {m: preds[m](df) for m in lib}
            pi = sum(w[j] * members[m] for j, m in enumerate(lib))
            out["plugin_sl"] = P._plugin_alpha(estimand, np.clip(pi, 1e-12, 1 - 1e-12))
            for c in P.CLIPS:
                out[f"plugin_sl_clip{str(c)[2:]}"] = P._plugin_alpha(estimand, np.clip(pi, c, 1 - c))
            out["plugin_dsl_clip01"] = P._plugin_alpha(estimand, np.clip(members[discrete], 0.01, 0.99))
            for m in lib:
                out[f"psl_{m}_clip01"] = P._plugin_alpha(estimand, np.clip(members[m], 0.01, 0.99))
        return out
    return predict, {}, None, {"members": info, "discrete": discrete}


# ----------------------------------------------------------- summary ---

HEAD = ["riesz_sl_clip01", "plugin_sl_clip01", "riesz_dsl_clip01", "plugin_dsl_clip01",
        *[f"rsl_{m}_clip01" for m in RIESZ_LIB], *[f"psl_{m}_clip01" for m in PLUGIN_LIB], "oracle"]
MARGIN = 1.10


def rmse_ratio(psi, a, b, n_boot=2000, seed=0):
    """RMSE[a] / RMSE[b] of psi-hat over paired replicates, with a percentile
    bootstrap 95% interval (replicates resampled)."""
    w = psi.pivot_table(index="rep", columns="variant", values="sqerr")[[a, b]].dropna()
    x, y = w[a].to_numpy(), w[b].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    boot = np.sqrt(x[idx].mean(1) / y[idx].mean(1))
    return float(np.sqrt(x.mean() / y.mean())), *np.quantile(boot, [0.025, 0.975]), len(x)


def summarize():
    import pandas as pd
    _, recs, errs = P.load()
    recs = [r for r in recs if r["block"] == "sl"]
    errs = [r for r in errs if r["block"] == "sl"]
    print(f"{len(recs)} sl task files, {len(errs)} errors")
    for e in errs[:3]:
        print(e["rep"], e["method"], e["error"].strip().splitlines()[-1])
    psi = P.load_psi(recs)
    if psi.empty:
        return
    psi = psi[psi.variant.isin(HEAD)]
    t = P.psi_table(psi).droplevel(["dgp", "n"]).reindex([v for v in HEAD if v in set(psi.variant)])
    t.insert(0, "reps", psi.groupby("variant").rep.nunique())
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print("\n== psi-hat, overlap_g1, ATE, n = 1000")
    print(t.iloc[:, :6].round(4).to_string())
    if {"riesz_sl_clip01", "plugin_sl_clip01"} <= set(psi.variant):
        r, lo, hi, n = rmse_ratio(psi, "riesz_sl_clip01", "plugin_sl_clip01")
        verdict = "met" if hi < MARGIN else "not met"
        print(f"\nRMSE ratio riesz_sl / plugin_sl = {r:.3f} [{lo:.3f}, {hi:.3f}] over {n} reps; "
              f"non-inferiority at {MARGIN}: {verdict}")
    print("\n== members: mean weight, share chosen by the discrete SL, mean CV loss")
    rows = []
    for r in recs:
        if r["method"] in ("riesz_sl", "plugin_sl") and "error" not in r:
            for m, i in r["members"].items():
                rows.append({"sl": r["method"], "member": m, "weight": i["weight"], "discrete": r["discrete"] == m,
                             "cv_risk": i["cv_risk"], "seconds": i["seconds"]})
    print(pd.DataFrame(rows).groupby(["sl", "member"]).mean().round(3).to_string())
    print("\n== edges: share of fits at the low / high end of each tuned hyperparameter")
    out = []
    for r in recs:
        if r["method"] not in ("riesz_sl", "plugin_sl") or "error" in r:
            continue
        for m, i in r["members"].items():
            grid = P.GRIDS[m] if m in P.GRIDS else P.GRIDS["xgb"] if m == "xgb" else PLUGIN_GRIDS[m]
            for hp, v in i["best"].items():
                vals = sorted({s[hp] for s in grid if hp in s})
                if vals:
                    out.append({"member": m, "hp": hp, "low": v == vals[0], "high": v == vals[-1]})
    if out:
        print(pd.DataFrame(out).groupby(["member", "hp"]).mean().round(2).to_string())


if __name__ == "__main__":
    if sys.argv[1:] == ["summarize"]:
        summarize()
