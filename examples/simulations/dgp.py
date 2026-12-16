"""Candidate DGPs for the claims in AIMS.md, their true representers, and the
diagnostics that check each DGP does what AIMS.md says it should.

Every binary DGP draws X ~ Unif(-1, 1)^p (p = P = 15 unless named otherwise)
and A ~ Bernoulli(expit(rho(X))). Only rho changes between them; every DGP,
binary or continuous, shares the outcome mu (see _mu). About half of Var(mu)
is linear in (A, X) (linear R^2 0.51 in overlap_g1), and the rest is hard to
fit, so that the one-step estimator depends on the quality of alpha-hat. The
first outcome, _mu_easy, was 87% linear, and with it every method's one-step
estimate looked alike; the 2026-11 outcome, 24% linear, was fit so poorly at
n = 1000 that every estimator, the propensity plug-in included, undercovered.

The covariates have three roles (changed on 2026-11-07 from p = 5, where all
five were confounders):
    X1..X10   confounders: they enter rho and mu
    X11, X12  outcome only: they enter mu's baseline, not rho
    X13..X15  noise: they enter nothing
Each logit below is the 5-covariate logit of the earlier study, g5 in X1..X5,
plus five weaker terms in X6..X10 of the same kind (linear for logistic,
univariate shapes for additive, products for interaction, and so on):
    rho(X) = c [g5(X) + e(X)],
with c chosen so that sd(rho) equals sd(g5), the value the overlap was
calibrated at with p = 5 (c = 0.81 to 0.90; X1..X5 keep 66-88% of Var(rho):
about 2/3 in the overlap ladder, additive, interaction and hard DGPs, 78% in
logistic, 85-88% in smooth, sparse50 and step, from first-order Sobol indices
on 10^6 draws). X6..X10 are thus weaker confounders than X1..X5. They make up
30% of Var(f) and do not enter tau. (From 2026-11-07 to
2026-11-30 the ten covariates instead entered as two copies of g5, one in
X1..X5 and one in X6..X10, each at 1/sqrt(2) of its amplitude.)

    base(X) = 0.9 X1 - 0.9 X2 + 1.2 (X3^2 - 1/3) + X4 X5
              + 0.6 X6 + 0.7 (X7^2 - 1/3) + 0.8 (X8^2 - 1/3) + 0.6 X9 + 0.6 (|X10| - 1/2)

Claim 1, Riesz regression vs the propensity plug-in:
    overlap_g{05,1,2,3}  rho = gamma 0.823 base(X), gamma in {0.5, 1, 2, 3}
    tail_feature         rho = 3 X1 + 1.5 sin(4 pi X2) 1{X1 < -0.6}
    bulk_feature         rho = 3 X1 + 1.5 sin(4 pi X2) 1{|X1| < 0.2}
    logistic             rho = 0.882 (0.8 X1 - 0.8 X2 + 0.6 X3 + 0.4 X4 - 0.3 X5
                                      + 0.4 X6 - 0.4 X7 + 0.3 X8 + 0.3 X9 - 0.2 X10)
The tail and bulk features have the same amplitude and cover the same 20% of
the X1 range. The tail one sits where pi is small (pi from 0.05 to 0.14 on
the smooth part), so where alpha is large; the bulk one sits where pi is
near 0.5. They have 2 confounders: a term in X3..X10 would move pi under
the feature, and where the feature sits relative to pi is their point.

Claim 2, learners:
    smooth       rho = 0.843 [1.3 sin(pi X1) + cos(pi X2) + 0.8 X3 + 0.6 tanh(2 X4)
                       - 0.5 cos(pi X5) + 0.5 sin(pi X6) + 0.4 X7 - 0.4 X8
                       + 0.3 sin(pi X9) + 0.3 cos(pi X10)]
    step         rho = 0.5 + 0.895 [1.6 1{X1 > 0} - 1.6 1{X2 > 0.4} + 1.2 1{X3 > -0.3} - 1.1
                       + seven smaller centred steps in X4..X10 (_STEP_EXTRA)]
    sparse50     p = 50, rho = 0.872 [1.2 X1 - 1.2 X2 + 1.5 (X3^2 - 1/3) + 0.5 X4 - 0.5 X5
                       + 0.4 X6 - 0.4 X7 + 0.6 (X8^2 - 1/3) + 0.3 X9 - 0.3 X10]
    additive     rho = 0.818 [sin(pi X1) + 1.5 (X2^2 - 1/3) - |X3| + 1/2 + 0.8 X4 - 0.6 X5
                       + 0.6 cos(pi X6) + 0.5 tanh(3 X7) - 0.6 (1{X8 > 0} - 1/2)
                       + 0.8 X9^3 + 0.5 (|X10| - 1/2)]
    interaction  rho = 0.814 [2.5 X1 X2 X3 + 1.5 X4 X5 + 1.2 X6 X7 + 1.5 X8 X9 X10]
    steps10      p = 20, rho = 0.6 sum_j s_j (1{X_j > c_j} - P(X_j > c_j)), j = 1..10
The weak-overlap row of claim 2 is overlap_g2 and overlap_g3. steps10 is
meant for rieszboost (see _steps10); it already had ten distinct terms in
X1..X10 and is unchanged. sparse50 and steps10 put noise in X13..X50 and
X13..X20.

The ATT and the local shift (LASE) use the same DGPs. The package fits the
numerator of each, a partial estimand: E[A (mu(1, X) - mu(0, X))] for the
ATT, and E[1(A < t) (mu(A + delta, X) - mu(A, X))] for the LASE, t =
THRESHOLD. Dividing by E[A] or P(A < t) gives the estimand (see denominator).

Hard representers, for the one-step estimator (see _hard_shared_1):
    hard_shared_{1,2}    rho = c f(X), f the outcome's baseline
    hard_unshared_{1,2}  rho = c f(X perm), the same law, not mu's nonlinear features
                         (perm = X3, X1, X4, X5, X2, X8, X9, X10, X6, X7)
with c matching sd(rho) of overlap_g1 and overlap_g2 (see _HARD_C).
    mix{33,67}_{1,2}     rho = c [w f(X) + sqrt(1 - w^2) f(X perm)] / k_w, w = 1/3, 2/3,
                         the rungs between unshared (w = 0) and shared (w = 1)

Claim 3, losses (TSM at A = 1):
    additive, additive_g2 (rho times 2), interaction.

Claim 1, continuous exposure, additive shift by delta = 0.5:
    A = m(X) + s(X) eps,
    m(X) = 0.845 [0.8 X1 - 0.6 X2 + 0.5 (X3^2 - 1/3) + 0.4 X4 X5
                  + 0.4 X6 - 0.3 X7 + 0.3 sin(pi X8) + 0.3 (X9^2 - 1/3) + 0.2 X10]
(sd(m) = 0.611, as before. alpha0 depends on A - m(X) and s(X) only, so m
changes the exposure's spread, not the representer.)
    shift_gauss    s = 1,               eps ~ N(0, 1)
    shift_hetero   s = exp(0.6 X1),     eps ~ N(0, 1)
    shift_skew     s = 1,               eps ~ (Gamma(2, 1) - 2) / sqrt(2)
    shift_bimodal  s = 1,               eps ~ 0.9 S + 0.45 N(0, 1), S = +-1 w.p. 1/2
Each eps has mean 0 and variance 1 (the bimodal one 1.01), so only the
shape of the conditional density changes.

Every DGP adds N(0, SIGMA^2) noise to mu. The noise is drawn after X and
A, so SIGMA, like any change to mu, leaves X, A and every representer fit
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

DELTA = 0.5   # additive shift
THRESHOLD = 0.0   # the LASE shifts only units with A < THRESHOLD (about half)
P = 15            # X1..X10 confounders, X11, X12 outcome only, X13..X15 noise
SIGMA = 1.0       # sd of the outcome noise
# 1: tau doubled into X1..X10 (8ed980f); 2: tau in X1..X5; 3: no doubling,
# mu half linear (2026-11-30). Version 3 also changed every logit, so its
# results go to a new run (pilot.py), not only new outcome tasks.
OUTCOME_VERSION = 3


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _unif(p):
    def sample(n, rng):
        return rng.uniform(-1, 1, size=(n, p))
    return sample


def _mu_easy(a, X):
    """The first outcome (five_confounders): about 87% of Var(mu) is linear in
    (A, X), so an outcome learner fits it about equally well everywhere and
    the one-step estimator barely depends on alpha-hat. Kept for comparison."""
    x1, x2, x3, x4, x5 = X[:, :5].T
    tau = 1.0 + 0.6 * x1 + 0.5 * np.cos(np.pi * x5)
    return (1.5 * np.sin(np.pi * x1 / 2) - x2**3 + 0.8 * x3 + 0.8 * x4
            + 0.6 * np.cos(np.pi * x5) + a * tau)


def _tau5(X):
    x1, x2, x5 = X[:, 0], X[:, 1], X[:, 4]
    return 1.0 + 0.8 * np.sin(2 * np.pi * x1) + x1 * x2 + 0.6 * np.cos(np.pi * (x2 + x5))


def _tau(X):
    """The effect, in X1..X5 only. When it was doubled into X1..X10, each of
    its features had 1/sqrt(2) of its amplitude, and at n = 1000 the outcome
    learner recovered about 5% of Var(tau). X6..X10 enter the baseline f and
    the logits, so all ten still confound."""
    return _tau5(X)


def _f5(X):
    x1, x2, x3, x4, x5 = X[:, :5].T
    return np.sin(2 * np.pi * x1) + 1.2 * x2 * x3 + np.cos(np.pi * (x3 + x4)) + 0.8 * (x4 > 0) * x5


def _f_extra(X):
    """f's nonlinear terms in X6..X10. On each of these covariates, none has
    the form of base's term on it (base has X6, X7^2, X8^2, X9, |X10|), so
    the overlap ladder's logit and f stay nearly uncorrelated."""
    x6, x7, x8, x9, x10 = X[:, 5:10].T
    return 0.8 * (x6**2 - 1 / 3) + 0.6 * np.cos(np.pi * x7) - 0.6 * x8 + 0.8 * x9 * x10


# The linear part of f, in X1..X10. It is nearly uncorrelated with the overlap
# ladder's logit (corr 0.01), so it adds no confounding there: a linear term
# that matched the logit's direction would line mu-hat's errors up with
# alpha-hat's in the tails, as the "soft" outcome of 2026-11-30 did.
_F_LIN = np.array([0.70, 0.56, -0.70, 0.56, 0.42, -0.56, 0.42, 0.0, 0.42, -0.42])
_NONLIN = 0.75   # the nonlinear part's scale, chosen with _F_LIN to keep Var(mu)


def _f(X):
    """The confounders' part of the outcome's baseline, f(X) in _mu. The
    hard_shared propensities reuse it, and the hard_unshared ones reuse it on
    permuted covariates."""
    return _NONLIN * (_f5(X) + _f_extra(X)) + X[:, :10] @ _F_LIN


def _h(X):
    """The outcome-only part of the baseline, in X11 and X12: mean 0."""
    return _NONLIN * (0.8 * np.sin(np.pi * X[:, 10]) + 1.2 * (X[:, 11] ** 2 - 1 / 3)) + 0.56 * X[:, 10]


def _mu(a, X):
    """The outcome, for every DGP:

        mu(a, X) = f(X) + h(X) + a tau(X) + 0.6 (sin(2a) - a sin 2)(1 + X1)
        f(X)     = 0.75 [sin(2 pi X1) + 1.2 X2 X3 + cos(pi (X3 + X4)) + 0.8 1{X4 > 0} X5
                         + 0.8 (X6^2 - 1/3) + 0.6 cos(pi X7) - 0.6 X8 + 0.8 X9 X10]
                   + 0.70 X1 + 0.56 X2 - 0.70 X3 + 0.56 X4 + 0.42 X5
                   - 0.56 X6 + 0.42 X7 + 0.42 X9 - 0.42 X10
        tau(X)   = 1 + 0.8 sin(2 pi X1) + X1 X2 + 0.6 cos(pi (X2 + X5))
        h(X)     = 0.75 [0.8 sin(pi X11) + 1.2 (X12^2 - 1/3)] + 0.56 X11

    tau is in X1..X5 (_tau), and h is in the two outcome-only covariates.
    About half of Var(mu) is linear; the other half holds two periods of a
    sine, products, a cosine of a sum (an interaction no additive model
    holds) and a step, in both f and the effect tau, in the covariates that
    drive the propensity. Making mu half linear (from 24%, at the same
    Var(mu)) cut mu-hat's RMSE at n = 1000 from 1.04 to 0.88 and the
    plug-in's bias/sd in interaction from 0.92 to 0.30 (100 replicates,
    2026-11-30). The last term is nonlinear in a and zero at a = 0 and a = 1,
    so it changes only the continuous-exposure DGPs."""
    return _f(X) + _h(X) + a * _tau(X) + 0.6 * (np.sin(2 * a) - a * np.sin(2.0)) * (1 + X[:, 0])


def m_mu0(estimand, a, X):
    """The estimand's functional applied to the true outcome regression, row by row."""
    if estimand == "ATE":
        return _mu(np.ones(len(X)), X) - _mu(np.zeros(len(X)), X)
    if estimand == "TSM":
        return _mu(np.ones(len(X)), X)
    if estimand == "ATT":
        return a * (_mu(np.ones(len(X)), X) - _mu(np.zeros(len(X)), X))
    if estimand == "LOCALSHIFT":
        return (a < THRESHOLD) * (_mu(a + DELTA, X) - _mu(a, X))
    return _mu(a + DELTA, X) - _mu(a, X)


def denominator(estimand, a):
    """Row by row, the denominator of a ratio estimand: A for the ATT,
    1(A < t) for the LASE, and 1 for the others, whose numerator is the
    estimand."""
    if estimand == "ATT":
        return np.asarray(a, dtype=float)
    if estimand == "LOCALSHIFT":
        return (np.asarray(a) < THRESHOLD).astype(float)
    return np.ones(len(a))


@lru_cache(maxsize=None)
def true_psi(dgp_name: str, estimand: str) -> float:
    """The true estimand. For a binary treatment it is exact: every term of
    f, h and tau - 1 integrates to 0 over X ~ Unif(-1, 1) (sin(2 pi X1),
    sin(pi X11), X12^2 - 1/3, X1 X2, X2 X3, 1{X4 > 0} X5, and the cosine of a
    sum, since E cos(pi U) = E sin(pi U) = 0, and the linear terms), so
    the ATE = E tau = 1 and the TSM at A = 1 = E f + E h + E tau = 1. For
    the shift the term nonlinear in a depends on the law of A, so psi0 is
    integrated by Monte Carlo over 4M draws (MC SE about 2e-4).
    The ATT, E[pi(X) tau(X)] / E[pi(X)], and the LASE, the ratio of
    m_mu0's mean to P(A < t), are integrated the same way."""
    if estimand in ("ATE", "TSM"):
        return 1.0
    g = DGPS[dgp_name]
    rng = np.random.default_rng(20261020)
    num, den = [], []
    for _ in range(4):
        if estimand == "ATT":
            X = _unif(g.p)(1_000_000, rng)
            pi = g.propensity(X)
            num.append(pi * _tau(X))
            den.append(pi)
            continue
        d = g.draw(1_000_000, rng)
        a = d["A"].to_numpy()
        num.append(m_mu0(estimand, a, d[g.covariates].to_numpy()))
        den.append(denominator(estimand, a))
    return float(np.concatenate(num).mean() / np.concatenate(den).mean())


def _outcome_diagnostics(d, covariates) -> dict:
    """How hard mu is: the share of Var(mu) and of Var(tau) that a linear fit
    in (A, X) explains, and the share of Var(Y) that is signal."""
    X, a = d[covariates].to_numpy(), d["A"].to_numpy()
    mu, tau = _mu(a, X), _tau(X)
    design = np.column_stack([np.ones(len(a)), a, X])

    def r2(y, D):
        return 1 - np.var(y - D @ np.linalg.lstsq(D, y, rcond=None)[0]) / np.var(y)
    return {"linear R2 of mu": r2(mu, design), "linear R2 of tau": r2(tau, np.delete(design, 1, axis=1)),
            "Var(h)/Var(mu)": np.var(_h(X)) / np.var(mu),
            "Var(mu)/Var(Y)": np.var(mu) / np.var(d["Y"])}


# ----------------------------------------------------------- binary DGPs ---

@dataclass(frozen=True)
class BinaryDGP:
    name: str
    p: int
    logit: Callable[[np.ndarray], np.ndarray]
    sigma: float = SIGMA

    @property
    def covariates(self) -> list[str]:
        return [f"X{j}" for j in range(1, self.p + 1)]

    def propensity(self, X):
        return expit(self.logit(X))

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        X = _unif(self.p)(n, rng)
        a = rng.binomial(1, self.propensity(X)).astype(float)
        df = pd.DataFrame(X, columns=self.covariates)
        df.insert(0, "A", a)
        df["Y"] = _mu(a, X) + rng.normal(0, self.sigma, n)
        return df

    def true_alpha(self, estimand: str, a, X):
        pi = self.propensity(X)
        if estimand == "ATE":
            return a / pi - (1 - a) / (1 - pi)
        if estimand == "TSM":
            return a / pi
        if estimand == "ATT":
            return a - (1 - a) * pi / (1 - pi)
        raise ValueError(estimand)

    def diagnose(self, n: int = 1_000_000, seed: int = 1) -> dict:
        d = self.draw(n, np.random.default_rng(seed))
        X, a = d[self.covariates].to_numpy(), d["A"].to_numpy()
        pi = self.propensity(X)
        ate, tsm = self.true_alpha("ATE", a, X), self.true_alpha("TSM", a, X)
        lo = np.minimum(pi, 1 - pi)
        rho = self.logit(X)
        design = np.column_stack([np.ones(len(X)), X])
        rho_lin = design @ np.linalg.lstsq(design, rho, rcond=None)[0]
        mu0 = _mu(a, X)
        return {
            "sd(logit)": rho.std(),
            "linear R2 of logit": 1 - np.var(rho - rho_lin) / np.var(rho),
            "corr(logit, f)": np.corrcoef(rho, _f(X))[0, 1],
            "corr(logit, mu)": np.corrcoef(rho, mu0)[0, 1],
            "P(A=1)": a.mean(),
            "pi 1%": np.quantile(pi, 0.01),
            "pi 99%": np.quantile(pi, 0.99),
            "share pi<0.05": np.mean(pi < 0.05),
            "share min(pi,1-pi)<0.05": np.mean(lo < 0.05),
            "share min(pi,1-pi)<0.01": np.mean(lo < 0.01),
            "ATE sd(alpha0)": ate.std(),
            "ATE max|alpha0|": np.abs(ate).max(),
            "ATE 99.9% |alpha0|": np.quantile(np.abs(ate), 0.999),
            "TSM max alpha0": tsm.max(),
            "TSM sd(alpha0)": tsm.std(),
            "ATT max|alpha0|": np.abs(self.true_alpha("ATT", a, X)).max(),
            "ATT sd(alpha0)": self.true_alpha("ATT", a, X).std(),
            **_outcome_diagnostics(d, self.covariates),
        }


# The logits. Each is the 5-covariate logit of the earlier study, in X1..X5,
# plus five weaker terms of the same kind in X6..X10, times a scale that
# brings sd(logit) back to the 5-covariate logit's (module docstring). Every
# one has mean 0 except _step, whose mean is 0.5. Module-level functions, so
# a DGP pickles into worker processes.
def _base(X):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = X[:, :10].T
    return 0.823 * (0.9 * x1 - 0.9 * x2 + 1.2 * (x3**2 - 1 / 3) + x4 * x5
                    + 0.6 * x6 + 0.7 * (x7**2 - 1 / 3) + 0.8 * (x8**2 - 1 / 3) + 0.6 * x9
                    + 0.6 * (np.abs(x10) - 0.5))


def _g05(X): return 0.5 * _base(X)
def _g1(X): return _base(X)
def _g2(X): return 2.0 * _base(X)
def _g3(X): return 3.0 * _base(X)


# tail and bulk have 2 confounders: their point is where the feature sits
# relative to pi (small in the tail, near 1/2 in the bulk), and terms in
# X3..X10 would move pi under the feature.
def _tail(X):
    x1, x2 = X[:, 0], X[:, 1]
    return 3 * x1 + 1.5 * np.sin(4 * np.pi * x2) * (x1 < -0.6)


def _bulk(X):
    x1, x2 = X[:, 0], X[:, 1]
    return 3 * x1 + 1.5 * np.sin(4 * np.pi * x2) * (np.abs(x1) < 0.2)


def _logistic(X):
    return 0.882 * (X[:, :10] @ np.array([0.8, -0.8, 0.6, 0.4, -0.3, 0.4, -0.4, 0.3, 0.3, -0.2]))


def _smooth(X):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = X[:, :10].T
    return 0.843 * (1.3 * np.sin(np.pi * x1) + np.cos(np.pi * x2) + 0.8 * x3 + 0.6 * np.tanh(2 * x4)
                    - 0.5 * np.cos(np.pi * x5) + 0.5 * np.sin(np.pi * x6) + 0.4 * x7 - 0.4 * x8
                    + 0.3 * np.sin(np.pi * x9) + 0.3 * np.cos(np.pi * x10))


# step: three large steps in X1..X3 and seven smaller centred ones in X4..X10.
_STEP_EXTRA_CUTS = np.array([0.5, -0.2, 0.0, 0.3, -0.5, 0.2, -0.4])
_STEP_EXTRA_SIZES = np.array([0.6, -0.6, 0.5, -0.5, 0.4, -0.4, 0.4])


def _step(X):
    x1, x2, x3 = X[:, :3].T
    big = 1.6 * (x1 > 0) - 1.6 * (x2 > 0.4) + 1.2 * (x3 > -0.3) - 1.1
    small = ((X[:, 3:10] > _STEP_EXTRA_CUTS) - (1 - _STEP_EXTRA_CUTS) / 2) @ _STEP_EXTRA_SIZES
    return 0.5 + 0.895 * (big + small)


def _sparse(X):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = X[:, :10].T
    return 0.872 * (1.2 * x1 - 1.2 * x2 + 1.5 * (x3**2 - 1 / 3) + 0.5 * x4 - 0.5 * x5 + 0.4 * x6
                    - 0.4 * x7 + 0.6 * (x8**2 - 1 / 3) + 0.3 * x9 - 0.3 * x10)


def _additive(X):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = X[:, :10].T
    return 0.818 * (np.sin(np.pi * x1) + 1.5 * (x2**2 - 1 / 3) - np.abs(x3) + 0.5 + 0.8 * x4 - 0.6 * x5
                    + 0.6 * np.cos(np.pi * x6) + 0.5 * np.tanh(3 * x7) - 0.6 * ((x8 > 0) - 0.5)
                    + 0.8 * x9**3 + 0.5 * (np.abs(x10) - 0.5))


def _interaction(X):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = X[:, :10].T
    return 0.814 * (2.5 * x1 * x2 * x3 + 1.5 * x4 * x5 + 1.2 * x6 * x7 + 1.5 * x8 * x9 * x10)


def _additive_g2(X): return 2.0 * _additive(X)


# Hard representers. hard_shared's logit is the outcome's own baseline f, so
# a learner that smooths over a feature of f misses it in alpha-hat and in
# mu-hat alike, and the two errors line up. hard_unshared's logit is f on the
# covariates permuted as (X3, X1, X4, X5, X2, X8, X9, X10, X6, X7): its
# nonlinear terms, such as sin(2 pi X3), 1.2 X1 X4 and X6 X7, appear nowhere
# in mu or tau. Its linear part is another linear function of X1..X10, so the
# two logits share part of a linear direction (corr(f(X), f(X perm)) =
# _RHO_F). The covariates are iid, so the two logits have exactly the same
# distribution: the same overlap and the same difficulty. _HARD_C gives the
# logit the standard deviation of overlap_g1; twice it, overlap_g2's.
_PERM = [2, 0, 3, 4, 1, 7, 8, 9, 5, 6]
_HARD_C = 0.668
def _hard_shared_1(X): return _HARD_C * _f(X)
def _hard_shared_2(X): return 2 * _HARD_C * _f(X)
def _hard_unshared_1(X): return _HARD_C * _f(X[:, _PERM])
def _hard_unshared_2(X): return 2 * _HARD_C * _f(X[:, _PERM])


# The mixing ladder between them: rho = c [w f(X) + sqrt(1 - w^2) f(X perm)] / k_w.
# w = 1 is hard_shared and w = 0 is hard_unshared. With corr(f(X), f(X perm))
# = _RHO_F (4M draws), k_w = sqrt(1 + 2 w sqrt(1 - w^2) _RHO_F) keeps sd(rho)
# equal to sd(c f) at every w, and the overlap matched.
_RHO_F = 0.083


def _mix(w, c):
    k = np.sqrt(1 + 2 * w * np.sqrt(1 - w**2) * _RHO_F)

    def logit(X):
        return c * (w * _f(X) + np.sqrt(1 - w**2) * _f(X[:, _PERM])) / k
    return logit


def _mix33_1(X): return _mix(1 / 3, _HARD_C)(X)
def _mix67_1(X): return _mix(2 / 3, _HARD_C)(X)
def _mix33_2(X): return _mix(1 / 3, 2 * _HARD_C)(X)
def _mix67_2(X): return _mix(2 / 3, 2 * _HARD_C)(X)


# steps10, meant for rieszboost: ten centred steps in X1..X10, with signs
# alternating so P(A = 1) is 1/2, among 20 covariates. The scale 0.6 matches
# overlap_g1's overlap (sd(logit) 0.88 against 0.88, sd(alpha0) 2.23 against
# 2.22, no units with min(pi, 1 - pi) < 0.05), where krrr wins, so only the
# shape changes. Boosting fits an additive sum of steps with one shallow tree
# per term and selects the ten variables. An isotropic kernel (krrr) smears
# the jumps and weighs all 20 dimensions; one tree (riesztree) or a forest
# has to build ten additive terms out of interactions.
_STEP_CUTS = np.array([-0.6, -0.3, 0.0, 0.3, 0.6, -0.45, -0.15, 0.15, 0.45, 0.0])
_STEP_SIGNS = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1])


def _steps10(X):
    return 0.6 * ((X[:, :10] > _STEP_CUTS) - (1 - _STEP_CUTS) / 2) @ _STEP_SIGNS


BINARY = {d.name: d for d in [
    BinaryDGP("overlap_g05", P, _g05),
    BinaryDGP("overlap_g1", P, _g1),
    BinaryDGP("overlap_g2", P, _g2),
    BinaryDGP("overlap_g3", P, _g3),
    BinaryDGP("tail_feature", P, _tail),
    BinaryDGP("bulk_feature", P, _bulk),
    BinaryDGP("logistic", P, _logistic),
    BinaryDGP("smooth", P, _smooth),
    BinaryDGP("step", P, _step),
    BinaryDGP("sparse50", 50, _sparse),
    BinaryDGP("additive", P, _additive),
    BinaryDGP("additive_g2", P, _additive_g2),
    BinaryDGP("interaction", P, _interaction),
    BinaryDGP("steps10", 20, _steps10),
    BinaryDGP("hard_shared_1", P, _hard_shared_1),
    BinaryDGP("hard_shared_2", P, _hard_shared_2),
    BinaryDGP("hard_unshared_1", P, _hard_unshared_1),
    BinaryDGP("hard_unshared_2", P, _hard_unshared_2),
    BinaryDGP("mix33_1", P, _mix33_1),
    BinaryDGP("mix67_1", P, _mix67_1),
    BinaryDGP("mix33_2", P, _mix33_2),
    BinaryDGP("mix67_2", P, _mix67_2),
]}


# ------------------------------------------------- continuous exposure ---

def _shift_mean(X):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 = X[:, :10].T
    return 0.845 * (0.8 * x1 - 0.6 * x2 + 0.5 * (x3**2 - 1 / 3) + 0.4 * x4 * x5 + 0.4 * x6 - 0.3 * x7
                    + 0.3 * np.sin(np.pi * x8) + 0.3 * (x9**2 - 1 / 3) + 0.2 * x10)


def _scale_one(X): return np.ones(len(X))
def _scale_hetero(X): return np.exp(0.6 * X[:, 0])


_SQ2 = np.sqrt(2.0)


def _eps_gauss(n, rng): return rng.normal(size=n)
def _pdf_gauss(e): return stats.norm.pdf(e)
def _eps_skew(n, rng): return (rng.gamma(2.0, 1.0, size=n) - 2.0) / _SQ2
def _pdf_skew(e): return _SQ2 * stats.gamma.pdf(_SQ2 * e + 2.0, 2.0)
def _eps_bimodal(n, rng): return 0.9 * rng.choice([-1.0, 1.0], size=n) + 0.45 * rng.normal(size=n)
def _pdf_bimodal(e): return 0.5 * (stats.norm.pdf(e, -0.9, 0.45) + stats.norm.pdf(e, 0.9, 0.45))


@dataclass(frozen=True)
class ShiftDGP:
    """A = m(X) + s(X) eps. The estimand is the additive shift effect
    E[mu(A + delta, X) - mu(A, X)], whose representer is
    alpha0(a, x) = p(a - delta | x) / p(a | x) - 1."""
    name: str
    scale: Callable[[np.ndarray], np.ndarray]
    eps: Callable[[int, np.random.Generator], np.ndarray]
    eps_pdf: Callable[[np.ndarray], np.ndarray]
    p: int = P
    sigma: float = SIGMA

    @property
    def covariates(self) -> list[str]:
        return [f"X{j}" for j in range(1, self.p + 1)]

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        X = _unif(self.p)(n, rng)
        a = _shift_mean(X) + self.scale(X) * self.eps(n, rng)
        df = pd.DataFrame(X, columns=self.covariates)
        df.insert(0, "A", a)
        df["Y"] = _mu(a, X) + rng.normal(0, self.sigma, n)
        return df

    def density(self, a, X):
        s = self.scale(X)
        return self.eps_pdf((a - _shift_mean(X)) / s) / s

    def true_alpha(self, estimand: str, a, X):
        """SHIFT: r(a, x) - 1, with r(a, x) = p(a - delta | x) / p(a | x).
        LOCALSHIFT: 1(a < t + delta) r(a, x) - 1(a < t), the representer of
        the LASE's numerator (substitute a -> a - delta in E[1(A < t)
        mu(A + delta, X)])."""
        r = self.density(a - DELTA, X) / self.density(a, X)
        if estimand == "SHIFT":
            return r - 1.0
        assert estimand == "LOCALSHIFT"
        return (a < THRESHOLD + DELTA) * r - (a < THRESHOLD)

    def diagnose(self, n: int = 1_000_000, seed: int = 1) -> dict:
        d = self.draw(n, np.random.default_rng(seed))
        X, a = d[self.covariates].to_numpy(), d["A"].to_numpy()
        alpha = self.true_alpha("SHIFT", a, X)
        return {
            "sd(A)": a.std(),
            "mean alpha0": alpha.mean(),
            "sd(alpha0)": alpha.std(),
            "max|alpha0|": np.abs(alpha).max(),
            "99.9% |alpha0|": np.quantile(np.abs(alpha), 0.999),
            "share alpha0 > 3": np.mean(alpha > 3),
            "psi0": true_psi(self.name, "SHIFT"),
            "P(A < t)": np.mean(a < THRESHOLD),
            "LASE max|alpha0|": np.abs(self.true_alpha("LOCALSHIFT", a, X)).max(),
            "LASE psi0": true_psi(self.name, "LOCALSHIFT"),
            **_outcome_diagnostics(d, self.covariates),
        }


SHIFT = {d.name: d for d in [
    ShiftDGP("shift_gauss", _scale_one, _eps_gauss, _pdf_gauss),
    ShiftDGP("shift_hetero", _scale_hetero, _eps_gauss, _pdf_gauss),
    ShiftDGP("shift_skew", _scale_one, _eps_skew, _pdf_skew),
    ShiftDGP("shift_bimodal", _scale_one, _eps_bimodal, _pdf_bimodal),
]}

DGPS = {**BINARY, **SHIFT}


if __name__ == "__main__":
    import sys
    rows = {name: DGPS[name].diagnose() for name in (sys.argv[1:] or DGPS)}
    pd.set_option("display.width", 200)
    for kind in (BinaryDGP, ShiftDGP):
        sub = {k: v for k, v in rows.items() if isinstance(DGPS[k], kind)}
        if sub:
            print(pd.DataFrame(sub).T.to_string(float_format=lambda v: f"{v:.4g}"), "\n")
