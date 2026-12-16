"""Claim 2 (PLAN.md): what each Riesz learner costs as n grows.

One DGP (overlap_g1, the ATE, the claim-4 DGP), a ladder of training sizes,
and, per (learner, n, rep), one fit at each setting of the learner's pilot
grid on the whole training sample, starting with the setting chosen most
often for overlap_g1 at n = 1000 in split_v3 (the modal setting). Each task
runs in its own process on one thread, as in pilot.py, and records

  * seconds: wall time of .fit() alone at the modal setting (data drawn and
    the package imported before the clock starts);
  * sweep_seconds: the same summed over the grid. pilot.py's tuned task is
    about K = 5 sweeps on 4/5 of the data plus one refit, so the sweep is the
    learner's tuning cost up to that factor;
  * peak_gb: the process's peak resident memory, and base_gb, the same before
    the fit, so peak_gb - base_gb is what the fit added;
  * rmse: alpha-hat RMSE against alpha0 on 5000 test draws, with A integrated
    out given X (as in pilot.py), so a faster solver's accuracy cost shows.

Kernel ridge (krrr) runs with each of the package's three solvers:
  krrr_direct  eigendecomposition of the n_o x n_o kernel matrix: O(n_o^3)
               time, O(n_o^2) memory. The package's choice up to 3000
               augmented rows.
  krrr_cg      conjugate gradients on the same full kernel matrix, with a
               Nystrom preconditioner: the same estimator as krrr_direct up
               to the CG tolerance, O(n_o^2) time per iteration and O(n_o^2)
               memory. The package's choice above 3000 augmented rows.
  krrr_rff     1024 random Fourier features: an approximation, O(n) memory.
n_o is the number of original training rows the solve uses, (1 -
validation_fraction) n = 0.8 n. A fit whose kernel matrices would need more
than --mem-gb is skipped and recorded with its estimate, so the laptop does
not swap. A learner that times out or fails at some n is not run at larger n
for that replicate.

split_v3's measured tuned times (n <= 4000) check the sweep-based estimate.
--quick runs the modal setting alone, for the scaling curve at large n.

Usage:
  .venv/bin/python examples/simulations/timing.py run --ns 500 1000 2000 --reps 0:2
  .venv/bin/python examples/simulations/timing.py run --ns 500 1000 2000 4000 8000 16000 32000 --reps 0:5 --timeout 3600
  .venv/bin/python examples/simulations/timing.py summarize
"""

from __future__ import annotations

import _env  # noqa: F401  (threads and import paths; must precede numpy)

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# $RIESZ_SIM_OUT/timing, as pilot.py writes to $RIESZ_SIM_OUT/<run> (on Savio, scratch).
OUT = Path(os.environ.get("RIESZ_SIM_OUT", HERE / "results")) / "timing"
DGP = "overlap_g1"
ESTIMAND = "ATE"
N_EVAL = 5000
VALID_FRAC = 0.2

# Modal setting for overlap_g1, ATE, n = 1000 in split_v3 (reps 0-99).
SETTINGS = {
    "rieszboost": dict(max_depth=1, reg_lambda=100.0, learning_rate=0.2),
    "riesznet": dict(learning_rate=3e-5),
    "forestriesz": dict(min_samples_leaf=20),
    "krrr_direct": dict(length_scale_mult=4.0),
    "krrr_cg": dict(length_scale_mult=4.0),
    "krrr_rff": dict(length_scale_mult=4.0),
}
METHODS = list(SETTINGS)
GRID_OF = {"rieszboost": "rieszboost", "riesznet": "riesznet", "forestriesz": "forestriesz",
           "krrr_direct": "krrr", "krrr_cg": "krrr", "krrr_rff": "krrr"}


def _rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def kernel_gb(method, n):
    """Peak memory of a krrr solve, from the kernel matrices it holds: K_oo
    (n_o^2) and K_vo (n_v n_o), and for the direct solver the eigenvectors
    (n_o^2) and LAPACK's workspace (about n_o^2 more). Calibrated on Savio
    (job 43375425, 2026-12-16): CG peaked at 2.4 times its two matrices at
    n = 16000, 32000 and 64000 (4.1, 15.5 and 61.6 GB; the kernel
    evaluation's temporaries), and the direct solver at 1.7 times its four
    at n = 4000 and 8000."""
    if method not in ("krrr_direct", "krrr_cg"):
        return 0.0
    n_o, n_v = (1 - VALID_FRAC) * n, VALID_FRAC * n
    if method == "krrr_cg":
        return 2.4 * 8 * (n_o**2 + n_v * n_o) / 1e9
    return 1.7 * 8 * (3 * n_o**2 + n_v * n_o) / 1e9


def task_path(method, n, rep):
    return OUT / method / f"n{n}_rep{rep:03d}.json"


def one(method, n, rep, quick=False):
    """Run one fit in this process and write its record."""
    import numpy as np

    import dgp as D
    import pilot as P

    base = _rss_gb()
    g = D.DGPS[DGP]
    train, _, _ = P.sample_data(DGP, n, rep)
    covs = g.covariates
    cols = ["A"] + covs
    est = P._estimand(ESTIMAND, covs)

    def make(s):
        if method.startswith("krrr"):
            from krrr import Gaussian, KernelRieszRegressor
            solver = {"direct": "direct", "cg": "nystrom_cg", "rff": "rff"}[method.split("_")[1]]
            return KernelRieszRegressor(
                estimand=est, solver=solver,
                kernel=Gaussian(length_scale=s["length_scale_mult"] * P._median_distance(train, covs)),
                validation_fraction=VALID_FRAC, random_state=P.SEED)
        return P.RIESZ[method](est, covs, train, **s)

    # Every setting of the learner's pilot grid, once each on the whole
    # training sample; the modal setting first, and its fit is kept.
    grid = P.GRIDS[GRID_OF[method]]
    grid = [SETTINGS[method]] + [s for s in grid if s != SETTINGS[method]]
    if quick:
        grid = grid[:1]
    sweep = []
    for i, s in enumerate(grid):
        mi = make(s)
        t0 = time.perf_counter()
        mi.fit(train[cols])
        sweep.append(time.perf_counter() - t0)
        if i == 0:
            m = mi
    seconds = sweep[0]
    peak = _rss_gb()

    test = g.draw(N_EVAL, np.random.default_rng([P.BASE_SEED, 7, 10**6]))
    X = test[covs].to_numpy()
    pi = g.propensity(X)
    one_, zero_ = np.ones(N_EVAL), np.zeros(N_EVAL)
    a1 = m.predict(test[cols].assign(A=1.0))
    a0 = m.predict(test[cols].assign(A=0.0))
    e1 = a1 - g.true_alpha(ESTIMAND, one_, X)
    e0 = a0 - g.true_alpha(ESTIMAND, zero_, X)
    rmse = float(np.sqrt(np.mean(pi * e1**2 + (1 - pi) * e0**2)))

    rec = dict(method=method, n=n, rep=rep, dgp=DGP, setting=SETTINGS[method], status="ok",
               seconds=seconds, sweep_seconds=float(sum(sweep)), grid_settings=len(sweep),
               sweep=[float(x) for x in sweep], base_gb=base, peak_gb=peak, rmse=rmse)
    if method == "krrr_cg":
        # CG status at the chosen lambda: 0 = converged, > 0 = hit cg_max_iter.
        rec["cg_info"] = (m.predictor_.result.extra or {}).get("cg_info")
    path = task_path(method, n, rep)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def cmd_run(args):
    lo, hi = map(int, args.reps.split(":"))
    methods = args.methods or METHODS
    for rep in range(lo, hi):
        # A learner that timed out, failed or was skipped for memory at a
        # smaller n, in this call or an earlier one, is not run again.
        stopped = {m for m in methods for f in (OUT / m).glob(f"n*_rep{rep:03d}.json")
                   if int(f.name[1:].split("_")[0]) < min(args.ns)
                   and json.loads(f.read_text())["status"] != "ok"}
        for n in sorted(args.ns):
            for method in methods:
                path = task_path(method, n, rep)
                if path.exists() and not args.overwrite:
                    if json.loads(path.read_text())["status"] != "ok":
                        stopped.add(method)
                    continue
                rec = dict(method=method, n=n, rep=rep, dgp=DGP, setting=SETTINGS[method])
                need = kernel_gb(method, n)
                if method in stopped:
                    continue
                if need > args.mem_gb:
                    rec.update(status="skipped_memory", need_gb=need)
                else:
                    t0 = time.time()
                    try:
                        p = subprocess.run([sys.executable, __file__, "one", method, str(n), str(rep)] + (["--quick"] if args.quick else []),
                                           timeout=args.timeout, capture_output=True, text=True)
                        if p.returncode == 0:
                            r = json.loads(path.read_text())
                            print(f"rep {rep} n {n:6d} {method:12s} {r['seconds']:8.1f}s "
                                  f"sweep {r['sweep_seconds']:8.1f}s ({r['grid_settings']}) {r['peak_gb']:6.2f} GB  rmse {r['rmse']:.3f}", flush=True)
                            continue
                        rec.update(status="error", error=p.stderr[-2000:])
                    except subprocess.TimeoutExpired:
                        rec.update(status="timeout", seconds=time.time() - t0)
                print(f"rep {rep} n {n:6d} {method:12s} {rec['status']}", flush=True)
                stopped.add(method)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rec))


def cmd_summarize(args):
    import pandas as pd

    import pilot as P
    recs = [json.loads(f.read_text()) for f in OUT.glob("*/n*_rep*.json")]
    if not recs:
        print("no results in", OUT)
        return
    df = pd.DataFrame(recs)
    ok = df[df.status == "ok"]
    agg = ok.groupby(["method", "n"]).agg(reps=("rep", "size"), seconds=("seconds", "median"),
                                          sweep_s=("sweep_seconds", "median"),
                                          settings=("grid_settings", "max"),
                                          peak_gb=("peak_gb", "max"), rmse=("rmse", "mean"))
    print(f"{DGP}, {ESTIMAND}: median seconds per fit, max peak GB, mean alpha-hat RMSE\n")
    print(agg.round(3).to_string())
    bad = df[df.status != "ok"]
    if len(bad):
        print("\nnot run or failed:")
        print(bad.groupby(["method", "n", "status"]).size().to_string())
        if "need_gb" in bad:
            print(bad.dropna(subset=["need_gb"]).groupby(["method", "n"]).need_gb.first().round(1).to_string())
    print(f"\nseconds: the modal setting; sweep_s: one fit at every grid setting. pilot.py's tuned"
          f" task is about {P.K} sweeps on 4/5 of the data plus one refit.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ns", type=int, nargs="+", default=[500, 1000, 2000, 4000, 8000, 16000, 32000])
    r.add_argument("--reps", default="0:5")
    r.add_argument("--methods", nargs="+", choices=METHODS)
    r.add_argument("--timeout", type=float, default=3600)
    r.add_argument("--mem-gb", type=float, default=20)
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--quick", action="store_true", help="modal setting only, no grid sweep")
    o = sub.add_parser("one")
    o.add_argument("method")
    o.add_argument("n", type=int)
    o.add_argument("rep", type=int)
    o.add_argument("--quick", action="store_true")
    sub.add_parser("summarize")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "one":
        one(a.method, a.n, a.rep, a.quick)
    else:
        cmd_summarize(a)


if __name__ == "__main__":
    main()
