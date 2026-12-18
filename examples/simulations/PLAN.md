# Simulation plan, narrowed (2026-12-16)

Four claims, each with one main display. AIMS.md keeps the history; this file is the plan.
Numbers quoted below come from results already on disk: `final_split` (5 covariates, 500 reps) and `split_v3` (15 covariates, reps 0–99).

| # | Claim | Data | New compute |
|---|---|---|---|
| 1 | Which Riesz learner is best for ψ̂ depends on the DGP (RMSE, SD, coverage) | 5-covariate ATE DGPs, `final_split`, 500 reps | none |
| 2 | Learners differ in cost, and kernel ridge is the one that does not scale | one DGP, ladder of n | timing runs only |
| 3 | Each loss earns its place for the TSM | `split_v3` TSM ladder, rieszboost only | bsq reps 0–99, then all three to 500 |
| 4 | The package's Riesz super learner does at least as well as a plug-in super learner built from the same learners | one DGP, n = 1000 | new: both super learners |

---

## Claim 1: the best learner depends on the DGP

**Aim.** At n = 1000 for the ATE, no single Riesz learner has the lowest ψ̂ RMSE in every DGP, and in at least three DGPs a different learner is resolved best (paired z ≥ 3 against the runner-up).

**What `final_split` already shows** (ATE, every learner capped at 0.01, 500 reps):

| DGP | Best on ψ̂ RMSE | z vs runner-up | Worst / best RMSE |
|---|---|---|---|
| additive | rieszboost | 3.2 (krrr) | 1.24 |
| bulk_feature | krrr | 3.9 (augforestriesz) | 1.52 |
| tail_feature | krrr | 3.0 (rieszboost) | 1.38 |
| overlap_g3 | forestriesz | 4.8 (rieszboost) | 1.58 |

In the other 9 ATE DGPs, and in every ATT and shift DGP, the best and runner-up are not resolved (z ≤ 2.4).
riesznet is never resolved best, and it is the worst learner in 7 of 13 ATE DGPs.

**Main display (mockup).** One table, rows = learners, column groups = the four DGPs above, cells = ψ̂ RMSE ratio to the best learner in that DGP, with SD ratio and coverage beside it. The best learner in each column is bold, and cells resolved worse than the best are marked.

> *Caption: The Riesz learner with the lowest ψ̂ RMSE changes with the DGP: boosting for an additive propensity, kernel ridge where the propensity's signal is in a smooth feature, and the forest at weak overlap. ATE, n = 1000, 500 replicates.*

**Caveat to say in the text.** Differences are larger on α̂ RMSE than on ψ̂: the SD of the runner-up is at most 1.17 times the best learner's in any DGP, and coverage differs only at weak overlap (overlap_g3: 0.81–0.93).
That follows from ψ̂'s error being mostly the shared outcome-model error in binary DGPs.

**Appendix.** The other 9 ATE DGPs, ATT, shift and LASE, from the same run (decision E).
On ψ̂ RMSE against each block's plug-in (both capped at 0.05):
- **ATT:** the Riesz learners are at 0.90–1.15×, with coverage 0.87–0.94. Worse at weak overlap: overlap_g2 and g3 cover 0.87–0.88, against 0.93 for the plug-in.
- **LASE:** rieszboost and krrr are at 0.95–1.00×, and riesznet at 1.03–1.11×.

---

## Claim 2: computational cost

**What the current runs show.** In the current runs kernel ridge (krrr) is never slow.
Median seconds per tuned task (5-fold CV over the grid, then the refit), split_v3 TSM block:

| n | krrr | forestriesz | rieszboost | riesznet | XGBoost plug-in |
|---|---|---|---|---|---|
| 250 | 0.8 | 4.2 | 66 | 20 | 4.1 |
| 1000 | 5.7 | 14 | 101 | 51 | 9.9 |
| 4000 | 33 | 73 | 174 | 256 | 24 |

**What krrr's three solvers are** (read from `packages/krrr`; `solver="auto"` uses direct up to 3,000 augmented rows, then CG):

| Solver | What it computes | Time | Memory |
|---|---|---|---|
| direct | exact KRR, one eigendecomposition for the whole λ path | O(n³) | O(n²) |
| nystrom_cg | the *same* exact KRR, by conjugate gradients on the full kernel matrix; Nyström is only the preconditioner | O(n²) per iteration | O(n²) |
| rff | an approximation: 1,024 random Fourier features | O(n) | O(n) |

So the package's switch to CG is not an approximation: CG and direct give identical α̂ (checked below).
Both still hold the full n × n kernel matrix, so memory, not time, is the wall that every exact solver hits.
The claim becomes: **exact kernel ridge is the only learner whose cost grows faster than about n log n: cubic time with the direct solver, and quadratic memory with either exact solver. Random features make it scale, at an accuracy cost to be measured.**

**Design (decision A, 2026-12-16: time exact against approximate).** `timing.py`. One DGP (overlap_g1, ATE: the claim-4 DGP), n ∈ {500, 1000, 2000, 4000, 8000, 16000, 32000}.
Learners: rieszboost, riesznet, forestriesz, krrr_direct, krrr_cg, krrr_rff. Each task runs in its own process on one thread, as in the pilot, and records:
- wall time at the modal setting;
- a sweep: one fit at every setting of the pilot grid, which is the tuning cost up to the factor of 5 folds;
- peak memory;
- α̂ RMSE on 5,000 test draws.

A learner that times out (default 1 h) stops for larger n. A krrr fit whose kernel matrices would need more than 20 GB is skipped, and its estimated memory is recorded.

**Smoke test (1 rep, n ≤ 2000, sweep seconds).**

| n | rieszboost (40 settings) | riesznet (8) | forestriesz (7) | krrr direct (7) | krrr CG (7) | krrr RFF (7) |
|---|---|---|---|---|---|---|
| 500 | 5.7 | 3.0 | 0.8 | 0.1 | 0.1 | 1.5 |
| 1000 | 7.7 | 3.4 | 1.8 | 0.4 | 0.2 | 1.6 |
| 2000 | 9.6 | 5.0 | 4.3 | 2.4 | 0.7 | 1.8 |

α̂ RMSE is identical for direct and CG (0.784, 0.785, 0.721), and RFF is within 0.005 of them. Every CG fit converged.
Direct grows 5.5× per doubling of n at 1000 → 2000, approaching cubic's 8×. Extrapolated, a direct sweep takes about 20 min at n = 16,000 and about 3 h at 32,000 on one thread. The memory estimate at 32,000 is 17 GB direct and 7 GB CG.

**Proposed run.** Laptop, about 3 h, sequential:

```bash
cd ~/Documents/research/rieszreg_sims/rieszreg && .venv/bin/python examples/simulations/timing.py run --ns 500 1000 2000 4000 8000 16000 --reps 0:3
```

```bash
cd ~/Documents/research/rieszreg_sims/rieszreg && .venv/bin/python examples/simulations/timing.py run --ns 32000 --reps 0:3 --quick --timeout 7200
```

(`PYTHONPYCACHEPREFIX` may be needed; see the local-env notes.)

**On Savio, 2026-12-16** (`results/timing`, copied 2026-12-17). savio3, one thread per learner, reps 0–2, median over reps.
Job 43375425 ran the sweeps (n ≤ 16,000) for all six learners and started n = 32,000 and 64,000 before it was cancelled after 16 min.
Job 43378112 (4 h 16 min) ran rieszboost, riesznet, forestriesz and krrr_rff at n = 128,000 to 1,024,000.
A fill-in job (2026-12-17) finished riesznet and CG at 32,000 and 64,000, so every cell has 3 reps except the direct solver's (rep 0 only).

Seconds per fit at the modal setting (peak GB in parentheses where over 2 GB):

| n | rieszboost | forestriesz | riesznet | krrr RFF | krrr CG | krrr direct |
|---|---|---|---|---|---|---|
| 1,000 | 0.3 | 0.4 | 3.7 | 0.8 | 0.05 | 0.13 |
| 4,000 | 0.5 | 2.3 | 9.1 | 1.0 | 0.8 | 6.7 |
| 16,000 | 1.0 | 12.6 | 61 | 2.1 | 11.9 (4.1) | stopped |
| 64,000 | 5.1 | 65 | 239 | 6.3 (2.3) | 185 (61.6) | |
| 256,000 | 23 | 351 | 1,097 | 24 (8.5) | | |
| 1,024,000 | 139 | 1,834 | 2,103 | 98 (33.6) | | |

- **Every learner reaches a million rows on one core**: kernel ridge by RFF in 1.6 min, rieszboost 2.3 min, forestriesz 31 min, riesznet 35 min. All but RFF stay under 3 GB.
- **The exact kernel solvers hit the wall.** Direct ran to 8,000 only (rep 0; 51 s per fit, 362 s per sweep, 7.7× per doubling). CG reached 64,000 at 62 GB, about 4× per doubling, so 128,000 would need about 250 GB.
- **RFF costs nothing in α̂ RMSE**: 0.722 against CG's 0.718 at 16,000, and 0.721 at every n.
- **The RMSE column is not an accuracy comparison across learners.** Every fit uses one fixed modal setting from n = 1,000 tuning. Kernel ridge flattens at 0.72 for the exact solvers too, and rieszboost at 0.58 (depth 1), while riesznet keeps falling to 0.24. A tuned learner at large n would do better. Claim 2 reports RMSE only to compare RFF with exact.
- **Tuning cost** (sweep over the pilot grid, n = 16,000): rieszboost 75 s (40 settings), forestriesz 94 s (7), riesznet 129 s (8), CG 108 s (7), RFF 16 s (7).

**What this does to the claim.** With RFF, kernel ridge is the *cheapest* learner, not the slowest.
So claim 2 is no longer "kernel ridge is slow". It becomes: **every learner in the package scales to a million rows on one core; kernel ridge does so only with its approximate solver, which costs nothing in α̂ RMSE here, while its exact solvers hit a wall (cubic time for direct, quadratic memory for both).**

**Main display (mockup).** Two log–log panels sharing x = n, from 500 to 1,024,000.
- Left: seconds per fit at the modal setting, one line per learner. Kernel ridge is drawn solid for RFF, with exact CG and direct dashed and ending where they stopped.
- Right: peak memory, same lines.

The tuning cost (grid sweeps, n ≤ 16,000) and α̂ RMSE go in a small table beside the plots.

> *Caption: The package's learners all fit a million rows on one core within 35 minutes. Kernel ridge does so with random features in under 2 minutes, matching its exact fit's α̂ RMSE, while the exact solvers stop well short: the direct solver's time grows about eightfold per doubling of n (51 s at 8,000), and conjugate gradients needs 62 GB of kernel matrix at 64,000.*

---

## Claim 3: the losses

**Aim.** For the TSM, with rieszboost fixed, the squared, KL and bounded-squared losses each do best somewhere on the n ladder (250, 1000, 4000) or across the three DGPs (additive, additive_g2, interaction).

**Losses available for the TSM.** Squared, KL (exp link, α̂ > 0) and BoundedSquared(0, 100) fit it directly.
BernoulliLoss is left out (decision C): it needs α ∈ (0, 1), and the TSM's α is 0 or 1/π, which is at least 1, so it would need a rescaled TSM that the package does not ship.

**Measures.** α̂ RMSE, ψ̂ RMSE, coverage, and the share of treated units with α̂ ≤ 0 (squared loss only; the other two cannot go there).
That last column is the plainest justification for KL and bounded squared, independent of RMSE.

**Main display (mockup).** Rows = loss, columns = n within each DGP, cells = α̂ RMSE ratio to squared loss, with ψ̂ coverage and the negative-weight share beside it.

> *Caption: KL and bounded squared never produce a negative weight; KL lowers α̂ RMSE when ___ and costs ___ when ___.*

**Status.** Squared and KL have reps 0–99 in `split_v3`; bsq needs reps 0–99 (its λ = 1000 edge to be checked), then all three extend to 500.

---

## Claim 4: the package is at least as good as a plug-in

**Aim.** On one DGP at n = 1000, the one-step ATE with the Riesz super learner's α̂ has ψ̂ RMSE no more than 10% above the one with the plug-in super learner's α̂ (upper end of the 95% interval for the RMSE ratio below 1.10), and coverage within 0.02 of it.
The margin of 1.10 is decision D: a 10% RMSE gap means intervals about 10% wider, which few readers would count as a practical difference. About 500 replicates should resolve it if the two are close, and the claim-4 pilot sets the final number with the equivalence check.

**Matched libraries.** One learner per family, the same family on both sides:

| Family | Riesz super learner | Plug-in super learner (propensity π̂, then α = A/π̂ − (1−A)/(1−π̂), clipped at 0.01) |
|---|---|---|
| Boosted trees | rieszboost | XGBoost classifier |
| Forest | forestriesz | random forest classifier |
| Kernel | krrr | kernel logistic regression (same Gaussian kernel) |
| Neural net | riesznet (64, 64) | MLP classifier, same architecture |

No linear learner on either side (decision B), so the two libraries hold the same four families.
Logistic regression could join the plug-in side alone, as an extra that only makes the comparator stronger.

forestriesz stays in although it shares a family with boosting, since it is the best learner at weak overlap.
riesztree and augforestriesz are left out: neither was ever resolved best.

**Combining.** Convex weights over the learners' cross-validated predictions: by Riesz loss for the Riesz super learner (a quadratic program, since the squared Riesz loss is quadratic in the weights) and by log loss for the plug-in super learner.
Neither super learner exists in the package, so both live in `superlearner.py`, run through `pilot.py` as block `sl`.
That way they share pilot.py's datasets, outcome model, one-step estimator and caps.

**Build (2026-12-16).**
- Each member is tuned by pilot.py's 5-fold CV over its pilot grid.
- Its out-of-fold predictions come from refitting the chosen setting on each fold's other four folds. XGBoost's tuning fits early-stop on the held-out fold itself, so they are not reused.
- The Riesz members' predictions are capped at 100 (clip01) before weighting. The super learner is reported capped at 0.01, as every Riesz learner is.

Each task also stores the discrete super learner and every member alone, which gives the "best single learner" rows.
The plug-in members copy the matching Riesz learner where they can:
- **Random forest:** ForestRiesz's 100 trees, 45% subsample, every feature at each split, and its leaf-size grid.
- **Kernel logistic regression:** same Gaussian kernel and length-scale grid, plus a penalty grid.
- **MLP:** riesznet's (64, 64) shape and learning-rate grid, but ReLU, since scikit-learn has no ELU.

**Smoke test** (`results/sl_smoke`, 2 reps): 0 errors.
- **Weights:** forestriesz and rieszboost get most of the Riesz weight; kernel logistic and XGBoost most of the plug-in weight.
- **Cost:** about 130 core-seconds per replicate (outcome 48, plug-in SL 18, Riesz SL 66).
- **Grid edge:** kernel logistic picked the smallest penalty, 1e-4, in both fits, so its grid moved down two steps to {1e-6, …, 1e-2}. After the move, one of two fits is at 1e-6 with a larger length scale. The pilot's plateau check decides whether it moves again.
- **Unit check:** both weight solvers put 97–99% of the weight on the true learner in a synthetic test.

**Runs.** The 100-rep pilot is about 4 core-hours, roughly 25 min on the laptop with 9 processes:

```bash
cd ~/Documents/research/rieszreg_sims/rieszreg/examples/simulations && RIESZ_SIM_RUN=claim4 ../../.venv/bin/python pilot.py run --blocks sl --reps 0:100 --jobs 9
```

```bash
cd ~/Documents/research/rieszreg_sims/rieszreg/examples/simulations && RIESZ_SIM_RUN=claim4 ../../.venv/bin/python superlearner.py summarize
```

The summary prints the ψ̂ table, the RMSE ratio with its bootstrap interval against the 1.10 margin, member weights and grid edges.
The pilot then sets the number of replicates. The full 500 reps would be about 18 core-hours, roughly 2 h on the laptop.
On Savio, `savio_claim4.sh` runs it on one 32-core node: `REPS=0:100` for the pilot, then `REPS=100:500`. Output goes to `$RIESZ_SIM_OUT/claim4`.

**Pilot (Savio job 43375424, 2026-12-16; `results/claim4`, 100 reps, 0 errors).** About 3 min per Riesz SL task on Savio, three times the laptop.

| ψ̂ | bias | empSE | RMSE | coverage |
|---|---|---|---|---|
| Riesz SL (clip01) | 0.023 | 0.088 | 0.091 | 0.91 |
| plug-in SL (clip01) | 0.014 | 0.086 | 0.087 | 0.93 |
| Riesz discrete SL | 0.021 | 0.091 | 0.093 | 0.91 |
| plug-in discrete SL | 0.016 | 0.089 | 0.090 | 0.92 |
| best Riesz member (forestriesz) | 0.017 | 0.089 | 0.090 | 0.92 |
| best plug-in member (random forest) | 0.014 | 0.086 | 0.086 | 0.93 |
| oracle α₀ | 0.002 | 0.099 | 0.099 | 0.94 |

- **Margin.** RMSE ratio, Riesz SL / plug-in SL: 1.043 [1.000, 1.089] (bootstrap). Non-inferiority at 1.10 is met at 100 reps, but narrowly.
- **What it says.** The Riesz SL is about 4% worse (z ≈ 1.9, not resolved), with more bias (0.023 against 0.014) and coverage 0.02 lower (MCSE 0.014).
  So the honest wording is "within 10%, a few percent worse here", not "at least as good". Every Riesz member has more bias than the best two plug-in members.
- **Weights.** Riesz SL: forestriesz 0.53, rieszboost 0.24, krrr 0.16, riesznet 0.08. Plug-in SL: kernel logistic 0.49, XGBoost 0.37, random forest 0.12, MLP 0.03.
- **Pairing.** The Riesz members' chosen settings and α̂ match split_v3's ATE runs on the same datasets exactly, in all 100 reps.
- **Edges.** Every edge chosen often is a hard limit (forest leaf 1, depth 1, λ = 0) or a plateau: drop ≤ 0.25 SE of one fit's CV risk. That covers rieszboost λ = 1000 (17% of fits) and both learning rates, riesznet 3e-5 (26%), and kernel logistic λ = 1e-6 (18%). No grid moves.
- **Sizing** (delta-method SE of the ratio, 0.023 at 100 reps). If the ratio holds, the upper bound falls to 1.075 at 200 reps, 1.063 at 500 and 1.057 at 1000.
  500 keeps the bound under 1.10 even if the true ratio is as high as about 1.08, and puts the coverage MCSE near 0.012. **Recommended: 500** (`REPS=100:500`, about 1 h on one Savio node, no code change).

**Full run (Savio job 43379654, 2026-12-16; `results/claim4`, 500 reps, 0 errors of 1,500 tasks).** MCSE of bias about 0.004, of coverage about 0.011.

| ψ̂ | bias | empSE | RMSE | SE/empSE | coverage |
|---|---|---|---|---|---|
| Riesz SL (clip01) | 0.020 | 0.094 | 0.096 | 0.95 | 0.936 |
| plug-in SL (clip01) | 0.011 | 0.094 | 0.095 | 0.95 | 0.948 |
| Riesz discrete SL | 0.019 | 0.096 | 0.098 | 0.94 | 0.938 |
| plug-in discrete SL | 0.012 | 0.099 | 0.099 | 0.94 | 0.932 |
| best Riesz member (krrr) | 0.019 | 0.093 | 0.095 | 0.94 | 0.940 |
| best plug-in member (random forest) | 0.015 | 0.093 | 0.094 | 0.96 | 0.940 |
| oracle α₀ | −0.000 | 0.097 | 0.097 | 0.96 | 0.942 |

- **Margin.** RMSE ratio, Riesz SL / plug-in SL: **1.009 [0.991, 1.027]**. Non-inferiority at 1.10 is met with room, and the interval rules out a gap of more than 3% either way. The pilot's 1.043 was partly noise.
- **Bias.** The Riesz SL is more biased (0.020, about 4.7 MCSE from 0, against 0.011), but its variance is the same, so RMSE barely differs and coverage is 0.936 against 0.948.
- **Weights** as in the pilot: Riesz SL forestriesz 0.53, rieszboost 0.22, krrr 0.17, riesznet 0.08; plug-in SL kernel logistic 0.48, XGBoost 0.36, random forest 0.12, MLP 0.04.
- **The MLP plug-in alone is unstable** (empSE 0.205, SE/empSE 0.54), and its weight in the plug-in SL is near zero. riesznet alone is not (empSE 0.095).
- **Edges** match the pilot's: hard limits (depth 1) or the plateaus checked there. No grid moves.
- **Wording.** "The one-step estimator with the Riesz super learner's α̂ had ψ̂ RMSE 1.01 times that of the plug-in super learner (95% interval 0.99–1.03), well within the 10% non-inferiority margin."

**Other estimands (added 2026-12-17, user request).** Blocks `sl_att` (ATT, overlap_g1, the ATE's datasets), `sl_shift` and `sl_localshift` (ASE and LASE, both on shift_gauss's datasets), n = 1000, headline cap clip05.
- The Riesz SL's weights now minimize each estimand's own squared Riesz loss, computed from the package's augmented rows (`superlearner.riesz_weights`). On the ATE this reproduces the old formula to 1e-15, and the laptop's ATE reps 0–1 exactly.
- Shift and LASE: the plug-in side estimates the density ratio by classification (observed (A, X) against (A + δ, X), as `plugin_classif`), with the same four classifier families. The forest member on the Riesz side is AugForestRiesz, since the published ForestRiesz cannot fit a shift.
- shift_gauss because both plug-in and Riesz learners covered there in split_v3 (plug-in classifier 0.92, riesznet 0.94). On shift_hetero and shift_bimodal the plug-in itself undercovers (0.67, 0.81).
- Smoke test (2 reps per block, laptop): 0 errors; about 80 s per Riesz SL task and up to 85 s per plug-in SL task (kernel logistic on the 2n stacked rows).
- Run: `BLOCKS="sl_att sl_shift sl_localshift" REPS=0:100 sbatch --time=4:00:00 savio_claim4.sh`, about 1.5–2 h on one node; then extend to 500 with `REPS=100:500` and `--time=10:00:00`.

**Pilot, other estimands (Savio, 2026-12-17; `results/claim4`, 100 reps each, 0 errors).** ψ̂ RMSE, Riesz SL / plug-in SL, clip05:

| estimand | Riesz SL | plug-in SL | best Riesz member | best plug-in member | ratio [95%] | coverage R / P |
|---|---|---|---|---|---|---|
| ATT (overlap_g1) | 0.100 | 0.093 | forestriesz 0.101 | rf 0.091 | 1.074 [1.009, 1.135] | 0.93 / 0.95 |
| ASE (shift_gauss) | 0.048 (0.043 fixed) | 0.036 | krrr 0.039 | klr 0.038 | 1.341 [1.073, 1.630]; 1.21 fixed | 0.91 / 0.96 |
| LASE (shift_gauss) | 0.043 | 0.047 | rieszboost 0.043 | rf 0.045 | 0.913 [0.834, 1.006] | 0.98 / 0.97 |

- **Bug found and fixed.** The Riesz SL capped the combination of *uncapped* members, while its weights were fit on capped members. One member's drift (|α̂| up to 566) then pulled the SL to the cap in 3 ASE reps and 5 ATT reps. Now each capped variant combines the members capped the same way. ψ̂ is unchanged in every ATE (500) and LASE (100) rep; ATT and ASE need their riesz_sl tasks rerun.
- **Grid moved (edge rule).** On the ASE, rieszboost chose learning rate 0.2 (the top) in 64% of fits with the risk still falling by 7 SE, and λ = 1000 (the top) in 58% with a fall of 1.1 SE. `GRIDS_BY_ESTIMAND` now gives it learning rates {0.2, 0.8} and λ up to 10,000 for the shift only. A 10-rep probe up to λ = 10⁶ found a plateau: 10,000 within 0.2 SE of the best, 10⁵ worse, 10⁶ 4 SE worse; 0.2 and 0.8 tie. Every other edge in the three blocks is a plateau (≤ 0.45 SE) or a hard limit.
- **The ASE result is real, not only the bug.** The kernel logistic plug-in estimates α₀ better than every Riesz learner on shift_gauss (test α̂ RMSE 0.149 against krrr's 0.197). With Gaussian noise of constant scale, log r(a, x) is linear in a and m(x), so a smooth logistic classifier is close to the true model. The claim needs that condition, or a second shift DGP where the plug-in is misspecified.
- **ATT.** Riesz SL about 7% worse, resolved (interval excludes 1), and the interval straddles 1.10. The Riesz SL is more biased (0.032 against 0.023), as on the ATE.
- **LASE.** Riesz SL about 9% better, not yet resolved.
- **Cost on Savio**, core-hours per 100 reps: ATT 11, ASE 20, LASE 20 (kernel logistic on the 2n stacked rows is 60% of the shifts' cost).

**Shift DGP switched to shift_skew (user, 2026-12-17).** On shift_gauss the kernel logistic plug-in is close to the true model (log r linear in a and m(x)), which is why it won there. shift_skew's gamma noise has a lower edge: r = 0 (α₀ = −1, log r = −∞) for 15.7% of units, which no smooth log-odds fit can produce. The shift_gauss pilot stays in `results/claim4`, and the summary reads only each block's current DGP.
split_v3 on shift_skew (100 reps, clip05): ASE coverage 0.93 for the XGBoost density-ratio plug-in and 0.96–0.97 for krrr, rieszboost and riesznet (ψ̂ RMSE 0.043 against 0.034). On the LASE, plug-in 0.93; the Riesz learners 0.88–0.91 with SE/empSE 0.84–0.88, as on shift_gauss. In the shift_gauss SL pilot the LASE Riesz SL covered 0.98, so the SL may fix it.
Smoke test on shift_skew (2 reps per block): 0 errors.

**Runs.** (1) ATT: rerun the Riesz SL at reps 0–99 (cap fix), then extend to 500. (2) ASE and LASE on shift_skew: 100-rep pilot (about 40 core-hours, 1.5 h), then 500.

Each split over 4 nodes (`--array`, tasks sharded by name; about 10% imbalance between shards), about 25 min each; the ATT rerun is small enough for one node:

```bash
mkdir -p logs && BLOCKS="sl_att" REPS=0:100 EXTRA="--methods riesz_sl --overwrite" sbatch --time=0:45:00 savio_claim4.sh
```

```bash
mkdir -p logs && BLOCKS="sl_att" REPS=100:500 sbatch --array=0-3 --time=1:00:00 savio_claim4.sh
```

```bash
mkdir -p logs && BLOCKS="sl_shift sl_localshift" REPS=0:100 sbatch --array=0-3 --time=1:00:00 savio_claim4.sh
```

**Main display (mockup).** A small table, rows = Riesz SL, plug-in SL, each library's best single learner, oracle α₀; columns = bias, SD, RMSE, coverage, CI width, plus each SL's mean weights.

> *Caption: The Riesz super learner matches the plug-in super learner built from the same learner families (RMSE ratio 1.01 [0.99, 1.03], 500 replicates), and puts most weight on forestriesz.*

**DGP.** Recommended: overlap_g1 from split_v3 (15 covariates, moderate overlap, nonlinear propensity, plug-in coverage ≥ 0.90 in the pilot).
Using a DGP where the plug-in is favored (logistic) would make the test harder; one DGP only, so it is one or the other.

---

## Decisions for you

- **A. Claim 2.** Decided 2026-12-16: time exact against approximate. The approximation is RFF, because the package's "Nyström" solver turned out to be exact (see claim 2).
- **B. Linear learner for claim 4.** Decided 2026-12-16: none. Both libraries hold boosting, forest, kernel and net.
- **C. Bernoulli loss.** Decided 2026-12-16: not added. Claim 3 stays at squared, KL and bounded squared.
- **D. Non-inferiority margin.** Decided 2026-12-16: 1.10 (upper 95% bound of the ψ̂ RMSE ratio, Riesz SL / plug-in SL).
- **E. Scope cuts.** Decided 2026-12-16: ATT, shift and LASE go to the appendix, from `final_split` (5 covariates, 500 reps). The 15-covariate 500-rep extension of every block (planned earlier on 2026-12-16) is dropped. The only 15-covariate runs left are claim 3's TSM ladder and the single DGP shared by claims 2 and 4.
