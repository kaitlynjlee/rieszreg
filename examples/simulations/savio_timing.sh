#!/usr/bin/env bash
# Savio job for claim 2 (PLAN.md): what each Riesz learner costs as n grows
# (timing.py). One node; each learner's ladder runs in its own single-threaded
# process, the six side by side, so no two fits of one learner overlap. Output
# goes to $RIESZ_SIM_OUT/timing.
#
# Each learner, for reps 0-2:
#   1. n = 500 ... 16000: one fit at every setting of its pilot grid (the sweep),
#      1-hour limit per task;
#   2. n = 32000 and 64000: the modal setting alone (--quick), 4-hour limit per
#      task.
# A learner that times out or fails at some n is not run at larger n (timing.py
# reads the earlier records). A krrr fit whose kernel matrices would need more
# than MEM_GB is skipped and recorded with its estimate: at 64000 the direct
# solver needs about 68 GB, so it is skipped there, and CG about 26 GB.
#
# Laptop extrapolation (one thread): the direct solver's sweep takes about 20
# minutes at 16000 and one fit about 25 minutes at 32000, so krrr_direct takes
# about 50 minutes per replicate. CG at 64000 is the unknown; the job's 24 hours
# cover three 4-hour timeouts on top. Peak memory with all six running is about
# 17 GB (direct, 32000) + 26 GB (CG, 64000) + a few GB, within a savio3
# node's 96 GB.
#
# Times are wall times on one savio3 core, so they are comparable with each
# other, not with the laptop's smoke test (results/timing).
#
#     mkdir -p logs && sbatch savio_timing.sh
#     RIESZ_SIM_OUT=/global/scratch/users/$USER/rieszreg_sim uv run python timing.py summarize
#
# Account and setup as in savio_final.sh.
#
#SBATCH --job-name=riesz_timing
#SBATCH --account=co_biostat
#SBATCH --partition=savio3
#SBATCH --qos=biostat_savio3_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=logs/timing_%j.log

set -euo pipefail
REPS=${REPS:-0:3}
MEM_GB=${MEM_GB:-40}
METHODS=${METHODS:-"rieszboost riesznet forestriesz krrr_direct krrr_cg krrr_rff"}

export RIESZ_SIM_OUT=${RIESZ_SIM_OUT:-/global/scratch/users/$USER/rieszreg_sim}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/global/scratch/users/$USER/.uv-cache}
export PYTHONUNBUFFERED=1

cd "$HOME/rieszreg/examples/simulations"
echo "timing, reps $REPS, methods: $METHODS"
# Startup steps print a timestamp first and time out, so a hang at startup
# (both jobs of 2026-12-16 sat silent here until their time limits) fails
# within minutes and the log says where. Python is resolved once, so the six
# learners do not start six uv runs at once on the same environment.
echo "$(date '+%F %T') checking code"
CODE=$(timeout 60 git rev-parse --short HEAD || echo "unknown (git timed out)")
timeout 60 git diff --quiet HEAD -- . ../../packages || CODE="$CODE (uncommitted changes, or git timed out)"
echo "code: $CODE"
echo "$(date '+%F %T') resolving python"
PY=$(timeout 600 uv run python -c 'import sys; print(sys.executable)')
echo "python: $PY"

echo "$(date '+%F %T') starting the learners; each logs to logs/timing_${SLURM_JOB_ID}_<learner>.log"
for m in $METHODS; do
  (
    "$PY" -u timing.py run --methods "$m" --ns 500 1000 2000 4000 8000 16000 \
      --reps "$REPS" --timeout 3600 --mem-gb "$MEM_GB"
    "$PY" -u timing.py run --methods "$m" --ns 32000 64000 --quick \
      --reps "$REPS" --timeout 14400 --mem-gb "$MEM_GB"
  ) > "logs/timing_${SLURM_JOB_ID}_${m}.log" 2>&1 &
done
wait
echo "$(date '+%F %T') summarizing"
"$PY" -u timing.py summarize
