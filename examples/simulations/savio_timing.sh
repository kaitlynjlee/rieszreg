#!/usr/bin/env bash
# Savio job for claim 2 (PLAN.md): what each Riesz learner costs as n grows
# (timing.py). One node; each learner's ladder runs in its own single-threaded
# process, the six side by side, so no two fits of one learner overlap. Output
# goes to $RIESZ_SIM_OUT/timing.
#
# Each learner in METHODS, for the reps in REPS (default 0-2):
#   1. n in NS_SWEEP (default 500 ... 16000): one fit at every setting of its
#      pilot grid (the sweep), 1-hour limit per task;
#   2. n in NS_QUICK (default 32000 and 64000): the modal setting alone
#      (--quick), 4-hour limit per task.
# Either list can be empty. A learner that times out or fails at some n is not
# run at larger n (timing.py reads the earlier records). A krrr_direct or
# krrr_cg fit whose estimated peak memory (timing.kernel_gb, calibrated on job
# 43375425) is over MEM_GB is skipped and recorded with the estimate.
#
# Runs, 2026-12-16:
#   job 43375425, the defaults: all six learners. Measured on savio3, rep 2 at
#   n = 16000, sweep seconds: rieszboost 92, forestriesz 91, riesznet 129,
#   krrr_cg 108, krrr_rff 16; CG peaked at 4.1, 15.5 and 61.6 GB at 16000,
#   32000 and 64000; the direct solver at about 51 s per fit at 8000, growing
#   about 8 times per doubling.
#   The large-n extension (decided 2026-12-16: kernel ridge by its approximate
#   solver, random features, and larger n), one fit per learner and n:
#     mkdir -p logs && METHODS="rieszboost riesznet forestriesz krrr_rff" NS_SWEEP="" \
#       NS_QUICK="128000 256000 512000 1024000" sbatch savio_timing.sh
#   Projected from 64000 (one fit): rieszboost about 1-2 min, forestriesz
#   about 20 min, riesznet under an hour, krrr_rff about 2 min and 36 GB at
#   1024000, so a few hours in all.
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
MEM_GB=${MEM_GB:-80}
METHODS=${METHODS:-"rieszboost riesznet forestriesz krrr_direct krrr_cg krrr_rff"}
# No colon: an empty list set on the command line stays empty (skips that phase).
NS_SWEEP=${NS_SWEEP-"500 1000 2000 4000 8000 16000"}
NS_QUICK=${NS_QUICK-"32000 64000"}

export RIESZ_SIM_OUT=${RIESZ_SIM_OUT:-/global/scratch/users/$USER/rieszreg_sim}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/global/scratch/users/$USER/.uv-cache}
export PYTHONUNBUFFERED=1

cd "$HOME/rieszreg/examples/simulations"
echo "timing, reps $REPS, methods: $METHODS; sweep n: ${NS_SWEEP:-none}; quick n: ${NS_QUICK:-none}"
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
  # shellcheck disable=SC2086  # NS_SWEEP and NS_QUICK are word lists
  (
    if [ -n "$NS_SWEEP" ]; then
      "$PY" -u timing.py run --methods "$m" --ns $NS_SWEEP \
        --reps "$REPS" --timeout 3600 --mem-gb "$MEM_GB"
    fi
    if [ -n "$NS_QUICK" ]; then
      "$PY" -u timing.py run --methods "$m" --ns $NS_QUICK --quick \
        --reps "$REPS" --timeout 14400 --mem-gb "$MEM_GB"
    fi
  ) > "logs/timing_${SLURM_JOB_ID}_${m}.log" 2>&1 &
done
wait
echo "$(date '+%F %T') summarizing"
"$PY" -u timing.py summarize
