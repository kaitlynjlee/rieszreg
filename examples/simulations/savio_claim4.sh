#!/usr/bin/env bash
# Savio job for claim 4 (PLAN.md): the Riesz super learner against the plug-in
# super learner, pilot.py's blocks in BLOCKS (default "sl": overlap_g1, ATE,
# n = 1000; also sl_att, sl_shift, sl_localshift; the learners are in
# superlearner.py). Output goes to $RIESZ_SIM_OUT/claim4.
#
# Runs: job 43375424 (sl, reps 0-99, 24 min) and 43379654 (sl, reps 100-499,
# 1 h 30 min), 2026-12-16. The other estimands, added 2026-12-17:
#     mkdir -p logs && BLOCKS="sl_att sl_shift sl_localshift" REPS=0:100 sbatch savio_claim4.sh
#
# Cost: about 130 core-seconds per replicate on the laptop (outcome 48, plugin_sl
# 18, riesz_sl 66), so the 100-replicate pilot is about 4 core-hours: about
# 10-15 minutes on one 32-core node. 500 replicates are about 18 core-hours,
# under an hour. Tasks resume, so a later REPS range extends the run.
#
# Pilot first, then check the summary (psi-hat table, RMSE ratio against the
# 1.10 margin, member weights, grid edges) before extending:
#     mkdir -p logs && REPS=0:100 sbatch savio_claim4.sh
#     RIESZ_SIM_OUT=/global/scratch/users/$USER/rieszreg_sim RIESZ_SIM_RUN=claim4 uv run python superlearner.py summarize
#     mkdir -p logs && REPS=100:500 sbatch savio_claim4.sh
#
# Several nodes: submit as an array, e.g. sbatch --array=0-3; each array task
# runs a fixed quarter of the tasks (pilot.py --shard, by task name, so the
# split is the same on every submission) and the summary is left to the end:
#     RIESZ_SIM_OUT=/global/scratch/users/$USER/rieszreg_sim RIESZ_SIM_RUN=claim4 uv run python superlearner.py summarize
# The condo runs at most as many at once as it has free nodes.
#
# Outcome super learner (2026-12-18): task "outcome_sl" in all four blocks.
# It needs pymars (mars-earth, from GitHub, in the docs group), so after the
# pull, sync on the login node before submitting (compute nodes may have no
# network):
#     export UV_CACHE_DIR=/global/scratch/users/$USER/.uv-cache   # the job's cache
#     uv sync --all-packages --all-groups && uv run python -c "import pymars"
# Then one array run fills in outcome_sl for reps 0-499 of every block and
# extends sl_shift and sl_localshift to 500 (finished tasks are skipped):
#     mkdir -p logs && BLOCKS="sl sl_att sl_shift sl_localshift" REPS=0:500 sbatch --array=0-3 --time=3:00:00 savio_claim4.sh
#
# Account and setup as in savio_final.sh (pull first; check the compiled
# riesztree after any pull that touches packages/).
#
#SBATCH --job-name=riesz_claim4
#SBATCH --account=co_biostat
#SBATCH --partition=savio3
#SBATCH --qos=biostat_savio3_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=2:00:00
#SBATCH --output=logs/claim4_%j.log

set -euo pipefail
REPS=${REPS:-0:100}
BLOCKS=${BLOCKS:-sl}
EXTRA=${EXTRA:-}   # more pilot.py run arguments, e.g. "--methods riesz_sl --overwrite"
SHARD=""
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  SHARD="--shard $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT"
fi

export RIESZ_SIM_OUT=${RIESZ_SIM_OUT:-/global/scratch/users/$USER/rieszreg_sim}
export RIESZ_SIM_RUN=claim4
export UV_CACHE_DIR=${UV_CACHE_DIR:-/global/scratch/users/$USER/.uv-cache}
export PYTHONUNBUFFERED=1

cd "$HOME/rieszreg/examples/simulations"
echo "claim 4, blocks $BLOCKS, reps $REPS ${SHARD:+($SHARD) }on $SLURM_CPUS_PER_TASK cores"
# Startup steps print a timestamp first and time out, so a hang at startup
# (both jobs of 2026-12-16 sat silent here until their time limits) fails
# within minutes and the log says where.
echo "$(date '+%F %T') checking code"
CODE=$(timeout 60 git rev-parse --short HEAD || echo "unknown (git timed out)")
timeout 60 git diff --quiet HEAD -- . ../../packages || CODE="$CODE (uncommitted changes, or git timed out)"
echo "code: $CODE"
echo "$(date '+%F %T') resolving python"
PY=$(timeout 600 uv run python -c 'import sys; print(sys.executable)')
echo "python: $PY"

echo "$(date '+%F %T') running"
# shellcheck disable=SC2086  # BLOCKS, SHARD and EXTRA are word lists
"$PY" -u pilot.py run --blocks $BLOCKS --reps "$REPS" --jobs "$SLURM_CPUS_PER_TASK" $SHARD $EXTRA
if [ -z "$SHARD" ]; then
  echo "$(date '+%F %T') summarizing"
  "$PY" -u superlearner.py summarize
fi
