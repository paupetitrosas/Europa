#!/bin/bash
# Launch campaign targets as independent single-core processes (Linux: uses taskset).
# Usage: scripts/launch_campaign.sh FIRST_INDEX LAST_INDEX FIRST_CORE
# Python: $PYTHON if set, else .venv/bin/python if it exists, else python (an activated venv).
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}"
export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
mkdir -p logs
core=$3
for i in $(seq $1 $2); do
  nohup taskset -c $core "$PY" scripts/campaign_bounded.py $i > logs/campaign_v3_$(printf %02d $i).log 2>&1 &
  core=$((core+1))
done
