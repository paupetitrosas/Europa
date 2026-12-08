#!/bin/bash
# Run NN optimisation jobs from a file (one argument list per line) on a pool of cores (Linux: uses taskset).
# Usage: scripts/nn_queue.sh JOBFILE N_PARALLEL CORE_LIST      e.g. results/nn_fig7_jobs.txt 2 16-17
# Python: $PYTHON if set, else .venv/bin/python if it exists, else python (an activated venv).
cd "$(dirname "$0")/.."
export PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}"
export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
mkdir -p logs/nn
grep -v '^#' "$1" | grep -v '^$' | xargs -P "$2" -L 1 bash -c \
  'name=$(echo "$@" | sed -E "s/.*--name ([^ ]+).*/\1/"); taskset -c '"$3"' "$PY" scripts/nn_optimize.py "$@" > logs/nn/$name.log 2>&1' _
