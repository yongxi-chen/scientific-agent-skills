#!/usr/bin/env bash
# One-shot setup and run of Plans B, A and C on CIFAR-10 with DINO features (lab server).
#
# Expected before running (see the step-by-step guide):
#   $HOME/cifar/cifar_png/train/, $HOME/cifar/cifar_png/test/   CIFAR-10 JPEG folders
#   $HOME/cifar/cifar_feats.npz                                  DINO features (tr, te arrays)
#
# Run it in the background so it keeps going if the SSH window closes:
#   cd ~/cse && nohup bash server_run.sh > run.log 2>&1 &
#   tail -f run.log        # Ctrl+C stops watching, not the run
set -euo pipefail

cd "$(dirname "$0")"
DATA="$HOME/cifar"

echo "== 1. Python"
PY="${PY:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), f"need Python >= 3.9, found {sys.version}"'
"$PY" --version

echo "== 2. Data check"
test -d "$DATA/cifar_png/train" || { echo "missing $DATA/cifar_png/train"; exit 1; }
test -d "$DATA/cifar_png/test" || { echo "missing $DATA/cifar_png/test"; exit 1; }
test -f "$DATA/cifar_feats.npz" || { echo "missing $DATA/cifar_feats.npz"; exit 1; }
# The code reads /tmp/cifar; point it at the data folder in your home directory.
if [ ! -e /tmp/cifar ] && [ ! -L /tmp/cifar ]; then ln -s "$DATA" /tmp/cifar; fi
test -e /tmp/cifar/cifar_png/train || { echo "/tmp/cifar does not point to the data"; exit 1; }

echo "== 3. Python packages (first run only)"
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q numpy scipy scikit-learn pillow matplotlib pytest pyflakes jax optax
fi
PYBIN=.venv/bin/python

echo "== 4. Lint and tests (expect 18 passed)"
"$PYBIN" -m pyflakes continuous_sheaf_entropy/*.py continuous_sheaf_entropy/tests/*.py
"$PYBIN" -m pytest -q continuous_sheaf_entropy/tests

echo "== 5. Plans on DINO features (outputs in continuous_sheaf_entropy/results/cifar/dino/)"
export FEATURES=dino
export FEATURE_FILE="$DATA/cifar_feats.npz"
mkdir -p logs
# Plan B and Plan A are independent, so they run in parallel.
"$PYBIN" -m continuous_sheaf_entropy.cifar_plan_b grid prune kmeans test report > logs/plan_b.log 2>&1 &
PID_B=$!
"$PYBIN" -m continuous_sheaf_entropy.cifar_plan_a grid test report > logs/plan_a.log 2>&1 &
PID_A=$!
wait "$PID_B" "$PID_A"
echo "Plan B and Plan A finished"

# Plan C reads plan_b.json, so it runs after Plan B.
"$PYBIN" -m continuous_sheaf_entropy.cifar_plan_c corr select test report > logs/plan_c.log 2>&1
echo "== ALL DONE. Results in continuous_sheaf_entropy/results/cifar/dino/"
ls -la continuous_sheaf_entropy/results/cifar/dino/
