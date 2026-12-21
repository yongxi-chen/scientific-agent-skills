#!/usr/bin/env bash
# Run Plans B, A and C on CIFAR-10 for one feature set, in dependency order.
#   FEATURES=pixel                                  (no external file)
#   FEATURES=dino FEATURE_FILE=/path/cifar_feats.npz
# Outputs go to results/cifar/$FEATURES/. Plan C reads plan_b.json, so it runs last.
set -euo pipefail
cd "$(dirname "$0")/.."
export FEATURES="${FEATURES:-pixel}"
python -m continuous_sheaf_entropy.cifar_plan_b grid prune kmeans test report
python -m continuous_sheaf_entropy.cifar_plan_a grid test report
python -m continuous_sheaf_entropy.cifar_plan_c corr select test report
