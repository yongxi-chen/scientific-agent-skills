# ZENN-style experiment, frozen features `pixel`, d=64

Epochs 20, selected eps=0.9, gamma=0.5 (validation). Test 2000 points, seeds [0, 1, 2]; mean +- standard error.

ACC of the sheaf and k-means rows is Hungarian-matched clustering accuracy (cluster labels are unknown); the supervised rows are direct accuracies.

| method | test |
|---|---|
| ZENN objective, supervised CE, T=1 head (label-free prediction) | 0.3393 +- 0.0173 |
| ZENN objective, supervised CE, entropy-weighted T mix (label-free) | 0.4308 +- 0.0113 |
| ZENN objective, labelled-posterior protocol (uses test labels; not a valid accuracy) | 0.8257 +- 0.0032 |
| Sheaf objective, ZENN optimiser (label-free, Hungarian ACC) | 0.2405 +- 0.0079 |
| Sheaf objective, ZENN optimiser (label-free, NMI) | 0.1169 +- 0.0018 |
| Sheaf objective, labelled-posterior protocol (uses test labels; diagnostic) | 0.1123 +- 0.0246 |
| k-means (label-free, Hungarian ACC) | 0.2295 +- 0.0077 |
| k-means (label-free, NMI) | 0.1038 +- 0.0019 |
| logistic regression (supervised, ACC) | 0.4025 +- 0.0000 |
