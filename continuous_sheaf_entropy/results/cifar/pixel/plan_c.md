# Plan C on CIFAR-10 (pixel features): diagnostics and label-free model selection

## Which diagnostic tracks validation ACC (flat grid of plan_b.json)

| Group | G | G_null | dR | Lambda | eta | mem_entropy |
|---|---|---|---|---|---|---|
| pooled | +0.50 | +0.36 | +0.62 | -0.20 | +0.60 | -0.41 |
| d=32 | +0.11 | +0.05 | +0.53 | +0.16 | +0.63 | -0.16 |
| d=64 | +0.65 | +0.67 | +0.68 | -0.30 | +0.72 | -0.22 |
| d=128 | -0.41 | -0.41 | -0.10 | +0.56 | -0.41 | -0.37 |
| eps=0.9 | +0.49 | +0.49 | +0.42 | -0.64 | +0.49 | -0.05 |
| eps=1.3 | +0.66 | +0.68 | +0.79 | -0.38 | +0.71 | -0.44 |
| eps=1.8 | +0.08 | -0.08 | +0.87 | +0.37 | +0.68 | -0.63 |

Spearman rho with validation ACC. The pooled row has 27 rows but only about 9 independent (d, eps) cells.

## K selection at the oracle softBA configuration (d=64, eps=0.9; oracle K = 10)

Per-seed argmax G_null: [2, 2, 2, 2, 2]; argmax G: [15, 16, 16, 16, 16]; oracle ACC: [10, 14, 10, 12, 9]. Selected K (median argmax G_null) = 2.

## Test subset at K = 2: diagnostics M1-M7 (mean ± sd over 5 seeds)

| Quantity | Value |
|---|---|
| ACC | 0.1622 ± 0.0004 |
| NMI | 0.0489 ± 0.0006 |
| M1 net gain G | -0.1075 ± 0.0003 |
| M1 null-corrected G_null | -0.1762 ± 0.0007 |
| M3 efficiency eta | 0.8426 ± 0.0003 |
| M4 critical scale eps* | 0.7577 ± 0.0000 |
| M5 compression rho | 1.0063 ± 0.0000 |
| M6 membership entropy | 0.0091 ± 0.0001 |
| M6 Lambda/H(p) | 0.9868 ± 0.0002 |
| M7 max principal cosine | 1.0000 ± 0.0000 |
