# Plan A on CIFAR-10 (pixel features): two-level hierarchy

Test subset: 2000 images, mean and standard deviation over 5 fitting seeds. Hyper-parameters (d, schedule, gamma) chosen on the validation split.

| Selection | d | schedule (eps_root, eps_leaf) | gamma | leaves | leaf ACC | superclass ACC | leaf NMI | identity error |
|---|---|---|---|---|---|---|---|---|
| oracle (val leaf ACC) | 32 | (0.7, 0.7) | 0.25 | 12.0 | 0.2042 ± 0.0070 | 0.5500 ± 0.0000 | 0.0805 | 1.3e-15 |
| label-free (max layered G) | 128 | (0.5, 0.5) | 0.25 | 9.4 | 0.1648 ± 0.0110 | 0.5698 ± 0.0230 | 0.0466 | 1.1e-14 |

Validation grid: see plan_a.json (key grid).
