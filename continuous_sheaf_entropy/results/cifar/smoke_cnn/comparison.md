# CIFAR-10: Plans A/B/C and MCR^2 on cnn smoke-test features

Test subset: 3000 CIFAR-10 test images (the classifier rows use all 10000).
Hyper-parameters chosen on a 2000-image validation subset of the training split.

| Method | Selection | d | eps | Test ACC | Test NMI |
|---|---|---|---|---|---|
| softBA oracle (val ACC) | softBA-0.1 | 128 | 1.8 | 0.1870 | 0.0488 |
| softBA label-free (G_null) | softBA-0.3 | 32 | 1.8 | 0.1127 | 0.0000 |
| softBA + bottom-up pruning (val-tuned gamma) | softBA-0.1 | 128 | 1.8 | 0.1593 | 0.0519 |
| MCR2-flat oracle (val ACC) | MCR2-flat | 128 | 1.3 | 0.1827 | 0.0553 |
| MCR2-flat label-free (max dR) | MCR2-flat | 128 | 0.9 | 0.1923 | 0.0595 |
| Plan C: all configs, label-free (G_null) | softBA-0.3 | 32 | 1.8 | 0.1127 | 0.0000 |
| k-means | val-tuned | 128 | - | 0.2220 | 0.1170 |
| Plan A oracle (val leaf ACC) | hierarchy | 128 | [0.7, 0.5] | leaf 0.1847, superclass 0.5343 | 0.0592 |
| Plan A label-free (layered G) | hierarchy | 128 | [0.5, 0.5] | leaf 0.1850, superclass 0.5333 | 0.0595 |

Reference (full test set, 10000 images, pixel PCA features): subspace classifier 0.3525, nearest centroid 0.2575, logistic regression 0.3878.

## Plan C: which diagnostic tracks clustering accuracy (validation, 27 flat configurations)

| Diagnostic | Spearman rho with ACC | p |
|---|---|---|
| G | +0.072 | 0.722 |
| G_null | +0.072 | 0.722 |
| dR | +0.765 | 3.37e-06 |
| Lambda | +0.447 | 0.0194 |
| eta | +0.679 | 9.83e-05 |
| mem_entropy | -0.582 | 0.00146 |

K selection without labels: argmax G_null = 2, argmax G = 2, oracle ACC = 10 (true 10).
