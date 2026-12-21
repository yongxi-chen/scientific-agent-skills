# CIFAR-10: Plans A/B/C and MCR^2 on the same pixel features

Test subset: 3000 CIFAR-10 test images (the classifier rows use all 10000).
Hyper-parameters chosen on a 2000-image validation subset of the training split.

| Method | Selection | d | eps | Test ACC | Test NMI |
|---|---|---|---|---|---|
| softBA oracle (val ACC) | softBA-0.1 | 64 | 0.9 | 0.1913 | 0.0812 |
| softBA label-free (G_null) | softBA-0.3 | 128 | 0.9 | 0.2147 | 0.0904 |
| softBA + bottom-up pruning (val-tuned gamma) | softBA-0.1 | 64 | 0.9 | 0.1883 | 0.0900 |
| MCR2-flat oracle (val ACC) | MCR2-flat | 128 | 1.3 | 0.1907 | 0.0732 |
| MCR2-flat label-free (max dR) | MCR2-flat | 128 | 0.9 | 0.2150 | 0.0901 |
| Plan C: all configs, label-free (G_null) | softBA-0.3 | 128 | 0.9 | 0.2147 | 0.0904 |
| k-means | val-tuned | 128 | - | 0.2323 | 0.0973 |
| Plan A oracle (val leaf ACC) | hierarchy | 64 | [0.5, 0.5] | leaf 0.2243, superclass 0.5763 | 0.0906 |
| Plan A label-free (layered G) | hierarchy | 64 | [0.5, 0.5] | leaf 0.2243, superclass 0.5763 | 0.0906 |

Reference (full test set, 10000 images, same pixel PCA features): subspace classifier 0.3525, nearest centroid 0.2575, logistic regression 0.3878.

## Plan C: which diagnostic tracks clustering accuracy (validation, 27 flat configurations)

| Diagnostic | Spearman rho with ACC | p |
|---|---|---|
| G | +0.502 | 0.00759 |
| G_null | +0.358 | 0.0669 |
| dR | +0.625 | 0.000494 |
| Lambda | -0.196 | 0.328 |
| eta | +0.597 | 0.00102 |
| mem_entropy | -0.405 | 0.036 |

K selection without labels: argmax G_null = 2, argmax G = 15, oracle ACC = 10 (true 10).
