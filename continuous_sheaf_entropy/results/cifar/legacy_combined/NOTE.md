Superseded outputs. These came from the earlier single script `cifar_compare.py`, which ran Plans A, B and C
in one chain. Its Plan A fixed the leaf count (2 x 5) so gamma did not affect the tree, and its pruning
selected gamma by validation ACC of an unpruned partition. Do not cite these as results.
The per-plan outputs now live in results/cifar/<features>/plan_a.json, plan_b.json, plan_c.json.
