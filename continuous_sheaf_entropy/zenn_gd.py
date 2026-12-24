"""Gradient training of the sheaf objective with ZENN's optimisation (JAX).

ZENN (github.com/WilliamMoriaty/ZENN, CIFAR-10 ViT-B/32 script) trains two coupled heads, E(x)
and S(x), with one score per class and temperature:

    s_c(x, T) = -(E_c(x) - T S_c(x)) / (T + eps) - (S_c(x) / 100)^2,   S = softplus(raw),
    P_m(c | x) = softmax_c s_c(x, T_m),                                 T_m in a learnable grid,
    L_m = -sum_c y_c log P_m(c | x)          (CE at temperature m),
    q_m(x) = softmax_m(-5 L_m),   loss = mean_x sum_m q_m(x) L_m       (soft-min over T).

Here the same heads, temperature grid and soft-min mixture are kept, but the loss at each
temperature is the net gain of our method (paper §2, one level of the hierarchy):

    Q_m = P_m^T  (K x n) is a soft partition of the batch into K clusters,
    p_c = mean_i Q_ci,  Lambda = H(p) - mean_i H(Q_{.i})   (label information, = I(X; C)),
    dR  = R(all) - sum_c p_c R(Q_c)                        (Jensen gap, geometric gain),
    G_m = dR_m - gamma Lambda_m,        L_m = -G_m,        loss = sum_m q_m L_m, q = softmax(-lam L).

With one level, G_m = R_root - Z_root, the identity of §1.2. The label-free loss needs no labels;
the supervised ZENN baseline replaces L_m by CE_m and uses the labels in its posterior.

Symbols
-------
Z          (d, n) unit-norm features, columns z_i (MCR^2 convention); the coding rate is taken on Z.
X          (n, d) head input, X = sqrt(d) Z^T (roughly unit variance per coordinate).
K          number of clusters = number of classes (10, as ZENN's 10 outputs).
T_m        m-th temperature; T_0 = 1 is fixed, T_1..T_{M-1} in [0.1, 10] are learned.
gamma      weight on the label-information cost Lambda in G (theory: gamma = 1).
lam        sharpness of the soft-min over temperatures (ZENN: 5).
eps        coding precision, a = d / eps^2.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

_TINY = 1e-12


# --------------------------------------------------------------------------- #
# Coding rate and the one-level net gain (differentiable)
# --------------------------------------------------------------------------- #
def coding_rate_jax(Z: jnp.ndarray, w: jnp.ndarray, eps: float) -> jnp.ndarray:
    """R(w) = 1/2 logdet(I + a Sigma_w), Sigma_w = Z diag(w/t) Z^T, t = sum w. Differentiable in w."""
    d = Z.shape[0]
    a = d / eps**2
    t = jnp.sum(w) + _TINY
    M = jnp.eye(d) + a * ((Z * (w / t)) @ Z.T)
    return 0.5 * jnp.linalg.slogdet(M)[1]


def split_gain(Z: jnp.ndarray, Q: jnp.ndarray, eps: float):
    """Batch-level quantities of one soft split Q (K, n) with columns summing to one.

    Returns (p, Lambda, dR): the child probabilities, the label information and the Jensen gap.
    """
    n = Z.shape[1]
    p = jnp.sum(Q, axis=1) / n
    R_root = coding_rate_jax(Z, jnp.ones(n), eps)
    R_c = jax.vmap(lambda q: coding_rate_jax(Z, q, eps))(Q)
    dR = R_root - p @ R_c
    H_p = -jnp.sum(p * jnp.log(p + _TINY))
    H_cond = -jnp.mean(jnp.sum(Q * jnp.log(Q + _TINY), axis=0))
    return p, H_p - H_cond, dR


def sheaf_loss_per_T(Z: jnp.ndarray, logP: jnp.ndarray, eps: float, gamma: float):
    """L_m = -(dR_m - gamma Lambda_m) for every temperature. logP has shape (M, n, K)."""

    def one(lp):
        _, lam_, dR = split_gain(Z, jnp.exp(lp).T, eps)
        return -(dR - gamma * lam_), dR, lam_

    return jax.vmap(one)(logP)  # each (M,)


# --------------------------------------------------------------------------- #
# ZENN heads and temperature grid
# --------------------------------------------------------------------------- #
def _mlp_init(key, sizes):
    layers = []
    for k, (i, o) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        W = jax.random.normal(k, (i, o)) * np.sqrt(1.0 / i)
        layers.append((W, jnp.zeros(o)))
    return layers


def _mlp(layers, x):
    for W, b in layers[:-1]:
        x = jax.nn.gelu(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def init_params(key, d: int, K: int, hidden: int, n_learned_T: int = 3):
    kE, kS = jax.random.split(key)
    return dict(
        E=_mlp_init(kE, (d, hidden, K)),
        S=_mlp_init(kS, (d, hidden, K)),
        # Spread initial temperatures: identical values get identical gradients and never separate.
        u=jnp.linspace(-2.0, 2.0, n_learned_T),
    )


def temperatures(params) -> jnp.ndarray:
    """T = (1, T_1, ..., T_{M-1}) with T_k = 0.1 + 9.9 sigmoid(u_k), as in ZENN's T module."""
    return jnp.concatenate([jnp.ones(1), 0.1 + 9.9 * jax.nn.sigmoid(params["u"])])


def log_posteriors(params, X: jnp.ndarray) -> jnp.ndarray:
    """log P_m(c | x) with shape (M, n, K), using ZENN's score."""
    E = _mlp(params["E"], X)
    S = jax.nn.softplus(_mlp(params["S"], X))
    T = temperatures(params)[:, None, None]
    s = -(E[None] - T * S[None]) / (T + 1e-9) - (S[None] / 100.0) ** 2
    return jax.nn.log_softmax(s, axis=-1)


# --------------------------------------------------------------------------- #
# Objectives
# --------------------------------------------------------------------------- #
def zenn_ce_loss(logP: jnp.ndarray, Y: jnp.ndarray, lam: float = 5.0) -> jnp.ndarray:
    """ZENN's supervised objective: mean_x sum_m softmax_m(-lam CE_m) CE_m."""
    ce = -jnp.einsum("mnk,nk->mn", logP, Y).T  # (n, M)
    q = jax.nn.softmax(-lam * ce, axis=1)
    return jnp.mean(jnp.sum(q * ce, axis=1))


def sheaf_objective(Z: jnp.ndarray, logP: jnp.ndarray, eps: float, gamma: float, lam: float = 5.0):
    """Label-free objective: sum_m q_m L_m with q = softmax(-lam L) over temperatures."""
    L, dR, lam_ = sheaf_loss_per_T(Z, logP, eps, gamma)
    q = jax.nn.softmax(-lam * L)
    return jnp.sum(q * L), dict(L=L, dR=dR, Lam=lam_, q=q)


def mixture_weights(Z, logP, eps, gamma, lam: float = 5.0) -> jnp.ndarray:
    """Label-free temperature weights used at prediction time (same soft-min as training)."""
    L, _, _ = sheaf_loss_per_T(Z, logP, eps, gamma)
    return jax.nn.softmax(-lam * L)


# --------------------------------------------------------------------------- #
# Training (AdamW, as in ZENN) and prediction
# --------------------------------------------------------------------------- #
def _adamw_init(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return dict(m=zeros, v=zeros, t=jnp.zeros((), jnp.int32))


def _adamw_step(params, grads, state, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1 - b1) * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v_, g: b2 * v_ + (1 - b2) * g * g, state["v"], grads)
    c1, c2 = 1 - b1**t, 1 - b2**t
    new = jax.tree_util.tree_map(
        lambda p, m_, v_: p - lr * ((m_ / c1) / (jnp.sqrt(v_ / c2) + eps) + wd * p), params, m, v
    )
    return new, dict(m=m, v=v, t=t)


def train(
    loss_fn,
    X: np.ndarray,
    Z: np.ndarray,
    Y: np.ndarray,
    *,
    d: int,
    K: int,
    seed: int,
    epochs: int = 20,
    batch: int = 512,
    lr: float = 1e-3,
    wd: float = 1e-4,
    hidden: int = 256,
    clip: float = 1.0,
):
    """Minibatch AdamW on loss_fn(params, Zb, logP_b, Yb). Returns trained params and loss history.

    loss_fn receives the batch features Zb (d, b) for the coding rate, logP (M, b, K) and labels Yb.
    The labels are passed to every loss; the label-free objective ignores them.
    """
    key = jax.random.PRNGKey(seed)
    params = init_params(key, d, K, hidden)
    state = _adamw_init(params)
    Xj, Zj, Yj = jnp.asarray(X), jnp.asarray(Z), jnp.asarray(Y)
    n = X.shape[0]
    steps_per_epoch = n // batch
    total = epochs * steps_per_epoch

    def full_loss(p, xb, zb, yb):
        return loss_fn(zb, log_posteriors(p, xb), yb)

    @jax.jit
    def step(p, s, xb, zb, yb, lr_t):
        loss, g = jax.value_and_grad(full_loss)(p, xb, zb, yb)
        gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g)))
        g = jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, clip / (gn + 1e-12)), g)
        p, s = _adamw_step(p, g, s, lr_t, wd)
        return p, s, loss

    rng = np.random.default_rng(seed)
    history, k = [], 0
    for _ in range(epochs):
        perm = rng.permutation(n)
        for b in range(steps_per_epoch):
            idx = jnp.asarray(perm[b * batch : (b + 1) * batch])
            lr_t = lr * 0.5 * (1 + np.cos(np.pi * k / total))  # cosine decay
            params, state, loss = step(params, state, Xj[idx], Zj[:, idx], Yj[idx], lr_t)
            k += 1
        history.append(float(loss))
    return params, history


def predict_labeled(params, X, Y, lam: float = 5.0) -> np.ndarray:
    """ZENN's evaluation: q(T|x,y) ~ exp(-CE_m(x,y)), predict argmax_c sum_m q_m P_m(c|x).

    Uses the labels Y, so it is an oracle protocol (ZENN reports this number)."""
    logP = log_posteriors(params, jnp.asarray(X))
    ce = -jnp.einsum("mnk,nk->mn", logP, jnp.asarray(Y)).T
    q = jax.nn.softmax(-lam * ce, axis=1)  # (n, M)
    mix = jnp.einsum("nm,mnk->nk", q, jnp.exp(logP))
    return np.asarray(jnp.argmax(mix, axis=1))


def predict_entropy_mix(params, X, lam: float = 5.0) -> np.ndarray:
    """Label-free prediction for the CE model: per-sample soft-min over T of the predictive entropy.

    q_m(x) = softmax_m(-lam H_m(x)), H_m(x) = entropy of P_m(. | x). No labels are used."""
    logP = log_posteriors(params, jnp.asarray(X))
    H = -jnp.sum(jnp.exp(logP) * logP, axis=-1).T  # (n, M)
    q = jax.nn.softmax(-lam * H, axis=1)
    mix = jnp.einsum("nm,mnk->nk", q, jnp.exp(logP))
    return np.asarray(jnp.argmax(mix, axis=1))


def predict_T1(params, X) -> np.ndarray:
    """Label-free prediction of the T = 1 head alone (the ordinary classifier of the CE model)."""
    return np.asarray(jnp.argmax(log_posteriors(params, jnp.asarray(X))[0], axis=1))


def predict_label_free(params, Z, eps: float, gamma: float, X=None, lam: float = 5.0) -> np.ndarray:
    """Label-free prediction: the same temperature soft-min as training, computed on the eval set."""
    logP = log_posteriors(params, jnp.asarray(X))
    q = mixture_weights(jnp.asarray(Z), logP, eps, gamma, lam)  # (M,)
    mix = jnp.einsum("m,mnk->nk", q, jnp.exp(logP))
    return np.asarray(jnp.argmax(mix, axis=1))


def label_free_objective(params, Z, eps: float, gamma: float, X=None) -> dict:
    """The unsupervised quantities of the trained model on a set: L_m, dR_m, Lambda_m, G_m = -L_m."""
    logP = log_posteriors(params, jnp.asarray(X))
    L, dR, lam_ = sheaf_loss_per_T(jnp.asarray(Z), logP, eps, gamma)
    return dict(G=(-L).tolist(), dR=dR.tolist(), Lambda=lam_.tolist(), T=np.asarray(temperatures(params)).tolist())


def one_hot(y: np.ndarray, K: int) -> np.ndarray:
    return np.eye(K, dtype=np.float64)[y]
