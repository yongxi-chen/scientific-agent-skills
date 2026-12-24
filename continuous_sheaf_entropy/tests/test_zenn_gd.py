"""Checks of the gradient (ZENN-style) objective against the NumPy reference implementation."""

import jax.numpy as jnp
import numpy as np
import pytest

from continuous_sheaf_entropy import zenn_gd as zg
from continuous_sheaf_entropy.coding_rate import coding_rate
from continuous_sheaf_entropy.sheaf import Node, recursive_code, split_terms


def _random_split(rng, d=6, m=60, K=3):
    Z = rng.standard_normal((d, m))
    Z /= np.linalg.norm(Z, axis=0)
    Q = rng.dirichlet(np.ones(K), size=m).T  # (K, m) columns sum to one
    return Z, Q


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_gain_matches_numpy(seed):
    rng = np.random.default_rng(seed)
    Z, Q = _random_split(rng)
    eps = 0.8
    p, lam, dR = zg.split_gain(jnp.asarray(Z), jnp.asarray(Q), eps)
    ref = split_terms(Z, np.ones(Z.shape[1]), Q, eps)
    assert np.allclose(np.asarray(p), ref["p"], atol=1e-10)
    assert float(lam) == pytest.approx(ref["Lam"], abs=1e-10)
    assert float(dR) == pytest.approx(ref["dR"], abs=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_jensen_and_mutual_information_nonnegative(seed):
    rng = np.random.default_rng(seed)
    Z, Q = _random_split(rng)
    _, lam, dR = zg.split_gain(jnp.asarray(Z), jnp.asarray(Q), 0.8)
    assert float(dR) >= -1e-10  # concavity of logdet: splitting cannot lose coding rate
    assert float(lam) >= -1e-10  # Lambda = I(X; C) >= 0


@pytest.mark.parametrize("seed", [0, 1])
def test_net_gain_equals_root_minus_sheaf_entropy(seed):
    """One level: G = R_root - Z_root with Z_root = Lambda + sum_c p_c R_c (the recursion, §1.2)."""
    rng = np.random.default_rng(seed)
    Z, Q = _random_split(rng)
    eps = 0.8
    m = Z.shape[1]
    root = Node(w=np.ones(m), children=[Node(w=Q[c]) for c in range(Q.shape[0])])
    Z_root = recursive_code(Z, root, eps)
    R_root = coding_rate(Z, np.ones(m), eps)
    _, lam, dR = zg.split_gain(jnp.asarray(Z), jnp.asarray(Q), eps)
    assert float(dR - lam) == pytest.approx(R_root - Z_root, abs=1e-10)


def test_sheaf_objective_is_minus_net_gain_per_temperature():
    rng = np.random.default_rng(3)
    Z, _ = _random_split(rng, d=5, m=40, K=4)
    logits = rng.standard_normal((3, 40, 4))  # three temperatures
    logP = jnp.asarray(logits - np.log(np.exp(logits).sum(-1, keepdims=True)))
    L, dR, lam = zg.sheaf_loss_per_T(jnp.asarray(Z), logP, 0.9, 0.7)
    for m in range(3):
        _, lm, dm = zg.split_gain(jnp.asarray(Z), jnp.exp(logP[m]).T, 0.9)
        assert float(L[m]) == pytest.approx(-(float(dm) - 0.7 * float(lm)), abs=1e-10)


def test_zenn_ce_matches_manual_softmin():
    rng = np.random.default_rng(4)
    n, M, K = 7, 4, 5
    logits = rng.standard_normal((M, n, K))
    logP = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    y = rng.integers(0, K, n)
    Y = zg.one_hot(y, K)
    ce = -np.stack([logP[m][np.arange(n), y] for m in range(M)], axis=1)  # (n, M)
    q = np.exp(-5 * ce) / np.exp(-5 * ce).sum(axis=1, keepdims=True)
    ref = float(np.mean(np.sum(q * ce, axis=1)))
    assert float(zg.zenn_ce_loss(jnp.asarray(logP), jnp.asarray(Y))) == pytest.approx(ref, abs=1e-10)


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(5)
    Z, _ = _random_split(rng, d=4, m=30, K=3)
    raw = rng.standard_normal((2, 30, 3))
    direction = rng.standard_normal(raw.shape)

    def f(t):
        lp = jnp.asarray(raw + t * direction)
        lp = lp - jax_logsumexp(lp)
        return zg.sheaf_objective(jnp.asarray(Z), lp, 0.9, 1.0)[0]

    import jax

    g = jax.grad(lambda t: f(t))(0.0)
    h = 1e-6
    fd = (float(f(h)) - float(f(-h))) / (2 * h)
    assert float(g) == pytest.approx(fd, rel=1e-5, abs=1e-8)


def jax_logsumexp(x):
    import jax

    return jax.scipy.special.logsumexp(x, axis=-1, keepdims=True)


def test_training_reduces_loss():
    rng = np.random.default_rng(6)
    d, n, K = 8, 256, 3
    centers = rng.standard_normal((K, d))
    y = rng.integers(0, K, n)
    Z = centers[y].T + 0.3 * rng.standard_normal((d, n))
    Z /= np.linalg.norm(Z, axis=0)
    X = np.sqrt(d) * Z.T
    loss = lambda zb, lp, yb: zg.sheaf_objective(zb, lp, 0.9, 1.0)[0]  # noqa: E731
    _, hist = zg.train(loss, X, Z, zg.one_hot(y, K), d=d, K=K, seed=0, epochs=6, batch=64)
    assert np.all(np.isfinite(hist))
    assert hist[-1] < hist[0]


def test_learned_temperatures_start_distinct():
    params = zg.init_params(__import__("jax").random.PRNGKey(0), 4, 3, 8)
    T = np.asarray(zg.temperatures(params))
    assert T[0] == 1.0
    assert np.all(np.diff(T[1:]) > 0)  # distinct, so the soft-min over T has something to choose
