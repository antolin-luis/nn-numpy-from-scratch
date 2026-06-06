"""
Gradient checks for the parametric layers: Dense, BatchNorm1d, Dropout.

For a layer we must check two kinds of gradient:
  - ∂L/∂params  (W, b, gamma, beta)  → stored in layer.grads after backward()
  - ∂L/∂input   (passed to the layer below) → returned by backward()

As in test_activations, we contract the output with a fixed upstream gradient g
to get a scalar L = Σ(forward(x)·g), then compare analytic gradients to the
numerical gradient of L.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nn import Dense, BatchNorm1d, Dropout
from tests.grad_check import numerical_grad, rel_error


# ─── Dense ──────────────────────────────────────────────────────────────────

def test_dense_input_gradient():
    rng = np.random.default_rng(0)
    layer = Dense(4, 3, initializer='xavier')
    x = rng.standard_normal((5, 4))
    g = rng.standard_normal((5, 3))

    layer.forward(x.copy())
    dx = layer.backward(g)

    def loss(inp):
        return float(np.sum(layer.forward(inp) * g))

    assert rel_error(dx, numerical_grad(loss, x.copy())) < 1e-6


@pytest.mark.parametrize("param", ['W', 'b'])
def test_dense_param_gradients(param):
    rng = np.random.default_rng(1)
    layer = Dense(4, 3, initializer='xavier')
    x = rng.standard_normal((5, 4))
    g = rng.standard_normal((5, 3))

    layer.forward(x.copy())
    layer.backward(g)
    analytic = layer.grads[param]

    def loss(theta):
        saved = layer.params[param]
        layer.params[param] = theta
        out = float(np.sum(layer.forward(x.copy()) * g))
        layer.params[param] = saved
        return out

    numeric = numerical_grad(loss, layer.params[param].copy())
    assert rel_error(analytic, numeric) < 1e-6


def test_dense_l2_adds_lambda_w_to_dW():
    """With l2=λ, dW should be (plain dW) + λ·W."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((5, 4))
    g = rng.standard_normal((5, 3))

    plain = Dense(4, 3, initializer='xavier', l2=0.0)
    reg = Dense(4, 3, initializer='xavier', l2=0.5)
    reg.params['W'] = plain.params['W'].copy()   # identical weights
    reg.params['b'] = plain.params['b'].copy()

    plain.forward(x.copy()); plain.backward(g)
    reg.forward(x.copy());   reg.backward(g)

    expected = plain.grads['W'] + 0.5 * plain.params['W']
    assert np.allclose(reg.grads['W'], expected)
    assert np.allclose(reg.grads['b'], plain.grads['b'])   # bias unaffected


# ─── BatchNorm1d (the trickiest backward pass) ───────────────────────────────

def test_batchnorm_input_gradient():
    rng = np.random.default_rng(3)
    layer = BatchNorm1d(4)
    x = rng.standard_normal((8, 4)) * 2.0 + 1.0
    g = rng.standard_normal((8, 4))

    layer.training = True
    layer.forward(x.copy())
    dx = layer.backward(g)

    def loss(inp):
        layer.training = True
        return float(np.sum(layer.forward(inp) * g))

    assert rel_error(dx, numerical_grad(loss, x.copy())) < 1e-5


@pytest.mark.parametrize("param", ['gamma', 'beta'])
def test_batchnorm_param_gradients(param):
    rng = np.random.default_rng(4)
    layer = BatchNorm1d(4)
    layer.params['gamma'] = rng.uniform(0.5, 1.5, size=4)
    layer.params['beta'] = rng.standard_normal(4)
    x = rng.standard_normal((8, 4)) * 2.0 + 1.0
    g = rng.standard_normal((8, 4))

    layer.training = True
    layer.forward(x.copy())
    layer.backward(g)
    analytic = layer.grads[param]

    def loss(theta):
        saved = layer.params[param]
        layer.params[param] = theta
        layer.training = True
        out = float(np.sum(layer.forward(x.copy()) * g))
        layer.params[param] = saved
        return out

    numeric = numerical_grad(loss, layer.params[param].copy())
    assert rel_error(analytic, numeric) < 1e-5


# ─── Dropout ─────────────────────────────────────────────────────────────────

def test_dropout_gradient_with_fixed_mask():
    """
    Dropout's mask is random, so the numerical check must use the SAME mask on
    every forward call. We re-seed np.random right before each forward so the
    mask is reproduced identically; otherwise the finite differences would
    compare two different random networks and the check would fail spuriously.
    """
    rng = np.random.default_rng(5)
    layer = Dropout(keep_prob=0.7)
    x = rng.standard_normal((6, 5))
    g = rng.standard_normal((6, 5))
    SEED = 123

    layer.training = True
    np.random.seed(SEED)
    layer.forward(x.copy())
    dx = layer.backward(g)

    def loss(inp):
        np.random.seed(SEED)          # identical mask every call
        return float(np.sum(layer.forward(inp) * g))

    assert rel_error(dx, numerical_grad(loss, x.copy())) < 1e-6


def test_dropout_is_identity_in_eval():
    rng = np.random.default_rng(6)
    layer = Dropout(keep_prob=0.5)
    layer.training = False
    x = rng.standard_normal((4, 4))
    assert np.array_equal(layer.forward(x), x)


def test_dropout_preserves_expected_value():
    """Inverted dropout: E[output] ≈ input (scaling by 1/keep_prob)."""
    layer = Dropout(keep_prob=0.6)
    layer.training = True
    x = np.ones((20000, 1))
    out = layer.forward(x)
    assert abs(out.mean() - 1.0) < 0.02
