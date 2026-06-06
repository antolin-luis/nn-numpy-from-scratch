"""
Gradient checks for the loss functions.

A loss maps (prediction, target) to a scalar, so it is the easiest thing to
gradient-check: backward() returns ∂L/∂prediction directly, and we compare it
to the numerical gradient of forward() with respect to the prediction.

For CategoricalCrossEntropy the "prediction" is the raw logits (softmax is
fused inside), so we check the famous (ŷ − y)/N gradient end-to-end.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nn import MSE, BinaryCrossEntropy, CategoricalCrossEntropy, one_hot
from tests.grad_check import numerical_grad, rel_error


def test_mse_gradient():
    rng = np.random.default_rng(0)
    y_pred = rng.standard_normal((6, 3))
    y_true = rng.standard_normal((6, 3))
    loss = MSE()

    loss.forward(y_pred.copy(), y_true)
    analytic = loss.backward()

    def f(p):
        return loss.forward(p, y_true)

    assert rel_error(analytic, numerical_grad(f, y_pred.copy())) < 1e-6


def test_binary_cross_entropy_gradient():
    rng = np.random.default_rng(1)
    # Predictions are probabilities in (0, 1); keep them away from the clip edges.
    y_pred = rng.uniform(0.05, 0.95, size=(6, 1))
    y_true = rng.integers(0, 2, size=(6, 1)).astype(float)
    loss = BinaryCrossEntropy()

    loss.forward(y_pred.copy(), y_true)
    analytic = loss.backward()

    def f(p):
        return loss.forward(p, y_true)

    assert rel_error(analytic, numerical_grad(f, y_pred.copy())) < 1e-5


def test_categorical_cross_entropy_fused_gradient():
    rng = np.random.default_rng(2)
    N, C = 6, 4
    logits = rng.standard_normal((N, C))
    labels = rng.integers(0, C, size=N)
    y_true = one_hot(labels, C)
    loss = CategoricalCrossEntropy()

    loss.forward(logits.copy(), y_true)
    analytic = loss.backward()

    def f(z):
        return loss.forward(z, y_true)

    assert rel_error(analytic, numerical_grad(f, logits.copy())) < 1e-6


def test_categorical_cross_entropy_matches_closed_form():
    """backward() must equal (softmax(logits) − y) / N."""
    rng = np.random.default_rng(3)
    N, C = 5, 3
    logits = rng.standard_normal((N, C))
    y_true = one_hot(rng.integers(0, C, size=N), C)
    loss = CategoricalCrossEntropy()
    loss.forward(logits.copy(), y_true)

    shifted = logits - logits.max(axis=1, keepdims=True)
    softmax = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    expected = (softmax - y_true) / N
    assert np.allclose(loss.backward(), expected)
