"""
Gradient checks for every activation's backward pass.

Strategy
--------
An activation maps an input array to an output array of the same shape. To turn
its backward pass into something we can check numerically, we contract the
output against a fixed upstream gradient g (pretend ∂L/∂out = g) and define a
scalar:

    L(x) = Σ (activation.forward(x) * g)

Then ∂L/∂x = activation.backward(g), and we compare that to the numerical
gradient of L. This is exactly how the activation is used inside a real
backward pass, so a passing check means the chain rule wiring is correct.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nn import ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, Linear
from tests.grad_check import numerical_grad, rel_error


def check_activation(act, x, g):
    """Compare act.backward(g) to the numerical grad of Σ(forward(x)·g)."""
    act.forward(x.copy())              # populate cache
    analytic = act.backward(g)

    def loss(inp):
        return float(np.sum(act.forward(inp) * g))

    numeric = numerical_grad(loss, x.copy())
    return rel_error(analytic, numeric)


# Inputs are kept away from 0 for ReLU/LeakyReLU so the finite-difference step
# never straddles the non-differentiable kink at x=0.
@pytest.mark.parametrize("act", [ReLU(), LeakyReLU(), LeakyReLU(alpha=0.2),
                                 Sigmoid(), Tanh(), Linear()])
def test_elementwise_activation_gradients(act):
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 2.0, size=(5, 4)) * rng.choice([-1.0, 1.0], size=(5, 4))
    g = rng.standard_normal((5, 4))
    assert check_activation(act, x, g) < 1e-6


def test_softmax_gradient():
    """Softmax has a full Jacobian per row — check it against finite differences."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((6, 5))
    g = rng.standard_normal((6, 5))
    assert check_activation(Softmax(), x, g) < 1e-6


def test_softmax_is_a_distribution():
    rng = np.random.default_rng(2)
    out = Softmax().forward(rng.standard_normal((4, 7)))
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.all(out > 0)


def test_leaky_relu_leaks_on_negatives():
    """ReLU kills negative gradients; LeakyReLU lets α through."""
    x = np.array([[-2.0, 3.0]])
    g = np.ones_like(x)
    relu = ReLU(); relu.forward(x)
    leaky = LeakyReLU(alpha=0.1); leaky.forward(x)
    assert relu.backward(g)[0, 0] == 0.0       # dead on negative
    assert leaky.backward(g)[0, 0] == 0.1      # leaks on negative
    assert relu.backward(g)[0, 1] == leaky.backward(g)[0, 1] == 1.0  # same when positive
