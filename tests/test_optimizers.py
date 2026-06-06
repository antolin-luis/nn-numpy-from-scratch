"""
Behavioral checks for the optimizers and LR schedulers.

Gradient checking does not apply to optimizers (they consume gradients rather
than produce them), so instead we verify the property that actually matters:
on a small, smooth problem each optimizer must drive the loss steadily down.

The test problem is linear regression with MSE — convex, so every optimizer
should converge. This also exercises the full forward/backward/step loop end
to end.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nn import (Sequential, Dense, MSE,
                SGD, SGDMomentum, RMSProp, Adam,
                StepLR, ExponentialLR)


def _train_a_few_steps(optimizer_cls, steps=200, **opt_kwargs):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((64, 3))
    true_W = rng.standard_normal((3, 1))
    Y = X @ true_W + 0.1 * rng.standard_normal((64, 1))

    np.random.seed(0)
    model = Sequential([Dense(3, 1, initializer='xavier')])
    criterion = MSE()
    optimizer = optimizer_cls(model, **opt_kwargs)

    losses = []
    for _ in range(steps):
        pred = model.forward(X)
        losses.append(criterion.forward(pred, Y))
        model.backward(criterion.backward())
        optimizer.step()
    return losses


@pytest.mark.parametrize("opt_cls,kwargs", [
    (SGD, {'lr': 0.05}),
    (SGDMomentum, {'lr': 0.02}),
    (RMSProp, {'lr': 0.01}),
    (Adam, {'lr': 0.05}),
])
def test_optimizer_reduces_loss(opt_cls, kwargs):
    losses = _train_a_few_steps(opt_cls, **kwargs)
    assert losses[-1] < losses[0] * 0.1          # loss dropped by >10x
    assert losses[-1] < 0.05                       # converged near the noise floor


def test_adam_first_step_is_well_scaled():
    """
    Bias correction means Adam's very first update has magnitude ≈ lr,
    independent of the gradient size. Without it the first step would be tiny.
    """
    np.random.seed(0)
    model = Sequential([Dense(2, 1, initializer='xavier')])
    opt = Adam(model, lr=0.01)

    # Inject a large constant gradient and take one step.
    layer = model.layers[0]
    W_before = layer.params['W'].copy()
    layer.grads['W'] = np.full_like(layer.params['W'], 1000.0)
    layer.grads['b'] = np.zeros_like(layer.params['b'])
    opt.step()

    step_size = np.abs(W_before - layer.params['W'])
    # Each element should move ~lr regardless of the gradient's magnitude.
    assert np.allclose(step_size, 0.01, rtol=1e-3)


def test_step_lr_decays_in_jumps():
    model = Sequential([Dense(2, 1)])
    opt = SGD(model, lr=1.0)
    sched = StepLR(opt, step_size=3, gamma=0.5)

    seen = [opt.lr]
    for _ in range(7):
        sched.step()
        seen.append(opt.lr)
    # epochs: 0→1.0, 1→1.0, 2→1.0, 3→0.5, 4→0.5, 5→0.5, 6→0.25, 7→0.25
    assert seen == [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.25, 0.25]


def test_exponential_lr_decays_every_epoch():
    model = Sequential([Dense(2, 1)])
    opt = SGD(model, lr=1.0)
    sched = ExponentialLR(opt, gamma=0.9)

    sched.step()
    assert opt.lr == pytest.approx(0.9)
    sched.step()
    assert opt.lr == pytest.approx(0.81)
