"""
Gradient-checking helpers
=========================
The single most reliable way to know a backward pass is correct is to compare
it against a *numerical* gradient computed from the forward pass alone.

This is the same technique demonstrated by hand in examples/01_single_neuron.py,
factored out here so every layer, activation, and loss in the library can be
verified the same way.

Centered finite differences:

    ∂f/∂xᵢ ≈ [ f(x + ε·eᵢ) − f(x − ε·eᵢ) ] / (2ε)

This is O(ε²) accurate (the first-order error terms cancel), which is why it is
the gold standard for verifying backprop. If the analytical gradient and this
numerical estimate agree to ~6 decimal places, the backward pass is correct.

Theory: docs/theory/02-backpropagation.md §7 (gradient check),
        docs/theory/10-training-pipeline.md §5 (centered differences, rel-error).
"""

import numpy as np


def numerical_grad(f, x, eps=1e-5):
    """
    Numerical gradient of a scalar function f at array x.

    Parameters
    ----------
    f   : callable  array -> float   (must return a scalar)
    x   : np.ndarray                 (perturbed element-wise, restored each time)
    eps : finite-difference step

    Returns an array the same shape as x holding ∂f/∂xᵢ for every element.
    """
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        original = x[idx]

        x[idx] = original + eps
        f_plus = f(x)
        x[idx] = original - eps
        f_minus = f(x)
        x[idx] = original  # restore

        grad[idx] = (f_plus - f_minus) / (2 * eps)
        it.iternext()
    return grad


def rel_error(a, b):
    """
    Maximum relative error between two arrays.

    Identical metric to the gradient check in examples/01:
      |a − b| / (|a| + |b| + tiny)

    Returns the worst (largest) element-wise relative error, so a single bad
    entry can't hide behind many good ones.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.abs(a) + np.abs(b) + 1e-10
    return float(np.max(np.abs(a - b) / denom))
