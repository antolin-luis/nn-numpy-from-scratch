"""
Loss Functions
==============
A loss function measures how wrong the model's predictions are.

Every loss implements:
  forward(y_pred, y_true) → scalar loss value (also caches for backward)
  backward()              → ∂L/∂y_pred  (gradient w.r.t. network output)

The gradient returned by backward() is what gets fed into model.backward().

Theory: docs/theory/05-losses.md
"""

import numpy as np


class MSE:
    """
    Mean Squared Error: L = (1/N) Σᵢ (ŷᵢ - yᵢ)²

    ─── When to use ──────────────────────────────────────────────────────────
    Regression problems where the target is a real number.
    Assumes outputs ~ Gaussian around the true value (maximum likelihood).

    ─── Forward ──────────────────────────────────────────────────────────────
    L = mean((ŷ - y)²)

    ─── Backward ─────────────────────────────────────────────────────────────
    ∂L/∂ŷᵢ = 2(ŷᵢ - yᵢ) / M

    where M is the TOTAL number of elements being averaged — batch × outputs.
    The forward pass uses np.mean, which divides by every element, so the
    gradient must divide by the same M to stay consistent (this matches
    PyTorch's MSELoss with reduction='mean'). For single-output regression
    M = batch size, but for multi-output targets the distinction matters.

    The factor of 2 is often absorbed into the learning rate — some
    implementations use (ŷ - y)/M instead. We keep the mathematically
    correct 2/M here.

    Theory: docs/theory/05-losses.md §2 (Mean Squared Error)
    """

    def __init__(self):
        self._diff = None

    def forward(self, y_pred, y_true):
        self._diff = y_pred - y_true
        return float(np.mean(self._diff ** 2))

    def backward(self):
        # Divide by total element count to match np.mean in forward.
        return 2.0 * self._diff / self._diff.size


class BinaryCrossEntropy:
    """
    Binary Cross-Entropy (log loss):
      L = -(1/N) Σᵢ [ yᵢ·log(ŷᵢ) + (1-yᵢ)·log(1-ŷᵢ) ]

    ─── When to use ──────────────────────────────────────────────────────────
    Binary classification: single-output Sigmoid predicting P(y=1).

    ─── Intuition ────────────────────────────────────────────────────────────
    When y=1: loss = -log(ŷ) → 0 as ŷ→1, → ∞ as ŷ→0
    When y=0: loss = -log(1-ŷ) → 0 as ŷ→0, → ∞ as ŷ→1
    Confident wrong predictions are penalized very heavily (log → -∞).

    ─── Backward ─────────────────────────────────────────────────────────────
    ∂L/∂ŷᵢ = -(yᵢ/ŷᵢ) + (1-yᵢ)/(1-ŷᵢ)   / N
            = (ŷᵢ - yᵢ) / [ŷᵢ(1-ŷᵢ)]     / N

    When paired with Sigmoid (s = σ(z)):
      ∂L/∂z = ∂L/∂ŷ · ∂ŷ/∂z
             = [(ŷ-y)/(ŷ(1-ŷ))] · [ŷ(1-ŷ)]     (sigmoid derivative cancels!)
             = (ŷ - y) / N

    This beautiful cancellation is why Sigmoid + BCE is the standard combo.
    (In practice you can fuse them, but here we keep them separate to show
    that backprop handles it correctly via the chain rule.)

    ─── Numerical stability ──────────────────────────────────────────────────
    log(0) = -∞. We clip predictions away from 0 and 1.

    Theory: docs/theory/05-losses.md §3 (Binary Cross-Entropy)
    """

    def __init__(self):
        self._cache = None

    def forward(self, y_pred, y_true):
        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        self._cache = (y_pred, y_true)
        return float(-np.mean(
            y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred)
        ))

    def backward(self):
        y_pred, y_true = self._cache
        N = y_true.shape[0]
        return (y_pred - y_true) / (y_pred * (1.0 - y_pred) + 1e-12) / N


class CategoricalCrossEntropy:
    """
    Categorical Cross-Entropy with fused Softmax.

    Takes raw logits (pre-softmax) and one-hot labels.

    L = -(1/N) Σᵢ Σₖ yᵢₖ · log(ŷᵢₖ)

    where ŷ = softmax(z) and y is one-hot encoded.

    ─── Why fuse Softmax with Cross-Entropy? ────────────────────────────────

    If computed separately, we'd need the full Softmax Jacobian which is an
    (N × C × C) tensor — slow and prone to numerical issues.

    When fused, the gradient simplifies to a remarkable closed form:

    Derivation:
      ŷₖ = e^{zₖ} / Σⱼ e^{zⱼ}            (softmax)
      L = -Σₖ yₖ · log(ŷₖ)               (cross-entropy)

      ∂L/∂zᵢ = Σₖ (∂L/∂ŷₖ) · (∂ŷₖ/∂zᵢ)

      Softmax Jacobian: ∂ŷₖ/∂zᵢ = ŷₖ·(δₖᵢ - ŷᵢ)

      ∂L/∂ŷₖ = -yₖ / ŷₖ

      Substituting:
        ∂L/∂zᵢ = Σₖ (-yₖ/ŷₖ) · ŷₖ · (δₖᵢ - ŷᵢ)
               = Σₖ -yₖ · (δₖᵢ - ŷᵢ)
               = -yᵢ + ŷᵢ · Σₖ yₖ
               = ŷᵢ - yᵢ            ← because Σₖ yₖ = 1 (one-hot)

    The gradient is simply (prediction - ground_truth) / N.
    This is why training deep classifiers is so computationally tractable.

    ─── Numerical stability ──────────────────────────────────────────────────
    We subtract max(logits) before exp — standard log-sum-exp trick.
    This is built into the forward pass here.

    Theory: docs/theory/05-losses.md §4 (Categorical Cross-Entropy + fused Softmax)
    """

    def __init__(self):
        self._y_hat = None
        self._y_true = None

    def forward(self, logits, y_true):
        # Numerically stable softmax
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        self._y_hat = exp_z / exp_z.sum(axis=1, keepdims=True)
        self._y_true = y_true
        # Cross-entropy: -mean(sum(y_true * log(y_hat), axis=1))
        eps = 1e-12
        return float(-np.mean(np.sum(y_true * np.log(self._y_hat + eps), axis=1)))

    def backward(self):
        # Fused gradient: (ŷ - y) / N
        N = self._y_true.shape[0]
        return (self._y_hat - self._y_true) / N


def one_hot(labels, num_classes):
    """Convert integer label array (N,) to one-hot matrix (N, C).

    Theory: docs/theory/05-losses.md §5 (One-hot encoding)
    """
    N = len(labels)
    out = np.zeros((N, num_classes))
    out[np.arange(N), labels] = 1.0
    return out
