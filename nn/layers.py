"""
Layers
======
A layer transforms its input tensor and knows how to backpropagate gradients.

Interface every layer must satisfy:
  forward(x)         → output tensor (stores cache for backward)
  backward(grad)     → gradient w.r.t. input (also fills self.grads)
  params             → dict of learnable parameters {'W': ..., 'b': ...}
  grads              → dict of gradients (same keys as params)
  training           → bool, controls behaviour of Dropout / BatchNorm

Theory: docs/theory/06-layers.md
"""

import numpy as np
from .initializers import he_normal, xavier_uniform, zeros


class Dense:
    """
    Fully-connected (linear) layer: Z = X @ W + b

    ─── What is a neuron? ────────────────────────────────────────────────────

    A single neuron with n inputs computes:
      output = activation( w₁x₁ + w₂x₂ + ... + wₙxₙ + b )
             = activation( wᵀx + b )

    A Dense layer is simply m such neurons operating in parallel.
    Each neuron has its own weight vector (a column of W) and bias scalar.
    Written as a matrix:

      Z = X @ W + b

    where:
      X : (batch, in_features)  — each row is one sample
      W : (in_features, out_features) — column j = weights of neuron j
      b : (out_features,)        — one bias per neuron
      Z : (batch, out_features)  — pre-activations for each sample × neuron

    Z_ij = Σ_k X_ik * W_kj + b_j   (sample i, neuron j)

    ─── Backpropagation derivation ───────────────────────────────────────────

    We receive from the layer above: dL/dZ  (shape: batch × out_features)

    We need to compute three things:

    1. ∂L/∂W  (to update W)
       dL/dW_kj = Σᵢ (dL/dZ_ij) * (dZ_ij/dW_kj)
                = Σᵢ dZ_ij * X_ik           ← dZ_ij/dW_kj = X_ik
                = (Xᵀ @ dZ)_kj

       ∴ dW = Xᵀ @ dZ          shape: (in, out) ✓

    2. ∂L/∂b  (to update b)
       b_j appears in every sample i:
       dL/db_j = Σᵢ dL/dZ_ij
               = dZ.sum(axis=0)_j

       ∴ db = dZ.sum(axis=0)   shape: (out,) ✓

    3. ∂L/∂X  (to pass gradient backward)
       dL/dX_ik = Σ_j (dL/dZ_ij) * (dZ_ij/dX_ik)
                = Σ_j dZ_ij * W_kj           ← dZ_ij/dX_ik = W_kj
                = (dZ @ Wᵀ)_ik

       ∴ dX = dZ @ Wᵀ          shape: (batch, in) ✓

    ──────────────────────────────────────────────────────────────────────────

    ─── L2 weight regularization (optional) ──────────────────────────────────

    Setting l2 > 0 adds a penalty (λ/2)·‖W‖² to the loss, which discourages
    large weights and reduces overfitting. Its gradient is simply λ·W, so it
    is added directly to dW in the backward pass:

      dW = Xᵀ @ dZ + λ·W

    We regularize the weights only, never the biases (penalizing biases just
    shifts the function without controlling complexity). Note: the penalty
    term is folded into the gradient only — the scalar loss reported by the
    loss function does not include it. This is the common teaching
    simplification; it does not change the parameter updates.

    Parameters
    ----------
    in_features  : number of input neurons
    out_features : number of output neurons
    initializer  : 'he' for ReLU (He normal), 'xavier' for Sigmoid/Tanh
    l2           : L2 regularization strength λ (0.0 = disabled)

    Theory: docs/theory/00-neuron-and-network.md §1-2 (neuron/layer),
            docs/theory/02-backpropagation.md §5 (dW/db/dX derivation),
            docs/theory/09-regularization.md §3 (L2 weight decay)
    """

    def __init__(self, in_features, out_features, initializer='he', l2=0.0):
        if initializer == 'he':
            W = he_normal(in_features, out_features)
        else:
            W = xavier_uniform(in_features, out_features)

        self.l2 = l2
        self.params = {
            'W': W,
            'b': zeros(out_features),
        }
        self.grads = {'W': None, 'b': None}
        self.training = True
        self._cache = None

    def forward(self, x):
        self._cache = x
        return x @ self.params['W'] + self.params['b']

    def backward(self, grad):
        X = self._cache
        self.grads['W'] = X.T @ grad + self.l2 * self.params['W']
        self.grads['b'] = grad.sum(axis=0)
        return grad @ self.params['W'].T


class Dropout:
    """
    Dropout regularization (Srivastava et al., 2014)

    During training: randomly zero out neurons with probability (1 - keep_prob),
    then scale survivors by 1/keep_prob.

    ─── Why inverted dropout? ────────────────────────────────────────────────

    Without scaling: E[output_i] = keep_prob * x_i
    At test time (no dropout) output_i = x_i  ← mismatch in expected value

    With inverted dropout (divide by keep_prob during training):
      E[output_i] = keep_prob * (x_i / keep_prob) + (1-keep_prob) * 0 = x_i ✓
    At test time we just pass x through unchanged — no correction needed.

    ─── Why does dropout help? ───────────────────────────────────────────────

    It prevents "co-adaptation": neurons can't rely on specific other neurons
    always being present, so each must learn useful features independently.
    This forces the network to learn redundant representations, acting like
    training an ensemble of 2^n thinned networks that share weights.

    ─── Backward pass ────────────────────────────────────────────────────────

    The mask M is binary (0 or keep_prob^{-1} scaled). Since it's applied
    element-wise, the gradient just flows through the same mask:
      ∂L/∂x = ∂L/∂out * M

    Theory: docs/theory/06-layers.md §1 (Dropout),
            docs/theory/09-regularization.md §4 (dropout as a regularizer)
    """

    def __init__(self, keep_prob=0.8):
        self.keep_prob = keep_prob
        self.training = True
        self.params = {}
        self.grads = {}
        self._mask = None

    def forward(self, x):
        if not self.training:
            return x
        self._mask = (np.random.rand(*x.shape) < self.keep_prob) / self.keep_prob
        return x * self._mask

    def backward(self, grad):
        if not self.training:
            return grad
        return grad * self._mask


class BatchNorm1d:
    """
    Batch Normalization (Ioffe & Szegedy, 2015)

    Normalizes each feature across the batch, then applies learnable
    scale (γ) and shift (β). Drastically stabilizes and speeds up training.

    ─── Forward pass ─────────────────────────────────────────────────────────

    Training mode (uses batch statistics):
      μ  = (1/N) Σᵢ xᵢ              per-feature batch mean     (D,)
      σ² = (1/N) Σᵢ (xᵢ - μ)²      per-feature batch variance  (D,)
      x̂  = (x - μ) / √(σ² + ε)     normalize to ~N(0,1)
      y  = γ * x̂ + β               re-scale with learnable params

    Why re-add γ and β?
      Pure normalization (γ=1, β=0) would force every hidden layer to have
      unit-normal activations, which might not be optimal. γ and β let the
      network undo normalization if needed, preserving representational power.

    Inference mode (uses running statistics accumulated during training):
      x̂ = (x - running_mean) / √(running_var + ε)
      y = γ * x̂ + β

    Running stats update rule (EMA):
      running_mean = momentum * running_mean + (1 - momentum) * batch_mean
      (typical momentum = 0.9 or 0.99)

    ─── Backward pass ────────────────────────────────────────────────────────

    Given grad = ∂L/∂y (shape N×D), we need ∂L/∂γ, ∂L/∂β, ∂L/∂x.

    ∂L/∂γ = Σᵢ grad_i * x̂_i               (shape D)
    ∂L/∂β = Σᵢ grad_i                        (shape D)

    For ∂L/∂x, x affects y through THREE paths:
      1. Directly through x̂ = (x - μ) / σ  →  path (a)
      2. Through μ = mean(x)                →  path (b)
      3. Through σ² = var(x)               →  path (c)

    Let dx̂ = grad * γ   (gradient of L w.r.t. x̂)

    After computing all three paths and collecting terms
    (see: https://arxiv.org/abs/1502.03167 Appendix):

      ∂L/∂x = (1/(N·σ)) * [ N·dx̂  -  Σ(dx̂)  -  x̂ · Σ(dx̂ · x̂) ]

    The three terms correspond to:
      N·dx̂          → direct gradient through x̂
      -Σ(dx̂)        → correction because μ depends on x (path b)
      -x̂·Σ(dx̂·x̂)  → correction because σ² depends on x (path c)

    ──────────────────────────────────────────────────────────────────────────

    Theory: docs/theory/06-layers.md §2 (Batch Normalization)
    """

    def __init__(self, num_features, momentum=0.9, epsilon=1e-5):
        self.eps = epsilon
        self.momentum = momentum
        self.params = {
            'gamma': np.ones(num_features),
            'beta':  np.zeros(num_features),
        }
        self.grads = {'gamma': None, 'beta': None}
        self.running_mean = np.zeros(num_features)
        self.running_var  = np.ones(num_features)
        self.training = True
        self._cache = None

    def forward(self, x):
        if self.training:
            mu   = x.mean(axis=0)
            var  = x.var(axis=0)
            x_hat = (x - mu) / np.sqrt(var + self.eps)
            # Exponential moving average of statistics
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var  = self.momentum * self.running_var  + (1 - self.momentum) * var
            self._cache = (x, x_hat, mu, var)
        else:
            x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
        return self.params['gamma'] * x_hat + self.params['beta']

    def backward(self, grad):
        x, x_hat, mu, var = self._cache
        N = x.shape[0]
        sigma = np.sqrt(var + self.eps)

        self.grads['gamma'] = (grad * x_hat).sum(axis=0)
        self.grads['beta']  = grad.sum(axis=0)

        dx_hat = grad * self.params['gamma']

        # 3-term formula — see docstring derivation
        dx = (1.0 / N) * (1.0 / sigma) * (
            N * dx_hat
            - dx_hat.sum(axis=0)
            - x_hat * (dx_hat * x_hat).sum(axis=0)
        )
        return dx
