"""
Optimizers
==========
An optimizer reads the gradients stored in each layer (layer.grads) and
updates the parameters (layer.params) to reduce the loss.

All optimizers follow the same interface:
  step()       → apply one update step using current gradients
  zero_grad()  → reset gradients to None (call before backward if needed)

Each optimizer is constructed with a model reference so it can iterate
over all parameters via model.parameters().

─── Why not just use SGD? ────────────────────────────────────────────────────

Plain SGD has one global learning rate for all parameters. But in practice:
  - Some parameters need big steps (sparse gradients, small curvature)
  - Others need tiny steps (dense gradients, sharp curvature)
  - Gradients can oscillate in some directions while progressing slowly in others

Adaptive methods (RMSProp, Adam) solve this by learning a per-parameter
effective learning rate from the history of past gradients.

Theory: docs/theory/07-optimization.md
"""

import numpy as np


class SGD:
    """
    Stochastic Gradient Descent: θ ← θ - lr · ∂L/∂θ

    The simplest possible optimizer. Move each parameter in the direction
    of steepest descent (negative gradient direction).

    "Stochastic" because we compute the gradient on a mini-batch of data
    rather than the full dataset. This:
      - Makes each step cheap (O(batch_size) not O(dataset_size))
      - Adds noise that can help escape flat regions and local minima
      - Enables learning on datasets that don't fit in memory

    Drawbacks:
      - Single global learning rate
      - Sensitive to learning rate choice
      - Slow on problems with high curvature (loss landscape elongated valleys)

    Theory: docs/theory/07-optimization.md §3 (SGD)
    """

    def __init__(self, model, lr=0.01):
        self.model = model
        self.lr = lr

    def step(self):
        for layer, name in self.model.parameters():
            layer.params[name] -= self.lr * layer.grads[name]

    def zero_grad(self):
        for layer, name in self.model.parameters():
            layer.grads[name] = None


class SGDMomentum:
    """
    SGD with Momentum (Polyak 1964 / Sutskever et al. 2013)

    Accumulates an exponentially weighted moving average of past gradients:
      vₜ = β·vₜ₋₁ + dW          (Sutskever convention — no (1-β) factor)
      θ  = θ - lr · v

    ─── Intuition ────────────────────────────────────────────────────────────
    Imagine a ball rolling down a hill with friction (β < 1):
      - It accelerates in directions where gradients consistently agree
      - It decelerates where gradients oscillate (opposing directions average out)

    In a loss landscape shaped like an elongated bowl:
      - Narrow dimension: gradients oscillate ← dampened by momentum
      - Wide dimension: gradients align      ← accelerated by momentum

    The effective step size in direction d after k consistent steps approaches:
      v_∞ ≈ dW · (1/(1-β))

    With β=0.9: effective window ≈ 1/(1-0.9) = 10 past gradients.
    ──────────────────────────────────────────────────────────────────────────

    Theory: docs/theory/07-optimization.md §4 (Momentum)
    """

    def __init__(self, model, lr=0.01, beta=0.9):
        self.model = model
        self.lr = lr
        self.beta = beta
        # Initialize velocity buffers to zero
        self.v = {
            (id(layer), name): np.zeros_like(layer.params[name])
            for layer, name in model.parameters()
        }

    def step(self):
        for layer, name in self.model.parameters():
            key = (id(layer), name)
            self.v[key] = self.beta * self.v[key] + layer.grads[name]
            layer.params[name] -= self.lr * self.v[key]

    def zero_grad(self):
        for layer, name in self.model.parameters():
            layer.grads[name] = None


class RMSProp:
    """
    RMSProp: Root Mean Squared Propagation (Hinton, Coursera 2012)

    Adapts the learning rate per parameter using a running average of
    squared gradients:
      sₜ = β·sₜ₋₁ + (1-β)·dW²
      θ  = θ - lr · dW / √(s + ε)

    ─── Why squared gradients? ───────────────────────────────────────────────
    s estimates E[dW²] — the expected magnitude of recent gradients.
    Dividing by √s normalizes the update so:
      - Parameters with consistently large gradients → small effective lr
      - Parameters with small gradients → large effective lr

    This is especially helpful for recurrent networks (sequential data)
    where different parameters have very different gradient magnitudes.

    ─── Why (1-β) factor? ────────────────────────────────────────────────────
    Makes s a proper exponential moving average with unit weight total.
    Steady-state: s_∞ → E[dW²]. Without (1-β): s would grow without bound.
    ──────────────────────────────────────────────────────────────────────────

    Theory: docs/theory/07-optimization.md §5 (RMSProp)
    """

    def __init__(self, model, lr=0.001, beta=0.9, epsilon=1e-8):
        self.model = model
        self.lr = lr
        self.beta = beta
        self.eps = epsilon
        self.s = {
            (id(layer), name): np.zeros_like(layer.params[name])
            for layer, name in model.parameters()
        }

    def step(self):
        for layer, name in self.model.parameters():
            key = (id(layer), name)
            g = layer.grads[name]
            self.s[key] = self.beta * self.s[key] + (1.0 - self.beta) * g ** 2
            layer.params[name] -= self.lr * g / (np.sqrt(self.s[key]) + self.eps)

    def zero_grad(self):
        for layer, name in self.model.parameters():
            layer.grads[name] = None


class Adam:
    """
    Adam: Adaptive Moment Estimation (Kingma & Ba, 2015)

    Adam combines Momentum (1st moment) with RMSProp (2nd moment):

      mₜ = β₁·mₜ₋₁ + (1-β₁)·dW        ← 1st moment: mean of gradients
      vₜ = β₂·vₜ₋₁ + (1-β₂)·dW²       ← 2nd moment: mean of squared grads

    ─── Bias Correction ──────────────────────────────────────────────────────

    Both m and v are initialized to 0. In early training (small t), they are
    biased toward zero because the exponential average hasn't "warmed up".

    Example: after 1 step with β₁=0.9:
      m₁ = 0.9·0 + 0.1·dW = 0.1·dW
    But we want m₁ ≈ dW (our best estimate of the gradient mean).

    The true expected value at step t is:
      E[mₜ] = E[dW] · (1 - β₁ᵗ)

    Proof (geometric series):
      mₜ = (1-β₁) Σᵢ₌₁ᵗ β₁^{t-i} · gᵢ
      Taking expectation (assuming g stationary with mean μ_g):
      E[mₜ] = (1-β₁) · μ_g · Σᵢ β₁^{t-i}
             = (1-β₁) · μ_g · (1-β₁ᵗ)/(1-β₁)
             = μ_g · (1-β₁ᵗ)                    ✓

    So the bias-corrected estimate is:
      m̂ₜ = mₜ / (1 - β₁ᵗ)   → m̂₁ = dW/0.1 = 10·dW... wait
      Actually m̂₁ = 0.1·dW / (1-0.9) = 0.1·dW / 0.1 = dW ✓

    Similarly: v̂ₜ = vₜ / (1 - β₂ᵗ)

    ─── Final update ─────────────────────────────────────────────────────────

      θ ← θ - lr · m̂ / (√v̂ + ε)

    This adapts the learning rate:
      - Directions where gradient is consistently large → small effective lr
      - Directions where gradient is small/noisy → large effective lr

    ─── Why Adam is the go-to optimizer ──────────────────────────────────────
    1. Adaptive per-parameter lr (like RMSProp)
    2. Momentum for fast convergence (like SGD+Momentum)
    3. Bias correction for reliable early updates
    4. Robust to hyperparameter choice (lr=1e-3, β₁=0.9, β₂=0.999 just works)

    Typical hyperparameters: lr=1e-3, β₁=0.9, β₂=0.999, ε=1e-8.

    Theory: docs/theory/07-optimization.md §6 (Adam + bias-correction proof)
    """

    def __init__(self, model, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.model = model
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = epsilon
        self.t = 0
        params = model.parameters()
        self.m = {
            (id(layer), name): np.zeros_like(layer.params[name])
            for layer, name in params
        }
        self.v = {
            (id(layer), name): np.zeros_like(layer.params[name])
            for layer, name in params
        }

    def step(self):
        self.t += 1
        for layer, name in self.model.parameters():
            key = (id(layer), name)
            g = layer.grads[name]

            # Update biased first and second moment estimates
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * g ** 2

            # Compute bias-corrected estimates
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.t)

            # Update parameters
            layer.params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for layer, name in self.model.parameters():
            layer.grads[name] = None
