"""
Weight Initializers
===================
Why does initialization matter? Consider a network with 100 layers.
If each weight is drawn from N(0, 1), then:
  - Forward pass: each layer multiplies the signal by roughly std(W)*sqrt(fan_in)
  - With fan_in=256 and std=1: signal scales by ~16x per layer → EXPLODES
  - With std=0.01: signal scales by 0.16x per layer → VANISHES

Good initializers keep the variance of activations constant as you go deeper.

Theory: docs/theory/04-initialization.md
"""

import numpy as np


def zeros(shape):
    """All-zero initialization. Used for biases."""
    return np.zeros(shape)


def random_normal(shape, std=0.01):
    """Naive random init. Fine for shallow nets, fails deep ones.

    Theory: docs/theory/04-initialization.md §5 (plain random init)
    """
    return np.random.randn(*shape) * std


def xavier_uniform(fan_in, fan_out):
    """
    Glorot & Bengio (2010) initialization for Sigmoid / Tanh.

    Derivation:
      We want Var[output] = Var[input].
      For a linear layer with n inputs: Var[z] = n * Var[W] * Var[x]
      Setting Var[z] = Var[x]  →  Var[W] = 1/n = 1/fan_in

      But we also want the backward pass to be stable (Var[grad_x] = Var[grad_z]).
      That needs Var[W] = 1/fan_out.

      Glorot's compromise: Var[W] = 2 / (fan_in + fan_out)
      For a uniform distribution U[-a, a]: Var = a²/3
      Setting a²/3 = 2/(fan_in+fan_out)  →  a = sqrt(6/(fan_in+fan_out))

    Theory: docs/theory/04-initialization.md §3 (Xavier / Glorot)
    """
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, size=(fan_in, fan_out))


def xavier_normal(fan_in, fan_out):
    """Normal variant of Xavier. std = sqrt(2/(fan_in+fan_out)).

    Theory: docs/theory/04-initialization.md §3 (Xavier / Glorot, normal variant)
    """
    std = np.sqrt(2.0 / (fan_in + fan_out))
    return np.random.randn(fan_in, fan_out) * std


def he_normal(fan_in, fan_out):
    """
    He et al. (2015) initialization for ReLU networks.

    Derivation:
      ReLU zeros out ~half the neurons (the negative half).
      So effective fan_in is halved → effective variance is halved.
      To compensate: Var[W] = 2/fan_in  →  std = sqrt(2/fan_in)

      Why this is necessary: with Xavier init (std=sqrt(1/fan_in)),
      a deep ReLU network's activations shrink by √(1/2) ≈ 0.71 per layer.
      After 30 layers: 0.71^30 ≈ 0.00002 → vanishing activations/gradients.

    Theory: docs/theory/04-initialization.md §4 (He initialization)
    """
    std = np.sqrt(2.0 / fan_in)
    return np.random.randn(fan_in, fan_out) * std
