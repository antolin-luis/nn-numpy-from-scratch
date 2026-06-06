"""
Activation Functions
====================
Activations introduce non-linearity. Without them, stacking N linear layers
is equivalent to a single linear layer:

    W₃(W₂(W₁x)) = (W₃W₂W₁)x = Wx

Non-linearities break this collapse, enabling universal function approximation.

Every activation class implements:
  forward(x)    → stores cache, returns output
  backward(grad) → returns gradient w.r.t. input (∂L/∂x)
  params        → {} (activations have no learnable parameters)
  grads         → {}
  training      → flag (most activations ignore it)

Theory: docs/theory/03-activations.md
"""

import numpy as np


class ReLU:
    """
    Rectified Linear Unit: f(x) = max(0, x)

    Forward:  out = max(0, x)
    Backward: ∂L/∂x = ∂L/∂out * 1{x > 0}

    The derivative is 1 where x > 0, and 0 elsewhere (undefined at x=0,
    but in practice we use 0 there — this never matters statistically).

    Why ReLU beats Sigmoid/Tanh for deep networks:
      - Gradient is exactly 1 for active neurons → no vanishing gradient
      - Computationally cheap (just a max)
      - Induces sparsity (negative neurons output 0)

    Downside — "dying ReLU":
      If a neuron's pre-activation is always negative (e.g., large negative bias),
      its gradient is always 0 → the neuron never updates → permanently dead.
      Mitigation: He initialization, careful learning rates, or use LeakyReLU
      (see the LeakyReLU class below).

    Theory: docs/theory/03-activations.md §2 (ReLU)
    """

    def __init__(self):
        self.training = True
        self.params = {}
        self.grads = {}
        self._cache = None

    def forward(self, x):
        self._cache = x
        return np.maximum(0.0, x)

    def backward(self, grad):
        return grad * (self._cache > 0)


class LeakyReLU:
    """
    Leaky Rectified Linear Unit: f(x) = x if x > 0 else α·x   (α small, e.g. 0.01)

    Forward:  out = max(α·x, x)
    Backward: ∂L/∂x = ∂L/∂out * (1 if x > 0 else α)

    ─── Why "leaky"? ─────────────────────────────────────────────────────────
    Plain ReLU has a gradient of exactly 0 for negative inputs, so a neuron
    that gets pushed into the negative region stops learning forever — the
    "dying ReLU" problem (see ReLU above). LeakyReLU lets a small gradient α
    "leak" through for x < 0, so a dead-looking neuron can still recover.

      ReLU'(x)      = 1 if x > 0 else 0      ← zero gradient kills the neuron
      LeakyReLU'(x) = 1 if x > 0 else α      ← tiny gradient keeps it alive

    The kink at x=0 is non-differentiable; as with ReLU we just use the x > 0
    branch there. α is a fixed hyperparameter (0.01 is the common default);
    making α learnable gives PReLU, which is beyond this library's scope.

    Theory: docs/theory/03-activations.md §3 (LeakyReLU)
    """

    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.training = True
        self.params = {}
        self.grads = {}
        self._cache = None

    def forward(self, x):
        self._cache = x
        return np.where(x > 0, x, self.alpha * x)

    def backward(self, grad):
        return grad * np.where(self._cache > 0, 1.0, self.alpha)


class Sigmoid:
    """
    Logistic function: f(x) = 1 / (1 + e^{-x})

    Forward:  s = 1 / (1 + e^{-x})
    Backward: ∂f/∂x = s * (1 - s)

    Gradient derivation:
      ds/dx = d/dx [ (1 + e^{-x})^{-1} ]
            = e^{-x} / (1 + e^{-x})²
            = [1/(1+e^{-x})] * [e^{-x}/(1+e^{-x})]
            = s * (1 - s)

    Saturation problem:
      When x >> 0: s → 1, s*(1-s) → 0  ← gradient vanishes
      When x << 0: s → 0, s*(1-s) → 0  ← gradient vanishes
      Only near x=0 does the gradient stay alive (~0.25 max).
      In a 10-layer network: 0.25^10 ≈ 1e-6 → dead gradients.

    Use case: output layer for binary classification (outputs probability).
    Avoid in hidden layers for deep networks; prefer ReLU.

    Numerical stability:
      e^{-x} for x >> 0 risks underflow (evaluates to 0, giving 1/1 = 1 ✓).
      e^{x} for x << 0 risks overflow. We handle this with the if/else below.

    Theory: docs/theory/03-activations.md §4 (Sigmoid)
    """

    def __init__(self):
        self.training = True
        self.params = {}
        self.grads = {}
        self._out = None

    def forward(self, x):
        # Stable sigmoid: avoid overflow in exp
        self._out = np.where(
            x >= 0,
            1.0 / (1.0 + np.exp(-x)),
            np.exp(x) / (1.0 + np.exp(x)),
        )
        return self._out

    def backward(self, grad):
        return grad * self._out * (1.0 - self._out)


class Tanh:
    """
    Hyperbolic tangent: f(x) = (e^x - e^{-x}) / (e^x + e^{-x})

    Forward:  out = tanh(x)   [NumPy implements this efficiently]
    Backward: ∂f/∂x = 1 - tanh²(x)

    Advantages over Sigmoid:
      - Zero-centered output ∈ (-1, 1)
        Sigmoid output ∈ (0, 1) means all gradients w.r.t. weights have the
        same sign → zig-zag updates when the gradient sign doesn't match.
        Tanh's zero-centered output avoids this.
      - Stronger gradient at x=0: tanh'(0) = 1 vs sigmoid'(0) = 0.25

    Still saturates for large |x| (just like sigmoid), so ReLU is preferred
    for very deep networks. Tanh is common in RNNs (hidden state gates).

    Theory: docs/theory/03-activations.md §5 (Tanh)
    """

    def __init__(self):
        self.training = True
        self.params = {}
        self.grads = {}
        self._out = None

    def forward(self, x):
        self._out = np.tanh(x)
        return self._out

    def backward(self, grad):
        return grad * (1.0 - self._out ** 2)


class Softmax:
    """
    Softmax: f(x)_i = e^{x_i} / Σ_j e^{x_j}

    Converts a vector of real numbers ("logits") into a probability distribution:
      - Each output ∈ (0, 1)
      - Outputs sum to 1
      - Larger logit → larger probability (but not linear)

    Numerically stable version:
      Subtract max(x) before taking exp. This doesn't change the output
      because the constant cancels in numerator and denominator:
        e^{x_i - c} / Σ e^{x_j - c}  =  e^{x_i} / Σ e^{x_j}
      But it prevents e^{x} overflow when x is large.

    NOTE: Do NOT pair this with CategoricalCrossEntropy — use the fused
    CategoricalCrossEntropy loss which handles both together and gives
    a much cleaner gradient (ŷ - y). Using Softmax standalone with
    CE loss requires computing the Jacobian which is slower and numerically
    less stable.

    Use this class only when you need probabilities for other purposes
    (e.g., inspection, custom losses).

    Theory: docs/theory/03-activations.md §6 (Softmax)
    """

    def __init__(self):
        self.training = True
        self.params = {}
        self.grads = {}
        self._out = None

    def forward(self, x):
        shifted = x - x.max(axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        self._out = exp_x / exp_x.sum(axis=1, keepdims=True)
        return self._out

    def backward(self, grad):
        # Full Jacobian: ∂f_i/∂x_j = f_i * (δ_ij - f_j)
        # For each sample: ∂L/∂x = J^T @ ∂L/∂f
        batch_size = self._out.shape[0]
        dx = np.zeros_like(grad)
        for i in range(batch_size):
            s = self._out[i].reshape(-1, 1)         # (C, 1)
            jacobian = np.diagflat(s) - s @ s.T     # (C, C)
            dx[i] = jacobian @ grad[i]
        return dx


class Linear:
    """
    Identity activation: f(x) = x

    Used as the output activation for regression problems — the network
    should output any real number, not a probability. No squashing.

    Theory: docs/theory/03-activations.md §7 (Linear)
    """

    def __init__(self):
        self.training = True
        self.params = {}
        self.grads = {}

    def forward(self, x):
        return x

    def backward(self, grad):
        return grad
