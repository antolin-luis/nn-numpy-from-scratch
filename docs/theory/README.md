# Theory

A self-contained, code-free tour of the mathematics and concepts behind this
library. Where the source-file docstrings explain the theory *in context of the
code*, these files explain the theory *on its own* — formulas, derivations,
figures, and definitions you can read without opening a `.py` file. (Each figure
keeps its original text/ASCII rendering in a collapsible block beneath it.)

Everything is framework-agnostic; NumPy is mentioned only where a numerical trick
(log-sum-exp, stable sigmoid) matters.

---

## The files

| # | File | Covers | In code |
|---|------|--------|---------|
| 00 | [`00-neuron-and-network.md`](00-neuron-and-network.md) | The neuron `z=wᵀx+b`, perceptron, layers, networks as function composition, why non-linearity is required, Universal Approximation | `nn/layers.py`, `nn/model.py` |
| 01 | [`01-forward-pass.md`](01-forward-pass.md) | Affine + activation maps, `(batch, features)` shapes, pre-activation `z` vs activation `a`, the computational graph and caching | `nn/layers.py`, `nn/model.py` |
| 02 | [`02-backpropagation.md`](02-backpropagation.md) | The chain rule, reverse-mode autodiff, the Dense layer's `dW/db/dX` derivation, the parameter-grad/input-grad split | `nn/model.py`, `nn/layers.py`, `tests/grad_check.py` |
| 03 | [`03-activations.md`](03-activations.md) | ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, Linear; vanishing gradients, saturation, dying ReLU, numerical stability | `nn/activations.py` |
| 04 | [`04-initialization.md`](04-initialization.md) | Variance propagation, Xavier/Glorot and He derivations, why init makes deep nets trainable | `nn/initializers.py` |
| 05 | [`05-losses.md`](05-losses.md) | Maximum-likelihood framing, MSE, Binary & Categorical Cross-Entropy, the fused softmax+CE gradient, one-hot encoding | `nn/loss.py` |
| 06 | [`06-layers.md`](06-layers.md) | Dropout (inverted, co-adaptation) and BatchNorm (normalize+rescale, EMA stats, the 3-term backward) | `nn/layers.py` |
| 07 | [`07-optimization.md`](07-optimization.md) | Gradient descent, mini-batching, SGD, Momentum, RMSProp, Adam and its bias-correction proof | `nn/optimizers.py` |
| 08 | [`08-lr-scheduling.md`](08-lr-scheduling.md) | Why decay the learning rate; StepLR and ExponentialLR | `nn/schedulers.py` |
| 09 | [`09-regularization.md`](09-regularization.md) | Overfitting, the bias–variance tradeoff, L2 weight decay, dropout/BatchNorm/early-stopping | `nn/layers.py` |
| 10 | [`10-training-pipeline.md`](10-training-pipeline.md) | The training loop, classification vs regression, preprocessing, train/eval mode, gradient checking, the XOR/sine/MNIST case studies | `examples/`, `nn/model.py` |

---

## Suggested reading order

The files are numbered to be read front to back, mirroring the learning path in
the top-level `README.md`:

<p align="center">
  <img src="../figures/diagrams/reading-order.svg" alt="Reading order: 00-01-02 foundations, then 03-04-05 building blocks, then 06-07-08-09 machinery, then 10 the full training pipeline" width="720">
</p>

<details><summary>Text version</summary>

```
 00 ─▶ 01 ─▶ 02      foundations: neuron → forward pass → backprop
        │
        ▼
 03 ─▶ 04 ─▶ 05      the building blocks: activations, init, losses
        │
        ▼
 06 ─▶ 07 ─▶ 08 ─▶ 09   the machinery: layers, optimizers, schedules, regularization
        │
        ▼
 10                 putting it all together: the full training pipeline
```

</details>

If you only read three, read **00** (why networks work), **02** (how they learn),
and **10** (how a real run is organized).

---

## Companion documents

- [`../backpropagation.md`](../backpropagation.md) — the same backprop story, but
  anchored to the library's actual `Sequential`, loss, and optimizer code. Read it
  alongside [`02-backpropagation.md`](02-backpropagation.md).
- [`../glossary.md`](../glossary.md) — one-line definitions of every term used here
  (logit, fan-in, saturation, EMA, …).

For the code that implements all of this, see the `nn/` package and the runnable
`examples/` (the top-level `README.md` is the guided walkthrough).
