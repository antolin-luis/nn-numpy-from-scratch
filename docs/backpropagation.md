# Backpropagation, end to end

The whole library rests on one idea: **reverse-mode automatic differentiation**,
better known as backpropagation. Every layer, activation, loss, and optimizer is
just a piece of machinery built around it. This document ties together the
derivations that are scattered (correctly, in context) across the source files
into one continuous story.

If you have only read `examples/01_single_neuron.py`, you have already seen
backprop by hand for a network of one neuron. Everything below is that same idea
applied at scale.

---

## 1. A network is a function composition

A neural network is nothing more than a chain of functions applied one after
another:

<p align="center">
  <img src="figures/diagrams/computational-graph.svg" alt="A network as a chain of functions ending in the loss" width="700">
</p>

<details><summary>Text version</summary>

```
x ──f₁──▶ a₁ ──f₂──▶ a₂ ──▶ ... ──fₙ──▶ ŷ ──L──▶ loss
```

</details>

In this library each `fᵢ` is a layer or activation (`Dense`, `ReLU`, …) and `L`
is a loss (`MSE`, `CategoricalCrossEntropy`, …). `Sequential` is the object that
holds the list `[f₁, f₂, …, fₙ]` and runs them in order — see `nn/model.py`.

Training means: find the parameters (the `W`, `b`, `gamma`, `beta` living inside
the layers) that make `loss` small. To do that with gradient descent we need
`∂loss/∂θ` for **every** parameter `θ`. Backprop computes all of them in a single
backward sweep.

---

## 2. The chain rule is the whole trick

For a composition `L = L(fₙ(…f₁(x)…))`, the chain rule gives:

$$\frac{\partial L}{\partial x}=\frac{\partial L}{\partial f_n}\cdot\frac{\partial f_n}{\partial f_{n-1}}\cdots\frac{\partial f_1}{\partial x}\qquad(\textit{read right to left})$$

Read it right to left. The gradient at the very end (`∂L/∂ŷ`, produced by the
loss) is multiplied by each layer's *local* derivative as we walk back toward the
input. That is the single multiplication you saw spelled out in `examples/01`:

<p align="center">
  <img src="figures/diagrams/chain-rule-factors.svg" alt="A weight's gradient is a product of local derivatives owned by the loss, the activation, and the layer" width="640">
</p>

<details><summary>Text version</summary>

```
∂L/∂w = (∂L/∂a) · (∂a/∂z) · (∂z/∂w)
        └ loss ┘   └ act ┘   └ layer ┘
```

</details>

Each factor is owned by a different component. None of them needs to know about
the others — each only needs to know its own local derivative. That locality is
exactly what makes the code modular.

---

## 3. Why the backward pass runs in reverse

Look at `Sequential` in `nn/model.py`:

```python
def forward(self, x):
    for layer in self.layers:          # left → right
        x = layer.forward(x)
    return x

def backward(self, grad):
    for layer in reversed(self.layers): # right → left
        grad = layer.backward(grad)
    return grad
```

The forward pass flows data left to right. The backward pass flows the gradient
right to left, and `grad` is exactly the running product of chain-rule factors.
Each call to `layer.backward(grad)`:

1. receives `∂L/∂(this layer's output)` (the incoming `grad`),
2. uses it to compute `∂L/∂(this layer's parameters)` and stores them in
   `self.grads`,
3. returns `∂L/∂(this layer's input)`, which is the incoming `grad` for the layer
   *before* it.

This is why every layer in `nn/layers.py` and every activation in
`nn/activations.py` follows the same two-method contract: `forward` stores
whatever it will need (the "cache"), and `backward` consumes that cache plus the
incoming gradient.

---

## 4. The local derivative of a `Dense` layer

`Dense` computes `Z = X @ W + b`. Given `dZ = ∂L/∂Z` from above, its three local
derivatives are (full derivation in the `Dense` docstring in `nn/layers.py`):

$$\frac{\partial L}{\partial W}=X^{\top} dZ
\qquad
\frac{\partial L}{\partial b}=\textstyle\sum_{\text{rows}} dZ
\qquad
\frac{\partial L}{\partial X}=dZ\,W^{\top}$$

- `∂L/∂W` → stored in `self.grads['W']`, consumed by the optimizer
- `∂L/∂b` → stored in `self.grads['b']`
- `∂L/∂X` → returned, becomes `dZ` for the previous layer

The first two are gradients with respect to *parameters* (the optimizer will
consume them). The third is the gradient with respect to the *input* (it keeps
the chain going). Every parametric layer does exactly this split — compare with
`BatchNorm1d.backward`, whose famous 3-term formula is the same idea applied to a
trickier function.

---

## 5. Where the chain starts: the loss

The backward sweep needs a seed value, `∂L/∂ŷ`. That is what `loss.backward()`
returns (see `nn/loss.py`). Two cases worth knowing:

- **MSE**: `∂L/∂ŷ = 2(ŷ − y)/M`.
- **Softmax + Cross-Entropy (fused)**: `∂L/∂z = (ŷ − y)/N`. The softmax Jacobian
  and the cross-entropy derivative cancel into this remarkably clean form — the
  full cancellation is derived in the `CategoricalCrossEntropy` docstring. This
  is why we feed *raw logits* to the loss rather than pairing a standalone
  `Softmax` activation with it.

The single most reliable way to know any of these derivatives is correct is to
compare it against a **numerical gradient** (centered finite differences). That
is what `examples/01` does by hand and what the `tests/` suite does for every
component automatically — see `tests/grad_check.py`.

---

## 6. From gradients to learning: the optimizer

After `model.backward(grad)` runs, every layer's `self.grads` is populated. The
optimizer (in `nn/optimizers.py`) then iterates over `model.parameters()` and
nudges each parameter downhill:

$$\theta \leftarrow \theta - \text{lr}\cdot\big(\text{something built from } \partial L/\partial\theta\big)$$

`SGD` uses the raw gradient; `SGDMomentum`, `RMSProp`, and `Adam` build smarter
update directions from the *history* of gradients. None of them care where the
gradients came from — they only read `layer.grads`. That clean separation
(layers produce gradients, optimizers consume them) is the same separation the
chain rule gave us in step 2.

---

## 7. The full training step in one place

```python
model.train()                       # Dropout/BatchNorm in training mode
logits = model.forward(x_batch)      # § forward, left → right
loss   = criterion.forward(logits, y_batch)
grad   = criterion.backward()        # § seed: ∂L/∂ŷ
model.backward(grad)                 # § chain rule, right → left, fills .grads
optimizer.step()                     # § θ ← θ − lr · f(∂L/∂θ)
```

Six lines. Everything else in this repository is an explanation of one of them.

---

### See also

- `examples/01_single_neuron.py` — the same loop, fully unrolled by hand.
- `nn/layers.py` — `Dense` and `BatchNorm1d` backward derivations.
- `nn/loss.py` — the fused Softmax + Cross-Entropy gradient.
- `nn/optimizers.py` — how Adam turns gradients into updates.
- `tests/grad_check.py` — verifying any backward pass numerically.
- [`theory/02-backpropagation.md`](theory/02-backpropagation.md) — the same story as
  pure math (chain rule, reverse mode, the Dense derivation).
- [`theory/05-losses.md`](theory/05-losses.md) — where the gradient is seeded;
  [`theory/07-optimization.md`](theory/07-optimization.md) — how it becomes an update.
- [`glossary.md`](glossary.md) — definitions of the terms used above.
