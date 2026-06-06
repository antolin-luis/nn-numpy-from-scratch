# Activation Functions

Activations are the element-wise non-linearities applied after each affine map.
They are the reason a network is more than linear regression (see
[`00-neuron-and-network.md`](00-neuron-and-network.md) §4). This chapter defines
each activation in the library, derives its gradient, sketches its shape, and
collects the cross-cutting issues — vanishing gradients, saturation, dying ReLU,
zero-centering, and numerical stability — that decide which one to reach for.

---

## 1. The cast, at a glance

<p align="center">
  <img src="../figures/plots/activations.svg" alt="ReLU, LeakyReLU, Sigmoid and Tanh plotted with their derivatives overlaid" width="900">
</p>

<details><summary>Text version</summary>

```
 ReLU            LeakyReLU         Sigmoid            Tanh
  │   /           │   /            1 ┤    _____      1 ┤    ____
  │  /            │  /               │   /             │   /
──┼─/──         ──┼─/──          0.5┤  /            0 ┼──/──────
  │/            ╱ │/                 │_/               │ /
  0           ╱   0                0 ┴───────       -1 ┴/

 max(0,x)     x>0: x            1/(1+e⁻ˣ)        (eˣ−e⁻ˣ)/(eˣ+e⁻ˣ)
              x<0: αx           range (0,1)       range (-1,1)
 range [0,∞)  range (-∞,∞)
```

</details>

| Activation | `f(x)` | `f'(x)` | Output range | Typical use |
|-----------|--------|---------|--------------|-------------|
| ReLU | `max(0, x)` | `1{x>0}` | `[0, ∞)` | default hidden layers |
| LeakyReLU | `x if x>0 else αx` | `1 if x>0 else α` | `(−∞, ∞)` | hidden layers, fixes dying ReLU |
| Sigmoid | `1/(1+e⁻ˣ)` | `s(1−s)` | `(0, 1)` | binary-classification output |
| Tanh | `tanh(x)` | `1 − tanh²(x)` | `(−1, 1)` | RNN gates, zero-centered hidden |
| Softmax | `eˣⁱ/Σeˣ ʲ` | Jacobian `ŷₖ(δₖᵢ−ŷᵢ)` | `(0,1)`, sums to 1 | multi-class output |
| Linear | `x` | `1` | `(−∞, ∞)` | regression output |

---

## 2. ReLU — the default

$$f(x)=\max(0,x)\qquad f'(x)=\begin{cases}1&x>0\\0&x\le0\end{cases}$$

The derivative is exactly `1` for active (positive) neurons and `0` for inactive
ones. (At `x = 0` the derivative is undefined; in practice we just use `0` there —
it never matters statistically.) Three reasons it dominates modern hidden layers:

- **No vanishing gradient for active units.** Gradient is *exactly* 1, so it
  passes backward undiminished (contrast sigmoid's ≤ 0.25, §4 and §7).
- **Cheap.** Just a comparison and a max — no exponentials.
- **Sparsity.** Negative pre-activations output 0, so a typical layer is ~half
  zeros, which is both efficient and a mild regularizer.

### Dying ReLU

The flip side of the zero branch: if a neuron's pre-activation is always negative
(e.g. a large negative bias, or a too-big learning-rate update), its gradient is
**always 0**, so it never updates again — it is permanently dead. Mitigations: He
initialization (next chapter), careful learning rates, or LeakyReLU.

> **In code:** `nn/activations.py` → `ReLU` (`forward`/`backward`).

---

## 3. LeakyReLU — keeping dead neurons alive

$$f(x)=\begin{cases}x&x>0\\\alpha x&x\le0\end{cases}\qquad f'(x)=\begin{cases}1&x>0\\\alpha&x\le0\end{cases}\quad(\alpha\approx0.01)$$

LeakyReLU lets a small gradient `α` "leak" through for negative inputs:

$$\text{ReLU}'(x)=\begin{cases}1&x>0\\0&\text{else}\end{cases}\qquad
\text{LeakyReLU}'(x)=\begin{cases}1&x>0\\\alpha&\text{else}\end{cases}$$

ReLU's zero branch *kills* a negative neuron (no gradient); LeakyReLU's `α` leaks
a tiny gradient that keeps it alive.

So a neuron pushed into the negative region can still recover, directly addressing
dying ReLU. `α` is a fixed hyperparameter (0.01 is standard); the kink at `x=0` is
handled with the `x>0` branch as before. Making `α` learnable yields **PReLU**
(beyond this library's scope).

> **In code:** `nn/activations.py` → `LeakyReLU` (`forward`/`backward`).

---

## 4. Sigmoid — squashing to a probability

$$f(x)=\frac{1}{1+e^{-x}}=s$$

Maps any real number into `(0, 1)`, so its output reads naturally as a
probability — its canonical use is the **output** of a binary classifier.

### Gradient derivation

$$\begin{aligned}
\frac{ds}{dx} &= \frac{d}{dx}(1+e^{-x})^{-1}\\
&= \frac{e^{-x}}{(1+e^{-x})^2}\\
&= \frac{1}{1+e^{-x}}\cdot\frac{e^{-x}}{1+e^{-x}}\\
&= s\,(1-s)
\end{aligned}$$

The derivative written purely in terms of the output `s` — which is why the
forward pass caches `s`, not `x`.

### Saturation = vanishing gradient

$$\begin{aligned}
x \gg 0:&\quad s\to1,\ \ s(1-s)\to0 &&\text{gradient dies}\\
x \ll 0:&\quad s\to0,\ \ s(1-s)\to0 &&\text{gradient dies}\\
x \approx 0:&\quad s\approx0.5,\ \ s(1-s)=0.25 &&\text{(the maximum possible)}
\end{aligned}$$

The gradient peaks at just **0.25** and collapses toward 0 in both tails. Chaining
this through a deep network multiplies these small factors: `0.25¹⁰ ≈ 10⁻⁶`. That
is the **vanishing gradient problem** — early layers receive almost no learning
signal. Hence sigmoid is avoided in deep hidden layers; ReLU is preferred.

### Numerical stability

`e⁻ˣ` overflows for very negative `x`. A stable implementation branches:
`1/(1+e⁻ˣ)` for `x ≥ 0` and `eˣ/(1+eˣ)` for `x < 0`, so the exponent is always of
a non-positive number and cannot overflow.

> **In code:** `nn/activations.py` → `Sigmoid` (stable `forward`, `backward` caches `s`).

---

## 5. Tanh — the zero-centered cousin

$$f(x)=\frac{e^{x}-e^{-x}}{e^{x}+e^{-x}}=\tanh(x)\qquad f'(x)=1-\tanh^2(x)$$

Tanh is a rescaled sigmoid (`tanh(x) = 2σ(2x) − 1`) with two advantages:

- **Zero-centered output** `∈ (−1, 1)`. Sigmoid's all-positive output `∈ (0, 1)`
  means the gradients on a neuron's weights all share a sign, forcing inefficient
  zig-zag update paths. Tanh's symmetric output avoids this.
- **Stronger central gradient:** `tanh'(0) = 1` vs `sigmoid'(0) = 0.25`.

It still **saturates** in the tails (gradient → 0 for large `|x|`), so for very
deep networks ReLU remains preferable. Tanh is common in RNN hidden-state gates,
where its bounded, zero-centered range is useful.

> **In code:** `nn/activations.py` → `Tanh` (`forward`/`backward`).

---

## 6. Softmax — a probability distribution over classes

$$f(x)_i=\frac{e^{x_i}}{\sum_j e^{x_j}}\qquad f(x)_i\in(0,1),\ \ \sum_i f(x)_i=1$$

Softmax generalizes sigmoid to `C` mutually exclusive classes: it turns a vector
of logits into a probability distribution. Larger logit → larger probability (but
non-linearly, because of the normalization).

### Numerical stability — subtract the max

`eˣ` overflows for large `x`. Subtracting the per-row maximum before exponentiating
changes nothing mathematically (the constant cancels top and bottom) but keeps the
exponentials bounded:

$$\frac{e^{x_i-c}}{\sum_j e^{x_j-c}}=\frac{e^{x_i}}{\sum_j e^{x_j}}\qquad c=\max(x)$$

This is the **log-sum-exp trick**.

### The Jacobian

Because every output depends on every input (through the shared denominator),
softmax has a full Jacobian rather than an element-wise derivative:

$$\frac{\partial f(x)_i}{\partial x_j}=f(x)_i\big(\delta_{ij}-f(x)_j\big)\qquad \delta_{ij}=\begin{cases}1&i=j\\0&\text{else}\end{cases}$$

This `C×C`-per-sample Jacobian is slow and fiddly to use standalone. The crucial
practical point: **do not** pair a standalone softmax with cross-entropy. Fusing
them collapses the Jacobian into the clean gradient `(ŷ − y)` — derived in
[`05-losses.md`](05-losses.md). Use the standalone softmax only when you need the
probabilities for their own sake (inspection, a custom loss).

> **In code:** `nn/activations.py` → `Softmax` (standalone, full Jacobian in
> `backward`); the fused path lives in `nn/loss.py` → `CategoricalCrossEntropy`.

---

## 7. Linear (identity) — for regression

$$f(x)=x\qquad f'(x)=1$$

No squashing. Used as the **output** activation for regression, where the network
must be able to emit any real number, not a bounded probability. With identity
output and MSE loss, the network can fit unbounded continuous targets. (Hidden
layers still need real non-linearities; identity everywhere would collapse the
network back to linear — §4 of the neuron chapter.)

> **In code:** `nn/activations.py` → `Linear` (`forward`/`backward` are pass-throughs).

---

## 8. Choosing an activation — summary

| Situation | Activation |
|-----------|------------|
| Hidden layers | ReLU (default); LeakyReLU if neurons are dying |
| Binary classification | Sigmoid on the single output |
| Multi-class output | Softmax (fused with cross-entropy) |
| Regression output | Linear (identity) |
| RNN gates | Tanh / Sigmoid |
| Avoid in deep hidden | Sigmoid / Tanh (they saturate → vanishing gradients) |

The recurring villain is **saturation**: any activation with flat tails (sigmoid,
tanh) multiplies small derivatives through depth and starves early layers of
gradient. ReLU's non-saturating positive branch is precisely the fix, at the cost
of the dying-ReLU failure mode that LeakyReLU patches.

---

## Key takeaways

- Activations are element-wise non-linearities; their derivatives are the `∂a/∂z`
  factor in backprop, so each is cached accordingly.
- **ReLU** (`max(0,x)`, gradient 0/1) is the default: cheap, sparse, no vanishing
  gradient for active units — but can "die"; **LeakyReLU** leaks `α` to revive it.
- **Sigmoid** (`s(1−s)`, max 0.25) and **Tanh** (`1−tanh²`) **saturate**, causing
  vanishing gradients in deep nets (`0.25¹⁰ ≈ 10⁻⁶`); tanh is zero-centered and so
  preferable to sigmoid when one of the two is needed.
- **Softmax** turns logits into a class distribution; stabilize with max-subtraction
  and fuse with cross-entropy rather than using its full Jacobian.
- **Linear/identity** is the regression output activation — no squashing.

## See also

- [`00-neuron-and-network.md`](00-neuron-and-network.md) — why non-linearity is
  required at all.
- [`04-initialization.md`](04-initialization.md) — He init is tuned to ReLU;
  Xavier to sigmoid/tanh.
- [`05-losses.md`](05-losses.md) — the softmax + cross-entropy fusion.
- **In code:** `nn/activations.py` (all six activations).
- [`../glossary.md`](../glossary.md) — activation, saturation, ReLU, softmax,
  vanishing gradients.
