# Composite Layers: Dropout and Batch Normalization

Beyond the plain affine map (the Dense layer, covered in
[`00-neuron-and-network.md`](00-neuron-and-network.md) and
[`02-backpropagation.md`](02-backpropagation.md)), two special-purpose layers
appear throughout the material: **Dropout**, which regularizes by randomly
silencing neurons, and **Batch Normalization**, which stabilizes training by
normalizing activations. Both behave differently in training vs inference, and
BatchNorm has the trickiest backward pass in the library. This chapter derives
both.

---

## 1. Dropout

Dropout (Srivastava et al., 2014) randomly sets a fraction of activations to zero
on each training step. With keep-probability `p` (so drop-probability `1−p`):

```
 Training:
   mask  ~ Bernoulli(p)        (1 with prob p, 0 with prob 1−p, per unit)
   out   = (x · mask) / p      ← note the /p  ("inverted dropout")

 Inference:
   out   = x                   (no dropping, no scaling)
```

<p align="center">
  <img src="../figures/diagrams/dropout-mask.svg" alt="On each training step dropout silences a different random subset of units; survivors are scaled by 1/p" width="640">
</p>

<details><summary>Text version</summary>

```
       training step                    next training step
   x₁ ─●─               x₁ ─●─
   x₂ ─✕─ (dropped)     x₂ ─●─
   x₃ ─●─               x₃ ─✕─ (dropped)
   x₄ ─●─               x₄ ─●─
   a different random subset is silenced every forward pass
```

</details>

### Why "inverted" dropout — the expectation algebra

We want the expected output to be the same whether or not dropout is active, so
that inference (which never drops) sees the same scale training did. Without any
scaling:

$$\mathbb{E}[\text{out}_i]=p\cdot x_i+(1-p)\cdot 0=p\,x_i\ \neq\ x_i\quad(\text{scale mismatch})$$

At inference there is no dropout, so `out_i = x_i` — a factor-`p` mismatch. The fix
is to divide by `p` **during training** ("inverted" because the correction lives on
the training side):

$$\mathbb{E}[\text{out}_i]=p\cdot\frac{x_i}{p}+(1-p)\cdot 0=x_i\quad\checkmark\ \text{matches inference}$$

So inference needs no change at all — just pass `x` through. This is why inverted
dropout is the standard formulation.

### Why dropout helps — breaking co-adaptation

Dropout prevents **co-adaptation**: a neuron cannot rely on a specific other
neuron always being present, because any neuron may vanish on any step. Each unit
is therefore pushed to learn a feature that is useful on its own, yielding more
robust, redundant representations. Another view: dropout trains an **ensemble of
2ⁿ "thinned" sub-networks** that share weights, and inference (using all units,
scaled) approximates averaging that ensemble.

### Backward pass

The mask `M` (already scaled by `1/p`) is applied element-wise in the forward
pass, so the gradient simply flows back through the *same* mask:

$$\frac{\partial L}{\partial x}=\frac{\partial L}{\partial \text{out}}\cdot M$$

Dropped units (mask 0) get zero gradient; survivors pass their gradient scaled by
`1/p`. At inference, dropout is a pass-through in both directions. Dropout has no
learnable parameters.

> **In code:** `nn/layers.py` → `Dropout` (inverted mask in `forward`, same mask in
> `backward`).

---

## 2. Batch Normalization

Batch Normalization (Ioffe & Szegedy, 2015) normalizes each feature across the
batch to roughly zero-mean/unit-variance, then re-scales with two **learnable**
parameters per feature, `γ` (scale) and `β` (shift). It dramatically stabilizes
and speeds up training.

### Forward pass — training mode

Per feature, over the `N` samples in the batch:

$$\begin{aligned}
\mu &= \frac{1}{N}\sum_i x_i &&\text{batch mean }(D,)\\
\sigma^2 &= \frac{1}{N}\sum_i (x_i-\mu)^2 &&\text{batch variance }(D,)\\
\hat{x} &= \frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}} &&\text{normalize }\sim N(0,1)\\
y &= \gamma\,\hat{x}+\beta &&\text{learnable rescale}
\end{aligned}$$

<p align="center">
  <img src="../figures/diagrams/batchnorm-distribution.svg" alt="A feature's distribution before BatchNorm, after normalizing to zero mean and unit variance, and after the learnable rescale" width="760">
</p>

<details><summary>Text version</summary>

```
 a feature's distribution across the batch

 before BN:  ░░░░▓▓██▓░░          (arbitrary mean & spread, drifts each step)
                    │ normalize (− μ, ÷ σ)
 after norm: ░░▓▓████▓▓░░         (centered at 0, unit spread)
                    │ rescale (· γ, + β)
 after BN:   learnable mean/spread the network can choose
```

</details>

The `ε` in the denominator guards against division by zero when a feature is
constant across the batch.

### Why re-add `γ` and `β`?

Forcing every hidden layer to be exactly `N(0,1)` would throw away
representational power — sometimes the best activation distribution for a layer is
*not* unit-normal. `γ` and `β` let the network **undo** the normalization if that
is optimal (it could even recover the identity by learning `γ=σ`, `β=μ`), so
normalization can only help, never constrain.

### What problem does it solve?

The original motivation is **internal covariate shift**: as earlier layers update,
the distribution of inputs to later layers keeps shifting, forcing them to chase a
moving target. Normalizing each layer's inputs holds that distribution steady.
(Later work argued the deeper benefit is a smoother loss landscape; regardless of
the exact mechanism, the empirical effect — faster, more stable training, and some
regularization from batch noise — is robust.)

### Forward pass — inference mode

At inference you may have a single example, with no meaningful "batch statistics."
So BatchNorm accumulates **running statistics** during training via an exponential
moving average (EMA), and uses them at test time:

```
 Training, each step (EMA update):
   running_mean = momentum · running_mean + (1 − momentum) · μ_batch
   running_var  = momentum · running_var  + (1 − momentum) · σ²_batch
   (typical momentum 0.9–0.99)

 Inference:
   x̂ = (x − running_mean) / √(running_var + ε)
   y = γ · x̂ + β
```

This train/inference split is exactly why a network must be told which mode it is
in (the `training` flag).

### Backward pass — the 3-term formula

This is the hardest derivative in the library. Given `grad = ∂L/∂y` (shape `N×D`),
we need `∂L/∂γ`, `∂L/∂β`, and `∂L/∂x`.

The two parameter gradients are straightforward sums over the batch (since
`y = γx̂ + β`):

$$\frac{\partial L}{\partial \gamma}=\sum_i \text{grad}_i\cdot\hat{x}_i,
\qquad
\frac{\partial L}{\partial \beta}=\sum_i \text{grad}_i$$

The input gradient is harder because **`x` influences `y` through three paths**:
directly through `x̂`, *and* through the `μ` and `σ²` that themselves depend on
every `x` in the batch:

<p align="center">
  <img src="../figures/diagrams/batchnorm-grad-paths.svg" alt="x influences the output through three paths: directly, via the batch mean, and via the batch variance" width="640">
</p>

<details><summary>Text version</summary>

```
            ┌──────────────▶ x̂ ──▶ y       (a) direct
   x ───────┼──▶ μ ─────────▶ x̂ ──▶ y       (b) via the batch mean
            └──▶ σ² ────────▶ x̂ ──▶ y       (c) via the batch variance
```

</details>

Let `dx̂ = grad · γ`. Collecting all three paths (full derivation in the original
paper's appendix) yields the compact 3-term formula:

$$\frac{\partial L}{\partial x}=\frac{1}{N}\cdot\frac{1}{\sigma}\Big[\,N\,d\hat{x}\;-\;\textstyle\sum(d\hat{x})\;-\;\hat{x}\sum(d\hat{x}\cdot\hat{x})\,\Big]$$

with `σ = √(σ² + ε)`. Each bracket term is one path:

- `N·dx̂` → direct gradient through `x̂` (path a)
- `−Σ(dx̂)` → correction because `μ` depends on `x` (path b)
- `−x̂·Σ(dx̂·x̂)` → correction because `σ²` depends on `x` (path c)

The two correction terms are what make BatchNorm's gradient couple all samples in
a batch together — a sample's gradient depends on its batch-mates. This is also
why BatchNorm behaves differently with very small batches (the statistics get
noisy).

> **In code:** `nn/layers.py` → `BatchNorm1d` (EMA stats in `forward`, the 3-term
> `backward`).

---

## 3. Dropout vs BatchNorm at a glance

| | Dropout | BatchNorm |
|---|---------|-----------|
| purpose | regularize | stabilize / speed up |
| learnable | none | γ, β (per feature) |
| train ≠ infer | drop + scale vs pass | batch stats vs running stats |
| batch coupling | none (per-unit mask) | yes (shared μ, σ² over batch) |
| main effect | breaks co-adaptation | steadies activation distribution |

Both rely on the `training` flag, and both are why "training mode" and "evaluation
mode" forward passes differ (see [`10-training-pipeline.md`](10-training-pipeline.md)).

---

## Key takeaways

- **Dropout** randomly zeros units in training and scales survivors by `1/p`
  (inverted dropout) so inference needs no change; it breaks co-adaptation and
  approximates a `2ⁿ`-network ensemble. Backward = gradient through the same mask.
- **BatchNorm** normalizes each feature over the batch, then rescales with
  learnable `γ, β`; the rescale preserves representational power.
- BatchNorm uses **batch statistics in training** and **EMA running statistics at
  inference**, so it must know which mode it is in.
- BatchNorm's input gradient is the **3-term formula**
  `(1/Nσ)[N·dx̂ − Σdx̂ − x̂·Σ(dx̂·x̂)]`, with the three terms accounting for the
  direct, mean, and variance paths — which couples samples within a batch.

## See also

- [`02-backpropagation.md`](02-backpropagation.md) — the parameter-grad/input-grad
  split these layers follow.
- [`04-initialization.md`](04-initialization.md) — BatchNorm reduces sensitivity to
  weight initialization.
- [`09-regularization.md`](09-regularization.md) — dropout (and BatchNorm's batch
  noise) as regularizers.
- [`10-training-pipeline.md`](10-training-pipeline.md) — why train vs eval mode
  matters.
- **In code:** `nn/layers.py` (`Dropout`, `BatchNorm1d`); `examples/03_regression.py`
  compares with/without BatchNorm.
- [`../glossary.md`](../glossary.md) — dropout, batch normalization, EMA.
