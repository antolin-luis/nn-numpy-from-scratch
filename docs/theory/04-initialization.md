# Weight Initialization

Before training begins, every weight must be given a starting value. This choice
seems trivial but is not: bad initialization makes deep networks untrainable
before the first gradient step, by letting the signal explode or vanish as it
propagates through layers. This chapter derives the variance-preserving
initializers — Xavier/Glorot and He — from first principles.

---

## 1. Why initialization matters

Picture a deep network and ask what happens to the **magnitude** of the signal as
it passes through each layer. For a linear layer with `fan_in` inputs, the
pre-activation variance grows roughly as:

$$\text{std(signal) scales by}\ \approx\ \text{std}(W)\cdot\sqrt{n_{\text{in}}}\quad\text{per layer}$$

Now compound that over depth:

| Setup | per-layer factor | after 10 layers |
|-------|------------------|-----------------|
| `fan_in = 256, std(W) = 1` | ×16 | `16¹⁰` → **explodes** |
| `fan_in = 256, std(W) = 0.01` | ×0.16 | `0.16¹⁰` → **vanishes** |

<p align="center">
  <img src="../figures/plots/variance-vs-depth.svg" alt="Activation magnitude versus depth: too-large weights explode, well-scaled weights stay constant, too-small weights vanish" width="640">
</p>

<details><summary>Text version</summary>

```
 activation magnitude vs depth

 bad (too large)        good (preserved)       bad (too small)
   │        ╱             │ ─────────            │╲
   │      ╱               │                      │ ╲___
   │    ╱                 │                      │     ╲____
   └──────────  depth     └──────────  depth     └──────────  depth
   explodes → NaN         constant variance      vanishes → no learning
```

</details>

If activations explode, the loss becomes `NaN`. If they vanish, gradients vanish
too (the backward pass multiplies by the same weights), and early layers never
learn. **The goal of a good initializer is to keep the variance of activations
roughly constant from layer to layer.** Biases are initialized to zero — they add
no variance and any constant offset is quickly learned.

---

## 2. Variance through a linear layer

Take one pre-activation `z = Σₖ₌₁ⁿ Wₖ xₖ` (drop the bias, set to 0). Assume the
`Wₖ` and `xₖ` are independent, zero-mean, and identically distributed. The
variance of a sum of `n` independent zero-mean products is:

$$\mathrm{Var}[z]=\sum_k \mathrm{Var}[W_k x_k]=n\cdot\mathrm{Var}[W]\cdot\mathrm{Var}[x]$$

with `n = fan_in`. To keep the signal stable layer-to-layer we want
`Var[z] = Var[x]`, which forces:

$$n\cdot\mathrm{Var}[W]=1\quad\Longrightarrow\quad \mathrm{Var}[W]=\frac{1}{n_{\text{in}}}$$

That single equation is the seed of every initializer below; they differ only in
how they balance the forward and backward passes and whether they correct for an
activation that discards signal.

---

## 3. Xavier / Glorot initialization (for Sigmoid / Tanh)

Glorot & Bengio (2010) noticed you cannot satisfy both passes at once:

$$\begin{aligned}
\text{Forward } (\mathrm{Var}[z]=\mathrm{Var}[x]):&\quad \mathrm{Var}[W]=1/n_{\text{in}}\\
\text{Backward } (\mathrm{Var}[\nabla_x]=\mathrm{Var}[\nabla_z]):&\quad \mathrm{Var}[W]=1/n_{\text{out}}
\end{aligned}$$

The two demands conflict whenever `fan_in ≠ fan_out`. Glorot's compromise is the
harmonic-style average of the two:

$$\mathrm{Var}[W]=\frac{2}{n_{\text{in}}+n_{\text{out}}}$$

### Uniform variant

For a uniform distribution `U[−a, a]`, the variance is `a²/3`. Setting it equal to
the target:

$$\frac{a^2}{3}=\frac{2}{n_{\text{in}}+n_{\text{out}}}\quad\Longrightarrow\quad a=\sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}}$$

so weights are drawn from `U[−√(6/(fan_in+fan_out)), +√(6/(fan_in+fan_out))]`.

### Normal variant

A Gaussian directly matching the target variance:

$$\text{std}=\sqrt{\frac{2}{n_{\text{in}}+n_{\text{out}}}}$$

Xavier is tuned for activations that are roughly **linear and symmetric near the
origin** — sigmoid and tanh, which behave like the identity for small inputs.

> **In code:** `nn/initializers.py` → `xavier_uniform` and `xavier_normal`.

---

## 4. He initialization (for ReLU)

ReLU breaks Xavier's symmetry assumption: it zeros out the entire negative half of
its inputs. On average, **half** the units in a layer output 0, which halves the
variance that survives to the next layer:

$$\text{effective variance after ReLU}\approx \tfrac{1}{2}\cdot(\text{variance before})$$

To compensate, double the weight variance:

$$\mathrm{Var}[W]=\frac{2}{n_{\text{in}}}\quad\Longrightarrow\quad \text{std}=\sqrt{\frac{2}{n_{\text{in}}}}$$

This is He et al. (2015) initialization. Why it is *necessary* and not merely
nicer than Xavier for ReLU nets:

With Xavier (`std = √(1/fan_in)`) feeding ReLU, each layer shrinks the activation
by `√(1/2) ≈ 0.71`, so after 30 layers:

$$0.71^{30}\approx 0.00002\quad\Rightarrow\quad\text{vanishing activations \& gradients}$$

The factor-of-2 in He init is exactly what cancels the factor-of-½ that ReLU
removes, restoring constant variance through depth.

> **In code:** `nn/initializers.py` → `he_normal`.

---

## 5. Which initializer for which activation

| Activation in the layer | Initializer |
|-------------------------|-------------|
| ReLU / LeakyReLU | **He** — `std = √(2/fan_in)` |
| Sigmoid / Tanh | **Xavier** — `Var = 2/(fan_in+fan_out)` |
| Linear (regression head) | **Xavier** — linear ≈ symmetric |

The rule of thumb: **match the initializer to the activation that follows the
layer.** He compensates for ReLU's discarded half; Xavier balances forward and
backward variance for symmetric activations. Modern frameworks default to He for
ReLU networks for exactly the depth-survival reason in §4.

### What about plain random init?

Drawing `W ~ N(0, σ²)` with a fixed small `σ` (e.g. 0.01) works for *shallow*
networks but, as the explode/vanish table in §1 shows, fails as depth grows
because it ignores `fan_in`. The variance-aware initializers above are the fix.

> **In code:** `nn/initializers.py` → `random_normal` (the naive baseline);
> `nn/layers.py` → `Dense(initializer=...)` picks `'he'` vs `'xavier'`.

---

## Key takeaways

- Initialization must keep activation variance roughly constant across depth;
  otherwise the signal explodes (→ NaN) or vanishes (→ no learning) before the
  first useful gradient step.
- For a linear layer, `Var[z] = fan_in · Var[W] · Var[x]`, giving the baseline
  `Var[W] = 1/fan_in`.
- **Xavier/Glorot** balances forward and backward passes with
  `Var[W] = 2/(fan_in+fan_out)` (uniform limit `√(6/(fan_in+fan_out))`); use for
  sigmoid/tanh.
- **He** uses `Var[W] = 2/fan_in` (`std = √(2/fan_in)`) to undo ReLU zeroing half
  its units; use for ReLU/LeakyReLU.
- Biases start at zero; match the initializer to the layer's activation.

## See also

- [`03-activations.md`](03-activations.md) — why ReLU discards half the signal and
  sigmoid/tanh are symmetric.
- [`01-forward-pass.md`](01-forward-pass.md) — the signal whose variance we are
  preserving.
- [`06-layers.md`](06-layers.md) — BatchNorm is an alternative route to stable
  activations that is less sensitive to initialization.
- **In code:** `nn/initializers.py` (all initializers), `nn/layers.py` (`Dense`).
- [`../glossary.md`](../glossary.md) — fan-in/fan-out, He init, Xavier init,
  vanishing/exploding gradients.
