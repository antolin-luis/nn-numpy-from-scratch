# Optimization: From Gradient Descent to Adam

Backpropagation produces the gradients; the **optimizer** decides how to turn them
into parameter updates. This chapter builds up from plain gradient descent through
the four optimizers in the library — SGD, Momentum, RMSProp, Adam — deriving the
key results (the momentum effective-window, RMSProp's normalization, Adam's
bias-correction proof) along the way.

---

## 1. Gradient descent geometry

The loss `L(θ)` is a surface over parameter space. The gradient `∂L/∂θ` points
uphill (steepest increase), so we step the opposite way to go down:

$$\theta \leftarrow \theta - \text{lr}\cdot\frac{\partial L}{\partial \theta}$$

<p align="center">
  <img src="../figures/plots/gradient-descent.svg" alt="Gradient descent stepping downhill along a loss surface toward the minimum; too-big a learning rate overshoots, too-small crawls" width="560">
</p>

<details><summary>Text version</summary>

```
 L
  │ ╲                    ●  start
  │  ╲                  ╱
  │   ╲___           ╱      each step moves downhill by lr · gradient
  │       ‾●──●──●─╱        too-big lr overshoots; too-small crawls
  └──────────────────── θ
            minimum
```

</details>

The **learning rate `lr`** is the single most important hyperparameter: too large
and updates overshoot or diverge; too small and training crawls. The optimizers
below all start from this rule and differ in *what they substitute for the raw
gradient*.

---

## 2. Batch, stochastic, and mini-batch

How much data do we use to estimate `∂L/∂θ` for one update?

| Variant | Data per step | Trade-off |
|---------|---------------|-----------|
| Batch GD | full dataset | exact gradient, but slow & memory-heavy |
| Stochastic GD | one sample | very noisy, but cheap |
| Mini-batch GD | a small batch | the practical middle ground (e.g. 32–256) |

"Stochastic" means we estimate the gradient from a random mini-batch rather than
the whole dataset. This is not just a cost saving — the **noise is useful**:

- each step is cheap, `O(batch)` not `O(dataset)`;
- the noise helps the trajectory escape flat regions and shallow local minima;
- it enables training on datasets too large to fit in memory.

All four optimizers below are used in this mini-batch regime.

---

## 3. SGD — the baseline

$$\theta \leftarrow \theta - \text{lr}\cdot\frac{\partial L}{\partial \theta}$$

The literal rule from §1, applied per mini-batch. Simple and memory-free, but it
has real weaknesses:

- a **single global learning rate** for all parameters;
- very sensitive to the `lr` choice;
- **slow in ill-conditioned valleys** — loss landscapes shaped like long narrow
  ravines, where the gradient mostly points across the valley (oscillating) rather
  than along it (progress).

The next three optimizers each fix one of these.

> **In code:** `nn/optimizers.py` → `SGD`.

---

## 4. Momentum — accumulate a velocity

SGD-with-Momentum keeps an exponentially weighted moving average of past gradients
(a "velocity") and steps along that instead of the raw gradient:

$$\begin{aligned}
v_t &= \beta\, v_{t-1} + \frac{\partial L}{\partial \theta} &&(\beta\approx0.9;\ \text{no }(1-\beta)\text{ factor})\\
\theta &\leftarrow \theta - \text{lr}\cdot v_t
\end{aligned}$$

### Intuition: a ball with friction

<p align="center">
  <img src="../figures/plots/sgd-vs-momentum.svg" alt="In an elongated valley SGD zig-zags across the narrow axis and crawls along the long one, while Momentum builds velocity along the valley and reaches the minimum" width="700">
</p>

<details><summary>Text version</summary>

```
 elongated-valley contours (top view)

      ╭───────────────────╮
      │  ↘ ↗ ↘ ↗ ↘ ↗      │   SGD: zig-zags across the narrow axis,
      │ →→→→→→→→→→→→→→ ●   │        crawls along the long axis
      ╰───────────────────╯
   Momentum: the across-axis oscillations cancel (opposing gradients average
   out) while the along-axis steps reinforce → the "ball" accelerates toward ●
```

</details>

In directions where gradients **consistently agree**, the velocity builds up and
the step grows. In directions where gradients **oscillate**, successive
contributions cancel, damping the wobble.

### The effective-window result

After `k` consistent steps of magnitude `g`, the velocity is a geometric series
that approaches:

$$v_\infty \approx g\,(1+\beta+\beta^2+\cdots)=\frac{g}{1-\beta}$$

So with `β = 0.9` the effective step is up to `1/(1−0.9) = 10×` a single gradient —
equivalently, momentum averages over roughly the last `1/(1−β) = 10` gradients.
That averaging window is the whole benefit.

> **In code:** `nn/optimizers.py` → `SGDMomentum` (velocity buffers `self.v`).

---

## 5. RMSProp — per-parameter scaling

RMSProp (Hinton, 2012) attacks the *single global learning rate* weakness. It
keeps a running average of **squared** gradients and divides each update by its
square root:

$$\begin{aligned}
s_t &= \beta\, s_{t-1} + (1-\beta)\Big(\frac{\partial L}{\partial \theta}\Big)^2\\
\theta &\leftarrow \theta - \text{lr}\cdot\frac{\partial L/\partial \theta}{\sqrt{s_t}+\varepsilon}
\end{aligned}$$

`s` estimates `E[g²]` — the recent magnitude of each parameter's gradient. Dividing
by `√s` **normalizes** the step so every parameter moves at a comparable rate:

- consistently **large** gradients → large `√s` → **small** effective lr
- consistently **small** gradients → small `√s` → **large** effective lr

This per-parameter adaptivity is especially valuable when different parameters have
wildly different gradient scales (e.g. recurrent networks).

### Why the `(1 − β)` factor

It makes `s` a *proper* exponential moving average whose weights sum to 1, so in
steady state `s → E[g²]` rather than growing without bound. (Momentum in §4 omits
this factor by convention because its scale is absorbed into `lr`; for RMSProp the
factor matters because `s` sits under a square root in the denominator.)

> **In code:** `nn/optimizers.py` → `RMSProp` (squared-gradient average `self.s`).

---

## 6. Adam — momentum + RMSProp, bias-corrected

Adam (Kingma & Ba, 2015) combines both ideas: a first moment (mean of gradients,
like momentum) **and** a second moment (mean of squared gradients, like RMSProp):

$$\begin{aligned}
m_t &= \beta_1\, m_{t-1} + (1-\beta_1)\, g_t &&\text{1st moment — gradient mean}\\
v_t &= \beta_2\, v_{t-1} + (1-\beta_2)\, g_t^2 &&\text{2nd moment — squared-gradient mean}
\end{aligned}$$

### The bias-correction problem

Both `m` and `v` start at 0, so early in training they are biased toward zero — the
moving average hasn't "warmed up." After one step with `β₁ = 0.9`:

$$m_1 = 0.9\cdot 0 + 0.1\cdot g = 0.1\,g\qquad\text{but we want } m_1\approx g$$

### The correction, proved

The true expected value of `mₜ` for a stationary gradient with mean `μ_g`:

$$\begin{aligned}
m_t &= (1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\, g_i &&\text{(unrolling the recursion)}\\[4pt]
\mathbb{E}[m_t] &= (1-\beta_1)\,\mu_g\sum_{i=1}^{t}\beta_1^{\,t-i}\\
&= (1-\beta_1)\,\mu_g\,\frac{1-\beta_1^{\,t}}{1-\beta_1} &&\text{(geometric series)}\\
&= \mu_g\,(1-\beta_1^{\,t})
\end{aligned}$$

So dividing by `(1 − β₁ᵗ)` removes the bias exactly:

$$\hat{m}_t = \frac{m_t}{1-\beta_1^{\,t}}\quad\Big(\text{check at }t=1:\ \tfrac{0.1g}{1-0.9}=g\ \checkmark\Big),
\qquad
\hat{v}_t = \frac{v_t}{1-\beta_2^{\,t}}$$

As `t` grows, `β^t → 0` and the correction fades to 1 — it only matters in the
first dozens of steps.

### The update

$$\theta \leftarrow \theta - \text{lr}\cdot\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}$$

Momentum (`m̂`) gives a smoothed direction; the RMSProp-style denominator (`√v̂`)
adapts the rate per parameter; bias correction makes the early steps reliable.

### Why Adam is the default

1. per-parameter adaptive learning rate (from RMSProp);
2. momentum for fast, smooth convergence (from SGD+Momentum);
3. bias correction for trustworthy early updates;
4. robust to hyperparameters — `lr=1e-3, β₁=0.9, β₂=0.999, ε=1e-8` "just works."

> **In code:** `nn/optimizers.py` → `Adam` (moments `m`/`v`, bias-corrected by
> `1 − β^t` via the step counter `self.t`).

---

## 7. Choosing an optimizer

| Optimizer | When to reach for it |
|-----------|----------------------|
| SGD | simplest; strong final generalization with a tuned lr schedule |
| + Momentum | fixes ravine zig-zag; common in vision with careful tuning |
| RMSProp | per-parameter rates; good for RNNs / non-stationary objectives |
| Adam | the robust default — fast convergence, little tuning |

A useful mental model: **Momentum smooths *direction*, RMSProp adapts *step size*,
Adam does both** and corrects their early-step bias. Start with Adam; reach for
SGD+Momentum with a schedule when squeezing out the last bit of generalization.

---

## Key takeaways

- All optimizers descend `θ ← θ − lr · (something from the gradient)`; they differ
  in that "something." The learning rate is the key hyperparameter.
- Training is **mini-batch** (stochastic): cheap steps whose noise also helps
  escape flat regions and shallow minima.
- **Momentum** averages gradients into a velocity (`v∞ = g/(1−β)`, a `1/(1−β)`-step
  window), accelerating consistent directions and damping oscillation.
- **RMSProp** divides by `√E[g²]` for per-parameter step sizes; the `(1−β)` factor
  keeps that average bounded.
- **Adam** fuses both and **bias-corrects** the zero-initialized moments
  (`m̂ = m/(1−β₁ᵗ)`, proved via a geometric series); it is the robust default.

## See also

- [`02-backpropagation.md`](02-backpropagation.md) — where the gradients the
  optimizer consumes come from.
- [`08-lr-scheduling.md`](08-lr-scheduling.md) — decaying `lr` over training, which
  composes with any optimizer.
- [`04-initialization.md`](04-initialization.md) — good init gives the optimizer a
  well-conditioned starting point.
- **In code:** `nn/optimizers.py` (`SGD`, `SGDMomentum`, `RMSProp`, `Adam`).
- [`../glossary.md`](../glossary.md) — optimizer, learning rate, EMA, iteration.
