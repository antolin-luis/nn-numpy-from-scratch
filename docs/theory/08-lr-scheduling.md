# Learning-Rate Scheduling

A fixed learning rate forces a single compromise for the entire run. Scheduling
*changes* the learning rate over training — large early, small late — to get fast
progress at first and a careful settle at the end. This chapter covers the two
schedules in the library, StepLR and ExponentialLR, with the reasoning and worked
numbers.

---

## 1. Why decay the learning rate

Early and late training want different step sizes:

<p align="center">
  <img src="../figures/plots/loss-near-minimum.svg" alt="Far from the minimum big steps make fast progress; near the minimum big steps overshoot while small steps settle in" width="560">
</p>

<details><summary>Text version</summary>

```
 L
  │╲                  early: far from any minimum
  │ ╲                 → big steps move quickly toward a good region
  │  ╲___
  │      ‾●·.         late: near the minimum
  │         '·.       → big steps overshoot and bounce; small steps settle in
  └────────────────── θ
```

</details>

A constant `lr` must compromise: large enough to make progress, small enough not
to bounce around the minimum — you cannot have both. **Decaying** the rate gives
the best of both: explore fast, then converge precisely.

- **fixed lr (too big)** — bounces around the minimum, never settles
- **fixed lr (too small)** — crawls, may not arrive in time
- **decayed lr** — big steps early, fine steps late ✓

A scheduler wraps an optimizer and adjusts its `lr` over time, typically **once per
epoch**. It composes with any optimizer (SGD, Adam, …) — it only changes the step
size, not the update rule.

---

## 2. StepLR — drop by a factor every `k` epochs

Multiply the learning rate by `γ` every `step_size` epochs — a staircase:

$$lr_t = lr_0\cdot\gamma^{\lfloor t/\text{step\_size}\rfloor}$$

Worked example (`lr₀ = 0.1`, `step_size = 10`, `γ = 0.5`):

| epoch | lr |
|-------|------|
| 0–9 | 0.1 |
| 10–19 | 0.05 |
| 20–29 | 0.025 |
| 30–39 | 0.0125 |

<p align="center">
  <img src="../figures/plots/steplr.svg" alt="StepLR staircase: the learning rate is constant within each block of epochs then drops by a factor" width="560">
</p>

<details><summary>Text version</summary>

```
 lr
 0.10 ┤████████──┐
 0.05 ┤          └████████──┐
 0.025┤                     └████████──┐
      └──────────────────────────────────── epoch
       0        10        20        30
       constant within each block, then a sudden drop
```

</details>

This is the classic "drop the LR by 10× every N epochs" schedule from many
image-classification papers (there `γ = 0.1`). The discrete drops often line up
with visible plateaus in the loss: the model stalls at one rate, the drop lets it
descend further.

A practical note: the rate is recomputed from `lr₀` each step
(`lr₀ · γ^⌊t/step⌋`) rather than multiplying the current `lr` repeatedly, which
avoids floating-point drift accumulating over many epochs.

> **In code:** `nn/schedulers.py` → `StepLR`.

---

## 3. ExponentialLR — shrink a little every epoch

Multiply by `γ` **every** epoch, for a smooth geometric decay:

$$lr_t = lr_0\cdot\gamma^{t}$$

<p align="center">
  <img src="../figures/plots/exponentiallr.svg" alt="ExponentialLR: a smooth geometric decay that shrinks the learning rate a little every epoch" width="560">
</p>

<details><summary>Text version</summary>

```
 lr
 0.10 ┤●
      │ ●·
 0.05 ┤   ●··
      │      ●····
 0.02 ┤          ●·······●·············
      └──────────────────────────────────── epoch
   a small multiplicative shrink after every single epoch
```

</details>

Smoother than StepLR — the rate eases down continuously instead of jumping. Use
`γ` close to 1 (e.g. 0.95–0.99) so the decay is gradual; `γ = 0.95` retains
`0.95²⁰ ≈ 0.36` of the original rate after 20 epochs, whereas a smaller `γ` would
collapse the rate too fast and stall learning prematurely.

> **In code:** `nn/schedulers.py` → `ExponentialLR`.

---

## 4. StepLR vs ExponentialLR

| | StepLR | ExponentialLR |
|---|--------|---------------|
| shape | staircase (sudden drops) | smooth geometric decay |
| formula | `lr₀ · γ^⌊t/step⌋` | `lr₀ · γ^t` |
| typical γ | 0.1–0.5 | 0.95–0.99 |
| when | drop at known plateaus | gentle continuous anneal |

Both are **monotonic decays**. They differ only in granularity: StepLR holds a
rate then drops; ExponentialLR shrinks every epoch.

---

## 5. Beyond these two (further reading)

The library implements the two simplest, most common schedules. The same idea
extends to schemes worth knowing about:

- **Warmup** — *increase* `lr` linearly for the first few epochs before decaying.
  Helps large-batch / adaptive-optimizer training avoid an unstable start.
- **Cosine annealing** — follow a half-cosine from `lr₀` down to ~0, a smooth decay
  that spends more time at small rates near the end.
- **ReduceLROnPlateau** — drop `lr` only when a monitored metric stops improving,
  rather than on a fixed timetable.

All share the §1 rationale: more exploration early, finer convergence late.

---

## Key takeaways

- A fixed learning rate compromises between fast early progress and a precise late
  settle; **decaying** it gets both.
- A scheduler adjusts an optimizer's `lr` (usually once per epoch) and composes
  with any optimizer.
- **StepLR** = `lr₀·γ^⌊t/step⌋`: a staircase, constant within blocks then dropping
  — classic "÷10 every N epochs."
- **ExponentialLR** = `lr₀·γ^t`: a smooth geometric shrink every epoch; use `γ`
  near 1.
- Warmup, cosine annealing, and plateau-based decay extend the same idea.

## See also

- [`07-optimization.md`](07-optimization.md) — the optimizers whose `lr` the
  scheduler modifies.
- [`10-training-pipeline.md`](10-training-pipeline.md) — where `scheduler.step()`
  fits in the epoch loop.
- **In code:** `nn/schedulers.py` (`StepLR`, `ExponentialLR`).
- [`../glossary.md`](../glossary.md) — learning rate, epoch, iteration.
