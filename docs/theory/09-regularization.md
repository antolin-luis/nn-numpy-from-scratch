# Regularization and Generalization

A model that memorizes its training data but fails on new data is useless.
**Regularization** is the collection of techniques that close the gap between
training performance and real-world performance. This chapter frames the problem
(overfitting, the bias–variance tradeoff) and covers the regularizers the material
uses: L2 weight decay, dropout, batch-norm noise, and more data / early stopping.

---

## 1. Overfitting and generalization

Training minimizes loss on the **training** set, but what we actually care about is
the **test** set — unseen data. The two can diverge:

<p align="center">
  <img src="../figures/plots/train-test-error.svg" alt="Training error keeps dropping while test error bottoms out then rises; the widening gap is overfitting" width="560">
</p>

<details><summary>Text version</summary>

```
 error
   │╲                              ── test error
   │ ╲                  ╱╱         ── training error
   │  ╲              ╱╱
   │   ╲__________╱╱              the gap between the curves = overfitting
   │    ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
   └──────────────┼─────────────── model capacity / training time
            best generalization
```

</details>

- **Underfitting** — model too simple (or trained too little): high error on both
  train and test.
- **Overfitting** — model too flexible (or trained too long): low train error, high
  test error. It has memorized noise specific to the training set.

<p align="center">
  <img src="../figures/plots/under-good-overfit.svg" alt="Three fits to the same noisy data: an underfit straight line, a good fit that follows the trend, and an overfit curve that wiggles through every point" width="900">
</p>

<details><summary>Text version</summary>

```
        underfit              good fit               overfit
   │   ____                │    ╱‾╲                │   ╱╲  ╱╲ ╱
   │  /    (straight       │   ╱   ╲   (captures   │  ╱  ╲╱  V   (wiggles
   │ /      line misses    │  ╱     ╲   the trend) │ ╱        through every
   │/       the curve)     │ ╱       ╲             │╱          noisy point)
   └──────────             └──────────             └──────────
```

</details>

The **train/test gap** is the practical signal of overfitting; shrinking it without
hurting training accuracy is the goal of regularization.

---

## 2. The bias–variance tradeoff

The expected test error decomposes (conceptually) into three parts:

$$\text{test error}\ \approx\ \text{bias}^2\ +\ \text{variance}\ +\ \text{irreducible noise}$$

- **Bias** — error from the model being too rigid to capture the true pattern
  (underfitting). High for a linear model on a curved problem.
- **Variance** — error from the model being too sensitive to the particular
  training sample (overfitting). High for an over-flexible model.
- **Irreducible noise** — randomness in the data no model can remove.

<p align="center">
  <img src="../figures/plots/bias-variance.svg" alt="Bias falls and variance rises with capacity; their sum is a U-shaped total error minimized at a sweet spot" width="560">
</p>

<details><summary>Text version</summary>

```
 error
   │╲                          ╱  variance (↑ with capacity)
   │ ╲ bias (↓ with capacity)╱
   │  ╲                     ╱
   │   ╲__            ___╱        total = bias² + variance
   │      ‾‾●·······●‾‾           minimized at the sweet spot ●
   └──────────────────────────── model capacity
```

</details>

Regularization works by **trading a little extra bias for a large reduction in
variance** — constraining the model so it generalizes, accepting a small hit to how
perfectly it can fit the training data.

---

## 3. L2 weight decay

L2 regularization adds a penalty proportional to the squared magnitude of the
weights to the loss:

$$L_{\text{total}} = L_{\text{data}} + \frac{\lambda}{2}\,\lVert W\rVert^2\qquad \lambda\ge 0\ \text{controls the strength}$$

This discourages large weights, which keeps the function **smoother** (large
weights let the output swing sharply in response to small input changes — the
hallmark of overfitting). Its gradient is simply `λW`, so it folds directly into
the weight gradient:

$$\frac{\partial L_{\text{total}}}{\partial W} = \frac{\partial L_{\text{data}}}{\partial W} + \lambda W\qquad\text{i.e.}\quad dW\mathrel{+}=\lambda W$$

Hence the name **weight decay**: each step subtracts `lr·λ·W`, nudging every weight
toward zero unless the data gradient actively pushes back.

### Why weights but not biases?

Only the **weights** are penalized, never the biases. A bias just shifts the
function up or down (`z = wᵀx + b`); it does not control the model's *complexity* or
how sharply it responds to inputs. Penalizing biases would handicap the model's
ability to fit the target's overall level without any generalization benefit.

### A teaching note on the reported loss

In this library the penalty is folded into the **gradient** (`dW += λW`) but the
scalar loss value reported during training excludes the `(λ/2)‖W‖²` term. This is
the common teaching simplification — it does not change the parameter updates, only
the displayed number. (A fully rigorous setup would add the penalty to the printed
loss too.)

> **In code:** `nn/layers.py` → `Dense(l2=λ)` folds `λ·W` into `dW` in `backward`.

---

## 4. Other regularizers in the material

L2 is the explicit penalty, but several other techniques in the library regularize
as a side effect:

- **Dropout** — randomly silencing neurons during training prevents co-adaptation
  and approximates an ensemble of `2ⁿ` sub-networks. A direct, powerful regularizer.
  Full treatment in [`06-layers.md`](06-layers.md).
- **Batch Normalization** — the per-batch mean/variance inject a small amount of
  noise into each activation (the statistics differ batch to batch), which has a
  mild regularizing effect on top of its main stabilization role. See
  [`06-layers.md`](06-layers.md).
- **More / augmented data** — the most reliable cure for overfitting. A model that
  sees more varied examples has less opportunity to memorize noise.
- **Early stopping** — halt training when validation error starts rising (the dip in
  the test-error curve of §1), before the model overfits the training set.

| Regularizer | Mechanism |
|-------------|-----------|
| L2 weight decay | penalize large weights → smoother function |
| Dropout | break co-adaptation → robust, ensemble-like |
| BatchNorm | batch-statistic noise (secondary effect) |
| More data | less room to memorize noise |
| Early stopping | stop before the test curve turns up |

These compose: a typical network might use He init + BatchNorm + Dropout + a small
L2 + early stopping together.

> **In code:** `nn/layers.py` → `Dropout` and `BatchNorm1d`; `examples/04_mnist.py`
> combines He init + Dropout + Adam.

---

## Key takeaways

- We minimize **training** loss but care about **test** loss; their gap is
  overfitting. Underfitting = too simple; overfitting = memorizing noise.
- Test error ≈ bias² + variance + noise; regularization trades a little bias for a
  large drop in variance.
- **L2 weight decay** adds `(λ/2)‖W‖²` to the loss, giving `dW += λW` — it shrinks
  weights toward zero for a smoother function. Weights are penalized, biases are not.
- **Dropout** and **BatchNorm noise** also regularize; **more data** and **early
  stopping** are reliable complements. They compose.

## See also

- [`06-layers.md`](06-layers.md) — dropout and batch normalization in full.
- [`05-losses.md`](05-losses.md) — the data loss the L2 penalty is added to.
- [`08-lr-scheduling.md`](08-lr-scheduling.md) — schedules interact with
  early-stopping decisions.
- **In code:** `nn/layers.py` (`Dense` `l2`, `Dropout`, `BatchNorm1d`).
- [`../glossary.md`](../glossary.md) — overfitting, regularization, dropout.
