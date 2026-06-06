# The Training Pipeline

This chapter ties the pieces together: how a full training run is organized, how
classification and regression differ, why inputs are preprocessed, how the
train/eval distinction works, and how to *prove* the whole gradient machinery is
correct. It closes with the three example problems from the material — XOR, sine
regression, and MNIST — as conceptual case studies.

---

## 1. The training loop

One **training step** is the four-beat cycle that every example runs:

<p align="center">
  <img src="../figures/diagrams/training-loop-cycle.svg" alt="The training cycle: forward to predictions, loss, backward to fill gradients, update parameters, then repeat for the next batch" width="560">
</p>

1. **forward** — run the batch through the network → predictions ŷ
2. **loss** — compare ŷ to targets y → scalar L, and seed ∂L/∂ŷ
3. **backward** — propagate the gradient back → fill every ∂L/∂θ
4. **update** — optimizer nudges each parameter downhill

<details><summary>Text version</summary>

```
   ┌─────────────────────────────────────────────────────┐
   │                                                     │
   ▼                                                     │
 FORWARD ──▶ LOSS ──▶ BACKWARD ──▶ UPDATE ───────────────┘
 ŷ=f(x)    L(ŷ,y)   ∂L/∂θ (backprop)  θ←θ−lr·g

 1. forward   : run the batch through the network → predictions ŷ
 2. loss      : compare ŷ to targets y → scalar L, and seed ∂L/∂ŷ
 3. backward  : propagate the gradient back → fill every ∂L/∂θ
 4. update    : optimizer nudges each parameter downhill
```

</details>

Two nested levels of iteration wrap that step:

- **Epoch** — one full pass over the entire training set
- **Iteration (step)** — one parameter update = one mini-batch's forward→backward→update; `iterations per epoch = ⌈ N / batch_size ⌉`

### Mini-batch shuffling

At the start of each epoch the data is **randomly shuffled** and sliced into
mini-batches. Shuffling matters: if batches were always formed in the same order,
the optimizer would see the same gradient sequence every epoch, which can induce
spurious cyclic patterns and worse generalization. Fresh random batches each epoch
give the stochastic gradient its decorrelating noise (see
[`07-optimization.md`](07-optimization.md) §2).

> **In code:** the four-beat loop (`forward` → `criterion.forward` →
> `criterion.backward`/`model.backward` → `optimizer.step`) runs in every
> `examples/*.py`; see `get_batches` in `examples/03_regression.py` / `04_mnist.py`.

---

## 2. Classification vs regression

The same machinery serves both tasks; only three coupled choices change:

| | Regression | Classification |
|---|------------|----------------|
| output range | any real number | a probability / distribution |
| output activation | Linear (identity) | Sigmoid (binary) / Softmax (multi) |
| loss | MSE | Binary / Categorical Cross-Entropy |
| seed gradient | 2(ŷ−y)/M | (ŷ−y)/N |

The pattern from [`05-losses.md`](05-losses.md): the **output activation and loss
are chosen together** so the seed gradient simplifies to a clean
`(prediction − target)` form. Pick the task, and these three follow.

<p align="center">
  <img src="../figures/diagrams/task-heads.svg" alt="Regression head ends in a Linear output for any real number; classification head ends in a Softmax fused into cross-entropy, fed raw logits" width="720">
</p>

<details><summary>Text version</summary>

```
 regression head            classification head
   …─▶ Dense ─▶ Linear ─▶ ŷ   …─▶ Dense ─▶ (Softmax) ─▶ ŷ
            (any real)              fused into CrossEntropy → logits in
```

</details>

---

## 3. Data preprocessing

### Input normalization

Raw inputs are scaled to a small, consistent range (e.g. pixels `[0,255] → [0,1]`)
before training. Why it matters:

- **unnormalized pixels (0–255):** the dot products `X·W` are ~255× larger → to keep pre-activations sane `W` must be ~255× smaller → initialization and learning-rate choices become awkward & slow
- **normalized pixels (0–1):** `X·W` is already well-scaled → standard init and lr just work

Normalization puts every feature on a comparable scale so that no feature dominates
the gradient purely because of its units, and so the loss surface is better
conditioned for the optimizer.

### One-hot targets

For multi-class classification the integer label is expanded to a one-hot vector
(`3 → [0,0,0,1,0,…]`) so it can serve as the target *distribution* that
cross-entropy compares against — see [`05-losses.md`](05-losses.md) §5. Using the
raw integer would falsely imply the classes are ordered.

---

## 4. Train mode vs eval mode

Two layers behave differently depending on whether the network is learning or
predicting, so the network is explicitly switched between modes:

| | train mode | eval / inference mode |
|---|------------|------------------------|
| Dropout | drops + scales units | passes data through unchanged |
| BatchNorm | uses batch statistics | uses running (EMA) statistics |
| everything else | identical | identical |

The rule in the loop: switch to **train mode** before the forward/backward/update
of each training batch, and to **eval mode** before measuring accuracy or making
predictions. Forgetting to switch to eval mode is a classic bug — dropout would
randomly corrupt test predictions, and BatchNorm would (wrongly) use the statistics
of whatever evaluation batch it happened to see. Details in
[`06-layers.md`](06-layers.md).

> **In code:** `nn/model.py` → `Sequential.train` / `Sequential.eval` flip every
> layer's `training` flag; `examples/04_mnist.py` calls them around each epoch.

---

## 5. Gradient checking — proving the math

Every analytical gradient in the library is verified against a **numerical
gradient** computed from the forward pass alone, using centered finite differences:

$$\frac{\partial f}{\partial \theta_i}\approx \frac{f(\theta+\varepsilon e_i)-f(\theta-\varepsilon e_i)}{2\varepsilon}$$

<p align="center">
  <img src="../figures/plots/gradient-check-secant.svg" alt="The secant line through f(θ−ε) and f(θ+ε); its slope approximates the derivative at θ" width="560">
</p>

<details><summary>Text version</summary>

```
 f(θ)
   │        ●  f(θ+ε)
   │      ╱
   │    ╱  slope of this secant ≈ the derivative at θ
   │  ╱
   │●  f(θ−ε)
   └──────────────── θ
    θ−ε   θ   θ+ε
```

</details>

Why **centered** differences (using both `θ+ε` and `θ−ε`) rather than a one-sided
`[f(θ+ε)−f(θ)]/ε`? Taylor expansion shows the centered form's first-order error
terms cancel, leaving error `O(ε²)` instead of `O(ε)` — far more accurate for the
same `ε`. That accuracy is what makes it the gold standard for catching backprop
bugs.

The check compares analytical vs numerical gradients with a **relative-error**
metric:

$$\text{rel\_error}=\frac{|\text{analytical}-\text{numerical}|}{|\text{analytical}|+|\text{numerical}|+\text{tiny}}$$

Agreement to ~6 decimal places means the backward pass is correct. Taking the
*maximum* relative error over all elements ensures a single bad entry can't hide
behind many good ones. This is exactly how the library validates every activation,
layer, and loss. (See [`02-backpropagation.md`](02-backpropagation.md) §7.)

> **In code:** `tests/grad_check.py` (`numerical_grad`, `rel_error`); driven by
> `tests/test_activations.py`, `test_layers.py`, `test_losses.py`.

---

## 6. Three case studies

The material's examples each isolate one lesson. Summarized conceptually (the code
is in the `examples/` folder):

### XOR — why non-linearity is necessary

<p align="center">
  <img src="../figures/plots/xor-problem.svg" alt="The XOR points are not linearly separable; a linear model tops out near 75% while a 2-layer ReLU net reaches 100%" width="400">
</p>

<details><summary>Text version</summary>

```
 ○ ●
 ● ○     a linear model maxes out ~75% (one straight line, 3 of 4 points)
         a 2-layer net with ReLU bends the boundary → 100%
```

</details>

The demonstration of [`00-neuron-and-network.md`](00-neuron-and-network.md) §4: a
single linear cut cannot separate XOR, but one hidden layer with a non-linearity
can. The smallest possible proof that depth + non-linearity buys real expressive
power.

### Sine regression — continuous output

Learning `sin(x)` from noisy samples exercises the **regression** path: a Linear
output head, **MSE** loss, and the simpler `2(ŷ−y)/M` gradient. It also showcases
**BatchNorm** speeding up convergence (compare training curves with and without).
The contrast with classification is the whole point: no probabilities, no softmax,
just fitting a real-valued curve.

### MNIST — the full pipeline

Handwritten-digit classification (784 pixels → 10 classes) brings everything
together:

```
 normalize pixels → one-hot labels → mini-batch shuffle →
   [Dense→ReLU→Dropout→Dense→ReLU→Dense] →
   CategoricalCrossEntropy (fused softmax) → Adam → repeat for ~20 epochs
   → ~98% test accuracy
```

It uses He init (ReLU), Dropout (regularization), Adam (optimizer), the fused
softmax+cross-entropy loss, and the train/eval mode switch — i.e. essentially every
concept in this theory set, working in concert. The classic confusions it makes
(2↔7, 9↔4) are a reminder that even a good model's errors are structured and
interpretable.

> **In code:** `examples/02_xor.py` (XOR), `examples/03_regression.py` (sine),
> `examples/04_mnist.py` (MNIST); run them via `main.py`.

---

## Key takeaways

- A training step is **forward → loss → backward → update**, wrapped in
  **iterations** (one per mini-batch) and **epochs** (one per full-dataset pass),
  with the data reshuffled each epoch.
- **Regression** uses a Linear head + MSE; **classification** uses Sigmoid/Softmax
  + cross-entropy — chosen together so the seed gradient is `(ŷ−y)`-shaped.
- **Normalize inputs** (so features share scale and the loss is well-conditioned)
  and **one-hot the labels** (so cross-entropy has a target distribution).
- Switch to **train mode** for learning and **eval mode** for prediction — Dropout
  and BatchNorm depend on it.
- **Gradient checking** with centered finite differences (`O(ε²)`) and a max
  relative-error metric proves the backward passes correct.
- XOR (non-linearity), sine (regression), and MNIST (full pipeline) each isolate a
  lesson, and MNIST exercises nearly every concept together.

## See also

- [`02-backpropagation.md`](02-backpropagation.md) — the backward step of the loop.
- [`05-losses.md`](05-losses.md) — the loss/activation pairings per task.
- [`06-layers.md`](06-layers.md) — why train vs eval mode matters.
- [`07-optimization.md`](07-optimization.md) — the update step and mini-batch noise.
- [`../backpropagation.md`](../backpropagation.md) — the same training step anchored
  to the library code.
- **In code:** `examples/01–04`, `nn/model.py` (`train`/`eval`), `tests/grad_check.py`.
- [`../glossary.md`](../glossary.md) — epoch, iteration, batch, gradient check.
