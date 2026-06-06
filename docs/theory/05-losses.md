# Loss Functions

A loss function turns "how wrong is the prediction?" into a single scalar that
training minimizes. It also produces the seed gradient `∂L/∂ŷ` that starts the
backward sweep. This chapter covers the three losses in the library — MSE, Binary
Cross-Entropy, Categorical Cross-Entropy — their probabilistic justification via
maximum likelihood, their full gradient derivations, one-hot encoding, and the
numerical-stability tricks each needs.

---

## 1. Loss as negative log-likelihood

Every loss here is not arbitrary — each is the **negative log-likelihood** of a
probabilistic model of the targets. Maximizing the likelihood of the data under
the model is equivalent to minimizing the negative log-likelihood, and that
quantity *is* the loss:

| Assumed noise / output model | Maximum-likelihood loss |
|------------------------------|-------------------------|
| Gaussian around prediction | Mean Squared Error |
| Bernoulli (single yes/no) | Binary Cross-Entropy |
| Categorical (1 of C classes) | Categorical Cross-Entropy |

This is why the loss is dictated by the *task*: choosing a loss is choosing what
kind of randomness you believe generated the targets.

---

## 2. Mean Squared Error (regression)

$$L=\frac{1}{N}\sum_i (\hat{y}_i-y_i)^2=\operatorname{mean}\big((\hat{y}-y)^2\big)$$

**When:** regression, real-valued targets. It is the MLE loss when the target is
assumed Gaussian-distributed around the network's prediction. Large errors are
penalized quadratically, so MSE is sensitive to outliers.

### Gradient

$$\frac{\partial L}{\partial \hat{y}_i}=\frac{2(\hat{y}_i-y_i)}{M}$$

The subtlety is `M`. The forward pass uses `mean`, which divides by **every
element averaged** — that is `batch × outputs`, not just the batch. So the backward
pass must divide by the same `M` to stay consistent (this matches PyTorch's
`MSELoss(reduction='mean')`):

$$\text{single-output regression:}\ \ M=\text{batch size}
\qquad
\text{multi-output targets:}\ \ M=\text{batch}\times\text{outputs}$$

The factor of `2` is mathematically correct; some implementations fold it into the
learning rate and write `(ŷ − y)/M` instead. Either is fine as long as it is
consistent.

<p align="center">
  <img src="../figures/plots/mse-bowl.svg" alt="MSE is a quadratic bowl in the error; its gradient is linear in the error so updates shrink smoothly as the prediction approaches the target" width="560">
</p>

<details><summary>Text version</summary>

```
 MSE(error)
   │      ╲          ╱
   │       ╲        ╱        quadratic bowl — gradient is linear in the error,
   │        ╲__   _╱          so the update shrinks smoothly as ŷ → y
   └───────────●──────── error = ŷ − y
               0
```

</details>

> **In code:** `nn/loss.py` → `MSE` (`backward` divides by `_diff.size` = M).

---

## 3. Binary Cross-Entropy (binary classification)

$$L=-\frac{1}{N}\sum_i\big[\,y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)\,\big]$$

**When:** binary classification — a single sigmoid output `ŷ ∈ (0,1)` predicting
`P(y = 1)`. It is the negative log-likelihood of a Bernoulli model.

### Intuition

Only one term is active per sample (the other is multiplied by 0):

$$\begin{aligned}
y=1:&\quad L=-\log(\hat{y}) &&\to 0\ \text{as}\ \hat{y}\to1,\quad \to\infty\ \text{as}\ \hat{y}\to0\\
y=0:&\quad L=-\log(1-\hat{y}) &&\to 0\ \text{as}\ \hat{y}\to0,\quad \to\infty\ \text{as}\ \hat{y}\to1
\end{aligned}$$

<p align="center">
  <img src="../figures/plots/bce-curve.svg" alt="Binary cross-entropy loss versus predicted probability: it diverges as a confident prediction turns out wrong and goes to zero when confident and right" width="560">
</p>

<details><summary>Text version</summary>

```
 BCE when y = 1
  L │╲
    │ ╲
    │  ╲___
    │      ‾‾‾───____
    └──────────────────── ŷ
    0                    1
   confident-wrong (ŷ→0): loss → ∞   |   confident-right (ŷ→1): loss → 0
```

</details>

Confidently wrong predictions are punished without bound — exactly what you want
for a probabilistic classifier.

### Gradient and the sigmoid cancellation

$$\begin{aligned}
\frac{\partial L}{\partial \hat{y}_i}
&= \frac{1}{N}\Big[-\frac{y_i}{\hat{y}_i}+\frac{1-y_i}{1-\hat{y}_i}\Big]\\
&= \frac{1}{N}\cdot\frac{\hat{y}_i-y_i}{\hat{y}_i(1-\hat{y}_i)}
\end{aligned}$$

That denominator looks dangerous, but when BCE follows a **sigmoid** output
`ŷ = σ(z)`, the chain rule produces a beautiful cancellation against the sigmoid
derivative `ŷ(1−ŷ)`:

$$\begin{aligned}
\frac{\partial L}{\partial z}
&= \frac{\partial L}{\partial \hat{y}}\cdot\frac{\partial \hat{y}}{\partial z}\\
&= \frac{\hat{y}-y}{\hat{y}(1-\hat{y})}\cdot \hat{y}(1-\hat{y}) &&\text{(sigmoid derivative)}\\
&= \frac{\hat{y}-y}{N} &&\text{the ugly denominator vanishes}
\end{aligned}$$

This is why **Sigmoid + BCE** is the standard binary-classification pairing: the
gradient at the logit reduces to the clean `(ŷ − y)`. (The library keeps the two
separate to show backprop handles the cancellation automatically via the chain
rule, but they can be fused.)

### Numerical stability

`log(0) = −∞`. Predictions are **clipped** away from 0 and 1 (e.g. to
`[ε, 1−ε]`) before taking the log, so the loss stays finite.

> **In code:** `nn/loss.py` → `BinaryCrossEntropy` (paired with `Sigmoid`).

---

## 4. Categorical Cross-Entropy (multi-class) + fused Softmax

$$L=-\frac{1}{N}\sum_i\sum_k y_{ik}\log(\hat{y}_{ik})\qquad \hat{y}=\operatorname{softmax}(z),\ y\ \text{one-hot}$$

**When:** multi-class classification, `C` mutually exclusive classes. It is the
negative log-likelihood of a Categorical model. Because `y` is one-hot, the inner
sum collapses to a single term: `−log(ŷ at the true class)`.

### Information-theory reading

Cross-entropy measures the distance between the true distribution `y` and the
predicted distribution `ŷ`. Since `y` is one-hot (zero entropy), minimizing the
cross-entropy is equivalent to minimizing the **KL divergence** `KL(y ‖ ŷ)` —
pushing all predicted mass onto the correct class.

### Why fuse Softmax with Cross-Entropy

Computed separately, you would need the full softmax Jacobian (a `C×C` matrix per
sample — slow and numerically delicate; see [`03-activations.md`](03-activations.md)
§6). Fused, the gradient collapses to a remarkable closed form. The derivation:

$$\hat{y}_k=\frac{e^{z_k}}{\sum_j e^{z_j}}\ \ (\text{softmax}),
\qquad
L=-\sum_k y_k\log(\hat{y}_k)\ \ (\text{cross-entropy})$$

The softmax Jacobian is $\dfrac{\partial \hat{y}_k}{\partial z_i}=\hat{y}_k(\delta_{ki}-\hat{y}_i)$
and the cross-entropy derivative is $\dfrac{\partial L}{\partial \hat{y}_k}=-\dfrac{y_k}{\hat{y}_k}$. Substituting:

$$\begin{aligned}
\frac{\partial L}{\partial z_i}
&= \sum_k \frac{\partial L}{\partial \hat{y}_k}\frac{\partial \hat{y}_k}{\partial z_i}
 = \sum_k \Big(-\frac{y_k}{\hat{y}_k}\Big)\hat{y}_k(\delta_{ki}-\hat{y}_i)\\
&= \sum_k -y_k(\delta_{ki}-\hat{y}_i)\\
&= -y_i + \hat{y}_i\sum_k y_k\\
&= \hat{y}_i - y_i &&\text{since }\textstyle\sum_k y_k=1\ \text{(one-hot)}
\end{aligned}$$

$$\frac{\partial L}{\partial z}=\frac{\hat{y}-y}{N}\qquad\text{prediction minus ground truth}$$

The same clean `(prediction − target)` form as Sigmoid + BCE — the binary case is
just the two-class special case of this. This simplicity is a big part of why deep
classifiers are computationally tractable. For this reason the library's
`CategoricalCrossEntropy` consumes **raw logits**, not probabilities.

### Numerical stability

The softmax inside uses the **log-sum-exp trick** (subtract `max(logits)` before
exponentiating — see activations §6), and a small `ε` is added inside the `log`.

> **In code:** `nn/loss.py` → `CategoricalCrossEntropy` (fused softmax; `backward`
> returns `(ŷ − y) / N`).

---

## 5. One-hot encoding

Categorical cross-entropy needs the target as a probability vector, so an integer
class label is expanded into a length-`C` indicator vector:

<p align="center">
  <img src="../figures/diagrams/one-hot.svg" alt="Class label 3 of 10 expands to a length-10 vector that is 1 at index 3 and 0 everywhere else" width="640">
</p>

<details><summary>Text version</summary>

```
 label 3  (of C=10)  →  [0,0,0,1,0,0,0,0,0,0]
                                ▲ index 3 = 1, rest = 0
```

</details>

This lets `y·log(ŷ)` be computed element-wise and makes "the true distribution"
literally a vector. One-hot encoding represents class membership without implying
any ordering between classes (unlike using the raw integer, which would falsely
suggest class 9 is "more" than class 1).

> **In code:** `nn/loss.py` → `one_hot(labels, num_classes)`.

---

## 6. Choosing a loss

| Task | Output activation | Loss |
|------|-------------------|------|
| Regression (real value) | Linear | MSE |
| Binary classification | Sigmoid | Binary Cross-Entropy |
| Multi-class classification | Softmax (fused) | Categorical Cross-Entropy |

Notice the pattern: the output activation and the loss are chosen together so that
the seed gradient simplifies to `(ŷ − y)` (or `2(ŷ−y)/M` for MSE). The
activation/loss pairing is not a coincidence — it is the MLE model and its clean
gradient working in tandem.

---

## Key takeaways

- Each loss is a negative log-likelihood: Gaussian→MSE, Bernoulli→BCE,
  Categorical→Cross-Entropy. The task picks the loss.
- **MSE** gradient is `2(ŷ−y)/M` where `M = batch × outputs` (matching `mean`);
  the distinction matters for multi-output targets.
- **BCE** punishes confident-wrong predictions toward ∞; paired with sigmoid its
  logit-gradient cancels to `(ŷ−y)/N`.
- **Categorical CE fused with softmax** gives the same clean `(ŷ−y)/N` via the
  softmax-Jacobian cancellation, which is why the loss takes raw logits.
- One-hot encoding turns integer labels into the target distribution without
  implying class ordering; stabilize logs with clipping / log-sum-exp.

## See also

- [`03-activations.md`](03-activations.md) — sigmoid and softmax, whose
  derivatives cancel into the clean loss gradients.
- [`02-backpropagation.md`](02-backpropagation.md) — the loss seeds the backward
  sweep with `∂L/∂ŷ`.
- [`10-training-pipeline.md`](10-training-pipeline.md) — classification vs
  regression, where these losses are applied end to end.
- **In code:** `nn/loss.py` (`MSE`, `BinaryCrossEntropy`, `CategoricalCrossEntropy`,
  `one_hot`).
- [`../glossary.md`](../glossary.md) — loss function, cross-entropy, MSE, logit,
  one-hot encoding.
