# Backpropagation and the Chain Rule

Backpropagation is the algorithm that computes the gradient of the loss with
respect to **every** parameter in the network, in a single backward sweep. It is
nothing more than the chain rule from calculus applied systematically to a
function composition. This chapter is the *mathematical* treatment; for a
code-anchored walkthrough of how the same idea maps onto this library's
`Sequential.backward`, loss, and optimizer, see
[`../backpropagation.md`](../backpropagation.md).

---

## 1. The problem: gradients for gradient descent

Training minimizes a scalar loss `L` by gradient descent:

$$\theta \leftarrow \theta - \text{lr}\cdot\frac{\partial L}{\partial \theta}\qquad\text{for every parameter }\theta$$

A network has thousands to millions of parameters (`W`, `b`, `γ`, `β`, …). We need
`∂L/∂θ` for **all** of them. Computing each one independently by perturbing it and
re-running the network would cost one forward pass per parameter — hopelessly
expensive. Backpropagation gets all of them for the price of *one* backward pass.

---

## 2. The chain rule on a composition

Recall the network is a composition `L = L(fₙ(fₙ₋₁(… f₁(x) …)))`. The chain rule
says the derivative of a composition is the product of the local derivatives:

$$\frac{\partial L}{\partial x}=\frac{\partial L}{\partial f_n}\cdot\frac{\partial f_n}{\partial f_{n-1}}\cdots\frac{\partial f_1}{\partial x}\qquad(\textit{read right to left})$$

For a single neuron's weight, fully unrolled, this is the famous three-factor
product:

<p align="center">
  <img src="../figures/diagrams/chain-rule-factors.svg" alt="A weight's gradient is a product of three local derivatives, owned by the loss, the activation, and the layer" width="640">
</p>

<details><summary>Text version</summary>

```
∂L/∂w =  ∂L/∂a   ·   ∂a/∂z   ·   ∂z/∂w
        └ loss ┘   └ activ. ┘   └ linear ┘
```

</details>

Each factor is **local** — it depends only on one component. The loss knows
`∂L/∂a`. The activation knows `∂a/∂z`. The linear layer knows `∂z/∂w = x`. None of
them needs to know about the others. That locality is exactly why the code is
modular: every layer implements only its own local derivative.

---

## 3. Forward vs reverse mode — and why reverse wins

There are two ways to evaluate the chain-rule product. Consider the chain of
Jacobians for `L = fₙ ∘ … ∘ f₁`:

$$\frac{\partial L}{\partial x}=J_n\,J_{n-1}\cdots J_1\qquad(\text{each }J_i\text{ is a Jacobian matrix})$$

Matrix products are associative, so we can multiply them in any order:

- **Forward mode** multiplies right-to-left following the data:
  `(((Jₙ · Jₙ₋₁) · …) · J₁)`. Cost scales with the number of **inputs**.
- **Reverse mode** multiplies left-to-right starting from the output:
  `Jₙ · (Jₙ₋₁ · (… · J₁))`. Cost scales with the number of **outputs**.

A loss has exactly **one** output (a scalar) and millions of inputs (the
parameters). So reverse mode — backpropagation — computes the entire gradient in
work comparable to a single forward pass. Forward mode would need one pass per
parameter. This asymmetry is the whole reason deep learning is computationally
feasible.

A subtle but important consequence: because the loss is scalar, the "gradient
flowing backward" is always a **vector the same shape as a layer's output**, never
a full Jacobian matrix. We never materialize the giant Jacobians above; we only
ever propagate vector-times-Jacobian products (the `grad` argument each
`backward` receives).

---

## 4. Why the sweep runs in reverse

<p align="center">
  <img src="../figures/diagrams/forward-backward-flow.svg" alt="Forward pass carries data left to right to the loss; the backward pass carries the gradient right to left, seeded by dL/dy-hat" width="760">
</p>

<details><summary>Text version</summary>

```
 FORWARD  (data, left → right)
 x ──▶ f₁ ──▶ a₁ ──▶ f₂ ──▶ a₂ ──▶ … ──▶ ŷ ──▶ L
                                              │
                                              │  seed: ∂L/∂ŷ
 BACKWARD (gradient, right → left)            ▼
 ∂L/∂x ◀── f₁ ◀── ∂L/∂a₁ ◀── f₂ ◀── … ◀── ∂L/∂ŷ
```

</details>

The backward sweep starts from the loss (the only place a gradient can be seeded —
`∂L/∂ŷ`) and multiplies in each layer's local derivative as it walks toward the
input. The running quantity `grad` is the partial product of chain-rule factors so
far. At each layer, `grad` is exactly `∂L/∂(that layer's output)`.

Each layer's `backward(grad)` performs three jobs:

1. **Receive** `∂L/∂(output)` — the incoming `grad`.
2. **Produce parameter gradients** `∂L/∂(its W, b, …)` and store them (for the
   optimizer).
3. **Return** `∂L/∂(input)` — the `grad` for the layer before it, keeping the
   chain going.

Jobs 2 and 3 are the **parameter-grad / input-grad split**: every parametric layer
emits gradients for the optimizer to consume *and* a gradient to pass further back.

> **In code:** `nn/model.py` → `Sequential.backward` walks the layers in reverse,
> threading `grad` through each `layer.backward(grad)`.

---

## 5. Worked example: the Dense layer derivative

A dense layer computes `Z = X W + b`. Suppose the backward pass hands it
`dZ = ∂L/∂Z` (shape `N×m`, same as `Z`). We derive all three gradients from the
scalar definition `Zᵢⱼ = Σₖ Xᵢₖ Wₖⱼ + bⱼ`.

**(a) Gradient w.r.t. the weights `W`** — used to update `W`:

$$\begin{aligned}
\frac{\partial L}{\partial W_{kj}} &= \sum_i \frac{\partial L}{\partial Z_{ij}}\frac{\partial Z_{ij}}{\partial W_{kj}} &&(W_{kj}\text{ touches every sample }i)\\
&= \sum_i dZ_{ij}\,X_{ik} &&\text{since }\partial Z_{ij}/\partial W_{kj}=X_{ik}\\
&= (X^{\top} dZ)_{kj}
\end{aligned}$$

$$\therefore\quad dW = X^{\top} dZ\qquad\text{shape }(n, m)\ \checkmark\ \text{— matches }W$$

**(b) Gradient w.r.t. the bias `b`** — used to update `b`:

`bⱼ` is added to every sample `i`, so it accumulates over the batch:

$$\frac{\partial L}{\partial b_j}=\sum_i \frac{\partial L}{\partial Z_{ij}}\frac{\partial Z_{ij}}{\partial b_j}=\sum_i dZ_{ij}\cdot 1
\qquad\therefore\quad db=\textstyle\sum_i dZ_i\quad\text{shape }(m,)\ \checkmark$$

**(c) Gradient w.r.t. the input `X`** — passed back to the previous layer:

$$\begin{aligned}
\frac{\partial L}{\partial X_{ik}} &= \sum_j \frac{\partial L}{\partial Z_{ij}}\frac{\partial Z_{ij}}{\partial X_{ik}}\\
&= \sum_j dZ_{ij}\,W_{kj} &&\text{since }\partial Z_{ij}/\partial X_{ik}=W_{kj}\\
&= (dZ\,W^{\top})_{ik}
\end{aligned}$$

$$\therefore\quad dX = dZ\,W^{\top}\qquad\text{shape }(N, n)\ \checkmark\ \text{— matches }X$$

Three clean matrix expressions:

$$dW = X^{\top} dZ,\qquad db = \textstyle\sum_i dZ_i,\qquad dX = dZ\,W^{\top}$$

- `dW`, `db` — parameter gradients the optimizer consumes
- `dX` — the input gradient that keeps the chain going

A good sanity habit: **the gradient of a tensor always has the same shape as the
tensor itself.** `dW` matches `W`, `dX` matches `X`. If your shapes don't match,
your transpose or your multiply order is wrong.

Every parametric layer follows this same pattern. `BatchNorm`'s notorious 3-term
backward is just this idea applied to a trickier function — see
[`06-layers.md`](06-layers.md).

> **In code:** `nn/layers.py` → `Dense.backward` (`dW = X.T @ grad`,
> `db = grad.sum(0)`, returns `grad @ W.T`).

---

## 6. Where the chain is seeded: the loss

The backward sweep cannot start without `∂L/∂ŷ`. That seed is produced by the loss
function's backward. Two examples whose clean forms make training tractable:

$$\text{MSE:}\quad \frac{\partial L}{\partial \hat{y}}=\frac{2(\hat{y}-y)}{M}
\qquad
\text{Softmax + Cross-Entropy:}\quad \frac{\partial L}{\partial z}=\frac{\hat{y}-y}{N}$$

The full derivations live in [`05-losses.md`](05-losses.md). The point here is
only that the loss is the **origin** of the gradient flow; everything else
multiplies onto this seed.

> **In code:** `nn/loss.py` → each loss's `backward()` returns the seed `∂L/∂ŷ`.

---

## 7. Verifying a backward pass: the gradient check

Analytical gradients are easy to get subtly wrong (a missing transpose, a wrong
axis). The gold-standard check compares them against a **numerical gradient** from
centered finite differences:

$$\frac{\partial L}{\partial \theta_i}\approx \frac{L(\theta+\varepsilon e_i)-L(\theta-\varepsilon e_i)}{2\varepsilon}$$

This is `O(ε²)` accurate (the first-order error terms cancel — see the gradient
checking section of [`10-training-pipeline.md`](10-training-pipeline.md)). If the
analytical and numerical gradients agree to ~6 decimal places, the backward pass
is correct. This is how every layer, activation, and loss in the library is
validated.

> **In code:** `tests/grad_check.py` (`numerical_grad`, `rel_error`);
> `examples/01_single_neuron.py` does the same check by hand.

---

## Key takeaways

- Backprop = the chain rule applied to a function composition, computing
  `∂L/∂θ` for every parameter in one backward sweep.
- Each factor in the chain is a **local** derivative owned by one component; that
  locality is what makes the layers modular.
- **Reverse mode** is used because the loss is scalar: cost scales with the number
  of outputs (one), not parameters (millions).
- A layer's `backward` receives `∂L/∂output`, emits parameter gradients, and
  returns `∂L/∂input` — the parameter-grad / input-grad split.
- The Dense layer's gradients are `dW = XᵀdZ`, `db = Σ dZ`, `dX = dZWᵀ`; a
  gradient always has the same shape as the thing it differentiates.
- The loss seeds the sweep with `∂L/∂ŷ`; numerical gradient checking proves the
  whole thing correct.

## See also

- [`../backpropagation.md`](../backpropagation.md) — the same story anchored to the
  library's `Sequential`, loss, and optimizer code.
- [`01-forward-pass.md`](01-forward-pass.md) — the cached forward values the
  backward pass consumes.
- [`05-losses.md`](05-losses.md) — where the gradient is seeded.
- [`06-layers.md`](06-layers.md) — the BatchNorm backward, a harder example.
- **In code:** `nn/model.py` (`Sequential.backward`), `nn/layers.py`
  (`Dense.backward`), `nn/loss.py`, `tests/grad_check.py`.
- [`../glossary.md`](../glossary.md) — backpropagation, gradient, gradient check.
