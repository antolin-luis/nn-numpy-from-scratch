# The Neuron and the Network

This is where everything starts: a single artificial neuron, what it computes,
and why stacking many of them — with a non-linear twist between layers — turns a
trivial linear model into a universal function approximator. No code here; just
the objects the rest of the library is built from.

---

## 1. The artificial neuron

An artificial neuron takes a vector of inputs `x = (x₁, …, xₙ)`, weights each one,
adds a bias, and produces a single number. That number is then passed through an
**activation function** `f`:

<p align="center">
  <img src="../figures/diagrams/neuron.svg" alt="A single neuron: weighted inputs plus a bias are summed into a pre-activation z, then passed through an activation f" width="560">
</p>

<details><summary>Text version</summary>

```
            w₁
   x₁ ──────────┐
            w₂   │
   x₂ ──────────┤
            ...  ├──▶  z = w₁x₁ + w₂x₂ + … + wₙxₙ + b  ──▶  a = f(z)
            wₙ   │
   xₙ ──────────┘
                 b (bias, always-on input)
```

</details>

Written compactly with a dot product:

$$z = \mathbf{w}^{\top}\mathbf{x} + b \quad(\textit{pre-activation / logit}),
\qquad a = f(z) \quad(\textit{activation — the neuron's output})$$

- **Weights `w`** decide how much each input matters (and its sign).
- **Bias `b`** shifts the activation threshold, letting the neuron fire even when
  all inputs are zero. It is the `+b` that lets the decision boundary sit
  anywhere, not just through the origin.
- **Activation `f`** introduces non-linearity (see §4 and the activations chapter).

### The biological analogy — and its limits

The name borrows from biology: dendrites collect signals (inputs), the cell body
sums them (the weighted sum), and the axon fires if the sum crosses a threshold
(the activation). The analogy is motivational only. Real neurons are spiking,
stochastic, and far more complex; the artificial neuron is just a weighted sum
followed by a smooth-ish non-linearity, chosen because it is differentiable and
cheap, not because it is biologically faithful.

### The perceptron

The earliest version, the **perceptron** (Rosenblatt, 1958), used a hard step
function as `f`: output `1` if `z > 0`, else `0`. It can learn any
**linearly separable** decision boundary — a single straight cut through the
input space. Its fatal limitation (famously XOR, see §4) is exactly what motivates
non-linear activations and multiple layers. Modern neurons replace the
non-differentiable step with smooth functions (sigmoid, ReLU, …) so that gradients
exist and the network can be trained by gradient descent.

---

## 2. A layer is neurons in parallel

A single neuron emits one number. To emit `m` numbers we run `m` neurons side by
side on the **same** input `x`, each with its own weight vector and bias. Collect
their weight vectors as the columns of a matrix `W` and their biases into a vector
`b`, and the whole layer is one matrix expression:

$$\underbrace{x}_{(1\times n)}\;\underbrace{W}_{(n\times m)}+\underbrace{b}_{(m,)}=\underbrace{z}_{(1\times m)},
\qquad z_j=\textstyle\sum_k x_k W_{kj}+b_j$$

Processing a whole **batch** of `N` samples at once just stacks the inputs as rows:

$$\underbrace{X}_{(N\times n)}\;\underbrace{W}_{(n\times m)}+\underbrace{b}_{(m,)}=\underbrace{Z}_{(N\times m)},
\qquad Z_{ij}=\text{pre-activation of sample }i\text{ at neuron }j$$

This `(batch, features)` convention — rows are samples, columns are features — is
used everywhere in the library. A layer that computes `Z = XW + b` is called a
**fully-connected**, **dense**, or **linear** layer.

> **In code:** `nn/layers.py` → `Dense` (the neuron, the layer, and `Z = X @ W + b`).

---

## 3. A network is a composition of layers

Stack layers so that each one's output is the next one's input. With activations
`f` between linear maps, a 2-layer network looks like:

<p align="center">
  <img src="../figures/diagrams/net-composition.svg" alt="A 2-layer network: input x through affine W1,b1 then activation f, then affine W2,b2 then activation f, producing the output" width="720">
</p>
<p align="center">
  <img src="../figures/diagrams/fully-connected.svg" alt="Fully-connected graph: 2 inputs, 3 hidden units, 1 output, every input wired to every hidden unit" width="460">
</p>

<details><summary>Text version</summary>

```
        Layer 1              Layer 2
 x ──▶ [W₁,b₁] ──▶ f ──▶ a₁ ──▶ [W₂,b₂] ──▶ f ──▶ ŷ
        affine    act         affine    act

 ASCII graph (2 inputs → 3 hidden → 1 output):

   x₁ ──┐ ┌─▶(h₁)─┐
        ╳         ├─▶(ŷ)
   x₂ ──┘ ├─▶(h₂)─┤
          └─▶(h₃)─┘
   (every input connects to every hidden unit — "fully connected")
```

</details>

Mathematically the network is a **function composition**:

$$\hat{y} = f_2\big(W_2\,f_1(W_1 x + b_1) + b_2\big)$$

The "deep" in deep learning just means many such functions composed together.
This compositional view is the key to training: because the network is a chain of
functions, its gradient is a chain of derivatives (the chain rule), which is
exactly what backpropagation computes.

> **In code:** `nn/model.py` → `Sequential` (chains the layers in order).

---

## 4. Why non-linearity is non-negotiable

Suppose we drop the activations and stack purely linear layers:

$$\hat{y} = W_3\big(W_2(W_1 x)\big) = (W_3 W_2 W_1)\,x = W x$$

The product `W₃W₂W₁` is just another matrix `W`. **Any number of stacked linear
layers collapses into a single linear layer.** A 100-layer linear network is no
more expressive than one neuron with no activation — it can only draw straight
decision boundaries.

The classic demonstration is **XOR**:

<p align="center">
  <img src="../figures/plots/xor-problem.svg" alt="The four XOR points: (0,1) and (1,0) are class 1, (0,0) and (1,1) are class 0 — no straight line separates them" width="420">
</p>

<details><summary>Text version</summary>

```
 x₂
  1 │  ●(0,1)→1      ○(1,1)→0
    │
  0 │  ○(0,0)→0      ●(1,0)→1
    └──────────────────────── x₁
       0              1

  No single straight line separates the ● (class 1) from the ○ (class 0).
  A linear model tops out around 75% accuracy (it can get 3 of 4 points).
```

</details>

Insert a non-linear activation (e.g. ReLU) between two layers and the network can
**bend** its decision boundary, solving XOR exactly. The non-linearity is what
breaks the collapse in the equation above: `f(W₁x)` is not linear in `x`, so
`W₂f(W₁x)` cannot be folded back into a single matrix.

### Universal Approximation Theorem

This is not just an XOR trick. The **Universal Approximation Theorem** (Cybenko
1989; Hornik 1991) states:

> A feedforward network with a single hidden layer containing a finite number of
> neurons and a non-constant, bounded, continuous activation function can
> approximate any continuous function on a compact subset of ℝⁿ to arbitrary
> accuracy, given enough hidden units.

Two caveats worth knowing:

- It is an **existence** result. It guarantees that suitable weights exist; it
  says nothing about how many neurons you need or whether gradient descent will
  find them.
- "One wide hidden layer is enough in principle" does **not** mean it is
  efficient. In practice **depth** buys exponential representational efficiency:
  deep networks express many useful functions with far fewer total neurons than a
  single huge layer would need.

The activation function is therefore the ingredient that upgrades a network from
"fancy linear regression" to "universal approximator."

> **In code:** `nn/activations.py` (the non-linearities `f`);
> `examples/02_xor.py` runs the linear-vs-hidden-layer XOR comparison.

---

## Key takeaways

- A neuron computes `z = wᵀx + b` then `a = f(z)`; weights scale inputs, the bias
  shifts the threshold, the activation adds non-linearity.
- A dense layer is `m` neurons in parallel: `Z = XW + b`, with the
  `(batch, features)` convention used throughout the library.
- A network is a composition of layers; "deep" = many compositions.
- Without non-linear activations, stacked linear layers collapse to one linear
  layer (`W₃W₂W₁ = W`) and cannot solve problems like XOR.
- With non-linearity, the Universal Approximation Theorem guarantees the network
  can approximate any continuous function — though depth makes this efficient in
  practice.

## See also

- [`01-forward-pass.md`](01-forward-pass.md) — how data flows through the
  composition to produce a prediction.
- [`03-activations.md`](03-activations.md) — the non-linear functions `f` that
  break the linear collapse.
- [`02-backpropagation.md`](02-backpropagation.md) — how the chain rule
  differentiates the composition.
- **In code:** `nn/layers.py` (`Dense`), `nn/model.py` (`Sequential`),
  `nn/activations.py`, `examples/02_xor.py`.
- [`../glossary.md`](../glossary.md) — quick definitions (neuron, bias, logit, …).
