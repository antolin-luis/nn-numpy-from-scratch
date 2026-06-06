# The Forward Pass

The forward pass is the act of running data through the network to produce a
prediction. It is the easy half of training (the hard half, backpropagation, is
next). This chapter pins down the mechanics — affine maps, activations, shapes,
the `z`-vs-`a` distinction, and the computational graph that the backward pass
will later walk in reverse.

---

## 1. One layer = affine map + activation

Each layer does two things in sequence:

<p align="center">
  <img src="../figures/diagrams/forward-affine-activation.svg" alt="One layer: input X through the affine map Z = XW + b, then the activation A = f(Z), feeding the next layer" width="720">
</p>

<details><summary>Text version</summary>

```
   X ───▶  Z = X W + b  ───▶  A = f(Z)  ───▶ (next layer's input)
           └─ affine ─┘       └─ activation ─┘
```

</details>

- The **affine** step `Z = XW + b` is linear-plus-shift. It mixes features.
- The **activation** step `A = f(Z)` is element-wise and non-linear. It bends.

A full network just repeats this pair. For an `L`-layer network:

$$\begin{aligned}
A^{0} &= X &&\text{(the input is ``activation 0'')}\\
Z^{l} &= A^{l-1} W^{l} + b^{l} &&l = 1,\dots,L\\
A^{l} &= f^{l}(Z^{l})\\
\hat{y} &= A^{L} &&\text{(final activation = prediction)}
\end{aligned}$$

> **In code:** `nn/layers.py` → `Dense.forward` (`x @ W + b`) and the activation
> `forward` in `nn/activations.py`; `nn/model.py` → `Sequential.forward` chains them.

---

## 2. Pre-activation `z` vs activation `a`

Two values live at every layer, and keeping them distinct is essential for the
backward pass:

| Symbol | Name | Definition | Range |
|--------|------|------------|-------|
| `z` | pre-activation / logit | `z = Aᵖʳᵉᵛ W + b` | any real number |
| `a` | activation / output | `a = f(z)` | depends on `f` |

`z` is the raw linear score; `a` is what the next layer sees. The gradient of an
activation is taken with respect to its `z` (e.g. `σ'(z) = σ(z)(1−σ(z))`), so the
backward pass needs to know `z` (or `a`, from which `z`'s derivative can be
recovered). That is why the forward pass **caches** these values — see §4.

---

## 3. Shapes and the batch convention

The library processes a **batch** of samples at once. The unbreakable convention:

```
rows = samples,  columns = features
```

So an input batch of `N` samples each with `n` features is `X : (N, n)`. Tracking
shapes through a layer:

<p align="center">
  <img src="../figures/diagrams/matmul-shapes.svg" alt="Shapes through a Dense layer: X is (N,n), W is (n,m), b is (m,), giving Z and A of shape (N,m)" width="720">
</p>

<details><summary>Text version</summary>

```
   X          W          b           Z          A
 (N, n)  ×  (n, m)  +   (m,)   =    (N, m)  ─f─▶ (N, m)
  batch     weights    bias       pre-act      output
   ×in       in×out    out         batch×out

  Zᵢⱼ = Σₖ Xᵢₖ Wₖⱼ + bⱼ        (sample i, output neuron j)
```

</details>

Worth noting:

- The bias `b` has shape `(m,)` and is **broadcast** across all `N` rows — every
  sample gets the same bias added.
- Batching is not just convenience: it turns thousands of tiny per-sample dot
  products into a few large matrix multiplies, which is what makes training fast
  on real hardware (BLAS / vectorization).
- Shapes are a free correctness check. If the matrix dimensions don't line up,
  the layer is wired wrong.

A worked example (MNIST-sized first layer, batch of 64):

$$\underbrace{X}_{(64,\,784)}\;\underbrace{W}_{(784,\,256)}+\underbrace{b}_{(256,)}=\underbrace{Z}_{(64,\,256)}$$

---

## 4. The computational graph and the cache

A forward pass implicitly builds a **computational graph**: a directed acyclic
graph whose nodes are intermediate values and whose edges are the operations that
produced them.

<p align="center">
  <img src="../figures/diagrams/computational-graph.svg" alt="The forward pass as a computational graph: X and parameters W, b flow through the matmul and activation to produce the prediction and loss" width="720">
</p>

<details><summary>Text version</summary>

```
        W ─┐                       (parameters feed in as graph inputs)
           ▼
  X ─────▶ (·) ──▶ Z ──▶ f ──▶ A ──▶ … ──▶ ŷ ──▶ L
           ▲
        b ─┘
```

</details>

The graph matters because **backpropagation walks it backwards**. To compute a
layer's local gradient on the way back, you need values from the forward pass:

- a `Dense` layer needs its input `X` to form `dW = Xᵀ dZ`;
- a `ReLU` needs the sign of its input `z` to mask the gradient;
- a `Sigmoid`/`Tanh` needs its output `a` because their derivatives are written in
  terms of `a` (`a(1−a)`, `1−a²`);
- `BatchNorm` needs the batch mean, variance, and normalized `x̂`.

So the forward pass **caches** exactly the quantities its own backward pass will
need. This is a classic time/space trade-off: storing activations costs memory but
saves recomputation. "Forward computes and remembers; backward consumes the
memory" is the contract every layer in the library follows.

> **In code:** every `forward` in `nn/layers.py` / `nn/activations.py` stashes its
> cache (e.g. `Dense._cache = x`, `Sigmoid._out`, `BatchNorm1d._cache`) for `backward`.

---

## 5. Inference vs training forward passes

The forward pass is not always identical. Two layers behave differently depending
on whether the network is **training** or doing **inference (evaluation)**:

- **Dropout** randomly zeros activations during training, but passes data through
  untouched at inference.
- **BatchNorm** normalizes using the current batch's statistics during training,
  but uses accumulated running statistics at inference.

Everything else (Dense, ReLU, Sigmoid, …) behaves the same in both modes. The
distinction is covered in the layers and training-pipeline chapters; for now just
note that "the forward pass" has a training flavor and an inference flavor.

> **In code:** `nn/layers.py` → `Dropout.forward` / `BatchNorm1d.forward` branch on
> `self.training`, toggled by `nn/model.py` → `Sequential.train` / `Sequential.eval`.

---

## Key takeaways

- A forward pass alternates affine maps `Z = XW + b` with element-wise
  activations `A = f(Z)`, layer after layer, ending at the prediction `ŷ`.
- Keep `z` (pre-activation, any real number) distinct from `a = f(z)` (the
  output) — the backward pass differentiates activations with respect to `z`.
- The `(batch, features)` convention (rows = samples) holds everywhere; checking
  matrix shapes catches wiring bugs for free.
- The forward pass builds a computational graph and **caches** the intermediate
  values its backward pass will later need — a memory-for-compute trade.
- Dropout and BatchNorm make the forward pass behave differently in training vs
  inference; all other layers do not.

## See also

- [`00-neuron-and-network.md`](00-neuron-and-network.md) — what each layer in the
  chain is.
- [`02-backpropagation.md`](02-backpropagation.md) — walking the cached graph
  backwards to get gradients.
- [`06-layers.md`](06-layers.md) — Dropout and BatchNorm's training/inference
  split in detail.
- **In code:** `nn/model.py` (`Sequential.forward`), `nn/layers.py` (`Dense.forward`).
- [`../glossary.md`](../glossary.md) — forward pass, pre-activation, tensor, batch.
