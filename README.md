# Neural Networks from Scratch

A complete neural network library built with nothing but NumPy.
No TensorFlow. No PyTorch. No magic.

The goal is deep understanding: every forward pass, every gradient, every weight update is written out explicitly and derived mathematically in the source code comments.

---

## Learning Path

Work through the material in this order. Each step builds on the previous one.

---

### Step 1 — Run Example 01 and read it line by line

```bash
uv run python examples/01_single_neuron.py
```

**What you'll see:** A single neuron computing `z = w₁x₁ + w₂x₂ + b`, then `a = σ(z)`, then the loss. Every intermediate value is printed. The backward pass shows each partial derivative step by step. A numerical gradient check proves the math is correct.

**What to read next:** Open `examples/01_single_neuron.py` and read it alongside the output. This is the core loop that every neural network runs — forward, backward, update.

**Key insight:** The chain rule `∂L/∂w = (∂L/∂a)·(∂a/∂z)·(∂z/∂w)` is not magic. It's just multiplication of derivatives. Once you see it for one neuron, the rest of the library is the same idea applied at scale.

---

### Step 2 — Understand why non-linearity is necessary

```bash
uv run python examples/02_xor.py
```

**What you'll see:** A linear model trains for 5000 epochs on XOR and plateaus around 50% accuracy (75% at best — a single line can separate at most 3 of the 4 points). A two-layer network solves it with 100% accuracy.

**Why this matters:** Stacking linear layers is mathematically equivalent to a single linear layer — `W₃(W₂(W₁x)) = Wx`. Activations like ReLU break this collapse, giving the network the ability to approximate any function (Universal Approximation Theorem).

**What to read next:** `nn/activations.py`. Read the `ReLU` and `Sigmoid` classes. The docstrings explain why ReLU beats Sigmoid for deep networks (the vanishing gradient problem).

---

### Step 3 — Understand the building blocks

Read these files in order. Don't rush — the comments contain the actual lecture.

| File | What to focus on |
|---|---|
| `nn/initializers.py` | Why `std = sqrt(2/fan_in)` for ReLU — the variance derivation |
| `nn/activations.py` | The backward pass for each activation — derive them yourself before reading |
| `nn/layers.py` | The `Dense` backward derivation (`dW = Xᵀ@dZ`, `dX = dZ@Wᵀ`) and the BatchNorm 3-term formula |
| `nn/loss.py` | The fused Softmax+CrossEntropy gradient — why it simplifies to `(ŷ - y)/N` |
| `nn/optimizers.py` | Adam — read the bias-correction proof (geometric series argument) |
| `nn/schedulers.py` | `StepLR` / `ExponentialLR` — how and why to decay the learning rate over training |
| `nn/model.py` | How Sequential chains forward left-to-right and backward right-to-left |

---

### Step 4 — Regression (continuous output)

```bash
uv run python examples/03_regression.py
```

**What you'll see:** A network learning `sin(x)` from noisy data. Then the same network with Batch Normalization added, plus training-curve plots comparing how fast each converges.

**Key differences from classification:**
- Output layer has no activation (Identity) — the network can output any real number
- Loss is MSE, not cross-entropy
- The backward pass for MSE is `2(ŷ - y)/M` (M = total number of predictions averaged) — much simpler

---

### Step 5 — Full classification pipeline

```bash
uv run python examples/04_mnist.py
```

**What you'll see:** MNIST downloaded, preprocessed, trained for 20 epochs, evaluated at ~98% accuracy (≥97% target). Includes per-class accuracy and a confusion analysis showing which digits the network confuses most (2↔7, 9↔4 are classic).

**What to understand here:**
- Why we normalize pixels to [0, 1]
- Why labels are one-hot encoded
- How mini-batch training works (random shuffling, batch iteration)
- How `model.eval()` vs `model.train()` changes Dropout and BatchNorm behavior

---

## Concepts

For the big-picture story that ties the per-file derivations together:

- [`docs/backpropagation.md`](docs/backpropagation.md) — reverse-mode autodiff end to end: how the chain rule, `Sequential.backward`, the loss, and the optimizer fit into one training step.
- [`docs/glossary.md`](docs/glossary.md) — quick definitions of every term used in the code (logit, pre-activation, fan-in, saturation, EMA, …).

## Verifying the math

Every backward pass in the library is checked against a numerical gradient
(the same finite-difference technique demonstrated in Step 1):

```bash
uv run pytest -q
```

`tests/grad_check.py` holds the reusable helpers; the `test_*.py` files
gradient-check each activation, layer, and loss, and verify the optimizers and
LR schedulers behave. This suite is itself learning material — it shows *how* to
prove a backward pass correct rather than trusting it.

## How to go deeper

Once you've read the code and run the examples, try these modifications:

**Easy:**
- Change the XOR hidden layer size from 4 to 2. Does it still converge? Why?
- Switch the MNIST optimizer from Adam to SGD. How many more epochs does it need?
- Add a third hidden layer to the sine regression network.

**Medium** (these now ship in the library — read the implementation, then try using them):
- `LeakyReLU` (`f(x) = x if x > 0 else α·x`, fixes dying ReLU) — see `nn/activations.py`. Swap it into the XOR or MNIST model.
- Learning-rate decay — `StepLR` / `ExponentialLR` in `nn/schedulers.py`. Wrap your optimizer and call `scheduler.step()` once per epoch.
- L2 weight regularization (`dW += λ·W`) — pass `Dense(..., l2=1e-4)`; see the derivation in `nn/layers.py`. Watch the MNIST train/test gap shrink.

**Hard:**
- Read the gradient check for `BatchNorm1d` in `tests/test_layers.py` (the trickiest backward pass here), then write one for a layer of your own
- Implement a simple CNN layer (Conv2d with `np.lib.stride_tricks`)
- Build an RNN cell: `h_t = tanh(W_hh · h_{t-1} + W_xh · x_t + b)`

---

## Suggested reading (external)

These pair naturally with this code:

- **3Blue1Brown "Neural Networks" series** — visual intuition for everything here
- **CS231n Stanford notes** — `karpathy.github.io/neuralnets` — especially the backprop section
- **"The Matrix Calculus You Need For Deep Learning"** (Parr & Howard) — the math behind the Dense backward pass
- **Kingma & Ba 2015 (Adam paper)** — 8 pages, very readable, the bias-correction section maps directly to `optimizers.py`

---

## Quick reference

```python
from nn import Sequential, Dense, ReLU, Sigmoid, Dropout
from nn import BinaryCrossEntropy, CategoricalCrossEntropy, MSE, one_hot
from nn import Adam, SGD

# Build a model
model = Sequential([
    Dense(784, 256),        # He init by default (good for ReLU)
    ReLU(),
    Dropout(keep_prob=0.8),
    Dense(256, 10),
])

# Training loop
criterion = CategoricalCrossEntropy()  # takes raw logits, handles softmax internally
optimizer = Adam(model, lr=1e-3)

model.train()
logits = model.forward(x_batch)
loss   = criterion.forward(logits, y_onehot_batch)
grad   = criterion.backward()
model.backward(grad)
optimizer.step()

# Evaluation
model.eval()                           # disables Dropout, uses BatchNorm running stats
predictions = model.forward(x_test)
```

Optional building blocks:

```python
from nn import LeakyReLU, BatchNorm1d, StepLR, ExponentialLR

model = Sequential([
    Dense(784, 256, l2=1e-4),          # L2 weight regularization (dW += λ·W)
    BatchNorm1d(256),
    LeakyReLU(alpha=0.01),             # leaks a small gradient for x < 0
    Dense(256, 10, l2=1e-4),
])

optimizer = Adam(model, lr=1e-3)
scheduler = StepLR(optimizer, step_size=10, gamma=0.5)   # ×0.5 every 10 epochs
# ... after each epoch:
scheduler.step()
```
