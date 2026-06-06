# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A from-scratch implementation of neural networks using only NumPy — no deep learning frameworks. Covers everything from a single neuron to MNIST classification at ~98% accuracy.

## Commands

The project is managed with **uv**. Prefix Python invocations with `uv run`.

```bash
# Run all examples
uv run python main.py

# Run specific examples
uv run python main.py 1        # single neuron + gradient check
uv run python main.py 2        # XOR problem
uv run python main.py 3        # sine regression
uv run python main.py 4        # MNIST (~98% accuracy, downloads ~11MB on first run)

# Run a single example directly
uv run python examples/02_xor.py

# Run the gradient-check test suite
uv run pytest -q
```

## Architecture

```
nn/
  initializers.py    # zeros, xavier_uniform, xavier_normal, he_normal
  activations.py     # ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, Linear
  layers.py          # Dense (with optional L2), Dropout, BatchNorm1d
  loss.py            # MSE, BinaryCrossEntropy, CategoricalCrossEntropy, one_hot()
  optimizers.py      # SGD, SGDMomentum, RMSProp, Adam
  schedulers.py      # StepLR, ExponentialLR
  model.py           # Sequential
  __init__.py        # re-exports everything above

examples/
  01_single_neuron.py   # raw NumPy, no classes, gradient check demo
  02_xor.py             # linear vs non-linear classifier comparison
  03_regression.py      # sine wave, MSE, BatchNorm comparison + loss curves
  04_mnist.py           # full pipeline, 98%+ test accuracy

tests/
  grad_check.py         # numerical-gradient helpers (numerical_grad, rel_error)
  test_activations.py   # gradient-checks every activation
  test_layers.py        # gradient-checks Dense / BatchNorm1d / Dropout
  test_losses.py        # gradient-checks every loss
  test_optimizers.py    # optimizer + scheduler behavior

docs/
  backpropagation.md    # end-to-end reverse-mode autodiff narrative
  glossary.md           # term definitions

data/
  mnist.npz             # downloaded on first run of example 04
```

## Layer / Activation interface

Every layer and activation class exposes:

```python
layer.forward(x)       # stores cache, returns output
layer.backward(grad)   # fills layer.grads, returns ∂L/∂input
layer.params           # dict {'W': ..., 'b': ...}  (empty {} for activations)
layer.grads            # dict same keys as params
layer.training         # bool — Dropout and BatchNorm1d use this
```

`Sequential` chains layers; its `parameters()` method returns a list of `(layer, name)` pairs that optimizers iterate over.

## Key design decisions

- **Fused Softmax + CrossEntropy**: `CategoricalCrossEntropy` takes raw logits, not probabilities. The fused gradient `(ŷ - y)/N` is simpler and more numerically stable than computing them separately.
- **Inverted dropout**: `Dropout` scales activations by `1/keep_prob` during training so test-time forward passes need no modification.
- **BatchNorm backward**: uses the 3-term formula `(1/(N·σ)) * [N·dx̂ - Σ(dx̂) - x̂·Σ(dx̂·x̂)]` — derived in the docstring.
- **Adam bias correction**: implemented correctly with `(1 - β^t)` denominator; the derivation via geometric series is in `optimizers.py`.
- **MSE normalization**: `forward` uses `np.mean` (averages over all `batch × outputs` elements), so `backward` divides by `self._diff.size`, not just the batch size — matching PyTorch's `reduction='mean'`. Identical for single-output regression, but the distinction matters for multi-output targets.
- **L2 / dropout / BatchNorm are gradient-only where noted**: `Dense(l2=λ)` folds `λ·W` into `dW` (the reported loss excludes the penalty term); this is the common teaching simplification and does not change parameter updates.
