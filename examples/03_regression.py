"""
Example 03: Sine Wave Regression
==================================

Regression: the output is a real number, not a probability.

We'll teach a neural network to learn f(x) = sin(x) + noise
using only x values as input.

This example demonstrates:
  1. Output layer with no activation (Identity / Linear)
  2. MSE loss for regression
  3. The effect of Batch Normalization on training stability
  4. How a network can approximate a non-linear function

Architecture:
  Dense(1→64) → Tanh → Dense(64→64) → Tanh → Dense(64→1)  [no final activation]
  Loss: MSE
  Optimizer: Adam

Theory: docs/theory/05-losses.md §2 (MSE / regression), docs/theory/06-layers.md
        §2 (BatchNorm); case study in docs/theory/10-training-pipeline.md §6.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from nn import Sequential, Dense, Tanh, BatchNorm1d, MSE, Adam

print("=" * 65)
print("  EXAMPLE 03 — Sine Wave Regression")
print("=" * 65)

# ─── Dataset ──────────────────────────────────────────────────────────────
np.random.seed(0)
N = 300
x_all = np.linspace(0, 2 * np.pi, N).reshape(-1, 1)   # (300, 1)
y_all = np.sin(x_all) + 0.1 * np.random.randn(N, 1)   # (300, 1) with noise

# Train/test split (first 80% train, last 20% test)
split = int(0.8 * N)
shuffle_idx = np.random.permutation(N)
x_train, y_train = x_all[shuffle_idx[:split]], y_all[shuffle_idx[:split]]
x_test,  y_test  = x_all[shuffle_idx[split:]], y_all[shuffle_idx[split:]]

print(f"\n  Dataset: {N} samples of sin(x) + N(0, 0.1) noise")
print(f"  Train: {split} samples | Test: {N-split} samples")
print(f"  Input range: [0, 2π] ≈ [0, {2*np.pi:.2f}]")

# ─── Model ────────────────────────────────────────────────────────────────
print("\n── Model A: Standard MLP with Tanh ─────────────────────────")
print()
print("  Dense(1→64) → Tanh → Dense(64→64) → Tanh → Dense(64→1)")
print()
print("  Key points:")
print("  - Tanh output ∈ (-1, 1) suits sin(x) ∈ (-1, 1) well")
print("  - No final activation — output can be any real number")
print("  - MSE loss measures mean squared deviation from target")
print()

np.random.seed(42)
model_a = Sequential([
    Dense(1, 64, initializer='xavier'),
    Tanh(),
    Dense(64, 64, initializer='xavier'),
    Tanh(),
    Dense(64, 1, initializer='xavier'),
])
criterion_a = MSE()
optimizer_a = Adam(model_a, lr=0.005)

def get_batches(X, Y, batch_size, shuffle=True):
    """Mini-batch iterator."""
    N = X.shape[0]
    idx = np.random.permutation(N) if shuffle else np.arange(N)
    for i in range(0, N, batch_size):
        batch_idx = idx[i:i + batch_size]
        yield X[batch_idx], Y[batch_idx]

EPOCHS     = 500
BATCH_SIZE = 32

print(f"  {'Epoch':>6}  {'Train MSE':>10}  {'Test MSE':>9}")
print(f"  {'-'*6}  {'-'*10}  {'-'*9}")

train_losses_a = []
test_losses_a  = []

for epoch in range(EPOCHS + 1):
    model_a.train()
    epoch_loss = 0.0
    n_batches = 0

    for bx, by in get_batches(x_train, y_train, BATCH_SIZE):
        pred = model_a.forward(bx)
        loss = criterion_a.forward(pred, by)
        grad = criterion_a.backward()
        model_a.backward(grad)
        optimizer_a.step()
        epoch_loss += loss
        n_batches  += 1

    # Record train/test loss every epoch (used for the loss-curve plot below)
    model_a.eval()
    train_loss_avg = epoch_loss / n_batches
    test_loss = criterion_a.forward(model_a.forward(x_test), y_test)
    train_losses_a.append(train_loss_avg)
    test_losses_a.append(test_loss)

    if epoch % 100 == 0:
        print(f"  {epoch:>6}  {train_loss_avg:>10.5f}  {test_loss:>9.5f}")

# Final evaluation
model_a.eval()
final_pred_train = model_a.forward(x_train)
final_pred_test  = model_a.forward(x_test)
final_train_mse  = float(np.mean((final_pred_train - y_train)**2))
final_test_mse   = float(np.mean((final_pred_test  - y_test )**2))
print(f"\n  Final Train MSE: {final_train_mse:.5f}")
print(f"  Final Test  MSE: {final_test_mse:.5f}")

# ─── Model B: With Batch Normalization ────────────────────────────────────
print("\n── Model B: MLP + Batch Normalization ───────────────────────")
print()
print("  Dense(1→64) → BatchNorm1d(64) → Tanh → Dense(64→64) → BatchNorm1d(64) → Tanh → Dense(64→1)")
print()
print("  What BatchNorm does:")
print("  - Normalizes pre-activations → keeps activations out of saturation zone")
print("  - Reduces sensitivity to initialization and learning rate")
print("  - Acts as mild regularization (batch statistics add noise)")
print()
print("  Watch the training-curve plot: on THIS problem BatchNorm is actually")
print("  noisier and a bit worse. With only 1 input feature and small batches,")
print("  the per-batch mean/variance are very noisy, and that noise hurts more")
print("  than the normalization helps. BatchNorm pays off on deeper, wider")
print("  networks (e.g. MNIST) — a good reminder that techniques are tools,")
print("  not universal wins.")
print()

np.random.seed(42)
model_b = Sequential([
    Dense(1, 64, initializer='xavier'),
    BatchNorm1d(64),
    Tanh(),
    Dense(64, 64, initializer='xavier'),
    BatchNorm1d(64),
    Tanh(),
    Dense(64, 1, initializer='xavier'),
])
criterion_b = MSE()
optimizer_b = Adam(model_b, lr=0.005)

print(f"  {'Epoch':>6}  {'Train MSE':>10}  {'Test MSE':>9}")
print(f"  {'-'*6}  {'-'*10}  {'-'*9}")

train_losses_b = []
test_losses_b  = []

for epoch in range(EPOCHS + 1):
    model_b.train()
    epoch_loss = 0.0
    n_batches = 0

    for bx, by in get_batches(x_train, y_train, BATCH_SIZE):
        pred = model_b.forward(bx)
        loss = criterion_b.forward(pred, by)
        grad = criterion_b.backward()
        model_b.backward(grad)
        optimizer_b.step()
        epoch_loss += loss
        n_batches  += 1

    # Record train/test loss every epoch (used for the loss-curve plot below)
    model_b.eval()
    train_loss_avg = epoch_loss / n_batches
    test_loss = criterion_b.forward(model_b.forward(x_test), y_test)
    train_losses_b.append(train_loss_avg)
    test_losses_b.append(test_loss)

    if epoch % 100 == 0:
        print(f"  {epoch:>6}  {train_loss_avg:>10.5f}  {test_loss:>9.5f}")

model_b.eval()
final_pred_b_test = model_b.forward(x_test)
final_test_mse_b  = float(np.mean((final_pred_b_test - y_test)**2))
print(f"\n  Final Test MSE (BatchNorm): {final_test_mse_b:.5f}")
print(f"  Final Test MSE (Standard):  {final_test_mse:.5f}")

# ─── Visualization ────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x_vis = np.linspace(0, 2*np.pi, 500).reshape(-1, 1)

    model_a.eval()
    model_b.eval()
    y_vis_a = model_a.forward(x_vis)
    y_vis_b = model_b.forward(x_vis)
    y_true_vis = np.sin(x_vis)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5))

    for ax, y_vis, title in [
        (axes[0], y_vis_a, 'MLP (Tanh only)'),
        (axes[1], y_vis_b, 'MLP + Batch Normalization'),
    ]:
        ax.scatter(x_train, y_train, s=5, alpha=0.4, color='gray', label='Train data')
        ax.scatter(x_test,  y_test,  s=5, alpha=0.6, color='orange', label='Test data')
        ax.plot(x_vis, y_true_vis, 'g--', lw=2, label='True sin(x)')
        ax.plot(x_vis, y_vis, 'b-', lw=2, label='NN prediction')
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.legend(fontsize=9)

    # Panel 3: training curves — shows BatchNorm converging faster / lower
    ax = axes[2]
    epochs = range(len(train_losses_a))
    ax.plot(epochs, train_losses_a, color='tab:blue',   lw=1.5, label='Train (no BN)')
    ax.plot(epochs, test_losses_a,  color='tab:blue',   lw=1.5, ls='--', label='Test  (no BN)')
    ax.plot(epochs, train_losses_b, color='tab:red',    lw=1.5, label='Train (BatchNorm)')
    ax.plot(epochs, test_losses_b,  color='tab:red',    lw=1.5, ls='--', label='Test  (BatchNorm)')
    ax.set_yscale('log')
    ax.set_title('Training Curves (log scale)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE')
    ax.legend(fontsize=9)

    plt.suptitle('Sine Wave Regression — Neural Network Approximation', fontsize=13)
    plt.tight_layout()
    plt.savefig('regression_sine.png', dpi=100, bbox_inches='tight')
    print("\n  Plot saved to regression_sine.png")
    plt.close()
except ImportError:
    print("\n  (Install matplotlib to see regression plots)")
