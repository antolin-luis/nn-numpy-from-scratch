"""
Example 04: MNIST Digit Classification
========================================

MNIST: 70,000 handwritten digit images (28×28 pixels, 10 classes 0-9).
This is the "Hello World" of deep learning.

We build a multi-layer perceptron (MLP) and train it to classify digits.
Target: ≥97% test accuracy in ≤20 epochs.

Architecture:
  Dense(784→256) → ReLU → Dropout(keep=0.8) → Dense(256→128) → ReLU → Dense(128→10)
  Loss: CategoricalCrossEntropy (fused with Softmax)
  Optimizer: Adam(lr=1e-3)

Data pipeline:
  - Download MNIST .npz from TensorFlow CDN via urllib (no ML framework needed)
  - Normalize pixels to [0, 1]
  - One-hot encode labels
  - Mini-batch SGD with batch_size=64

Theory: docs/theory/10-training-pipeline.md (the full pipeline; §6 MNIST case
        study) — exercises nearly every chapter (He init, ReLU, Dropout, fused
        softmax+CE, Adam, train/eval mode).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import urllib.request
import numpy as np
from nn import Sequential, Dense, ReLU, Dropout, CategoricalCrossEntropy, Adam, one_hot

print("=" * 65)
print("  EXAMPLE 04 — MNIST Digit Classification")
print("=" * 65)

# ─── Data loading ─────────────────────────────────────────────────────────

MNIST_URL  = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
CACHE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'mnist.npz')

def load_mnist():
    """Download and cache MNIST as a .npz file (native NumPy format)."""
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        print(f"\n  Downloading MNIST from {MNIST_URL}")
        print("  (This is a one-time ~11 MB download, cached to data/mnist.npz)")
        urllib.request.urlretrieve(MNIST_URL, CACHE_PATH)
        print("  Download complete.")
    data = np.load(CACHE_PATH)
    return (data['x_train'], data['y_train']), (data['x_test'], data['y_test'])

print("\n  Loading MNIST...")
try:
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = load_mnist()
except Exception as e:
    print(f"\n  Could not download MNIST: {e}")
    print("  Falling back to synthetic data (random — accuracy will be ~10%)")
    x_train_raw = np.random.randint(0, 255, (60000, 28, 28)).astype(np.uint8)
    y_train_raw = np.random.randint(0, 10, 60000)
    x_test_raw  = np.random.randint(0, 255, (10000, 28, 28)).astype(np.uint8)
    y_test_raw  = np.random.randint(0, 10, 10000)

print(f"  Train samples: {len(x_train_raw)} | Test samples: {len(x_test_raw)}")
print(f"  Image shape: {x_train_raw.shape[1:]} ({x_train_raw.shape[1]*x_train_raw.shape[2]} pixels)")
print(f"  Classes: {len(np.unique(y_train_raw))} digits (0-9)")

# ─── Preprocessing ────────────────────────────────────────────────────────
#
# Flatten: 28×28 → 784
# Normalize: pixel ∈ [0, 255] → [0.0, 1.0]
#   Why normalize? Without it, the dot products in Dense layers would be
#   ~255× larger than with normalized inputs, requiring ~255× smaller weights
#   to compensate. This makes training slow and initialization harder.
#
# One-hot encode labels: integer 3 → [0,0,0,1,0,0,0,0,0,0]
#   Required for CategoricalCrossEntropy which computes y·log(ŷ) element-wise.

x_train = x_train_raw.reshape(-1, 784).astype(np.float64) / 255.0
x_test  = x_test_raw.reshape(-1, 784).astype(np.float64)  / 255.0

y_train = one_hot(y_train_raw.astype(int), num_classes=10)
y_test  = one_hot(y_test_raw.astype(int),  num_classes=10)

print(f"\n  After preprocessing:")
print(f"  x_train: shape={x_train.shape}, range=[{x_train.min():.1f}, {x_train.max():.1f}]")
print(f"  y_train: shape={y_train.shape} (one-hot)")

# ─── Model ────────────────────────────────────────────────────────────────
print("\n── Model Architecture ───────────────────────────────────────")
print()
print("  Dense(784→256)  — 784 inputs (pixels) × 256 neurons")
print("  ReLU")
print("  Dropout(0.8)    — 20% dropout regularization")
print("  Dense(256→128)")
print("  ReLU")
print("  Dense(128→10)   — 10 output logits (one per digit)")
print("  ↓ CategoricalCrossEntropy (fused Softmax + CrossEntropy)")
print()

np.random.seed(42)
model = Sequential([
    Dense(784, 256, initializer='he'),
    ReLU(),
    Dropout(keep_prob=0.8),
    Dense(256, 128, initializer='he'),
    ReLU(),
    Dense(128, 10, initializer='he'),
])
print(model)

criterion = CategoricalCrossEntropy()
optimizer = Adam(model, lr=1e-3)

# ─── Helpers ──────────────────────────────────────────────────────────────

def get_batches(X, Y, batch_size):
    N   = X.shape[0]
    idx = np.random.permutation(N)
    for i in range(0, N, batch_size):
        b = idx[i:i + batch_size]
        yield X[b], Y[b]

def accuracy(model, X, Y_onehot):
    """Accuracy when model is in eval mode."""
    logits = model.forward(X)
    preds  = np.argmax(logits, axis=1)
    labels = np.argmax(Y_onehot, axis=1)
    return float(np.mean(preds == labels))

# ─── Training ─────────────────────────────────────────────────────────────
EPOCHS     = 20
BATCH_SIZE = 64

print(f"\n── Training ({EPOCHS} epochs, batch_size={BATCH_SIZE}) ─────────────────────")
print()
print(f"  {'Epoch':>5}  {'Train Loss':>11}  {'Train Acc':>10}  {'Test Acc':>9}")
print(f"  {'-'*5}  {'-'*11}  {'-'*10}  {'-'*9}")

best_test_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for bx, by in get_batches(x_train, y_train, BATCH_SIZE):
        # Forward
        logits = model.forward(bx)
        loss   = criterion.forward(logits, by)

        # Backward
        grad = criterion.backward()
        model.backward(grad)

        # Update
        optimizer.step()

        total_loss += loss
        n_batches  += 1

    avg_loss = total_loss / n_batches

    # Evaluate (no dropout, use running stats for BatchNorm)
    model.eval()
    train_acc = accuracy(model, x_train, y_train)
    test_acc  = accuracy(model, x_test,  y_test)
    best_test_acc = max(best_test_acc, test_acc)

    print(f"  {epoch:>5}  {avg_loss:>11.4f}  {train_acc*100:>9.2f}%  {test_acc*100:>8.2f}%")

# ─── Final evaluation ─────────────────────────────────────────────────────
print(f"\n  Best test accuracy: {best_test_acc*100:.2f}%")
if best_test_acc >= 0.97:
    print("  ✓ Reached 97% target!")
elif best_test_acc >= 0.95:
    print("  ✓ Good result! (Try more epochs or tune lr to reach 97%)")
else:
    print("  (Try more epochs or add more capacity)")

# ─── Inspect some predictions ─────────────────────────────────────────────
print("\n── Sample Predictions ───────────────────────────────────────")
print()
model.eval()
sample_idx = np.random.choice(len(x_test), 10, replace=False)
sample_x   = x_test[sample_idx]
sample_y   = np.argmax(y_test[sample_idx], axis=1)
logits     = model.forward(sample_x)
preds      = np.argmax(logits, axis=1)

# Get confidence (max softmax probability)
shifted = logits - logits.max(axis=1, keepdims=True)
exp_z   = np.exp(shifted)
probs   = exp_z / exp_z.sum(axis=1, keepdims=True)

print(f"  {'Idx':>4}  {'True':>4}  {'Pred':>4}  {'Confidence':>10}  {'Result':>6}")
print(f"  {'-'*4}  {'-'*4}  {'-'*4}  {'-'*10}  {'-'*6}")
for i, (true_label, pred_label, prob) in enumerate(zip(sample_y, preds, probs)):
    conf   = float(prob.max())
    result = "✓" if true_label == pred_label else "✗"
    print(f"  {sample_idx[i]:>4}  {true_label:>4}  {pred_label:>4}  {conf*100:>9.1f}%  {result:>6}")

# ─── Confusion pattern ────────────────────────────────────────────────────
print("\n── Error Analysis (most common mistakes) ────────────────────")
model.eval()
all_preds  = np.argmax(model.forward(x_test), axis=1)
all_labels = np.argmax(y_test, axis=1)

# Build confusion matrix
confusion = np.zeros((10, 10), dtype=int)
for true, pred in zip(all_labels, all_preds):
    confusion[true, pred] += 1

# Find top mistakes (off-diagonal entries)
mistakes = []
for i in range(10):
    for j in range(10):
        if i != j and confusion[i, j] > 0:
            mistakes.append((confusion[i, j], i, j))
mistakes.sort(reverse=True)

print()
print(f"  {'True':>4}  {'Pred':>4}  {'Count':>5}  (confused digits)")
print(f"  {'-'*4}  {'-'*4}  {'-'*5}")
for count, true_d, pred_d in mistakes[:8]:
    print(f"  {true_d:>4}  {pred_d:>4}  {count:>5}")

# Per-class accuracy
print()
print(f"  Per-class accuracy:")
for cls in range(10):
    cls_total   = confusion[cls].sum()
    cls_correct = confusion[cls, cls]
    print(f"    Digit {cls}: {cls_correct}/{cls_total} = {100*cls_correct/cls_total:.1f}%")
