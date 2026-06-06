"""
Example 02: XOR Problem — Why We Need Hidden Layers
=====================================================

The XOR (exclusive-or) problem is the classic proof that linear classifiers
are fundamentally limited, and that non-linear hidden layers unlock new power.

XOR truth table:
  Input       Output
  (0, 0)  →  0
  (0, 1)  →  1
  (1, 0)  →  1
  (1, 1)  →  0

─── Why linear models fail ───────────────────────────────────────────────────

A linear classifier draws a straight hyperplane: w₁x₁ + w₂x₂ + b = 0.
XOR is NOT linearly separable: no single line can separate 0-class {(0,0),(1,1)}
from 1-class {(0,1),(1,0)}.

Try it: any line that puts (0,0) on the 0-side also puts (1,1) on the wrong side.

─── Why a hidden layer works ─────────────────────────────────────────────────

The Universal Approximation Theorem (Cybenko 1989, Hornik 1991) states that
a neural network with a single hidden layer and enough neurons can approximate
any continuous function to arbitrary precision.

In practice for XOR: 2 hidden neurons suffice. The hidden layer transforms
the input space into a new feature space where the classes ARE linearly separable.

Architecture:
  Dense(2→4) → ReLU → Dense(4→1) → Sigmoid
  Loss: BinaryCrossEntropy
  Optimizer: Adam

Theory: docs/theory/00-neuron-and-network.md §4 (why non-linearity is required;
        the XOR argument); case study in docs/theory/10-training-pipeline.md §6.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from nn import Sequential, Dense, ReLU, Sigmoid, BinaryCrossEntropy, Adam

print("=" * 65)
print("  EXAMPLE 02 — XOR Problem")
print("=" * 65)

# ─── Dataset ──────────────────────────────────────────────────────────────
X = np.array([[0., 0.],
              [0., 1.],
              [1., 0.],
              [1., 1.]])
Y = np.array([[0.], [1.], [1.], [0.]])

print("\n  XOR Truth Table:")
print("  Input (x₁, x₂)  →  Output")
for i in range(4):
    print(f"  ({X[i,0]:.0f}, {X[i,1]:.0f})          →  {Y[i,0]:.0f}")

# ─── Part 1: Linear classifier (should fail) ──────────────────────────────
print("\n── Part 1: Can a single neuron solve XOR? ───────────────────")

linear_model = Sequential([
    Dense(2, 1, initializer='xavier'),
    Sigmoid(),
])
linear_loss = BinaryCrossEntropy()
linear_opt  = Adam(linear_model, lr=0.1)

np.random.seed(0)
for _ in range(5000):
    probs = linear_model.forward(X)   # post-Sigmoid probabilities, not logits
    linear_loss.forward(probs, Y)
    grad = linear_loss.backward()
    linear_model.backward(grad)
    linear_opt.step()

preds  = linear_model.forward(X)
acc    = float(np.mean((preds >= 0.5).astype(float) == Y))
print(f"\n  After 5000 epochs of training:")
print(f"  {'Input':^12}  {'Prediction':^10}  {'Target':^6}  {'Correct':^7}")
print(f"  {'-'*12}  {'-'*10}  {'-'*6}  {'-'*7}")
for i in range(4):
    pred   = preds[i, 0]
    target = Y[i, 0]
    correct = "✓" if (pred >= 0.5) == (target >= 0.5) else "✗"
    print(f"  ({X[i,0]:.0f}, {X[i,1]:.0f})        {pred:>10.4f}  {target:>6.1f}  {correct:^7}")
print(f"\n  Accuracy: {acc*100:.1f}% (at best 75%, usually ~50% — XOR is not linearly separable)")

# ─── Part 2: Network with hidden layer (should succeed) ───────────────────
print("\n── Part 2: Network with hidden layer ────────────────────────")
print()
print("  Architecture: Dense(2→4) → ReLU → Dense(4→1) → Sigmoid")
print("  The hidden layer transforms the input into a space where")
print("  XOR becomes linearly separable.")
print()

np.random.seed(42)
model = Sequential([
    Dense(2, 4, initializer='he'),
    ReLU(),
    Dense(4, 1, initializer='xavier'),
    Sigmoid(),
])
criterion = BinaryCrossEntropy()
optimizer = Adam(model, lr=0.01)

print(f"  {'Epoch':>6}  {'Loss':>8}  {'Accuracy':>8}")
print(f"  {'-'*6}  {'-'*8}  {'-'*8}")

for epoch in range(2001):
    # Forward
    out  = model.forward(X)
    loss = criterion.forward(out, Y)

    # Backward
    grad = criterion.backward()
    model.backward(grad)

    # Update
    optimizer.step()

    if epoch % 200 == 0:
        preds_binary = (out >= 0.5).astype(float)
        accuracy = float(np.mean(preds_binary == Y))
        print(f"  {epoch:>6}  {loss:>8.4f}  {accuracy*100:>7.1f}%")

# ─── Final evaluation ─────────────────────────────────────────────────────
preds = model.forward(X)
acc   = float(np.mean((preds >= 0.5).astype(float) == Y))

print(f"\n  Final predictions:")
print(f"  {'Input':^12}  {'Raw prob':^10}  {'Rounded':^7}  {'Target':^6}  {'Correct':^7}")
print(f"  {'-'*12}  {'-'*10}  {'-'*7}  {'-'*6}  {'-'*7}")
for i in range(4):
    pred   = preds[i, 0]
    target = Y[i, 0]
    correct = "✓" if round(pred) == target else "✗"
    print(f"  ({X[i,0]:.0f}, {X[i,1]:.0f})        {pred:>10.4f}  {round(pred):>7.0f}  {target:>6.1f}  {correct:^7}")

print(f"\n  Accuracy: {acc*100:.1f}%")
if acc == 1.0:
    print("  ✓ Perfect! The hidden layer made XOR solvable.")
else:
    print(f"  (Try more epochs if accuracy < 100%)")

# ─── Visualization (if matplotlib available) ──────────────────────────────
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Create a grid of points to visualize the decision boundary
    h = 0.01
    xx, yy = np.meshgrid(np.arange(-0.5, 1.5, h), np.arange(-0.5, 1.5, h))
    grid = np.c_[xx.ravel(), yy.ravel()]

    model.eval()
    Z = model.forward(grid).reshape(xx.shape)
    model.train()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: Decision boundary
    ax = axes[0]
    ax.contourf(xx, yy, Z, levels=[0, 0.5, 1], alpha=0.3, colors=['#FF9999', '#9999FF'])
    ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
    colors = ['red' if y == 0 else 'blue' for y in Y.flatten()]
    ax.scatter(X[:, 0], X[:, 1], c=colors, s=200, zorder=5, edgecolors='black')
    for i, (xi, yi, label) in enumerate(zip(X[:, 0], X[:, 1], Y.flatten())):
        ax.annotate(f' ({xi:.0f},{yi:.0f})→{label:.0f}', (xi, yi), fontsize=10)
    ax.set_title('XOR Decision Boundary\n(red=0, blue=1)', fontsize=12)
    ax.set_xlabel('x₁')
    ax.set_ylabel('x₂')
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)

    # Panel 2: Hidden layer activations (what the network "sees")
    # Get the hidden layer output for the 4 XOR points
    h_layer_out = model.layers[1].forward(model.layers[0].forward(X))  # after ReLU

    ax2 = axes[1]
    ax2.scatter(h_layer_out[:, 0], h_layer_out[:, 1],
                c=['red', 'blue', 'blue', 'red'],
                s=200, edgecolors='black', zorder=5)
    for i, (xi, yi, label) in enumerate(zip(h_layer_out[:, 0], h_layer_out[:, 1], Y.flatten())):
        ax2.annotate(f' ({X[i,0]:.0f},{X[i,1]:.0f})', (xi, yi), fontsize=9)
    ax2.set_title('Learned Hidden Space (first 2 of 4 neurons)\n'
                  'Red=class 0, Blue=class 1\n'
                  'Now linearly separable!', fontsize=10)
    ax2.set_xlabel('Hidden neuron 1')
    ax2.set_ylabel('Hidden neuron 2')

    plt.tight_layout()
    plt.savefig('xor_decision_boundary.png', dpi=100, bbox_inches='tight')
    print("\n  Plot saved to xor_decision_boundary.png")
    plt.close()
except ImportError:
    print("\n  (Install matplotlib to see the decision boundary plot)")
