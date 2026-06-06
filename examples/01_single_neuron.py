"""
Example 01: A Single Neuron from Scratch
=========================================

NO CLASSES. Everything is raw NumPy arrays.
Goal: make the chain rule tangible and undeniable.

Network:
  x₁ ─┐
       ├─→  z = w₁x₁ + w₂x₂ + b  ─→  a = σ(z)  ─→  L = BCE(a, y)
  x₂ ─┘

We will:
  1. Do one complete forward pass, printing every intermediate value
  2. Do one complete backward pass, deriving every gradient from scratch
  3. Verify those gradients numerically (gradient check)
  4. Run a training loop and watch the loss converge

Theory: docs/theory/02-backpropagation.md (chain rule, the unrolled three-factor
        product) and §7 (gradient check); case study in
        docs/theory/10-training-pipeline.md §6.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

np.random.seed(42)

print("=" * 65)
print("  EXAMPLE 01 — A Single Neuron (No Classes, Raw NumPy)")
print("=" * 65)

# ─── Data ─────────────────────────────────────────────────────────────────
# One training sample: two features, one binary label
x = np.array([[2.0, 3.0]])   # shape (1, 2)
y = np.array([[1.0]])         # target: class 1

# ─── Parameters ───────────────────────────────────────────────────────────
w = np.array([[0.5], [-0.2]])  # shape (2, 1) — one weight per input
b = np.array([0.1])             # shape (1,)

print("\n── Parameters ──────────────────────────────────────────────")
print(f"  w = {w.flatten()}  (one weight per input feature)")
print(f"  b = {b}")

# ══════════════════════════════════════════════════════════════════════════
#   FORWARD PASS
# ══════════════════════════════════════════════════════════════════════════
print("\n── Forward Pass ─────────────────────────────────────────────")

# Step 1: Linear combination  z = w₁x₁ + w₂x₂ + b
z = x @ w + b
print(f"\n  Step 1: z = x @ w + b")
print(f"          z = {x[0,0]}×{w[0,0]} + {x[0,1]}×{w[1,0]} + {b[0]}")
print(f"          z = {x[0,0]*w[0,0]:.2f} + {x[0,1]*w[1,0]:.2f} + {b[0]}")
print(f"          z = {z[0,0]:.4f}")

# Step 2: Sigmoid activation  a = 1 / (1 + e^{-z})
a = 1.0 / (1.0 + np.exp(-z))
print(f"\n  Step 2: a = σ(z) = 1 / (1 + e^{{-z}})")
print(f"          a = 1 / (1 + e^{{-{z[0,0]:.4f}}})")
print(f"          a = 1 / (1 + {np.exp(-z[0,0]):.4f})")
print(f"          a = {a[0,0]:.4f}  ← probability of class 1")

# Step 3: Binary Cross-Entropy  L = -[y·log(a) + (1-y)·log(1-a)]
eps = 1e-12
loss = -float(np.mean(y * np.log(a + eps) + (1 - y) * np.log(1 - a + eps)))
print(f"\n  Step 3: L = -[y·log(a) + (1-y)·log(1-a)]")
print(f"          L = -[{y[0,0]}·log({a[0,0]:.4f})]    (since y=1, second term=0)")
print(f"          L = -{np.log(a[0,0]):.4f}")
print(f"          L = {loss:.4f}")

# ══════════════════════════════════════════════════════════════════════════
#   BACKWARD PASS  (Chain Rule)
# ══════════════════════════════════════════════════════════════════════════
print("\n── Backward Pass (Chain Rule) ───────────────────────────────")
print()
print("  Goal: compute ∂L/∂w and ∂L/∂b so we can improve the weights.")
print()
print("  Chain rule:  ∂L/∂w = (∂L/∂a) · (∂a/∂z) · (∂z/∂w)")
print()

# ∂L/∂a — how does the loss change as the output probability changes?
dL_da = -(y / (a + eps)) + (1 - y) / (1 - a + eps)
print(f"  ∂L/∂a = -(y/a) + (1-y)/(1-a)")
print(f"        = -({y[0,0]}/{a[0,0]:.4f}) + 0")
print(f"        = {dL_da[0,0]:.4f}")

# ∂a/∂z — how does sigmoid output change as pre-activation changes?
da_dz = a * (1.0 - a)
print(f"\n  ∂a/∂z = σ(z)·(1-σ(z)) = a·(1-a)   ← sigmoid derivative")
print(f"        = {a[0,0]:.4f} × {1-a[0,0]:.4f}")
print(f"        = {da_dz[0,0]:.4f}")

# ∂L/∂z = (∂L/∂a)·(∂a/∂z)  — intermediate: gradient at pre-activation
dL_dz = dL_da * da_dz
print(f"\n  ∂L/∂z = (∂L/∂a)·(∂a/∂z)")
print(f"        = {dL_da[0,0]:.4f} × {da_dz[0,0]:.4f}")
print(f"        = {dL_dz[0,0]:.4f}")

# Shortcut: for Sigmoid + BCE, the chain rule simplifies to (a - y)
shortcut = a - y
print(f"\n  ✦ Shortcut: when using Sigmoid + BCE loss,")
print(f"    ∂L/∂z = a - y = {a[0,0]:.4f} - {y[0,0]:.1f} = {shortcut[0,0]:.4f}")
print(f"    (Same result! The Jacobian terms cancel beautifully.)")

# ∂z/∂w = x (since z = wx + b, the derivative w.r.t. w is just x)
print(f"\n  ∂z/∂w = x = {x[0]}   ← trivial: z is linear in w")

# ∂L/∂w = (∂L/∂z)·x  (broadcast over batch dimension)
dL_dw = x.T @ dL_dz   # shape (2, 1)
print(f"\n  ∂L/∂w = xᵀ · (∂L/∂z)")
print(f"        = {x.T.flatten()} × {dL_dz[0,0]:.4f}")
print(f"        = {dL_dw.flatten()}")

# ∂L/∂b = ∂L/∂z (since z = wx + b, ∂z/∂b = 1)
dL_db = dL_dz.sum(axis=0)
print(f"\n  ∂L/∂b = ∂L/∂z = {dL_db}")

# ══════════════════════════════════════════════════════════════════════════
#   GRADIENT CHECK
# ══════════════════════════════════════════════════════════════════════════
print("\n── Gradient Check ───────────────────────────────────────────")
print()
print("  Numerical gradient (centered finite differences):")
print("    ∂L/∂θ ≈ [L(θ+ε) - L(θ-ε)] / (2ε)")
print()
print("  This is O(ε²) accurate — the gold standard for verifying backprop.")
print("  If analytical and numerical gradients agree to ~5 decimal places,")
print("  our chain-rule implementation is correct.")
print()

def forward_loss(x, w, b, y):
    z = x @ w + b
    a = 1.0 / (1.0 + np.exp(-z))
    return float(-np.mean(y * np.log(a + 1e-12) + (1 - y) * np.log(1 - a + 1e-12)))

EPSILON = 1e-5
all_pass = True

# Check each weight
for i in range(w.shape[0]):
    w_plus  = w.copy(); w_plus[i,0]  += EPSILON
    w_minus = w.copy(); w_minus[i,0] -= EPSILON
    num_grad   = (forward_loss(x, w_plus, b, y) - forward_loss(x, w_minus, b, y)) / (2 * EPSILON)
    anal_grad  = dL_dw[i, 0]
    rel_err    = abs(num_grad - anal_grad) / (abs(num_grad) + abs(anal_grad) + 1e-10)
    status     = "✓" if rel_err < 1e-5 else "✗"
    all_pass   = all_pass and (rel_err < 1e-5)
    print(f"  ∂L/∂w[{i}]: numerical={num_grad:+.6f}, analytical={anal_grad:+.6f}, "
          f"rel_err={rel_err:.2e}  {status}")

# Check bias
b_plus  = b.copy(); b_plus[0]  += EPSILON
b_minus = b.copy(); b_minus[0] -= EPSILON
num_grad_b  = (forward_loss(x, w, b_plus, y) - forward_loss(x, w, b_minus, y)) / (2 * EPSILON)
anal_grad_b = dL_db[0]
rel_err_b   = abs(num_grad_b - anal_grad_b) / (abs(num_grad_b) + abs(anal_grad_b) + 1e-10)
status_b    = "✓" if rel_err_b < 1e-5 else "✗"
all_pass    = all_pass and (rel_err_b < 1e-5)
print(f"  ∂L/∂b[0]:  numerical={num_grad_b:+.6f}, analytical={anal_grad_b:+.6f}, "
      f"rel_err={rel_err_b:.2e}  {status_b}")

print()
if all_pass:
    print("  ✓ Gradient check PASSED — backprop is correct!")
else:
    print("  ✗ Gradient check FAILED — something is wrong.")

# ══════════════════════════════════════════════════════════════════════════
#   TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════
print("\n── Training Loop ────────────────────────────────────────────")
print()
print("  We run gradient descent: θ ← θ - lr · ∂L/∂θ")
print("  Watch the loss decrease and the prediction improve.")
print()

# Re-initialize weights randomly
np.random.seed(0)
w_t = np.random.randn(2, 1) * 0.1
b_t = np.zeros(1)
lr  = 0.5

print(f"  {'Step':>4}  {'Loss':>8}  {'Prediction':>12}  {'Target':>6}")
print(f"  {'-'*4}  {'-'*8}  {'-'*12}  {'-'*6}")

for step in range(101):
    # Forward
    z_t   = x @ w_t + b_t
    a_t   = 1.0 / (1.0 + np.exp(-z_t))
    loss_t = float(-np.mean(y * np.log(a_t + 1e-12) + (1 - y) * np.log(1 - a_t + 1e-12)))

    if step % 10 == 0:
        print(f"  {step:>4}  {loss_t:>8.4f}  {a_t[0,0]:>12.4f}  {y[0,0]:>6.1f}")

    # Backward (using fused Sigmoid+BCE gradient = a - y)
    dL_dz_t = (a_t - y) / len(y)
    dL_dw_t = x.T @ dL_dz_t
    dL_db_t = dL_dz_t.sum(axis=0)

    # Update
    w_t -= lr * dL_dw_t
    b_t -= lr * dL_db_t

print()
correct = "correctly ✓" if round(float(a_t[0,0])) == int(y[0,0]) else "incorrectly ✗"
print(f"  Final: prediction={a_t[0,0]:.4f}, target={y[0,0]}, classified {correct}")
