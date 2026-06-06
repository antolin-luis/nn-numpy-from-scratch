"""Generate every plot in ``docs/figures/plots`` from the shared theme.

Run with:  uv run python docs/figures/_src/generate_plots.py

Each function builds one figure and saves a transparent SVG. The figures are
*conceptual* — they illustrate the math in the theory docs, they are not run
artifacts (those live as the top-level ``regression_sine.png`` etc.).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from theme import PALETTE, style_axis, use_theme

OUT = Path(__file__).resolve().parent.parent / "plots"
FWD, BWD, GOOD, BAD, MUTED, ACCENT = (
    PALETTE["forward"],
    PALETTE["backward"],
    PALETTE["good"],
    PALETTE["bad"],
    PALETTE["muted"],
    PALETTE["accent"],
)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, format="svg")
    plt.close(fig)
    print(f"wrote plots/{name}")


# --- 1. activations ----------------------------------------------------------
def activations() -> None:
    x = np.linspace(-4, 4, 400)
    relu = np.maximum(0, x)
    drelu = (x > 0).astype(float)
    alpha = 0.1
    lrelu = np.where(x > 0, x, alpha * x)
    dlrelu = np.where(x > 0, 1.0, alpha)
    sig = 1 / (1 + np.exp(-x))
    dsig = sig * (1 - sig)
    tanh = np.tanh(x)
    dtanh = 1 - tanh**2

    panels = [
        ("ReLU", relu, drelu, r"$\max(0,x)$"),
        ("LeakyReLU", lrelu, dlrelu, r"$x$ if $x>0$ else $\alpha x$"),
        ("Sigmoid", sig, dsig, r"$1/(1+e^{-x})$"),
        ("Tanh", tanh, dtanh, r"$(e^x-e^{-x})/(e^x+e^{-x})$"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (title, f, df, sub) in zip(axes, panels):
        ax.axhline(0, color=PALETTE["grid"], lw=1)
        ax.axvline(0, color=PALETTE["grid"], lw=1)
        ax.plot(x, f, color=FWD, label="f(x)")
        ax.plot(x, df, color=BWD, lw=1.8, ls="--", label="f'(x)")
        ax.set_title(title)
        ax.text(0.5, -0.28, sub, transform=ax.transAxes, ha="center",
                fontsize=9, color=MUTED)
        ax.set_ylim(-1.4, 2.6)
        style_axis(ax)
    axes[0].legend(loc="upper left")
    fig.subplots_adjust(bottom=0.22, wspace=0.3)
    save(fig, "activations.svg")


# --- 2. MSE bowl -------------------------------------------------------------
def mse_bowl() -> None:
    e = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(e, e**2, color=FWD)
    ax.axvline(0, color=PALETTE["grid"], lw=1)
    ax.scatter([0], [0], color=GOOD, zorder=5, s=45)
    ax.annotate("gradient is linear in the error\n→ updates shrink smoothly as ŷ→y",
                xy=(1.5, 2.25), xytext=(0.2, 6.5), color=MUTED, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_title("MSE — a quadratic bowl")
    ax.set_xlabel("error  =  ŷ − y")
    ax.set_ylabel("loss")
    style_axis(ax)
    save(fig, "mse-bowl.svg")


# --- 3. BCE curve ------------------------------------------------------------
def bce_curve() -> None:
    p = np.linspace(1e-3, 1 - 1e-3, 400)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(p, -np.log(p), color=FWD, label="y = 1:  −log(ŷ)")
    ax.plot(p, -np.log(1 - p), color=BWD, label="y = 0:  −log(1−ŷ)")
    ax.set_ylim(0, 7)
    ax.set_title("Binary cross-entropy")
    ax.set_xlabel("predicted probability  ŷ")
    ax.set_ylabel("loss")
    ax.annotate("confident & wrong → loss → ∞", xy=(0.04, 3.2),
                xytext=(0.25, 5.5), color=MUTED, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.legend(loc="upper center")
    style_axis(ax)
    save(fig, "bce-curve.svg")


# --- 4. LR schedules ---------------------------------------------------------
def steplr() -> None:
    epochs = np.arange(0, 40)
    lr = 0.1 * 0.5 ** (epochs // 10)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.step(epochs, lr, where="post", color=FWD)
    ax.set_title("StepLR — staircase")
    ax.set_xlabel("epoch"); ax.set_ylabel("learning rate")
    ax.text(0.97, 0.9, r"$lr_0\cdot\gamma^{\lfloor t/\mathrm{step}\rfloor}$",
            transform=ax.transAxes, ha="right", color=MUTED, fontsize=11)
    ax.set_ylim(0, 0.11)
    style_axis(ax)
    save(fig, "steplr.svg")


def exponentiallr() -> None:
    epochs = np.arange(0, 40)
    lr = 0.1 * 0.94**epochs
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(epochs, lr, color=BWD)
    ax.set_title("ExponentialLR — smooth decay")
    ax.set_xlabel("epoch"); ax.set_ylabel("learning rate")
    ax.text(0.97, 0.9, r"$lr_0\cdot\gamma^{t}$", transform=ax.transAxes,
            ha="right", color=MUTED, fontsize=11)
    ax.set_ylim(0, 0.11)
    style_axis(ax)
    save(fig, "exponentiallr.svg")


# --- 5. loss near minimum ----------------------------------------------------
def loss_near_minimum() -> None:
    theta = np.linspace(-3, 3, 400)
    loss = theta**2
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(theta, loss, color=FWD)
    # big steps early (far out), small steps late (near 0)
    pts = [-2.8, -1.6, -0.8, -0.35, -0.12]
    for x0, x1 in zip(pts[:-1], pts[1:]):
        ax.annotate("", xy=(x1, x1**2), xytext=(x0, x0**2),
                    arrowprops=dict(arrowstyle="->", color=BWD, lw=2))
    ax.scatter([0], [0], color=GOOD, s=50, zorder=5)
    ax.text(-2.6, 8.2, "early: big steps\nmove fast", color=MUTED, fontsize=9)
    ax.text(0.15, 1.0, "late: small steps\nsettle in", color=MUTED, fontsize=9)
    ax.set_title("Why decay the learning rate")
    ax.set_xlabel("parameter θ"); ax.set_ylabel("loss")
    style_axis(ax)
    save(fig, "loss-near-minimum.svg")


# --- 6. train / test error ---------------------------------------------------
def train_test_error() -> None:
    t = np.linspace(0, 10, 400)
    train = 0.15 + 1.6 * np.exp(-0.55 * t)
    test = 0.32 + 1.6 * np.exp(-0.7 * t) + 0.045 * t
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(t, train, color=FWD, label="training error")
    ax.plot(t, test, color=BWD, label="test error")
    ax.fill_between(t, train, test, color=BAD, alpha=0.10)
    best = t[np.argmin(test)]
    ax.axvline(best, color=MUTED, lw=1, ls=":")
    ax.text(best + 0.15, 1.6, "best\ngeneralization", color=MUTED, fontsize=9)
    ax.text(7.2, 0.95, "gap = overfitting", color=BAD, fontsize=9)
    ax.set_title("The overfitting gap")
    ax.set_xlabel("model capacity / training time"); ax.set_ylabel("error")
    ax.legend(loc="upper right")
    style_axis(ax)
    save(fig, "train-test-error.svg")


# --- 7. under / good / overfit ----------------------------------------------
def under_good_overfit() -> None:
    rng = np.random.default_rng(0)
    xs = np.linspace(0, 1, 14)
    truth = np.sin(2 * np.pi * xs * 0.8)
    ys = truth + rng.normal(0, 0.25, xs.size)
    grid = np.linspace(0, 1, 200)
    truth_g = np.sin(2 * np.pi * grid * 0.8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    titles = ["Underfit", "Good fit", "Overfit"]
    degrees = [1, 4, 13]
    colors = [BAD, GOOD, BWD]
    for ax, title, deg, col in zip(axes, titles, degrees, colors):
        coef = np.polyfit(xs, ys, deg)
        ax.plot(grid, truth_g, color=MUTED, lw=1.4, ls="--", label="truth")
        ax.plot(grid, np.polyval(coef, grid), color=col, label="model")
        ax.scatter(xs, ys, color=PALETTE["ink"], s=18, zorder=5)
        ax.set_title(title)
        ax.set_ylim(-1.8, 1.8)
        ax.set_xticks([]); ax.set_yticks([])
        style_axis(ax)
    axes[1].legend(loc="lower center", ncol=2)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "under-good-overfit.svg")


# --- 8. bias-variance --------------------------------------------------------
def bias_variance() -> None:
    c = np.linspace(0.2, 5, 400)
    bias2 = 3.5 / c
    var = 0.25 * c
    total = bias2 + var
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(c, bias2, color=FWD, label="bias² (↓ with capacity)")
    ax.plot(c, var, color=BWD, label="variance (↑ with capacity)")
    ax.plot(c, total, color=PALETTE["ink"], lw=2.8, label="total = bias² + variance")
    cmin = c[np.argmin(total)]
    ax.scatter([cmin], [total.min()], color=GOOD, s=55, zorder=5)
    ax.annotate("sweet spot", xy=(cmin, total.min()), xytext=(cmin + 0.6, total.min() + 1.4),
                color=GOOD, fontsize=9, arrowprops=dict(arrowstyle="->", color=GOOD))
    ax.set_ylim(0, 6)
    ax.set_title("The bias–variance tradeoff")
    ax.set_xlabel("model capacity"); ax.set_ylabel("error")
    ax.legend(loc="upper center")
    style_axis(ax)
    save(fig, "bias-variance.svg")


# --- 9. gradient-check secant -----------------------------------------------
def gradient_check_secant() -> None:
    th = np.linspace(-1.2, 1.6, 400)
    f = lambda t: 0.6 * t**2 + 0.3 * t + 1
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(th, f(th), color=FWD, label="f(θ)")
    t0, eps = 0.4, 0.6
    a, b = t0 - eps, t0 + eps
    ax.plot([a, b], [f(a), f(b)], color=BWD, lw=2.4, label="secant")
    for x, lbl in [(a, "θ−ε"), (t0, "θ"), (b, "θ+ε")]:
        ax.axvline(x, color=PALETTE["grid"], lw=1)
        ax.text(x, 0.55, lbl, ha="center", color=MUTED, fontsize=9)
    ax.scatter([a, b], [f(a), f(b)], color=BWD, zorder=5, s=40)
    ax.text(0.5, 2.7, "slope of secant\n≈ ∂f/∂θ", color=MUTED, fontsize=9)
    ax.set_ylim(0.4, 3.4)
    ax.set_title("Numerical gradient (centered difference)")
    ax.set_xlabel("θ"); ax.set_ylabel("f")
    ax.legend(loc="upper left")
    style_axis(ax)
    save(fig, "gradient-check-secant.svg")


# --- 10. XOR problem ---------------------------------------------------------
def xor_problem() -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    cls1 = [(0, 1), (1, 0)]  # → 1
    cls0 = [(0, 0), (1, 1)]  # → 0
    for (x, y) in cls1:
        ax.scatter(x, y, s=240, color=FWD, zorder=5)
        ax.text(x, y, "1", color="white", ha="center", va="center", fontweight="bold")
    for (x, y) in cls0:
        ax.scatter(x, y, s=240, facecolors="none", edgecolors=BWD, linewidths=2.5, zorder=5)
        ax.text(x, y, "0", color=BWD, ha="center", va="center", fontweight="bold")
    # a few failing separating lines
    for b, m, in [(0.5, 1.0), (1.5, -1.0)]:
        xs = np.linspace(-0.4, 1.4, 10)
        ax.plot(xs, b - 0 * xs if m == 0 else (b - xs), color=MUTED, lw=1, ls=":")
    ax.set_xlim(-0.4, 1.4); ax.set_ylim(-0.4, 1.4)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.set_title("XOR — not linearly separable")
    ax.text(0.5, -0.32, "no straight line splits ● from ○ — a linear model tops out ~75%",
            transform=ax.transAxes, ha="center", color=MUTED, fontsize=9)
    style_axis(ax)
    save(fig, "xor-problem.svg")


# --- 11. variance vs depth ---------------------------------------------------
def variance_vs_depth() -> None:
    d = np.arange(0, 11)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(d, 1.6**d, color=BAD)
    ax.plot(d, np.ones_like(d, dtype=float), color=GOOD, lw=2.8)
    ax.plot(d, 0.6**d, color=FWD)
    ax.set_yscale("log")
    ax.set_xlim(0, 13.2)
    ax.text(10.2, 1.6**10, "too large\n→ explodes", color=BAD, fontsize=9, va="center")
    ax.text(10.2, 1.0, "well-scaled\n→ preserved", color=GOOD, fontsize=9, va="center")
    ax.text(10.2, 0.6**10, "too small\n→ vanishes", color=FWD, fontsize=9, va="center")
    ax.set_title("Activation magnitude vs depth")
    ax.set_xlabel("layer depth"); ax.set_ylabel("activation scale (log)")
    style_axis(ax)
    save(fig, "variance-vs-depth.svg")


# --- 13. gradient descent geometry -------------------------------------------
def gradient_descent() -> None:
    theta = np.linspace(-3.4, 3.4, 400)
    loss = theta**2
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(theta, loss, color=FWD)
    # a well-behaved descent: steps shrink as the gradient shrinks
    p = -3.0
    lr = 0.28
    xs = [p]
    for _ in range(7):
        p = p - lr * 2 * p
        xs.append(p)
    xs = np.array(xs)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(x1, x1**2), xytext=(x0, x0**2),
                    arrowprops=dict(arrowstyle="->", color=BWD, lw=2))
    ax.scatter([xs[0]], [xs[0] ** 2], color=PALETTE["ink"], s=45, zorder=5)
    ax.text(xs[0] + 0.1, xs[0] ** 2 + 0.2, "start", color=MUTED, fontsize=9)
    ax.scatter([0], [0], color=GOOD, s=50, zorder=5)
    ax.text(0.15, 0.4, "minimum", color=MUTED, fontsize=9)
    ax.text(-3.3, 6.0, "each step moves downhill by lr · gradient\n"
            "too-big lr overshoots; too-small crawls", color=MUTED, fontsize=9)
    ax.set_title("Gradient descent on the loss surface")
    ax.set_xlabel("parameter θ"); ax.set_ylabel("loss  L(θ)")
    style_axis(ax)
    save(fig, "gradient-descent.svg")


# --- 12. SGD vs Momentum -----------------------------------------------------
def sgd_vs_momentum() -> None:
    # elongated-valley quadratic: loss = x^2/a + y^2  (narrow in y, long in x)
    gx, gy = np.meshgrid(np.linspace(-10, 2, 300), np.linspace(-3.2, 3.2, 300))
    a = 26.0
    Z = gx**2 / a + gy**2

    def descend(momentum: float, lr: float, steps: int):
        p = np.array([-9.0, 2.7])
        path = [p.copy()]
        v = np.zeros(2)
        for _ in range(steps):
            g = np.array([2 * p[0] / a, 2 * p[1]])
            v = momentum * v + g
            p = p - lr * v
            path.append(p.copy())
        return np.array(path)

    sgd = descend(0.0, 0.6, steps=40)    # overshoots the steep axis → zig-zag, then crawls
    mom = descend(0.85, 0.15, steps=40)  # builds velocity along the valley → reaches the min

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.contour(gx, gy, Z, levels=12, colors=PALETTE["grid"], linewidths=0.8)
    ax.plot(sgd[:, 0], sgd[:, 1], "-o", color=BWD, ms=3, lw=1.6, label="SGD (zig-zags)")
    ax.plot(mom[:, 0], mom[:, 1], "-o", color=FWD, ms=3, lw=1.6, label="Momentum (accelerates)")
    ax.scatter([0], [0], color=GOOD, s=55, zorder=5)
    ax.set_title("SGD vs Momentum in an elongated valley")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower right")
    style_axis(ax)
    save(fig, "sgd-vs-momentum.svg")


def main() -> None:
    use_theme()
    activations()
    mse_bowl()
    bce_curve()
    steplr()
    exponentiallr()
    loss_near_minimum()
    train_test_error()
    under_good_overfit()
    bias_variance()
    gradient_check_secant()
    xor_problem()
    variance_vs_depth()
    sgd_vs_momentum()
    gradient_descent()


if __name__ == "__main__":
    main()
