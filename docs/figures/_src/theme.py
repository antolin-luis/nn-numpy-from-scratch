"""Shared visual language for the docs figures.

One palette and one matplotlib style power every generated plot so the figures
read as a designed set rather than ad-hoc screenshots. The same hex values are
used by the hand-authored SVG diagrams (see ``defs.svg``) — keep them in sync.

Import and call :func:`use_theme` before plotting, and pull colors from
:data:`PALETTE` rather than hard-coding hex strings.
"""

from __future__ import annotations

import matplotlib as mpl
from cycler import cycler

# --- Palette -----------------------------------------------------------------
# Forward / data flow is always blue; gradient / backward is always orange.
PALETTE = {
    "ink": "#1f2933",       # text + primary strokes
    "forward": "#2563eb",   # data / forward pass
    "backward": "#ea580c",  # gradient / backward pass
    "good": "#16a34a",      # success / "the right choice"
    "bad": "#dc2626",       # warning / failure mode
    "accent": "#7c3aed",    # third categorical series (violet)
    "neutral": "#e5e7eb",   # light fill
    "surface": "#f8fafc",   # panel background
    "muted": "#6b7280",     # secondary text / annotations
    "grid": "#d6dbe1",      # gridlines
}

# Ordered cycle for multi-series plots.
CYCLE = [
    PALETTE["forward"],
    PALETTE["backward"],
    PALETTE["good"],
    PALETTE["accent"],
    PALETTE["muted"],
]

FONT_STACK = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


def use_theme() -> None:
    """Apply the shared rcParams. Call once before building figures."""
    mpl.rcParams.update(
        {
            # typography
            "font.family": "sans-serif",
            "font.sans-serif": FONT_STACK,
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelcolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            # spare, modern axes — no top/right spines
            "axes.edgecolor": PALETTE["muted"],
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 12,
            "axes.titlelocation": "left",
            # light dotted grid
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.8,
            "grid.linestyle": ":",
            "axes.axisbelow": True,
            # lines
            "lines.linewidth": 2.4,
            "lines.solid_capstyle": "round",
            # color cycle
            "axes.prop_cycle": cycler(color=CYCLE),
            # transparent canvas so figures sit on light or dark GitHub themes
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.transparent": True,
            "savefig.bbox": "tight",
            "figure.dpi": 110,
            "legend.frameon": False,
            "legend.fontsize": 10,
        }
    )


def style_axis(ax) -> None:
    """Small per-axes touch-ups not expressible via rcParams."""
    ax.tick_params(length=0)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(PALETTE["muted"])
