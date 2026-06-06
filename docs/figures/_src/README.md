# Figure sources & design system

Every visual in `docs/` is a real figure living under `docs/figures/`:

- `diagrams/*.svg` — hand-authored conceptual diagrams (neuron, computational
  graph, training loop, …). Edited directly as SVG.
- `plots/*.svg` — function plots (activations, LR schedules, bias–variance, …)
  generated from `generate_plots.py`.

The markdown docs reference these files directly, and GitHub renders them inline,
so there is **no build step required to read the docs**. You only run the
generator if you change a plot.

## Regenerating the plots

```bash
uv run python docs/figures/_src/generate_plots.py
```

It is deterministic (fixed seeds) — a clean run leaves `plots/*.svg` byte-stable
apart from intentional edits.

## Design tokens

One palette drives both the matplotlib plots (`theme.py` → `PALETTE`) and the
SVG diagrams (`defs.svg`). Keep the two in sync.

| Token | Hex | Meaning |
|-------|-----|---------|
| ink | `#1f2933` | text, primary strokes |
| forward | `#2563eb` | data / forward pass (always blue, left→right) |
| backward | `#ea580c` | gradient / backward pass (always orange, right→left) |
| good | `#16a34a` | success / the right choice |
| bad | `#dc2626` | warning / failure mode |
| accent | `#7c3aed` | third categorical series |
| neutral | `#e5e7eb` | light fill |
| surface | `#f8fafc` | panel background |
| muted | `#6b7280` | secondary text, annotations |

**Type**: Inter / Helvetica / Arial sans; variables in *italic*; subscripts via
`<tspan baseline-shift="sub">`. **Geometry**: 2px primary strokes, rounded rects
`rx=8`, neuron circles `r≈18`, transparent background.

## Authoring a new diagram

1. Open `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 W H">`.
2. Paste the `<defs>` block from `defs.svg` (drop its leading comment).
3. Build with the shared classes: `.box`, `.node`, `.edge`/`.edge-fwd`/`.edge-bwd`,
   `.lbl`, `.var`, `.muted`, `.title`.
4. Save to `../diagrams/`, then embed it in the relevant doc with a centered
   `<img>` and the original ASCII tucked into a `<details>`.
