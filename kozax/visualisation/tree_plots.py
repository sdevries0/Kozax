"""Static diagrams of Kozax solutions: the expression tree(s) of one candidate.

Optional extra dependencies: matplotlib, and sympy for the equations
(pip install matplotlib sympy). Plain `import kozax` does not import this module.

    from kozax.visualisation.tree_plots import plot_solution
    gp.fit(key, data)
    plot_solution(gp)                          # best solution of the final Pareto front
    plot_solution(gp, which=3)                 # solution 3, in Kozax's printed order
    plot_pareto_front(gp, ncols=5)             # every solution of the front, 5 per row
    plot_solution(gp, candidate=c, save="c.pdf", tree_names=["dx/dt", "dy/dt"])

`which` counts front solutions the way `gp.print_pareto_front()` lists them
(single objective: by complexity, simplest first), so the printed front is
the menu. Trees are drawn root on top, side by side for multi-tree
candidates, with the equations underneath.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch
    from matplotlib.textpath import TextPath
except ImportError as e:  # optional dependency
    raise ImportError("kozax.visualisation.tree_plots needs matplotlib: pip install matplotlib sympy") from e

__all__ = ["plot_solution", "plot_pareto_front", "front_solutions", "select_candidate", "candidate_to_trees"]

# ------------------------------------------------------------------ style
FONT = 9.0                     # pt
LEVEL = 0.62                   # vertical distance between depths, inches
SEP = 0.16                     # minimum gap between neighbouring subtrees, inches
GAP = 0.6                      # gap between trees of one candidate, inches
OP_D = 0.32                    # operator circle diameter, inches

INK, INK_2, MUTED, EDGE = "#0b0b0b", "#52514e", "#8c8b86", "#a3a29c"
SURFACE, PANEL, VAR = "#fcfcfb", "#f1f0ec", "#2a78d6"

_SYMBOL = {"*": "×", "-": "−", "/": "÷", "**": "^"}

# numpy versions of common operators, used to fold constant-only subtrees.
# Operators missing here are drawn but never folded.
_NUMPY = {
    "+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "**": np.power,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "tanh": np.tanh, "exp": np.exp,
    "log": np.log, "sqrt": np.sqrt, "abs": np.abs, "neg": np.negative,
    "square": np.square, "**2": np.square, "cube": lambda a: a ** 3, "**3": lambda a: a ** 3,
}


def _text_w(s: str, size: float = FONT) -> float:
    return len(s) * 0.6 * size / 72


def _fmt(v: float, sig: int) -> str:
    s = f"{v:.{sig}g}"
    return s.replace("e+0", "e").replace("e-0", "e-").replace("-", "−")


# ------------------------------------------------------------------ trees
@dataclass(eq=False)
class _Node:
    kind: str                                   # "const", "var" or "op"
    name: str = ""
    children: List["_Node"] = field(default_factory=list)
    value: float = 0.0

    def nodes(self):
        for c in self.children:
            yield from c.nodes()
        yield self


def _parse(tree, names, arity) -> _Node:
    """One Kozax tree array (max_nodes, 2 + max_arity): rows [op, children..., value],
    root in the last row, op 0 empty, op 1 constant."""
    t = np.asarray(tree)
    ops, kids, vals = t[:, 0].astype(int), t[:, 1:-1].astype(int), t[:, -1]

    def build(i):
        op = int(ops[i])
        if op <= 1:
            return _Node("const", value=float(vals[i]) if op == 1 else 0.0)
        if arity[op] == 0:
            return _Node("var", names[op])
        return _Node("op", names[op], [build(int(c)) for c in kids[i][:arity[op]] if c >= 0])

    return build(len(t) - 1)


def candidate_to_trees(gp, candidate) -> list:
    """The trees of a candidate (num_trees, max_nodes, 2 + max_arity) as node objects."""
    names = {int(k): v for k, v in gp.node_to_string.items()}
    arity = [int(a) for a in np.asarray(gp.slots)]
    c = np.asarray(candidate)
    return [_parse(t, names, arity) for t in (c[None] if c.ndim == 2 else c)]


def _fold(n: _Node) -> _Node:
    """Replace constant-only subtrees by one constant."""
    ch = [_fold(c) for c in n.children]
    if n.kind == "op" and ch and all(c.kind == "const" for c in ch) and n.name in _NUMPY:
        with np.errstate(all="ignore"):
            v = float(np.asarray(_NUMPY[n.name](*[np.float64(c.value) for c in ch])).reshape(-1)[0])
        if np.isfinite(v):
            return _Node("const", value=v)
    return _Node(n.kind, n.name, ch, n.value)


def _flatten(n: _Node) -> _Node:
    """Chains of + or * become one n-ary node; their constants merge into one, placed last."""
    ch = [_flatten(c) for c in n.children]
    if n.kind != "op" or n.name not in ("+", "*"):
        return _Node(n.kind, n.name, ch, n.value)
    flat = []
    for c in ch:
        flat.extend(c.children if c.kind == "op" and c.name == n.name else [c])
    consts = [c.value for c in flat if c.kind == "const"]
    flat = [c for c in flat if c.kind != "const"]
    if consts:
        v = sum(consts) if n.name == "+" else math.prod(consts)
        if v != (0.0 if n.name == "+" else 1.0) or not flat:
            flat.append(_Node("const", value=v))
    return flat[0] if len(flat) == 1 else _Node("op", n.name, flat)


def _simplify(n: _Node) -> _Node:
    return _fold(_flatten(_fold(n)))


# ------------------------------------------------------------------ equations
def _to_sympy(n: _Node, sig: int):
    import sympy as sp
    if n.kind == "const":
        return sp.Float(float(f"{n.value:.{sig}g}"), sig)
    if n.kind == "var":
        return sp.Symbol(n.name)
    a = [_to_sympy(c, sig) for c in n.children]
    known = {"+": lambda *z: sp.Add(*z), "*": lambda *z: sp.Mul(*z),
             "-": lambda p, q: p - q, "/": lambda p, q: p / q, "**": lambda p, q: p ** q,
             "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "tanh": sp.tanh, "exp": sp.exp,
             "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "neg": lambda p: -p,
             "square": lambda p: p ** 2, "**2": lambda p: p ** 2,
             "cube": lambda p: p ** 3, "**3": lambda p: p ** 3}
    if n.name in known:
        return known[n.name](*a)
    return sp.Function(n.name)(*a)


def _equation(n: _Node, sig: int) -> Optional[str]:
    """Mathtext string of the tree's formula (sympy's automatic collection of
    like terms, no full simplify), or None if sympy is missing or fails."""
    try:
        import sympy as sp
        e = _to_sympy(n, sig)
        e = e.xreplace({f: sp.Float(float(f"{float(f):.{sig}g}"), sig) for f in e.atoms(sp.Float)})
        return "$" + sp.latex(e) + "$"
    except Exception:
        return None


# ------------------------------------------------------------------ layout + drawing
def _style(n: _Node, sig: int):
    """(shape, label, width, height, face, edge, text colour)."""
    if n.kind == "const":
        s = _fmt(n.value, sig)
        return "box", s, _text_w(s) + 0.16, 0.26, SURFACE, EDGE, INK_2
    if n.kind == "var":
        return "box", n.name, max(_text_w(n.name) + 0.18, 0.34), 0.28, VAR, VAR, "white"
    s = _SYMBOL.get(n.name, n.name)
    if len(s) <= 2:
        return "circle", s, OP_D, OP_D, PANEL, MUTED, INK
    return "box", s, _text_w(s) + 0.18, 0.30, PANEL, MUTED, INK


def _layout(root: _Node, sig: int):
    """x offset (inches) and depth per node; subtrees packed by their contours."""
    style = {}

    def rec(n):
        st = _style(n, sig)
        style[id(n)] = (n, st)
        hw = st[2] / 2
        if not n.children:
            return {id(n): 0.0}, [-hw], [hw]
        subs = [rec(c) for c in n.children]
        offsets, left, right = [], [], []
        for _, lc, rc in subs:
            m = min(len(right), len(lc))
            shift = max((right[d] - lc[d] + SEP for d in range(m)), default=0.0)
            offsets.append(shift)
            for d in range(len(lc)):
                if d < len(left):
                    left[d], right[d] = min(left[d], lc[d] + shift), max(right[d], rc[d] + shift)
                else:
                    left.append(lc[d] + shift)
                    right.append(rc[d] + shift)
        centre = (offsets[0] + offsets[-1]) / 2
        pos = {id(n): 0.0}
        for (p, _, _), off in zip(subs, offsets):
            pos.update({k: v + off - centre for k, v in p.items()})
        return pos, [-hw] + [v - centre for v in left], [hw] + [v - centre for v in right]

    xs, lc, rc = rec(root)
    depth = {}

    def walk(n, d):
        depth[id(n)] = d
        for c in n.children:
            walk(c, d + 1)

    walk(root, 0)
    return xs, depth, style, min(lc), max(rc)


def _draw_tree(ax, root: _Node, x0: float, sig: int, y0: float = 0.0):
    """Draw with the root at (x0, y0). Returns (xmin, xmax, ymin)."""
    xs, depth, style, lo, hi = _layout(root, sig)

    def P(n):
        return x0 + xs[id(n)], y0 - LEVEL * depth[id(n)]

    for n, st in style.values():
        px, py = P(n)
        for c in n.children:
            cx, cy = P(c)
            ax.plot([px, cx], [py - st[3] / 2, cy + style[id(c)][1][3] / 2], color=EDGE, lw=0.9,
                    zorder=1, solid_capstyle="round")
    for n, (shape, s, w, h, fc, ec, tc) in style.values():
        px, py = P(n)
        if shape == "circle":
            ax.add_patch(Circle((px, py), w / 2, fc=fc, ec=ec, lw=0.8, zorder=3))
        else:
            ax.add_patch(FancyBboxPatch((px - w / 2, py - h / 2), w, h, lw=0.8, zorder=3, fc=fc, ec=ec,
                                        boxstyle=f"round,pad=0,rounding_size={0.08 if n.kind == 'var' else 0.05}"))
        big = n.kind == "op" and len(s) <= 2
        ax.text(px, py, s, ha="center", va="center", color=tc, zorder=5,
                fontsize=FONT + 2 if big else FONT)
    ymin = y0 - LEVEL * max(depth.values()) - max(st[3] for _, st in style.values()) / 2
    return x0 + lo, x0 + hi, ymin


def _text_box(t, r, dpi):
    """(x0, x1, y0, y1) of a text artist in data units (= inches), from its anchor and
    alignment; the size comes from the renderer, so it does not depend on the axis limits."""
    bb = t.get_window_extent(r)
    w, h = bb.width / dpi, bb.height / dpi
    x, y = t.get_position()
    ha, va = t.get_horizontalalignment(), t.get_verticalalignment()
    x0 = x - {"left": 0.0, "center": w / 2, "right": w}[ha]
    y0 = y - {"bottom": 0.0, "baseline": 0.0, "center": h / 2, "center_baseline": h / 2, "top": h}[va]
    return x0, x0 + w, y0, y0 + h


def _fit(fig, ax, pad=0.2):
    """Size the figure so every artist fits; data units are inches."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    for t in ax.texts:
        if t.get_text():
            a, c, b, d = _text_box(t, r, fig.dpi)
            x0, x1, y0, y1 = min(x0, a - pad), max(x1, c + pad), min(y0, b - pad), max(y1, d + pad)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    fig.set_size_inches(x1 - x0, y1 - y0)


# ------------------------------------------------------------------ drawing one candidate
def _new_figure():
    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_aspect("equal")
    fig.patch.set_facecolor("white")
    return fig, ax


def _prepare(gp, candidate, tree_names, simplify):
    trees = candidate_to_trees(gp, candidate)
    if simplify:
        trees = [_simplify(t) for t in trees]
    if tree_names is None:
        tree_names = [None] if len(trees) == 1 else [f"tree {i}" for i in range(len(trees))]
    if len(tree_names) != len(trees):
        raise ValueError(f"{len(tree_names)} tree names for {len(trees)} trees")
    return trees, list(tree_names)


def _draw_candidate(ax, trees, tree_names, sig, equations, header, ox, oy, header_color=INK_2):
    """Header, trees side by side (roots at height oy) and equations underneath, starting
    at x = ox. Returns the drawn region (xmin, xmax, ybottom, ytop) without text overhang."""
    x, boxes = ox, []
    for t, name in zip(trees, tree_names):
        _, _, _, lo, hi = _layout(t, sig)
        name_w = TextPath((0, 0), name, size=FONT + 1).get_extents().width / 72 if name else 0.0
        left, right = min(lo, -name_w / 2), max(hi, name_w / 2)  # around the root: tree + caption
        xr = x - left                                           # root x; caption sits above it
        b = _draw_tree(ax, t, xr, sig, oy)
        if name:
            ax.text(xr, oy + 0.42, name, ha="center", va="bottom", fontsize=FONT + 1,
                    color=INK, weight="bold")
        boxes.append((x, x + right - left, b[2]))
        x += right - left + GAP
    xmin, xmax = boxes[0][0], boxes[-1][1]
    ytop = oy + 0.42 + (0.3 if any(tree_names) else 0.2)

    y = min(b[2] for b in boxes) - 0.35
    if equations:
        for t, name in zip(trees, tree_names):
            eq = _equation(t, sig)
            if eq is None:
                break
            lhs = f"{name} = " if name else ""
            ax.text(xmin, y, lhs + eq, ha="left", va="top", fontsize=FONT + 1, color=INK_2)
            y -= 0.34
    if header:
        ax.text(xmin, ytop + 0.1, header, ha="left", va="bottom", fontsize=FONT + 1,
                color=header_color)
        ytop += 0.1
    return xmin, xmax, y, ytop


# ------------------------------------------------------------------ choosing a candidate
def _complexity(gp, solutions) -> np.ndarray:
    """Kozax's complexity (summed operator FLOPs); node count if the GP has no FLOP table."""
    ops = np.asarray(solutions)[..., 0].astype(int)
    flops = getattr(gp, "operator_flops", None)
    if flops is None:
        return (ops > 0).reshape(len(ops), -1).sum(1).astype(float)
    return np.asarray(flops)[ops].reshape(len(ops), -1).sum(1)


def front_solutions(gp):
    """(fitness, complexity, solutions) of the final Pareto front, in the order
    `gp.print_pareto_front()` lists them; placeholder solutions (max fitness) dropped."""
    fit, sols = (np.asarray(a) for a in gp.pareto_front)
    keep = fit != gp.max_fitness if fit.ndim == 1 else np.all(fit != gp.max_fitness, axis=1)
    fit, sols = fit[keep], sols[keep]
    comp = _complexity(gp, sols)
    if fit.ndim == 1:                               # single objective: by complexity
        order = np.argsort(comp, kind="stable")
    elif getattr(gp, "complexity_objective", False):
        order = np.lexsort([fit[:, k] for k in range(fit.shape[1] - 1, -1, -1)] + [comp])
    else:                                           # by objectives, first one primary
        order = np.lexsort([fit[:, k] for k in range(fit.shape[1] - 1, -1, -1)])
    return fit[order], comp[order], sols[order]


def select_candidate(gp, which: Union[str, int] = "best"):
    """(candidate, fitness, complexity, index) of a solution on the final front.
    which: "best" (lowest fitness; first objective for multi-objective fronts),
    "simplest", or an index into `front_solutions` (negative counts from the end)."""
    fit, comp, sols = front_solutions(gp)
    if len(sols) == 0:
        raise ValueError("The Pareto front is empty; run gp.fit first.")
    if which == "best":
        score = fit if fit.ndim == 1 else fit[:, 0]
        i = int(np.lexsort([comp, score])[0])       # ties: the simpler one
    elif which == "simplest":
        i = 0 if fit.ndim == 1 else int(np.argmin(comp))
    elif isinstance(which, (int, np.integer)):
        if not -len(sols) <= which < len(sols):
            raise IndexError(f"which={which}, but the front has {len(sols)} solutions")
        i = int(which) % len(sols)
    else:
        raise ValueError(f"which must be 'best', 'simplest' or an int, got {which!r}")
    return sols[i], fit[i], comp[i], i


# ------------------------------------------------------------------ public
def plot_solution(gp, which: Union[str, int] = "best", candidate=None,
                  tree_names: Optional[Sequence[str]] = None, simplify: bool = True,
                  equations: bool = True, sig: int = 3, title: Union[str, bool] = True,
                  save: Optional[str] = None, dpi: int = 200):
    """Draw the expression tree(s) of one candidate of a fitted GeneticProgramming.

    gp:          the GeneticProgramming object (after `fit`); supplies the node names
                 and, unless `candidate` is given, the Pareto front.
    which:       "best" (default), "simplest", or the index of a front solution in the
                 order `gp.print_pareto_front()` prints them.
    candidate:   draw this array (num_trees, max_nodes, 2 + max_arity) instead.
    tree_names:  caption per tree, e.g. ["dx/dt", "dy/dt"] (default "tree 0", ...).
    simplify:    fold constant-only subtrees and merge chains of + / * into one node.
    equations:   list each tree's formula under the diagrams (needs sympy).
    sig:         significant digits of constants.
    title:       True for "fitness ... · complexity ..." (front solutions only), a string, or False.
    save:        path to save to (format from the extension: .png, .pdf, .svg, ...).

    Returns the matplotlib Figure. Figures are drawn at a fixed scale, so a larger
    tree gives a larger figure rather than smaller text.
    """
    info = None
    if candidate is None:
        candidate, fit, comp, idx = select_candidate(gp, which)
        f = np.atleast_1d(fit)
        info = _header(idx, idx == select_candidate(gp, "best")[3], f, comp)
    trees, tree_names = _prepare(gp, candidate, tree_names, simplify)
    fig, ax = _new_figure()
    s = (title if isinstance(title, str) else info) if title else None
    xmin, xmax, ybot, ytop = _draw_candidate(ax, trees, tree_names, sig, equations, s, 0.0, 0.0)
    ax.set_xlim(xmin - 0.2, xmax + 0.2)
    ax.set_ylim(ybot, ytop)
    fig.patch.set_facecolor("white")
    _fit(fig, ax)
    if save:
        fig.savefig(save, dpi=dpi, facecolor="white")
    return fig


def _header(i, is_best, fit, comp):
    return (f"solution {i}" + ("  (best)" if is_best else "") + "  ·  fitness "
            + ", ".join(_fmt(v, 4) for v in np.atleast_1d(fit)) + f"  ·  complexity {_fmt(comp, 4)}")


def _extent(ax, region, pad):
    """Drawn region of an axes including text overhang, in inches."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    x0, x1, y0, y1 = region
    for t in ax.texts:
        if t.get_text():
            a, c, b, d = _text_box(t, r, fig.dpi)
            x0, x1, y0, y1 = min(x0, a), max(x1, c), min(y0, b), max(y1, d)
    return x0 - pad, x1 + pad, y0 - pad, y1 + pad


def plot_pareto_front(gp, solutions: Optional[Sequence[int]] = None, ncols: Optional[int] = None,
                      tree_names: Optional[Sequence[str]] = None, simplify: bool = True,
                      equations: bool = True, sig: int = 3, max_width: float = 16.0,
                      title: Union[str, bool] = True, save: Optional[str] = None, dpi: int = 200):
    """Overview of the final Pareto front: one panel per solution, simplest first.

    Each panel is what `plot_solution(gp, which=k)` draws for solution k (header, trees,
    equations); the best solution's panel is outlined. `solutions` picks a subset of
    front indices (default all). Layout: `ncols` panels per row (1 = one vertical
    column, len(front) = one horizontal row); with ncols=None, rows wrap at
    `max_width` inches instead. Other arguments as in `plot_solution`.

    Returns the matplotlib Figure (fixed scale: more or larger solutions, larger figure).
    """
    fit, comp, sols = front_solutions(gp)
    if len(sols) == 0:
        raise ValueError("The Pareto front is empty; run gp.fit first.")
    if ncols is not None and ncols < 1:
        raise ValueError(f"ncols must be >= 1 or None, got {ncols}")
    _, _, _, best = select_candidate(gp, "best")
    idx = list(range(len(sols))) if solutions is None else [int(e) % len(sols) for e in solutions]

    pad, gap = 0.25, 0.3                                     # inside / between panels, inches
    panels = []
    for i in idx:
        trees, names = _prepare(gp, sols[i], tree_names, simplify)
        f = np.atleast_1d(fit[i])
        head = _header(i, i == best, f, comp[i])
        scratch, sax = _new_figure()                         # measure the panel at the origin
        e = _extent(sax, _draw_candidate(sax, trees, names, sig, equations, head, 0.0, 0.0), pad)
        plt.close(scratch)
        panels.append((i, trees, names, head, e))

    rows, row, w = [], [], 0.0                               # greedy row filling
    for p in panels:
        pw = p[4][1] - p[4][0]
        full = len(row) >= ncols if ncols else w + gap + pw > max_width
        if row and full:
            rows.append(row)
            row, w = [], 0.0
        w += (gap if row else 0.0) + pw
        row.append(p)
    rows.append(row)

    fig, ax = _new_figure()
    top = 0.0
    if title:
        s = title if isinstance(title, str) else f"Pareto front  ·  {len(sols)} solutions, simplest first"
        ax.text(0.0, 0.15, s, ha="left", va="bottom", fontsize=FONT + 3, color=INK)
    right, y = 0.0, -0.1
    for row in rows:
        h = max(p[4][3] - p[4][2] for p in row)
        x = 0.0
        for i, trees, names, head, (ex0, ex1, ey0, ey1) in row:
            ox, oy = x - ex0, y - ey1                        # panel top-left at (x, y)
            _draw_candidate(ax, trees, names, sig, equations, head, ox, oy,
                            header_color=INK if i == best else INK_2)
            ax.add_patch(FancyBboxPatch((x, y - h), ex1 - ex0, h, zorder=0,
                                        boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=SURFACE, ec=INK_2 if i == best else EDGE,
                                        lw=1.4 if i == best else 0.6))
            x += ex1 - ex0 + gap
        right = max(right, x - gap)
        y -= h + gap
    ax.set_xlim(-0.1, right + 0.1)
    ax.set_ylim(y + gap - 0.1, top + 0.5)
    _fit(fig, ax, pad=0.15)
    if save:
        fig.savefig(save, dpi=dpi, facecolor="white")
    return fig
