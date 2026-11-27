"""Video of how one Kozax solution was built, edit by edit, from a lineage record.

Companion of kozax.visualisation.tree_plots (same node style). Optional extra dependencies:
matplotlib and sympy (pip install matplotlib sympy), plus ffmpeg for .mp4
(a .gif works with Pillow alone).

    from kozax.visualisation.lineage_video import lineage_video
    gp.fit(key, data, record_lineage=True)            # fills gp.lineage_record
    lineage_video(gp)                                 # the final best, -> lineage.mp4
    lineage_video(gp, which=3, save="s3.gif", tree_names=["dx/dt", "dy/dt"])
    save_record(gp.lineage_record, "run.npz")         # keep it; lineage_video(gp, "run.npz") later

The lineage record
------------------
Written by `GeneticProgramming.fit(..., record_lineage=True)` to `gp.lineage_record`. A dict (or an .npz with these keys) of arrays over generations G, islands P and
candidates N; T trees per candidate:

    populations  (G, P, N, T, max_nodes, 2 + max_arity)  every generation's population,
                                                          as Kozax stores it
    fitness      (G, P, N) or (G, P, N, objectives)
    kind         (G, P, N) int   how candidate (g, p, i) was made from generation g-1:
                                 0 copy (elite), 1 crossover, 2 mutation, 3 new random tree
                                 (generation 0: all 3)
    parent       (G, P, N, 2) int  (island, index) of the main parent in generation g-1; -1 if none
    donor        (G, P, N, 2) int  (island, index) of the second parent of a crossover; else -1
    mutation     (G, P, N, T) int  mutation operator per tree (index into MUTATIONS); -1 if
                                   that tree was not mutated

Constants re-optimised after reproduction show up as changed constants between
parent and child; the video shows them as constant updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .tree_plots import Circle, FancyBboxPatch, TextPath  # raises a clear error without matplotlib
from .tree_plots import (EDGE, FONT, GAP, INK, INK_2, LEVEL, VAR, _complexity, _equation, _fmt,
                        _layout, _new_figure, _prepare, select_candidate)

__all__ = ["lineage_video", "ancestry", "locate", "load_record", "save_record",
           "KINDS", "MUTATIONS", "RECORD_KEYS"]

KINDS = ["copy", "crossover", "mutation", "new"]
MUTATIONS = ["add_subtree", "mutate_leaf", "mutate_operator", "delete_operator", "insert_operator"]
RECORD_KEYS = ["populations", "fitness", "kind", "parent", "donor", "mutation"]
_MUT_TEXT = {"add_subtree": "added a subtree", "mutate_leaf": "changed a leaf",
             "mutate_operator": "changed an operator", "delete_operator": "deleted an operator",
             "insert_operator": "inserted an operator"}

AMBER, AQUA = "#d98a1c", "#159a94"            # mutation, crossover


# ------------------------------------------------------------------ record
def save_record(record: Dict, path: str):
    np.savez_compressed(path, **{k: np.asarray(record[k]) for k in RECORD_KEYS})


def load_record(path: str) -> Dict:
    z = np.load(path)
    return {k: z[k] for k in RECORD_KEYS}


def _check(record):
    missing = [k for k in RECORD_KEYS if k not in record]
    if missing:
        raise KeyError(f"lineage record lacks {missing}")
    G, P, N = np.shape(record["kind"])
    if np.shape(record["populations"])[:3] != (G, P, N):
        raise ValueError("populations and kind disagree on (generations, islands, candidates)")


def ancestry(record, g: int, p: int, i: int) -> List[Tuple[int, int, int]]:
    """Main-parent chain of candidate (g, p, i) back to its origin, oldest first."""
    kind, parent = record["kind"], record["parent"]
    chain = [(g, p, i)]
    while g > 0 and kind[g, p, i] != 3:
        p, i = (int(v) for v in parent[g, p, i])
        if p < 0:
            break
        g -= 1
        chain.append((g, p, i))
    return chain[::-1]


def locate(record, candidate) -> Tuple[int, int, int]:
    """(g, p, i) of the latest copy of `candidate` in the recorded populations. Kozax's
    Pareto front keeps the best solution ever found per complexity, so it can be older
    than the final population."""
    pops = record["populations"]
    c = np.asarray(candidate, pops.dtype)
    for g in range(len(pops) - 1, -1, -1):
        hit = np.all(pops[g] == c, axis=tuple(range(2, pops.ndim - 1)))
        if hit.any():
            p, i = np.argwhere(hit)[0]
            return g, int(p), int(i)
    raise ValueError("candidate not found in the recorded populations")


# ------------------------------------------------------------------ matching two trees
def _iter(n):                       # pre-order
    yield n
    for c in n.children:
        yield from _iter(c)


def _size(n):
    return sum(1 for _ in _iter(n))


def _label(n):
    return ("c",) if n.kind == "const" else (n.kind, n.name)


def _skey(n):
    return (_label(n),) + tuple(_skey(c) for c in n.children)


def _match(old, new, loose=False):
    """new node id -> old node, plus the ids of relabelled new nodes.
    1. top-down along equal labels (constants match constants);
    2. remaining new subtrees that also exist, unmatched, in the old tree (moved by
       insert / delete / crossover), largest first;
    3. a remaining new node under a matched parent takes the old child in the same slot
       if both have the same arity (operator / leaf changed in place)."""
    M, used, relabel = {}, set(), set()

    def top_down(a, b):
        if id(b) in M or id(a) in used or _label(a) != _label(b) or len(a.children) != len(b.children):
            return
        M[id(b)] = a
        used.add(id(a))
        for ca, cb in zip(a.children, b.children):
            top_down(ca, cb)

    top_down(old, new)

    def free(n, done):
        return all(id(m) not in done for m in _iter(n))

    def whole(a, b):
        M[id(b)] = a
        used.add(id(a))
        for ca, cb in zip(a.children, b.children):
            whole(ca, cb)

    for b in sorted((n for n in _iter(new) if free(n, M) and _size(n) >= 2), key=lambda n: -_size(n)):
        if not free(b, M):
            continue
        for a in _iter(old):
            if free(a, used) and _skey(a) == _skey(b):
                whole(a, b)
                break

    parent_of = {id(c): n for n in _iter(new) for c in n.children}

    def slot(b):
        if id(b) not in M:
            par = parent_of.get(id(b))
            cand = None
            if par is None:
                cand = old
            elif id(par) in M:
                pa, k = M[id(par)], [id(c) for c in par.children].index(id(b))
                cand = pa.children[k] if k < len(pa.children) else None
            if cand is not None and id(cand) not in used and len(cand.children) == len(b.children):
                M[id(b)] = cand
                used.add(id(cand))
                relabel.add(id(b))
                for ca, cb in zip(cand.children, b.children):
                    top_down(ca, cb)
        for c in b.children:
            slot(c)

    slot(new)
    if loose:
        # After a mutation the rest of the tree is kept; simplification (merged + / * chains)
        # can still move it to another depth. Root counts as relabelled whatever its arity;
        # an unmatched node under a matched parent takes an unused node of the same
        # structure from the parent's old subtree.
        if id(new) not in M and id(old) not in used:
            M[id(new)] = old
            used.add(id(old))
            relabel.add(id(new))

        def adopt(b):
            for c in b.children:
                if id(c) not in M and id(b) in M:
                    for a in _iter(M[id(b)]):
                        if a is not M[id(b)] and free(a, used) and _skey(a) == _skey(c):
                            whole(a, c)
                            break
                adopt(c)

        adopt(new)
    return M, relabel


# ------------------------------------------------------------------ steps of the chain
@dataclass
class _Tree:
    root: object
    pos: Dict[int, Tuple[float, float]]          # node id -> (x, y), root at (0, 0)
    style: Dict[int, tuple]
    lo: float
    hi: float
    depth: int


def _tree(root, sig):
    xs, depth, style, lo, hi = _layout(root, sig)
    pos = {k: (xs[k], -LEVEL * depth[k]) for k in xs}
    return _Tree(root, pos, {k: v[1] for k, v in style.items()}, lo, hi, max(depth.values()))


@dataclass
class _Step:
    g: int
    trees: List[_Tree]
    fitness: np.ndarray
    complexity: float
    kind: str
    mutations: List[Optional[str]]
    changed: List[str]                         # per tree: "same", "const", "struct"
    caption: str
    equations: List[Optional[str]]


def _changes(a, b):
    if _skey(a) != _skey(b):
        return "struct"
    va = [n.value for n in _iter(a) if n.kind == "const"]
    vb = [n.value for n in _iter(b) if n.kind == "const"]
    return "same" if np.allclose(va, vb, rtol=1e-6, atol=0) else "const"


def _caption(kind, mutations, changed, names):
    which = [names[k] or f"tree {k}" for k, c in enumerate(changed) if c == "struct"]
    if kind == "new":
        return "new random candidate"
    if kind == "crossover" and which:
        return "crossover: " + ", ".join(which) + " gets material from another candidate"
    if kind == "mutation" and which:
        parts = [f"{names[k] or f'tree {k}'} {_MUT_TEXT.get(m, m)}" for k, m in enumerate(mutations)
                 if m is not None and changed[k] == "struct"]
        return "mutation: " + "; ".join(parts or which)
    if any(c == "const" for c in changed):
        return "constants re-optimised"
    return "copied unchanged"


# ------------------------------------------------------------------ drawing
def _ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _mix(c1, c2, h):
    import matplotlib.colors as mc
    a, b = np.array(mc.to_rgb(c1)), np.array(mc.to_rgb(c2))
    return tuple(a + (b - a) * h)


def _node(ax, st, x, y, scale=1.0, alpha=1.0, hl=None, h=0.0, label=None):
    shape, s, w, hh, fc, ec, tc = st
    if label is not None:
        s = label
    if scale <= 0.02 or alpha <= 0.02:
        return
    w, hh = w * scale, hh * scale
    lw = 0.8
    if hl is not None and h > 0:
        ec, fc, lw = _mix(ec, hl, h), _mix(fc, hl, 0.35 * h) if fc != VAR else fc, 0.8 + 1.6 * h
    if shape == "circle":
        ax.add_patch(Circle((x, y), w / 2, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=3))
    else:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - hh / 2), w, hh, lw=lw, fc=fc, ec=ec, alpha=alpha,
                                    zorder=3, boxstyle="round,pad=0,rounding_size=0.06"))
    big = shape == "circle"
    ax.text(x, y, s, ha="center", va="center", color=tc, alpha=alpha, zorder=5,
            fontsize=(FONT + 2 if big else FONT) * scale)


def _edge(ax, p, c, sp, sc, alpha=1.0):
    if alpha > 0.02:
        ax.plot([p[0], c[0]], [p[1] - sp[3] / 2, c[1] + sc[3] / 2], color=EDGE, lw=0.9,
                alpha=alpha, zorder=1, solid_capstyle="round")


def _draw_transition(ax, A: _Tree, B: _Tree, x0, t, h, hl, loose=False):
    """Tree morphing from A to B (t: 0..1), root at (x0, 0); h: highlight strength."""
    e = _ease(t)
    if A is None or A is B:
        for n in _iter(B.root):
            for c in n.children:
                _edge(ax, _off(B.pos[id(n)], x0), _off(B.pos[id(c)], x0), B.style[id(n)], B.style[id(c)])
            _node(ax, B.style[id(n)], *_off(B.pos[id(n)], x0))
        return
    M, relabel = _match(A.root, B.root, loose)
    used = {id(a) for a in M.values()}
    P, S, scale, hlt = {}, {}, {}, {}
    for n in _iter(B.root):
        k = id(n)
        if k in M:
            a = M[k]
            (ax_, ay), (bx, by) = A.pos[id(a)], B.pos[k]
            P[k] = (x0 + ax_ + (bx - ax_) * e, ay + (by - ay) * e)
            S[k] = A.style[id(a)] if t < 0.5 else B.style[k]
            scale[k] = 1.0
            hlt[k] = h if k in relabel else 0.0
        else:
            P[k] = _off(B.pos[k], x0)
            S[k] = B.style[k]
            scale[k] = e
            hlt[k] = h
    for a in _iter(A.root):                     # removed: fade out where they were
        if id(a) not in used:
            pa = _off(A.pos[id(a)], x0)
            for c in a.children:
                _edge(ax, pa, _off(A.pos[id(c)], x0), A.style[id(a)], A.style[id(c)], alpha=1 - e)
            _node(ax, A.style[id(a)], *pa, scale=1.0, alpha=1 - e)
    for n in _iter(B.root):
        for c in n.children:
            _edge(ax, P[id(n)], P[id(c)], S[id(n)], S[id(c)], alpha=min(1.0, scale[id(c)] * 1.5))
    for n in _iter(B.root):
        k = id(n)
        _node(ax, S[k], *P[k], scale=scale[k], hl=hl, h=hlt[k])


def _off(p, x0):
    return x0 + p[0], p[1]


# ------------------------------------------------------------------ public
def lineage_video(gp, record=None, which: Union[str, int] = "best", candidate=None,
                  tree_names: Optional[Sequence[str]] = None, simplify: bool = True,
                  equations: bool = True, sig: int = 3, title: Optional[str] = None,
                  save: str = "lineage.mp4", fps: int = 30, dpi: int = 150,
                  morph: float = 0.7, hold: float = 0.9, const_time: float = 0.35,
                  show_constant_updates: bool = True, frame_slice: Optional[slice] = None):
    """Render how one solution was built: its main-parent chain, one edit at a time.

    gp, which, candidate, tree_names, simplify, equations, sig: as in `plot_solution`.
    record:  the lineage record (dict or path to .npz; see the module docstring); default
             `gp.lineage_record`, written by `gp.fit(..., record_lineage=True)`.
    title:   label at the start of the header line (default "solution k", "(best)" if so). The
             header goes on with generation, fitness and complexity of the step on screen.
    save:    .mp4 (needs ffmpeg) or .gif. Returns the path.
    morph, hold: seconds per structural edit (animation, then highlighted pause);
    const_time: seconds per constants-only change (0 or show_constant_updates=False skips them).
    frame_slice: render only these frames (for quick checks).

    Kept nodes slide to their new place, nodes added by a mutation grow in amber,
    material from a crossover in aqua, removed nodes fade out, relabelled nodes flash.
    Generations in which the candidate is copied unchanged are skipped (the counter jumps).
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, PillowWriter

    if record is None:
        record = getattr(gp, "lineage_record", None)
        if record is None:
            raise ValueError("no lineage record: run gp.fit(..., record_lineage=True) or pass record=")
    if isinstance(record, str):
        record = load_record(record)
    _check(record)
    label = title
    if candidate is None:
        candidate, _, _, idx = select_candidate(gp, which)
        if label is None:
            label = f"solution {idx}" + ("  (best)" if idx == select_candidate(gp, "best")[3] else "")
    G = len(record["kind"])
    chain = ancestry(record, *locate(record, candidate))

    # steps: the candidate at each link of the chain, with what changed since the previous link
    steps: List[_Step] = []
    prev = None
    for (g, p, i) in chain:
        trees, names = _prepare(gp, record["populations"][g, p, i], tree_names, simplify)
        kind = KINDS[int(record["kind"][g, p, i])]
        muts = [MUTATIONS[m] if m >= 0 else None for m in np.asarray(record["mutation"][g, p, i]).astype(int)]
        changed = (["struct"] * len(trees) if prev is None
                   else [_changes(a.root, b) for a, b in zip(prev.trees, trees)])
        if prev is not None and all(c == "same" for c in changed):
            continue
        if prev is not None and all(c != "struct" for c in changed) and not (show_constant_updates and const_time > 0):
            prev.g, prev.fitness = g, np.atleast_1d(record["fitness"][g, p, i])
            continue
        comp = float(_complexity(gp, record["populations"][g, p, i][None])[0])
        st = _Step(g, [_tree(t, sig) for t in trees], np.atleast_1d(record["fitness"][g, p, i]), comp,
                   kind, muts, changed, "", [_equation(t, sig) if equations else None for t in trees])
        st.caption = ("random initial candidate" if prev is None
                      else _caption(kind, muts, changed, names))
        steps.append(st)
        prev = st

    # fixed layout: column per tree wide enough for every step, root x fixed
    nT = len(steps[0].trees)
    cap_w = [TextPath((0, 0), n, size=FONT + 1).get_extents().width / 72 if n else 0.0 for n in names]
    left = [min(min(s.trees[k].lo for s in steps), -cap_w[k] / 2) for k in range(nT)]
    right = [max(max(s.trees[k].hi for s in steps), cap_w[k] / 2) for k in range(nT)]
    roots, x = [], 0.0
    for k in range(nT):
        roots.append(x - left[k])
        x += right[k] - left[k] + GAP
    width = x - GAP
    depth = max(s.trees[k].depth for s in steps for k in range(nT))
    tree_bottom = -LEVEL * depth - 0.35
    eq_h = 0.34 * nT if equations else 0.0
    W = max(width, 7.0) + 0.6
    top, bottom = 1.42, tree_bottom - 0.3 - eq_h - 0.15
    H = top - bottom
    W, H = np.ceil(W * dpi / 2) * 2 / dpi, np.ceil(H * dpi / 2) * 2 / dpi       # even pixel sizes
    xoff, R = -0.3, W - 0.6                     # content from x = 0 to R

    # timeline
    frames = []                                  # (step index, t, h)
    n_intro = int(round(1.0 * fps))
    frames += [(0, 1.0, 0.0)] * n_intro
    for k in range(1, len(steps)):
        struct = any(c == "struct" for c in steps[k].changed)
        nm = int(round((morph if struct else const_time * 0.6) * fps))
        nh = int(round((hold if struct else const_time * 0.4) * fps))
        frames += [(k, (j + 1) / nm, 1.0 if struct else 0.0) for j in range(nm)]
        frames += [(k, 1.0, (1.0 - j / max(nh - 1, 1)) if struct else 0.0) for j in range(nh)]
    frames += [(len(steps) - 1, 1.0, 0.0)] * int(round(2.5 * fps))
    if frame_slice is not None:
        frames = frames[frame_slice]

    fig, ax = _new_figure()
    fig.set_size_inches(W, H)
    fig.set_dpi(dpi)

    def draw(f):
        k, t, h = f
        ax.clear()
        ax.axis("off")
        ax.set_xlim(xoff, xoff + W)
        ax.set_ylim(bottom, top)
        ax.set_aspect("equal")
        s = steps[k]
        prev_s = steps[k - 1] if k > 0 else None
        hl = AQUA if s.kind == "crossover" else AMBER
        fit = ", ".join(_fmt(v, 4) for v in s.fitness)
        head = (f"{label}  ·  " if label else "") + (f"generation {s.g} / {G - 1}  ·  fitness {fit}"
                                                     f"  ·  complexity {_fmt(s.complexity, 4)}")
        ax.text(0, top - 0.25, head, ha="left", va="top", fontsize=FONT + 1, color=INK_2)
        cap_c = INK_2 if h <= 0 or prev_s is None else _mix(INK_2, hl, 0.8)
        ax.text(0, top - 0.62, s.caption, ha="left", va="top", fontsize=FONT + 1, color=cap_c)
        for j in range(nT):
            if names[j]:
                ax.text(roots[j], 0.42, names[j], ha="center", va="bottom", fontsize=FONT + 1,
                        color=INK, weight="bold")
            A = prev_s.trees[j] if prev_s is not None and s.changed[j] != "same" else None
            _draw_transition(ax, A, s.trees[j], roots[j], t, h if s.changed[j] == "struct" else 0.0, hl,
                             loose=s.kind != "crossover")
        if equations:
            eqs = s.equations if (t >= 0.5 or prev_s is None) else prev_s.equations
            y = tree_bottom - 0.3
            for j in range(nT):
                if eqs[j] is None:
                    break
                lhs = f"{names[j]} = " if names[j] else ""
                ax.text(0, y, lhs + eqs[j], ha="left", va="top", fontsize=FONT + 1, color=INK_2)
                y -= 0.34

    if save.endswith(".gif"):
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, save, dpi):
        for f in frames:
            draw(f)
            writer.grab_frame(facecolor="white")
    plt.close(fig)
    n_struct = sum(any(c == "struct" for c in s.changed) for s in steps[1:])
    tall = max(steps, key=lambda s: max(t.depth for t in s.trees))
    print(f"deepest tree: depth {max(t.depth for t in tall.trees)} at generation {tall.g}")
    print(f"lineage video: {len(chain)} generations in the chain, {n_struct} structural edits, "
          f"{len(steps) - 1 - n_struct} constant updates; {len(frames)} frames "
          f"({len(frames) / fps:.1f} s) -> {save}")
    return save
