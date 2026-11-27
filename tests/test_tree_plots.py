"""plot_solution on a stand-in GP object (no JAX): front selection, parsing,
simplification and drawing.  python -m pytest tests/test_tree_plots.py"""
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from kozax.visualisation import tree_plots as V

# node ids as Kozax assigns them: 0 empty, 1 constant, operators, then variables
NAMES = {2: "+", 3: "*", 4: "sin", 5: "x0", 6: "x1"}
SLOTS = [0, 0, 2, 2, 1, 0, 0]
FLOPS = np.array([0, 0, 1, 1, 1, 0, 0], float)
PLUS, MUL, SIN, X0, X1 = 2, 3, 4, 5, 6


def tree(rows, n=8):
    """rows [op, c1, c2, value], padded at the top with empty rows (root stays last)."""
    a = np.array([r for r in rows], float)
    k = len(a)
    a[:, 1:3] = np.where(a[:, 1:3] >= 0, a[:, 1:3] + (n - k), -1)
    return np.concatenate([np.tile([0, -1, -1, 0.0], (n - k, 1)), a])


T_X0 = tree([[X0, -1, -1, 0]])
# (x0 * 2) + sin(x1)
T_MID = tree([[X0, -1, -1, 0], [1, -1, -1, 2.0], [MUL, 0, 1, 0], [X1, -1, -1, 0],
              [SIN, 3, -1, 0], [PLUS, 2, 4, 0]])
# ((x0 + (1 + 2)) + x1)
T_FOLD = tree([[1, -1, -1, 1.0], [1, -1, -1, 2.0], [PLUS, 0, 1, 0], [X0, -1, -1, 0],
               [PLUS, 3, 2, 0], [X1, -1, -1, 0], [PLUS, 4, 5, 0]])


def gp(fitness, cands):
    return SimpleNamespace(node_to_string=NAMES, slots=np.array(SLOTS), operator_flops=FLOPS,
                           max_fitness=1e8, pareto_front=(np.array(fitness), np.stack(cands)))


def test_front_order_and_selection():
    # 2-tree candidates; Kozax stores the front in any order, plus a placeholder solution
    g = gp([0.5, 3.0, 1e8, 0.2], [np.stack([T_MID, T_X0]), np.stack([T_X0, T_X0]),
                                  np.stack([T_X0, T_X0]), np.stack([T_MID, T_FOLD])])
    fit, comp, _ = V.front_solutions(g)
    assert list(fit) == [3.0, 0.5, 0.2] and list(comp) == [0, 3, 6]   # by complexity
    assert V.select_candidate(g, "best")[1] == 0.2
    assert V.select_candidate(g, "simplest")[1] == 3.0
    assert V.select_candidate(g, 1)[1] == 0.5 and V.select_candidate(g, -1)[1] == 0.2
    with pytest.raises(IndexError):
        V.select_candidate(g, 3)


def test_simplify():
    t = V._simplify(V.candidate_to_trees(gp([0.0], [T_FOLD[None]]), T_FOLD)[0])
    assert t.name == "+" and [c.name or c.value for c in t.children] == ["x0", "x1", 3.0]


@pytest.mark.parametrize("ext", ["png", "pdf"])
def test_plot(tmp_path, ext):
    g = gp([0.5, 0.2], [np.stack([T_MID, T_X0]), np.stack([T_MID, T_FOLD])])
    p = tmp_path / f"best.{ext}"
    fig = V.plot_solution(g, tree_names=["dx/dt", "u"], save=str(p))
    assert p.stat().st_size > 1000
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any(s.startswith("solution 1  (best)") for s in texts)       # best = most complex here
    assert any(s.startswith("u = $") for s in texts)
    V.plot_solution(g, candidate=T_MID, equations=False, title=False)   # single tree array


def test_bad_names():
    g = gp([0.5], [np.stack([T_MID, T_X0])])
    with pytest.raises(ValueError):
        V.plot_solution(g, tree_names=["only one"])


def test_pareto_front(tmp_path):
    g = gp([0.5, 0.2, 1e8], [np.stack([T_MID, T_X0]), np.stack([T_MID, T_FOLD]),
                            np.stack([T_X0, T_X0])])            # last one is a placeholder
    p = tmp_path / "front.png"
    fig = V.plot_pareto_front(g, tree_names=["dx/dt", "u"], save=str(p))
    assert p.stat().st_size > 1000
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert sum(s.startswith("solution ") for s in texts) == 2       # placeholder dropped
    assert any(s.startswith("solution 1  (best)") for s in texts)
    fig = V.plot_pareto_front(g, solutions=[0], max_width=1.0, title=False)
    assert sum(t.get_text().startswith("solution ") for t in fig.axes[0].texts) == 1


def _rows(fig):
    """Distinct heights of the panel frames = number of rows."""
    return len({round(p.get_y() + p.get_height(), 3) for p in fig.axes[0].patches
                if p.get_zorder() == 0})


def test_pareto_front_ncols():
    g = gp([0.5, 0.2, 0.1], [np.stack([T_X0, T_X0]), np.stack([T_MID, T_X0]),
                            np.stack([T_MID, T_FOLD])])
    assert _rows(V.plot_pareto_front(g, ncols=1)) == 3
    assert _rows(V.plot_pareto_front(g, ncols=2)) == 2
    assert _rows(V.plot_pareto_front(g, ncols=3, max_width=0.1)) == 1   # ncols overrides
    with pytest.raises(ValueError):
        V.plot_pareto_front(g, ncols=0)
