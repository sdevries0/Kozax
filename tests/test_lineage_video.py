"""kozax.visualisation.lineage_video on a hand-made 3-generation record (no JAX)."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

from kozax.visualisation import lineage_video as LV
from kozax.visualisation import tree_plots as V
from test_tree_plots import MUL, PLUS, SIN, T_FOLD, T_MID, T_X0, X0, X1, gp, tree

# generation 0: x0 | x0 ; gen 1: mutation of tree 0 -> (x0*2)+sin(x1) ; gen 2: constants change
T_MID2 = tree([[X0, -1, -1, 0], [1, -1, -1, 3.0], [MUL, 0, 1, 0], [X1, -1, -1, 0],
               [SIN, 3, -1, 0], [PLUS, 2, 4, 0]])


def record():
    c0, c1, c2 = (np.stack([a, T_X0]) for a in (T_X0, T_MID, T_MID2))
    other = np.stack([T_FOLD, T_X0])
    pops = np.stack([np.stack([np.stack([c0, other])]), np.stack([np.stack([c1, other])]),
                     np.stack([np.stack([c2, other])])])            # (G=3, P=1, N=2, T=2, nodes, 4)
    kind = np.array([[[3, 3]], [[2, 0]], [[0, 0]]])
    parent = np.full((3, 1, 2, 2), -1)
    parent[1, 0, 0] = parent[2, 0, 0] = (0, 0)
    parent[1, 0, 1] = parent[2, 0, 1] = (0, 1)
    mutation = np.full((3, 1, 2, 2), -1)
    mutation[1, 0, 0, 0] = LV.MUTATIONS.index("add_subtree")
    return {"populations": pops, "fitness": np.array([[[3.0, 2.0]], [[1.0, 2.0]], [[0.5, 2.0]]]),
            "kind": kind, "parent": parent, "donor": np.full((3, 1, 2, 2), -1), "mutation": mutation}


def test_ancestry_and_locate():
    r = record()
    assert LV.locate(r, r["populations"][2, 0, 0]) == (2, 0, 0)
    assert LV.locate(r, r["populations"][0, 0, 1]) == (2, 0, 1)        # latest copy
    assert LV.ancestry(r, 2, 0, 0) == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    with pytest.raises(ValueError):
        LV.locate(r, np.stack([T_FOLD, T_FOLD]))


def test_match_insert():
    g = gp([1.0], [np.stack([T_X0, T_X0])])
    a = V.candidate_to_trees(g, T_MID)[0]                             # (x0*2)+sin(x1)
    b = V.candidate_to_trees(g, T_FOLD)[0]
    M, relabel = LV._match(a, a)
    assert len(M) == LV._size(a) and not relabel
    M, _ = LV._match(a, b)                                            # partial overlap only
    assert 0 < len(M) <= LV._size(b)
    # operator change at the root: (x0*2)+sin(x1) -> (x0*2)*sin(x1); loose keeps both subtrees
    c = V.candidate_to_trees(g, tree([[X0, -1, -1, 0], [1, -1, -1, 2.0], [MUL, 0, 1, 0],
                                      [X1, -1, -1, 0], [SIN, 3, -1, 0], [MUL, 2, 4, 0]]))[0]
    c, a2 = V._simplify(c), V._simplify(a)
    M, relabel = LV._match(a2, c, loose=True)
    assert len(M) == LV._size(c) and id(c) in relabel


def test_video(tmp_path):
    r = record()
    g = gp([0.5, 2.0], [r["populations"][2, 0, 0], r["populations"][2, 0, 1]])
    p = tmp_path / "v.gif"
    LV.lineage_video(g, r, tree_names=["f", "u"], save=str(p), fps=5, dpi=40)
    assert p.stat().st_size > 1000
    r2 = dict(r)
    del r2["donor"]
    with pytest.raises(KeyError):
        LV.lineage_video(g, r2, save=str(tmp_path / "x.gif"))
