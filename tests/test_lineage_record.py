"""fit(record_lineage=True): the record has the documented format, describes the
children correctly, and recording does not change the evolution."""
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from kozax.genetic_programming import LINEAGE_RECORD_KEYS
from test_gp_workflows import SimpleRegressionFitness, _make_strategy, _toy_data

G, P, N = 6, 2, 20


def _fit(record_lineage, num_trees=1):
    strategy = _make_strategy(SimpleRegressionFitness(), num_generations=G, num_populations=P, population_size=N)
    strategy.migration_period = 2          # migrate after generations 1, 3, 5 (also exercises origins)
    strategy.migration_size = 3
    strategy.fit(jr.PRNGKey(1), _toy_data(), record_lineage=record_lineage)
    return strategy


def test_record_format_and_consistency():
    gp = _fit(True)
    rec = gp.lineage_record
    assert set(rec) == set(LINEAGE_RECORD_KEYS)
    T = gp.num_trees
    assert rec["populations"].shape[:4] == (G, P, N, T)
    assert rec["fitness"].shape[:3] == (G, P, N)
    assert rec["kind"].shape == (G, P, N) and rec["parent"].shape == (G, P, N, 2)
    assert rec["donor"].shape == (G, P, N, 2) and rec["mutation"].shape == (G, P, N, T)
    assert np.all(rec["kind"][0] == 3) and np.all(rec["parent"][0] == -1)

    pops, kind, parent, donor, mutation = (rec[k] for k in ["populations", "kind", "parent", "donor", "mutation"])
    assert np.all(np.isin(kind, [0, 1, 2, 3]))
    assert np.all((kind[1:] == 0).sum(-1) == 5)                       # 5 elites per island
    has_parent = kind != 3
    assert np.all((parent[..., 0] >= 0) == has_parent)
    assert np.all((donor[..., 0] >= 0) == (kind == 1))
    assert np.all((mutation >= 0).any(-1) == (kind == 2))
    assert np.all(parent[..., 0] < P) and np.all(parent[..., 1] < N)

    for g in range(1, G):
        for p in range(P):
            for i in range(N):
                child = pops[g, p, i]
                pp, pi = parent[g, p, i]
                if kind[g, p, i] == 0:                                    # elite: exact copy
                    np.testing.assert_array_equal(child, pops[g - 1, pp, pi])
                elif kind[g, p, i] == 2:                                  # mutation: other trees unchanged
                    for t in np.where(mutation[g, p, i] < 0)[0]:
                        np.testing.assert_array_equal(child[t], pops[g - 1, pp, pi, t])


def test_recording_does_not_change_evolution():
    on, off = _fit(True), _fit(False)
    assert off.lineage_record is None
    final = on.lineage_record["populations"][-1]
    np.testing.assert_array_equal(np.asarray(on.pareto_front[0]), np.asarray(off.pareto_front[0]))
    np.testing.assert_array_equal(np.asarray(on.pareto_front[1]), np.asarray(off.pareto_front[1]))
    assert final.shape[:2] == (P, N)


def test_record_keys_match_lineage_video():
    from kozax.visualisation.lineage_video import RECORD_KEYS
    assert RECORD_KEYS == LINEAGE_RECORD_KEYS
