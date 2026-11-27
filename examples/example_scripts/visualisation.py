"""
# Visualising solutions and how they were built

This example fits the Lotka-Volterra system as in `symbolic_regression_dynamical_system.py`, then
- draws the expression trees and equations of the best solution (`plot_solution`),
- draws an overview of the whole Pareto front (`plot_pareto_front`),
- renders a video of how the best solution was built over the generations (`lineage_video`).

The video needs a lineage record, which `fit` keeps when called with `record_lineage=True`. The flag
does not change the evolution itself.

Extra dependencies: matplotlib (pip install matplotlib), and ffmpeg for .mp4 output (a .gif works
without it).
"""

# Specify the cores to use for XLA
import os
os.environ["XLA_FLAGS"] = '--xla_force_host_platform_device_count=10'

import jax
import diffrax
import jax.numpy as jnp
import jax.random as jr

from kozax.genetic_programming import GeneticProgramming
from kozax.fitness_functions.ODE_fitness_function import ODEFitnessFunction
from kozax.environments.SR_environments.lotka_volterra import LotkaVolterra
from kozax.visualisation.tree_plots import plot_solution, plot_pareto_front
from kozax.visualisation.lineage_video import lineage_video, save_record


def get_data(key, env, dt, T, batch_size=20):
    x0s = env.sample_init_states(batch_size, key)
    ts = jnp.arange(0, T, dt)

    def solve(env, ts, x0):  # args = control input, zero here (drift reads args[0])
        system = diffrax.ODETerm(env.drift)
        sol = diffrax.diffeqsolve(system, diffrax.Dopri5(), ts[0], ts[-1], 0.001, x0, saveat=diffrax.SaveAt(ts=ts),
                                  max_steps=500, adjoint=diffrax.DirectAdjoint(), args=jnp.array([0.0]),
                                  stepsize_controller=diffrax.PIDController(atol=1e-7, rtol=1e-7, dtmin=0.001))
        return sol.ys

    ys = jax.vmap(solve, in_axes=[None, None, 0])(env, ts, x0s)
    return x0s, ts, ys


if __name__ == "__main__":
    key = jr.PRNGKey(0)
    data_key, gp_key = jr.split(key)

    env = LotkaVolterra()
    data = get_data(data_key, env, dt=0.2, T=30, batch_size=4)

    operator_list = [
        {"string": "+", "fn": lambda x, y: jnp.add(x, y), "arity": 2, "prob": 0.5, "flops": 1},
        {"string": "*", "fn": lambda x, y: jnp.multiply(x, y), "arity": 2, "prob": 0.5, "flops": 1}
    ]
    variable_list = [["x" + str(i) for i in range(env.n_var)]]
    layer_sizes = jnp.array([env.n_var])

    fitness_function = ODEFitnessFunction(solver=diffrax.Dopri5(), dt0=0.01, max_steps=300,
                                          stepsize_controller=diffrax.PIDController(atol=1e-6, rtol=1e-6, dtmin=0.001))
    strategy = GeneticProgramming(50, 100, fitness_function, operator_list, variable_list, layer_sizes,
                                  num_populations=5, constant_optimization=True, constant_optimization_steps=10,
                                  optimize_constants_elite=100, constant_step_size=0.05)

    # record_lineage=True keeps every generation and how each candidate was made in strategy.lineage_record
    strategy.fit(gp_key, data, verbose=10, record_lineage=True)

    # The menu: solution k in the plots below is entry k of this printout
    strategy.print_pareto_front()

    tree_names = ["dx0/dt", "dx1/dt"]

    # Trees and equations of the best solution; which="simplest" or which=k picks another one
    plot_solution(strategy, which="best", tree_names=tree_names, save="best_solution.png")

    # One panel per Pareto-front solution, simplest first, the best outlined
    plot_pareto_front(strategy, tree_names=tree_names, save="pareto_front.png")

    # How the best solution was built, edit by edit (mutations, crossovers, constant updates)
    lineage_video(strategy, which="best", tree_names=tree_names, save="lineage.mp4")

    # The record can be kept and the video rendered later: lineage_video(strategy, "lineage_record.npz")
    save_record(strategy.lineage_record, "lineage_record.npz")
