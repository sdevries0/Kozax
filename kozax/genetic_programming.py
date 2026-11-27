"""
kozax: Genetic programming framework in JAX

Copyright (c) 2024 sdevries0

This work is licensed under the Creative Commons Attribution-NonCommercial-NoDerivs 4.0 International License.
"""

import jax
print("These device(s) are detected:", jax.devices())
from jax import Array

import jax.numpy as jnp
import jax.random as jr
from jax.random import PRNGKey
import optax
from functools import partial
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental import mesh_utils
import sympy
from typing import Tuple, Callable
import time

import numpy as np

from kozax.genetic_operators.crossover import crossover_trees
from kozax.genetic_operators.initialization import sample_population, sample_tree
from kozax.genetic_operators.mutation import initialize_mutation_functions, mutation_choices
from kozax.genetic_operators.reproduction import evolve_populations, evolve_population, reproduction_record

# Keys of GeneticProgramming.lineage_record, the format kozax.visualisation.lineage_video reads
LINEAGE_RECORD_KEYS = ["populations", "fitness", "kind", "parent", "donor", "mutation"]

# Function containers
def lambda_operator_arity(f, n):
    return lambda x, _data: f(*x[:n])

def lambda_leaf(i):
    return lambda x, _data: _data[i]

class GeneticProgramming:
    """Genetic programming strategy of symbolic expressions.

    Parameters
    ----------
    num_generations : int
        The number of generations over which to evolve the population.
    population_size : int
        Number of candidates in the population.
    fitness_function : Callable
        Function that evaluates a candidate and assigns a fitness.
    operator_list : list, optional
        List of operators that can be included in the trees.
    variable_list : list, optional
        List of variables that can be included in the trees, which can vary between layers of a candidate.
    layer_sizes : Array, optional
        Size of each layer in a candidate.
    num_populations : int, optional
        Number of subpopulations.
    max_init_depth : int, optional
        Highest depth of a tree during initialization.
    max_nodes : int, optional
        Maximum number of nodes in a tree.
    device_type : str, optional
        Type of device on which the evaluation and evolution takes place.
    constant_sd : float, optional
        Standard deviation to sample constants.
    migration_period : int, optional
        Number of generations after which populations are migrated.
    migration_size : float, optional
        Number of candidates to migrate.
    tournament_size: int, optional
        Size of the tournament.
    constant_optimization_method : bool, optional
        If constant optimization should be applied during evolution.
    constant_optimization_steps : int, optional
        The number of iterations to optimize the constants.
    optimize_constants_elite : int, optional
        The number of the best candidates of which the constants are optimized.
    optimizer_class : optional
        optimizer for constant optimization.
    constant_step_size : float, optional
        Value of the step size for the optimizer.
    max_fitness : float, optional
        Maximum fitness value.
    max_pareto_size : int, optional
        Maximum number of solutions retained in the Pareto front.
    pareto_preprune_factor : int, optional
        Multiplier used to bound candidate pool size before non-dominated sorting.
    reproduction_probability_factors : Tuple[float], optional
        The reproduction probability for each subpopulation.
    crossover_probability_factors : Tuple[float], optional
        The crossover probability for each subpopulation.
    mutation_probability_factors : Tuple[float], optional
        The mutation probability for each subpopulation.
    sample_probability_factors : Tuple[float], optional
        The probability to sample a new candidate for each subpopulation.
    """

    def __init__(self, 
                 num_generations: int, 
                 population_size: int, 
                 fitness_function: Callable, 
                 operator_list: list = None,
                 variable_list: list = None,
                 layer_sizes: Array = jnp.array([1]),
                 num_populations: int = 1,
                 max_init_depth: int = 4,
                 max_nodes: int = 15,
                 device_type: str = 'cpu',
                 complexity_objective: bool = False,
                 constant_sd: float | Array = 1.0,
                 migration_period: int = 5,
                 migration_size: float = 10,
                 tournament_size: int = 7,
                 constant_optimization: bool = False,
                 constant_optimization_steps: int = 1,
                 optimize_constants_elite: int = 100,
                 optimizer_class = optax.adam,
                 constant_step_size: float = 0.1,
                 max_fitness: float = 1e8,
                 max_pareto_size: int | None = None,
                 pareto_preprune_factor: int = 4,
                 punish_duplicates: bool = True,
                 reproduction_probability_factors: float | Tuple[float] = (0.75, 0.75),
                 crossover_probability_factors: float | Tuple[float] = (0.9, 0.1),
                 mutation_probability_factors: float | Tuple[float] = (0.1, 0.9),
                 sample_probability_factors: float | Tuple[float] = (0.0, 0.0)) -> None:
        
        self.layer_sizes = layer_sizes
        assert num_populations > 0, "The number of populations should be larger than 0"
        self.num_populations = num_populations
        assert population_size > 0 and population_size % 2 == 0, "The population_size should be larger than 0 and an even number"
        
        self.population_size = population_size
        assert max_init_depth > 0, "The max initial depth should be larger than 0"
        self.max_init_depth = jnp.minimum(max_init_depth, 10)
        assert max_nodes > 0, "The max number of nodes should be larger than 0"
        self.max_nodes = max_nodes
        self.num_trees = jnp.sum(self.layer_sizes).item()
        assert self.num_trees > 0, "The number of trees should be larger than 0"
        assert tournament_size > 1, "The tournament size should be larger than 1"
        self.tournament_size = jnp.minimum(tournament_size, self.population_size).item()

        self.n_objectives = fitness_function.n_objectives
        self.complexity_objective = complexity_objective
        if (self.n_objectives > 1) and self.complexity_objective:
            print("To reduce the size of the shown Pareto front, for each complexity only the solutions that are best at each objective are printed.")

        assert num_generations > 0, "The number of generations should be larger than 0"
        self.num_generations = num_generations

        if isinstance(constant_sd, float) or isinstance(constant_sd, int):
            self.constant_sd_array = constant_sd * jnp.ones(jnp.sum(layer_sizes))
        else:
            assert isinstance(constant_sd, jnp.ndarray)
            if len(constant_sd)>1:
                assert len(constant_sd) == len(layer_sizes), "Either select on value for the constant standard deviation, or provide one value for each type of tree (len(layer_sizes))"
                constant_sd_array = jnp.zeros(jnp.sum(layer_sizes))
                counter = 0
                for i in range(constant_sd.shape[0]):
                    constant_sd_array = constant_sd_array.at[counter: counter+layer_sizes[i]].set(constant_sd[i])
                    counter += layer_sizes[i]
            else:
                constant_sd_array = constant_sd * jnp.ones(jnp.sum(layer_sizes))

            self.constant_sd_array = constant_sd_array

        assert migration_period > 1, "The migration period should be larger than 1"
        self.migration_period = migration_period
        assert isinstance(migration_size, int), "The migration size should be an integer"
        self.migration_size = migration_size
        
        if isinstance(crossover_probability_factors, float):
            crossover_probability_factors = (crossover_probability_factors, crossover_probability_factors)
        assert (crossover_probability_factors[0] >= 0) & (crossover_probability_factors[1] >= 0), "The crossover probability should not be negative"

        if isinstance(mutation_probability_factors, float):
            mutation_probability_factors = (mutation_probability_factors, mutation_probability_factors)
        assert (mutation_probability_factors[0] >= 0) & (mutation_probability_factors[1] >= 0), "The mutation probability should not be negative"

        if isinstance(sample_probability_factors, float):
            sample_probability_factors = (sample_probability_factors, sample_probability_factors)
        assert (sample_probability_factors[0] >= 0) & (sample_probability_factors[1] >= 0), "The sample probability should not be negative"

        self.reproduction_type_probabilities = jnp.vstack([jnp.linspace(*crossover_probability_factors, self.num_populations),
                                                           jnp.linspace(*mutation_probability_factors, self.num_populations),
                                                           jnp.linspace(*sample_probability_factors, self.num_populations)]).T
        
        if isinstance(reproduction_probability_factors, float):
            reproduction_probability_factors = (reproduction_probability_factors, reproduction_probability_factors)
        assert (reproduction_probability_factors[0] > 0) & (reproduction_probability_factors[1] > 0), "The reproduction probability should be larger than 0"

        self.reproduction_probabilities = jnp.linspace(*reproduction_probability_factors, self.num_populations)

        self.max_fitness = max_fitness
        if max_pareto_size is None:
            max_pareto_size = max(2 * self.population_size, 256)
        assert max_pareto_size > 0, "The maximum pareto size should be larger than 0"
        assert pareto_preprune_factor >= 1, "The pareto preprune factor should be at least 1"
        self.max_pareto_size = max_pareto_size
        self.pareto_preprune_size = self.max_pareto_size * pareto_preprune_factor
        self.complexities = jnp.arange(self.num_trees * self.max_nodes)
        self.punish_duplicates = punish_duplicates

        self.initialize_node_library(operator_list, variable_list)

        init_depth = int(jnp.maximum(self.max_init_depth, 3))
        if self.max_arity == 1:
            init_tree_size = init_depth
        else:
            init_tree_size = (self.max_arity**init_depth - 1) // (self.max_arity - 1)

        # Create a mapping from breadth-first indices to depth-first/postorder indices.
        self.map_b_to_d = self.map_breadth_indices_to_depth_indices(init_depth)

        # Define general tree structures
        self.tree_indices = jnp.tile(jnp.arange(self.max_nodes)[:, None], reps=(1, 2 + self.max_arity))
        self.empty_row = -jnp.ones(2 + self.max_arity).at[0].set(0).at[-1].set(0)
        self.empty_tree = jnp.tile(self.empty_row, (self.max_nodes, 1))

        print(f"Input data should be formatted as: {[self.node_to_string[i.item()] for i in self.variable_indices[1:]]}.")

        # Define jittable reproduction functions
        self.sample_args = (self.variable_indices, 
                            self.operator_indices, 
                            self.operator_probabilities, 
                            self.slots, 
                            self.map_b_to_d,
                            jnp.arange(self.max_arity))
                
        self.sample_tree = partial(sample_tree,
                                   max_nodes=self.max_nodes, 
                                   tree_size=init_tree_size,
                                   args=self.sample_args,
                                   max_arity = self.max_arity)
        
        self.sample_population = partial(sample_population, 
                                         num_trees=self.num_trees, 
                                         max_init_depth=self.max_init_depth, 
                                         variable_array=self.variable_array,
                                         constant_sd_array=self.constant_sd_array,
                                         sample_function=self.sample_tree)

        self.mutate_args = (self.sample_tree, 
                            self.max_nodes, 
                            self.max_init_depth, 
                            self.variable_indices, 
                            self.operator_indices, 
                            self.operator_probabilities, 
                            self.slots, 
                            self.tree_indices)

        self.mutate_trees = initialize_mutation_functions(self.mutate_args)

        self.partial_crossover = partial(crossover_trees, 
                                         operator_indices=self.operator_indices, 
                                         max_nodes=self.max_nodes,
                                         max_arity=self.max_arity, 
                                         tree_indices=self.tree_indices)

        self.reproduction_functions = [self.partial_crossover, self.mutate_pair, self.sample_pair]

        self.jit_evolve_population = jax.jit(jax.vmap(partial(evolve_population, 
                                                     reproduction_functions=self.reproduction_functions, 
                                                     num_trees=self.num_trees, 
                                                     population_size=population_size,
                                                     tournament_size=self.tournament_size),
                                                    in_axes=[0, 0, 0, 0, 0, 0, None]), donate_argnums=(0))

        # Same random choices as jit_evolve_population, without building the children (lineage recording)
        self.jit_reproduction_record = jax.jit(jax.vmap(partial(reproduction_record,
                                                       num_trees=self.num_trees,
                                                       population_size=population_size,
                                                       tournament_size=self.tournament_size,
                                                       mutation_choices=partial(mutation_choices, operator_indices=self.operator_indices)),
                                                      in_axes=[0, 0, 0, 0, 0, 0, None]))
        
        self.jit_simplify_constants = jax.jit(jax.vmap(jax.vmap(jax.vmap(self.simplify_constants))))

        # Define partial fitness function for evaluation
        self.jit_evaluate_row_from_tree = partial(self.evaluate_row_from_tree, node_function_list=self.node_function_list)
        self.partial_fitness_function = lambda constants, nodes, data: fitness_function(jnp.concatenate([nodes, constants], axis=-1), data, self.tree_evaluator)

        # Define parallel evaluation functions
        self.vmap_trees = jax.vmap(self.partial_fitness_function, in_axes=[0, 0, None])
        if self.n_objectives>1:
            def multi_obj_wrapper(*args):
                result = self.partial_fitness_function(*args)
                return result[0], result[1:]
            self.vmap_gradients = jax.vmap(jax.value_and_grad(multi_obj_wrapper, has_aux=True), in_axes=[0, 0, None])
        else:
            self.vmap_gradients = jax.vmap(jax.value_and_grad(self.partial_fitness_function), in_axes=[0, 0, None])

        assert device_type in ["cpu", "gpu", "tpu"], "The device type is not supported"
        devices = mesh_utils.create_device_mesh((len(jax.devices(device_type)),))
        self.mesh = Mesh(devices, axis_names=('i'))
        self.data_mesh = NamedSharding(self.mesh, P())
        
        # Define hyperparameters for constant optimization
        self.constant_step_size = constant_step_size
        if constant_optimization:
            self.optimize_constants_elite = min(optimize_constants_elite, num_populations * population_size)
        else:
            self.optimize_constants_elite = optimize_constants_elite
        self.constant_optimization = constant_optimization
        self.optimizer_class = optimizer_class

        if (self.n_objectives>1) and self.constant_optimization:
            print("Note that only the first objective is used for constant optimisation.")

        self.optimize_constants_function = partial(self.optimize_constants, n_epoch=constant_optimization_steps)

        # Define sharded functions for evaluation and optimization
        @partial(shard_map, mesh=self.mesh, in_specs=(P('i'), P(None)), out_specs=P('i'), check_vma=False)
        def shard_eval(array, data):
            fitness = self.vmap_trees(array[..., 3:], array[..., :3], data)

            # Regularize invalid solutions
            if self.n_objectives > 1:
                # For multi-objective, check if ANY objective is nan/inf for each candidate
                candidate_has_invalid = jax.vmap(lambda f: jnp.any(jnp.isinf(f) + jnp.isnan(f)))(fitness)
                nan_or_inf = candidate_has_invalid[:, None]  # Broadcast to all objectives
            else:
                nan_or_inf = jax.vmap(lambda f: jnp.isinf(f) + jnp.isnan(f))(fitness)
            fitness = jnp.where(nan_or_inf, jnp.ones(fitness.shape) * self.max_fitness, fitness)
            
            return jnp.minimum(fitness, self.max_fitness * jnp.ones_like(fitness))
            
        @partial(shard_map, mesh=self.mesh, in_specs=(P('i'), P(None), P('i'), P()), out_specs=(P('i'), P('i')), check_vma=False)
        def shard_optimize(array, data, keys, step_size):
            result, _array = self.optimize_constants_function(array, data, keys, step_size)
            return result, _array
        
        self.jit_eval = jax.jit(shard_eval)
        self.jit_optimize = jax.jit(shard_optimize, donate_argnums = (0))

        self.reset()
        
    def _warm_up_jit_functions(self, dummy_population: Array, data: Tuple) -> None:
        """
        Warm up JIT compilation with actual data shapes.

        Parameters
        ----------
        dummy_population : Array
            A JAX array representing a sample population with the same
            shape as will be used in actual evolution.
        data : Tuple
            A tuple containing the data used for evaluating fitness functions. This method prints the compilation start and completion time as a diagnostic.

        Returns
        -------
        None            
        """

        print("Compiling code for evaluation and evolution...")
        start = time.time()

        dummy_key = jr.PRNGKey(0)
        
        # Use actual data for compilation
        flat_populations = dummy_population.reshape(self.num_populations * self.population_size, *dummy_population.shape[2:])
        dummy_fitness, dummy_population = self.evaluate_population(dummy_population, data, dummy_key)

        self.jit_simplify_constants(dummy_population)
        
        # Warm up evolve function
        dummy_population = self.evolve_population(dummy_population, dummy_fitness, dummy_key)
        jax.block_until_ready(dummy_population)
        self.reset()
        print(f"Finished compilation in {(time.time() - start):.2f} seconds")

    def map_breadth_indices_to_depth_indices(self, depth: int) -> Array:
        """
        Creates a mapping from the breadth-first index to depth-first index given a depth.

        Parameters
        ----------
        depth : int
            Depth of the tree.

        Returns
        -------
        Array
            Index mapping.
        """
        depth = int(depth)
        arity = int(self.max_arity)

        if arity == 1:
            max_nodes = depth
        else:
            max_nodes = (arity**depth - 1) // (arity - 1)

        # Compute depth-first (postorder) indices with right-to-left child traversal
        # so every child index is smaller than its parent index.
        order = []

        def _postorder(node_idx: int) -> None:
            first_child = arity * node_idx + 1
            for child_offset in range(arity - 1, -1, -1):
                child_idx = first_child + child_offset
                if child_idx < max_nodes:
                    _postorder(child_idx)
            order.append(node_idx)

        _postorder(0)

        map_b_to_d = jnp.zeros(max_nodes, dtype=jnp.int32)
        for depth_idx, breadth_idx in enumerate(order):
            map_b_to_d = map_b_to_d.at[breadth_idx].set(depth_idx)

        return map_b_to_d

    def initialize_node_library(self, operator_list: list, variable_list: list) -> None:
        """
        Initializes the node library.

        Parameters
        ----------
        operator_list : list
            List of operators that can be included in the trees.
        variable_list : list
            List of variables that can be included in the trees, which can vary between layers of a candidate.
        """
        string_to_node = {}  # Maps string to node
        node_to_string = {}
        node_function_list = [lambda x, _data: 0.0, lambda x, _data: 0.0]

        if operator_list is None:
            operator_list = [{"string": "+", "fn": lambda x, y: jnp.add(x, y), "arity": 2, "prob": 0.1}, 
                             {"string": "-", "fn": lambda x, y: jnp.subtract(x, y), "arity": 2, "prob": 0.1},
                             {"string": "*", "fn": lambda x, y: jnp.multiply(x, y), "arity": 2, "prob": 0.1},
                             ]
            
        if variable_list is None:
            assert len(self.layer_sizes) == 1, "If more than one type of tree are optimized, you have to specify the input variables"
            variable_list = [["x" + str(i) for i in range(self.layer_sizes[0])]]

        n_operands = [0, 0] #Add 0 for empty node and constant node
        flop_list = [0.0, 0.0] # 0.0 FLOPs for empty node, 0.0 FLOPs for constant node
        index = 2
        operator_probabilities = jnp.zeros(len(operator_list))
        max_arity = 2

        assert len(operator_list) > 0, "No operators were given"

        for operator_dict in operator_list:
            string = operator_dict["string"]
            f = operator_dict["fn"]
            arity = operator_dict["arity"]
            probability = operator_dict.get("prob", 0.1)
            flops = operator_dict.get("flops", 1.0)

            if string not in string_to_node:
                string_to_node[string] = index
                node_to_string[index] = string
                node_function_list.append(lambda_operator_arity(f, arity))
                n_operands.append(arity)
                operator_probabilities = operator_probabilities.at[index - 2].set(probability)
                flop_list.append(flops)
                index += 1
            
            if arity > max_arity:
                max_arity = arity

        self.operator_probabilities = operator_probabilities
        self.operator_indices = jnp.arange(2, index) #Store the indices corresponding to operator nodes
        var_start_index = index #The leaf nodes are appended to the operator list
        self.max_arity = max_arity

        data_index = 0
        assert len(self.layer_sizes) == len(variable_list), "There is not a set of expressions for every type of layer"

        for var_list in variable_list:
            if len(var_list) == 0:
                continue     
            for var_or_tuple in var_list:
                if isinstance(var_or_tuple, str): #Variables may be provided with or without probability
                    var = var_or_tuple
                else:
                    var = var_or_tuple[0]
                if var not in string_to_node:
                    try:
                        sympy.parsing.sympy_parser.parse_expr(f"1.0*{var}"), "Variable is not a valid expression"
                        string_to_node[var] = index
                        node_to_string[index] = var
                        node_function_list.append(lambda_leaf(data_index))
                        n_operands.append(0) #Leaf nodes have no children
                        flop_list.append(0.0) # Variables have 0 FLOPs
                        index += 1
                        data_index += 1
                    except:
                        raise ValueError(f"Variable {var} is not a valid expression. Please use a valid expression or remove it from the variable list.")
        
        self.variable_indices = jnp.concatenate([jnp.array([1]), jnp.arange(var_start_index, index)]) #Store the indices corresponding to leaf nodes
        variable_array = jnp.zeros((self.num_trees, data_index + 1))

        counter = 0
        for layer_i, var_list in enumerate(variable_list):
            p = jnp.zeros((data_index + 1))
            if self.constant_sd_array[layer_i] > 0.0:
                p = p.at[0].set(0.1)
            for var_or_tuple in var_list:
                if isinstance(var_or_tuple, str): #Variables may be provided with or without probability
                    var = var_or_tuple
                    var_p = 0.1
                else:
                    var = var_or_tuple[0]
                    var_p = var_or_tuple[1]
                p = p.at[string_to_node[var] - var_start_index + 1].set(var_p)

            for _ in range(self.layer_sizes[layer_i]):
                variable_array = variable_array.at[counter].set(p)
                counter += 1

        self.slots = jnp.array(n_operands)
        self.string_to_node = string_to_node
        self.node_to_string = node_to_string
        self.node_function_list = node_function_list
        self.variable_array = variable_array
        self.operator_flops = jnp.array(flop_list)

    def fit(self, key: PRNGKey, data: Tuple, verbose: int = 0, save_pareto_front: bool = False, path_to_file: str = None, record_lineage: bool = False) -> None:
        """
        Fits the genetic programming algorithm to the data.

        Parameters
        ----------
        data : Tuple
            Data required for evaluation.
        key : PRNGKey
            Random key.
        verbose : int, optional
            Whether to print the best fitness and solution at each generation. By choosing a positive integer, you can control the frequency of the output.
        save_pareto_front : bool, optional
            Whether to save the Pareto front to a file.
        path_to_file : str, optional
            Name of the file to save the Pareto front.
        record_lineage : bool, optional
            Whether to record every generation and how each candidate was made, in
            `self.lineage_record` (see `LINEAGE_RECORD_KEYS`). Used by `kozax.visualisation.lineage_video`.
            Does not change the evolution. Keeps every generation's population in memory
            (num_generations x num_populations x population_size candidates).
        """

        # Check if path exists when saving is requested
        if save_pareto_front:
            assert path_to_file is not None, "A file name must be provided when saving the Pareto front"
            import os
            # Check if directory exists and create it if needed
            directory = os.path.dirname(path_to_file)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)

        key, init_key = jr.split(key)

        self.reset()
        
        # Warm up JIT functions with actual data shapes
        dummy_population = self.initialize_population(init_key)
        self._warm_up_jit_functions(dummy_population, data)

        population = dummy_population
        if record_lineage:
            record = {k: [] for k in LINEAGE_RECORD_KEYS}

        for g in range(self.num_generations):
            key, eval_key, sample_key = jr.split(key, 3)
            fitness, population = self.evaluate_population(population, data, eval_key)
            if record_lineage:
                # Copies: the population buffer is donated to the evolution step
                record["populations"].append(np.array(population, copy=True))
                record["fitness"].append(np.array(fitness, copy=True))

            if verbose:
                if g % verbose == 0:
                    print(f"In generation {g+1}")
                    self.print_pareto_front()

            if g < (self.num_generations-1):
                if record_lineage:
                    population, (kind, parent, donor, mutation) = self.evolve_population(population, fitness, sample_key, return_lineage=True)
                    for k, v in zip(["kind", "parent", "donor", "mutation"], [kind, parent, donor, mutation]):
                        record[k].append(np.array(v))
                else:
                    population = self.evolve_population(population, fitness, sample_key)

        if record_lineage:
            self.lineage_record = self._assemble_lineage_record(record)

        print("Final pareto front:")
        self.print_pareto_front(save_pareto_front, path_to_file)

    def reset(self) -> None:
        """Resets the state of the genetic programming algorithm."""
        self.current_generation = 0
        self.lineage_record = None

        # The Pareto front keeps track of the best solutions at each complexity level
        if self.n_objectives==1:
            self.pareto_front = (jnp.array([self.max_fitness]), jnp.ones((1, self.num_trees, self.max_nodes, self.max_arity+2)))    
        else:
            self.pareto_front = (self.max_fitness * jnp.ones((1, self.n_objectives)), jnp.ones((1, self.num_trees, self.max_nodes, self.max_arity+2)))        

    def initialize_population(self, key: PRNGKey) -> Array:
        """
        Randomly initializes the population.

        Parameters
        ----------
        key : PRNGKey
            Random key.

        Returns
        -------
        Array
            Population.
        """
        keys = jr.split(key, self.num_populations)
        populations = jax.vmap(self.sample_population, in_axes=[0, None])(keys, self.population_size)

        return self.jit_simplify_constants(populations)

    def evolve_population(self, populations: Array, fitness: Array, key: PRNGKey, return_lineage: bool = False) -> Array | Tuple[Array, Tuple[Array, Array, Array, Array]]:
        """
        Evolves each population independently.

        Parameters
        ----------
        populations : Array
            Populations of candidates.
        fitness : Array
            Fitness of candidates.
        key : PRNGKey
            Random key.
        return_lineage : bool, optional
            Whether to also return how each new candidate was made: (kind, parent, donor, mutation),
            see `reproduction.reproduction_record`, with parent and donor as flat indices
            (population * population_size + index) into `populations`. Does not change the evolution.

        Returns
        -------
        Array
            Evolved populations (and the lineage, if requested).
        """
        origins = None
        if return_lineage:
            num_populations, population_size = populations.shape[:2]
            origins = jnp.arange(num_populations * population_size).reshape(num_populations, population_size)
            if self.punish_duplicates:  # find_duplicates reorders the candidates
                indices, _ = jax.vmap(self.duplicate_order)(populations)
                origins = jnp.take_along_axis(origins, indices, axis=1)

        if self.punish_duplicates:
            populations, fitness = jax.vmap(self.find_duplicates)(populations, fitness) #Give duplicate candidates poor fitness
        
        if self.complexity_objective:
            complexities = jax.vmap(lambda population: jax.vmap(lambda candidate: jnp.sum(self.operator_flops[candidate[:,:,0].astype(int)]))(population))(populations)
            complexities = jnp.maximum(complexities, 5*jnp.ones_like(complexities))
            fitness = jnp.concatenate([fitness, complexities[:,:,None]], axis=-1)

        new_populations = evolve_populations(self.jit_evolve_population, 
                                             populations, 
                                             fitness,
                                             key, 
                                             self.current_generation, 
                                             self.migration_period, 
                                             self.migration_size, 
                                             self.reproduction_type_probabilities, 
                                             self.reproduction_probabilities,
                                             jnp.arange(self.population_size),
                                             self.jit_reproduction_record if return_lineage else None,
                                             origins)
        if return_lineage:
            new_populations, lineage = new_populations
        
        self.current_generation += 1
        if return_lineage:
            return self.jit_simplify_constants(new_populations), lineage
        return self.jit_simplify_constants(new_populations)

    def _assemble_lineage_record(self, record: dict) -> dict:
        """Stacks the per-generation lists of fit(record_lineage=True) into the lineage record."""
        N = self.population_size
        populations = np.stack(record["populations"])
        G, P = populations.shape[:2]

        def to_location(flat):  # flat index -> (population, index); -1 -> (-1, -1)
            flat = np.asarray(flat)
            return np.where(flat[..., None] >= 0, np.stack([flat // N, flat % N], axis=-1), -1).astype(np.int32)

        def with_first(first, steps):  # generation 0 is the random initial population
            return np.concatenate([first] + [np.asarray(x, np.int32)[None] for x in steps])

        return {
            "populations": populations,
            "fitness": np.stack(record["fitness"]),
            "kind": with_first(np.full((1, P, N), 3, np.int32), record["kind"]),
            "parent": with_first(-np.ones((1, P, N, 2), np.int32), [to_location(p) for p in record["parent"]]),
            "donor": with_first(-np.ones((1, P, N, 2), np.int32), [to_location(d) for d in record["donor"]]),
            "mutation": with_first(-np.ones((1, P, N, self.num_trees), np.int32), record["mutation"]),
        }
    
    def mutate_pair(self, parent1: Array, parent2: Array, keys: Array, reproduction_probability: float) -> Tuple[Array, Array]:
        """
        Mutates a pair of candidates.

        Parameters
        ----------
        parent1 : Array
            First parent candidate.
        parent2 : Array
            Second parent candidate.
        keys : Array
            Random keys.
        reproduction_probability : float
            Probability of a tree to be mutated.

        Returns
        -------
        Tuple[Array, Array]
            Pair of candidates after mutation.
        """
        offspring = jax.vmap(self.mutate_trees, in_axes=[0,1,None,None,None])(jnp.stack([parent1, parent2]), keys, reproduction_probability, self.variable_array, self.constant_sd_array)
        return offspring[0], offspring[1]

    def sample_pair(self, parent1: Array, parent2: Array, keys: Array, reproduction_probability: float) -> Tuple[Array, Array]:
        """
        Samples a pair of candidates.

        Parameters
        ----------
        parent1 : Array
            First parent candidate.
        parent2 : Array
            Second parent candidate.
        keys : Array
            Random keys.
        reproduction_probability : float
            Probability of a tree to be sampled.

        Returns
        -------
        Tuple[Array, Array]
            Pair of candidates.
        """
        offspring = jax.vmap(lambda _keys: jax.vmap(self.sample_tree, in_axes=[0, None, 0, 0])(_keys, self.max_init_depth, self.variable_array, self.constant_sd_array), in_axes=[1])(keys)
        return offspring[0], offspring[1]

    def compact_tree_rows(self, tree: Array) -> Array:
        """Compacts non-empty rows to the active suffix and remaps child indices."""
        non_empty_mask = tree[:, 0] != 0
        num_non_empty = jnp.sum(non_empty_mask)
        num_empty = self.max_nodes - num_non_empty

        non_empty_pos = jnp.cumsum(non_empty_mask.astype(jnp.int32)) - 1
        empty_pos = jnp.cumsum((~non_empty_mask).astype(jnp.int32)) - 1

        new_non_empty_idx = num_empty + non_empty_pos
        new_idx = jnp.where(non_empty_mask, new_non_empty_idx, empty_pos).astype(jnp.int32)
        old_to_new = jnp.where(non_empty_mask, new_non_empty_idx, -1).astype(jnp.int32)

        compact_tree = self.empty_tree.at[new_idx].set(tree)

        refs = compact_tree[:, 1:-1].astype(jnp.int32)
        valid_ref = (refs >= 0) & (refs < self.max_nodes)
        safe_refs = jnp.where(valid_ref, refs, 0)
        remapped_refs = jnp.where(valid_ref, old_to_new[safe_refs], -1)
        remapped_refs = jnp.where(compact_tree[:, 0:1] == 0, -1, remapped_refs)
        return compact_tree.at[:, 1:-1].set(remapped_refs)

    def simplify_constants_in_row(self, i: int, carry: Tuple[Array, Array]) -> Tuple[Array, Array]:
        """
        Simplifies the constants in a tree.

        Parameters
        ----------
        i : int
            Index of the node.
        carry : Tuple[Array, Array]
            Tuple containing the current tree and an empty-tree template.

        Returns
        -------
        Tuple[Array, Array]
            Updated tree and empty-tree template.
        """
        tree, empty_tree = carry

        row = tree[i]
        f_idx = row[0].astype(jnp.int32)
        child_indices = row[1:-1].astype(jnp.int32)
        valid_child_mask = child_indices >= 0
        safe_child_indices = jnp.where(valid_child_mask, child_indices, 0)

        child_rows = tree[safe_child_indices]
        child_are_constants = child_rows[:, 0] == 1
        all_children_constant = jnp.all(jnp.where(valid_child_mask, child_are_constants, True))
        has_children = jnp.any(valid_child_mask)
        is_operator = f_idx >= 2
        can_fold = has_children & all_children_constant & is_operator

        inputs = jnp.where(valid_child_mask, child_rows[:, -1], 0.0)
        folded_value = jax.lax.switch(f_idx.astype(int), self.node_function_list, inputs, jnp.zeros(1))
        folded_row = row.at[0].set(1.0).at[1:-1].set(-1.0).at[-1].set(folded_value)

        def fold_subtree(t: Array) -> Array:
            t = t.at[i].set(folded_row)
            old_child_rows = t[safe_child_indices]
            cleared_child_rows = jnp.where(valid_child_mask[:, None], empty_tree[safe_child_indices], old_child_rows)
            t = t.at[safe_child_indices].set(cleared_child_rows)
            return self.compact_tree_rows(t)

        new_tree = jax.lax.cond(can_fold, fold_subtree, lambda t: t, tree)

        return (new_tree, empty_tree)

    def simplify_constants(self, tree: Array) -> Array:
        """
        Simplifies a tree by evaluating constant subtrees.

        Parameters
        ----------
        tree : Array
            Tree to be simplified.

        Returns
        -------
        Array
            Simplified tree.
        """
        tree, _ = jax.lax.fori_loop(0, self.max_nodes, self.simplify_constants_in_row, (tree, self.empty_tree))

        return tree

    def evaluate_row_from_tree(self, i: int, carry: Tuple[Array, Array], node_function_list: list) -> Tuple[Array, Array]:
        """
        Evaluates a node given inputs.

        Parameters
        ----------
        i : int
            Index of the node.
        carry : Tuple[Array, Array]
            Tuple containing the tree and data.
        node_function_list : list
            List of functions corresponding to nodes.

        Returns
        -------
        Tuple[Array, Array]
            Evaluated node.
        """

        tree, data = carry
        row = tree[i]
        f_idx = row[0].astype(jnp.int32)
        child_indices = row[1:-1].astype(jnp.int32)
        constant = row[-1]

        valid_child_mask = child_indices >= 0
        safe_child_indices = jnp.where(valid_child_mask, child_indices, 0)

        child_values = tree[safe_child_indices, -1]
        inputs = jnp.where(valid_child_mask, child_values, 0.0)

        value = jax.lax.select(f_idx == 1, constant, jax.lax.switch(f_idx.astype(int), node_function_list, inputs, data))  # Computes value of the node

        tree = tree.at[i, -1].set(value)  # Store value

        return (tree, data)

    def iterate_through_tree(self, tree: Array, data: Array) -> Array:
        """
        Loops through a tree to compute the value of each node bottom up.

        Parameters
        ----------
        tree : Array
            Tree to be evaluated.
        data : Array
            Data for evaluation.

        Returns
        -------
        Array
            Value of the root node.
        """
        
        x, _ = jax.lax.fori_loop(0, self.max_nodes, self.jit_evaluate_row_from_tree, (tree, data)) #Iterate over the tree to compute the value of each node
        return x[-1, -1] #Return the value of the root node

    def tree_evaluator(self, candidate: Array, data: Array) -> Array:
        """
        Calls the evaluation function for each tree in a candidate.

        Parameters
        ----------
        candidate : Array
            Candidate to be evaluated.
        data : Array
            Data for evaluation.

        Returns
        -------
        Array
            Result of each tree.
        """
        result = jax.vmap(self.iterate_through_tree, in_axes=[0, None])(candidate, data) #Evaluate each tree in the candidate
        return result

    def evaluate_population(self, populations: Array, data: Tuple, key: PRNGKey) -> Tuple[Array, Array]:
        """
        Evaluates every candidate in population and assigns a fitness. Optionally, the constants in the candidates are optimized.

        Parameters
        ----------
        populations : Array
            Population of candidates.
        data : Tuple
            The data required to evaluate the population.
        key : PRNGKey
            Random key.

        Returns
        -------
        Tuple[Array, Array]
            Fitness and evaluated or optimized population.
        """

        # Flatten the populations so they can be distributed over the devices
        flat_populations = populations.reshape(self.num_populations * self.population_size, *populations.shape[2:])
        data = jax.device_put(data, self.data_mesh)

        fitness = self.jit_eval(flat_populations, data) # Evaluate the candidates

        if self.n_objectives > 1:
            assert (len(fitness.shape) == 2) & (fitness.shape[-1]==self.n_objectives), "The shape of the fitness does not match with the specified number of objectives. You can set the number of objectives in your fitness function with `num_objectives`."
        else:
            assert (len(fitness.shape)==1), "The fitness contains multiple values per candidate, but only one objective is required. You can set the number of objectives in your fitness function with `num_objectives`."

        # Optimize constants of the best candidates in the current generation
        if self.constant_optimization:
            self.optimizer = self.optimizer_class(self.constant_step_size)

            # Get best candidates
            if self.n_objectives > 1:
                best_candidates_idx = jnp.argsort(fitness[:,0])[:self.optimize_constants_elite]
            else:
                best_candidates_idx = jnp.argsort(fitness)[:self.optimize_constants_elite]
            best_candidates = flat_populations[best_candidates_idx]

            # Optimize constants of the best candidates with profiling
            optimized_fitness, optimized_population = self.jit_optimize(
                best_candidates, 
                data, 
                jr.split(key, self.optimize_constants_elite), 
                self.constant_step_size
                )
            optimized_population = jax.block_until_ready(optimized_population)
            # Store updated candidates and fitness
            flat_populations = flat_populations.at[best_candidates_idx].set(optimized_population)
            fitness = fitness.at[best_candidates_idx].set(optimized_fitness)

        # Gather sharded fitness to a single device before concatenation
        fitness = jnp.array(jax.device_get(fitness))
        flat_populations = jnp.array(jax.device_get(flat_populations))

        self.update_pareto_front(fitness, flat_populations)

        # Reshape the populations into the subpopulations
        fitness = fitness.reshape((self.num_populations, self.population_size, self.n_objectives))
        populations = flat_populations.reshape((self.num_populations, self.population_size, *flat_populations.shape[1:]))

        return fitness, populations
    
    def optimize_constants_epoch(self, carry: Tuple[Array, Array, Tuple], x: int) -> Tuple[Tuple[Array, Array, Tuple], Tuple[Array, Array]]:
        """
        Applies one step of constant optimization to a batch of candidates.

        Parameters
        ----------
        carry : Tuple[Array, Array, Tuple]
            Tuple containing candidates, states, and data.
        x : int
            Unused parameter for scan.

        Returns
        -------
        Tuple[Tuple[Array, Array, Tuple], Tuple[Array, Array]]
            Tuple containing updated candidates, states, and data, and the original candidates and loss.
        """
        candidates, states, data = carry
        # Candidate rows follow [node metadata..., value]; optimize only the value block.
        loss, gradients = self.vmap_gradients(candidates[..., -1:], candidates[..., :-1], data)
        
        if isinstance(loss, tuple):
            loss = jnp.concatenate([loss[0][:,None], loss[1]], axis=-1)

        # Regularize invalid solutions
        if self.n_objectives > 1:
            # For multi-objective, check if ANY objective is nan/inf for each candidate
            candidate_has_invalid = jax.vmap(lambda f: jnp.any(jnp.isinf(f) + jnp.isnan(f)))(loss)
            nan_or_inf = candidate_has_invalid[:, None]  # Broadcast to all objectives
        else:
            nan_or_inf = jax.vmap(lambda f: jnp.isinf(f) + jnp.isnan(f))(loss)
        loss = jnp.where(nan_or_inf, jnp.ones(loss.shape) * self.max_fitness, loss)

        loss = jnp.minimum(loss, self.max_fitness * jnp.ones_like(loss))

        updates, states = jax.vmap(self.optimizer.update)(gradients, states, candidates[..., -1:])
        new_candidates = candidates.at[..., -1:].set(jax.vmap(lambda t, u: t + u)(candidates[..., -1:], updates))

        return (new_candidates, states, data), (candidates, loss)

    def optimize_constants(self, candidates: Array, data: Tuple, key: PRNGKey, step_size: float, n_epoch: int) -> Tuple[Array, Array]:
        """
        Optimizes the selected optimizable slice in candidate rows.

        Parameters
        ----------
        candidates : Array
            Candidate solutions stored as [node metadata..., value].
        data : Tuple
            The data required to evaluate the population.
        key : PRNGKey
            Random key.
        n_epoch : int
            Number of steps to optimize constants.

        Returns
        -------
        Tuple[Array, Array]
            Optimized and evaluated candidate.
        """

        states = jax.vmap(self.optimizer.init)(candidates[..., 3:])  # Initialize optimizers on the selected parameter slice.

        def _sanitize_loss(_loss: Array) -> Array:
            if self.n_objectives > 1:
                # For multi-objective, check if ANY objective is nan/inf for each candidate.
                candidate_has_invalid = jax.vmap(lambda f: jnp.any(jnp.isinf(f) + jnp.isnan(f)))(_loss)
                nan_or_inf = candidate_has_invalid[:, None]  # Broadcast to all objectives
            else:
                nan_or_inf = jax.vmap(lambda f: jnp.isinf(f) + jnp.isnan(f))(_loss)
            _loss = jnp.where(nan_or_inf, jnp.ones(_loss.shape) * self.max_fitness, _loss)
            return jnp.minimum(_loss, self.max_fitness * jnp.ones_like(_loss))

        if n_epoch > 0:
            (last_candidates, _, _), out = jax.lax.scan(
                self.optimize_constants_epoch,
                (candidates, states, data),
                length=n_epoch,
            )
            candidate_history, loss_history = out
        else:
            # No optimization updates requested; still evaluate once for selection consistency.
            last_candidates = candidates
            candidate_history = candidates[None]
            loss_history = _sanitize_loss(self.vmap_trees(candidates[..., -1:], candidates[..., :-1], data))[None]

        # Evaluate final post-update candidates so step N is eligible for selection.
        last_loss = _sanitize_loss(self.vmap_trees(last_candidates[..., -1:], last_candidates[..., :-1], data))
        loss_history = jnp.concatenate([loss_history, last_loss[None]], axis=0)
        candidate_history = jnp.concatenate([candidate_history, last_candidates[None]], axis=0)

        if self.n_objectives > 1:
            best_indices = jnp.argmin(loss_history[:, :, 0], axis=0)
        else:
            best_indices = jnp.argmin(loss_history, axis=0)

        fitness = jax.vmap(lambda l, i: l[i], in_axes=[1, 0])(loss_history, best_indices)  # Get best fitness during constant optimization
        candidates = jax.vmap(lambda t, i: t[i], in_axes=[1, 0])(candidate_history, best_indices)  # Get best candidate during constant optimization

        return fitness, candidates

    def duplicate_order(self, population: Array) -> Tuple[Array, Array]:
        """Index of the first copy of each unique candidate (padded to the population size) and the number of copies."""
        _, indices, counts = jnp.unique(population, return_index=True, return_counts=True, axis=0, size=self.population_size)
        return indices, counts

    def find_duplicates(self, population: Array, fitness: Array) -> Tuple[Array, Array]:
        """
        Punishes duplicate candidates by setting their fitness to the maximum fitness.

        Parameters
        ----------
        population : Array
            Population of candidates.
        fitness : Array
            Fitness of candidates.

        Returns
        -------
        Tuple[Array, Array]
            Population and fitness with duplicates punished.
        """

        indices, counts = self.duplicate_order(population)
        population = population[indices]
        fitness = fitness[indices]
        return population, jnp.where(counts[:,None] > 0, fitness, self.max_fitness * jnp.ones_like(fitness))

    def update_pareto_front(self, fitness: Array, population: Array) -> None:
        """
        Updates the Pareto front with the current population.

        Parameters
        ----------
        current_fitness : Array
            Fitness of the current population.
        current_population : Array
            Current population.
        """
        current_pareto_fitness, current_pareto_solutions = self.pareto_front

        try:
            _fitness = jnp.concatenate([fitness, current_pareto_fitness], axis=0)
        except Exception as exc:
            raise ValueError("The shape of the fitness does not match with the specified number of objectives. You can set the number of objectives in your fitness function with `num_objectives`.") from exc

        _population = jnp.concatenate([population, current_pareto_solutions], axis=0)

        if self.n_objectives==1:
            _fitness = _fitness[:,None]

        # Compute complexity of the current population
        if (self.n_objectives == 1) or self.complexity_objective:
            complexity = jax.vmap(lambda array: jnp.sum(self.operator_flops[array[:, :, 0].astype(int)]))(_population)[:,None]
            metrics = jnp.concatenate([_fitness, complexity], axis=-1)
        else:
            metrics = _fitness

        # Pre-prune before O(n^2) non-dominated sorting to keep memory bounded.
        if metrics.shape[0] > self.pareto_preprune_size:
            sort_keys = [metrics[:, -obj_idx - 1] for obj_idx in range(metrics.shape[1])]
            preprune_indices = jnp.lexsort(sort_keys)[:self.pareto_preprune_size]
            metrics = metrics[preprune_indices]
            _fitness = _fitness[preprune_indices]
            _population = _population[preprune_indices]

        # Remove exact duplicate metric rows without jnp.unique by sorting + adjacent compare.
        sort_keys = [metrics[:, -obj_idx - 1] for obj_idx in range(metrics.shape[1])]
        sorted_indices = jnp.lexsort(sort_keys)
        metrics = metrics[sorted_indices]
        _fitness = _fitness[sorted_indices]
        _population = _population[sorted_indices]

        if metrics.shape[0] > 1:
            duplicate_metrics = jnp.all(metrics[1:] == metrics[:-1], axis=1)
            keep_mask = jnp.concatenate([jnp.array([True]), ~duplicate_metrics], axis=0)
            metrics = metrics[keep_mask]
            _fitness = _fitness[keep_mask]
            _population = _population[keep_mask]

        # For each solution i, check if it's dominated by any other solution j
        
        # Reshape metrics for broadcasting. Shape: (n_solutions, 1, n_objectives)
        metrics_i = jnp.expand_dims(metrics, axis=1)
        
        # Shape: (1, n_solutions, n_objectives)
        metrics_j = jnp.expand_dims(metrics, axis=0)
        
        # Check if j dominates i: 
        # 1. j is better or equal in all objectives
        # 2. j is strictly better in at least one objective
        j_better_or_equal = (metrics_j <= metrics_i)
        j_strictly_better = (metrics_j < metrics_i)
        
        # For each pair (i,j), check if j dominates i
        j_dominates_i = jnp.all(j_better_or_equal, axis=2) & jnp.any(j_strictly_better, axis=2)
        
        # Don't compare solutions with themselves
        mask = ~jnp.eye(metrics.shape[0], dtype=bool)
        j_dominates_i = j_dominates_i & mask
        
        # A solution is non-dominated if it's not dominated by any other solution
        non_dominated = ~jnp.any(j_dominates_i, axis=1)

        _pareto_front = _population[non_dominated]
        _pareto_fitness = _fitness[non_dominated]

        # Hard cap to prevent unbounded front growth in long runs.
        if _pareto_fitness.shape[0] > self.max_pareto_size:
            if (self.n_objectives == 1) or self.complexity_objective:
                complexity = jax.vmap(lambda array: jnp.sum(self.operator_flops[array[:, :, 0].astype(int)]))(_pareto_front)[:,None]
                cap_metrics = jnp.concatenate([_pareto_fitness, complexity], axis=-1)
            else:
                cap_metrics = _pareto_fitness
            cap_sort_keys = [cap_metrics[:, -obj_idx - 1] for obj_idx in range(cap_metrics.shape[1])]
            cap_indices = jnp.lexsort(cap_sort_keys)[:self.max_pareto_size]
            _pareto_fitness = _pareto_fitness[cap_indices]
            _pareto_front = _pareto_front[cap_indices]

        if self.n_objectives==1:
            _pareto_fitness = _pareto_fitness[:,0]

        # self.pareto_front = (_pareto_fitness[unique_indices], _pareto_front[unique_indices])
        self.pareto_front = (_pareto_fitness, _pareto_front)

    def print_pareto_front(self, save: bool = False, path_to_file: str = None):
        if self.n_objectives == 1:
            self.print_pareto_front_single(save, path_to_file)
        elif self.complexity_objective:
            self.print_pareto_front_multi_with_complexity(save, path_to_file)
        else:
            self.print_pareto_front_multi_no_complexity(save, path_to_file)

    def print_pareto_front_multi_no_complexity(self, save: bool = False, path_to_file: str = None) -> None:
        """
        Prints the Pareto front when complexity is NOT an objective.
        Solutions are sorted by first objective, then second, etc., ignoring complexity.

        Parameters
        ----------
        save : bool, optional
            Whether to save the Pareto front to a file.
        path_to_file : str, optional
            Name of the file to save the Pareto front.
        """
        # Check if path exists when saving is requested
        if save:
            assert path_to_file is not None, "A file name must be provided when saving the Pareto front"
            import os
            # Check if directory exists and create it if needed
            directory = os.path.dirname(path_to_file)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)

        pareto_fitness, pareto_solutions = self.pareto_front

        # Filter out solutions with max_fitness in any objective
        valid_mask = jnp.all(pareto_fitness != self.max_fitness, axis=1)
        pareto_fitness = pareto_fitness[valid_mask]
        pareto_solutions = pareto_solutions[valid_mask]

        # Sort by objectives: first objective, then second, etc.
        # Create sorting keys for lexicographic ordering
        sort_keys = []
        for obj_idx in range(self.n_objectives):
            sort_keys.append(pareto_fitness[:, -obj_idx - 1])
        
        # Lexicographic sort
        sorted_indices = jnp.lexsort(sort_keys)
        pareto_fitness = pareto_fitness[sorted_indices]
        pareto_solutions = pareto_solutions[sorted_indices]

        if save:
            pareto_table = ['Fitness']
            for i in range(self.num_trees):
                pareto_table.append(f'Equation {i}')
            pareto_table = [tuple(pareto_table)]

        expression_strings = []  # Track printed equations to avoid duplicates

        # Print all solutions in order, avoiding duplicates
        for c in range(pareto_fitness.shape[0]):
            string_equations = self.expression_to_string(pareto_solutions[c])
            fitness = pareto_fitness[c]
            
            # Save if requested
            if save:
                if self.num_trees > 1:
                    temp = (fitness,)
                    for tree in string_equations:
                        temp += (tree,)
                    pareto_table.append(temp)
                else:
                    pareto_table.append((fitness, string_equations))
            
            # Only print if we haven't seen this equation before
            if string_equations not in expression_strings:
                expression_strings.append(string_equations)
                
                # Print solution
                if self.num_trees > 1:
                    print(f"Fitness: {fitness}, equations: {string_equations}")
                else:
                    print(f"Fitness: {fitness}, equation: {string_equations}")

        if save:
            np.savetxt(f'{path_to_file}/pareto_front.csv', pareto_table, delimiter=',', fmt='%s')

    def print_pareto_front_multi_with_complexity(self, save: bool = False, path_to_file: str = None) -> None:
        """
        Prints the Pareto front when complexity IS an objective.
        Solutions are sorted by complexity, and shows the best solution for each objective at each complexity level.

        Parameters
        ----------
        save : bool, optional
            Whether to save the Pareto front to a file.
        path_to_file : str, optional
            Name of the file to save the Pareto front.
        """
        # Check if path exists when saving is requested
        if save:
            assert path_to_file is not None, "A file name must be provided when saving the Pareto front"
            import os
            # Check if directory exists and create it if needed
            directory = os.path.dirname(path_to_file)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)

        pareto_fitness, pareto_solutions = self.pareto_front

        # Filter out solutions with max_fitness in any objective
        valid_mask = jnp.all(pareto_fitness != self.max_fitness, axis=1)
        pareto_fitness = pareto_fitness[valid_mask]
        pareto_solutions = pareto_solutions[valid_mask]

        # Calculate complexities
        complexities = jax.vmap(lambda array: jnp.sum(self.operator_flops[array[:,:,0].astype(int)]))(pareto_solutions)

        # Sort by complexity first
        sorted_indices = jnp.argsort(complexities)
        pareto_fitness = pareto_fitness[sorted_indices]
        pareto_solutions = pareto_solutions[sorted_indices]
        complexities = complexities[sorted_indices]

        if save:
            pareto_table = ['Complexity', 'Fitness']
            for i in range(self.num_trees):
                pareto_table.append(f'Equation {i}')
            pareto_table = [tuple(pareto_table)]

        printed_complexities = {}  # Track solutions by complexity level
        expression_strings = []  # Track printed equations to avoid duplicates

        # Group solutions by complexity level
        for c in range(complexities.shape[0]):
            string_equations = self.expression_to_string(pareto_solutions[c])
            complexity = complexities[c].item()
            fitness = pareto_fitness[c]
            
            # Always save all solutions
            if save:
                if self.num_trees > 1:
                    temp = (complexity, fitness)
                    for tree in string_equations:
                        temp += (tree,)
                    pareto_table.append(temp)
                else:
                    pareto_table.append((complexity, fitness, string_equations))
            
            # Group by complexity level
            if complexity not in printed_complexities:
                printed_complexities[complexity] = []
            
            printed_complexities[complexity].append({
                'fitness': fitness,
                'equations': string_equations,
                'index': c
            })
        
        # For each complexity level, find solutions that are best in at least one objective
        for complexity in sorted(printed_complexities.keys()):
            solutions = printed_complexities[complexity]
            
            if len(solutions) == 1:
                # Only one solution at this complexity, check if we haven't printed this equation before
                sol = solutions[0]
                if sol['equations'] not in expression_strings:
                    expression_strings.append(sol['equations'])
                    # Only show the first n_objectives (fitness function objectives, not complexity)
                    fitness_display = sol['fitness'][:self.n_objectives]
                    
                    if self.num_trees > 1:
                        print(f"Complexity: {complexity}, fitness: {fitness_display}, equations: {sol['equations']}")
                    else:
                        print(f"Complexity: {complexity}, fitness: {fitness_display}, equation: {sol['equations']}")
            else:
                # Multiple solutions, find best for each objective (excluding complexity)
                best_solutions = set()  # Use set to avoid duplicates
                
                # When complexity_objective is True, fitness function objectives are first n_objectives,
                # and complexity is appended as the last objective
                num_fitness_objectives = self.n_objectives
                
                for obj_idx in range(num_fitness_objectives):
                    # Find minimum fitness for this objective at this complexity
                    min_fitness = min(sol['fitness'][obj_idx] for sol in solutions)
                    
                    # Add all solutions that achieve this minimum
                    for sol_idx, sol in enumerate(solutions):
                        if sol['fitness'][obj_idx] == min_fitness:
                            best_solutions.add(sol_idx)
                
                # Print only the best solutions, avoiding equation duplicates
                for sol_idx in sorted(best_solutions):
                    sol = solutions[sol_idx]
                    
                    # Only print if we haven't seen this equation before
                    if sol['equations'] not in expression_strings:
                        expression_strings.append(sol['equations'])
                        
                        # Find which objectives this solution is best in
                        best_objectives = []
                        for obj_idx in range(num_fitness_objectives):
                            min_fitness = min(s['fitness'][obj_idx] for s in solutions)
                            if sol['fitness'][obj_idx] == min_fitness:
                                best_objectives.append(f"obj{obj_idx}")
                        
                        best_obj_str = f" (best in: {', '.join(best_objectives)})" if len(best_objectives) > 0 else ""
                        
                        # Only show the first n_objectives (fitness function objectives)
                        fitness_display = sol['fitness'][:num_fitness_objectives]
                        
                        if self.num_trees > 1:
                            print(f"Complexity: {complexity}, fitness: {fitness_display}, equations: {sol['equations']}{best_obj_str}")
                        else:
                            print(f"Complexity: {complexity}, fitness: {fitness_display}, equation: {sol['equations']}{best_obj_str}")

        if save:
            np.savetxt(f'{path_to_file}/pareto_front.csv', pareto_table, delimiter=',', fmt='%s')

    def print_pareto_front_single(self, save: bool = False, path_to_file: str = None) -> None:
        """
        Prints the Pareto front.

        Parameters
        ----------
        save : bool, optional
            Whether to save the Pareto front to a file.
        path_to_file : str, optional
            Name of the file to save the Pareto front.
        """

        # Check if path exists when saving is requested
        if save:
            assert path_to_file is not None, "A file name must be provided when saving the Pareto front"
            import os
            # Check if directory exists and create it if needed
            directory = os.path.dirname(path_to_file)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)

        pareto_fitness, pareto_solutions = self.pareto_front

        # Filter out solutions with max_fitness
        valid_mask = pareto_fitness != self.max_fitness
        pareto_fitness = pareto_fitness[valid_mask]
        pareto_solutions = pareto_solutions[valid_mask]

        complexities = jax.vmap(lambda array: jnp.sum(self.operator_flops[array[:, :, 0].astype(int)]))(pareto_solutions)

        sorted_indices = jnp.argsort(complexities)
        pareto_fitness = pareto_fitness[sorted_indices]
        pareto_solutions = pareto_solutions[sorted_indices]
        complexities = complexities[sorted_indices]

        if save:
            pareto_table = ['Complexity', 'Fitness']
            for i in range(self.num_trees):
                pareto_table.append(f'Equation {i}')
            pareto_table = [tuple(pareto_table)]

        expression_strings = []

        # Group solutions by complexity and get the best fitness for each
        printed_complexities = set()  # Track which complexity levels we've printed

        for c in range(complexities.shape[0]):
            string_equations = self.expression_to_string(pareto_solutions[c])
            complexity = complexities[c].item()
            
            # Always save all solutions
            if save:
                if self.num_trees > 1:
                    temp = (complexity, pareto_fitness[c])
                    for tree in string_equations:
                        temp += (tree,)
                    pareto_table.append(temp)
                else:
                    pareto_table.append((complexity, pareto_fitness[c], string_equations))
            
            # Only print if we haven't printed this complexity level yet
            if complexity not in printed_complexities and string_equations not in expression_strings:
                printed_complexities.add(complexity)
                expression_strings.append(string_equations)
                
                if self.num_trees > 1:
                    print(f"Complexity: {complexity}, fitness: {pareto_fitness[c]}, equations: {string_equations}")
                else:
                    print(f"Complexity: {complexity}, fitness: {pareto_fitness[c]}, equation: {string_equations}")

        if save:
            np.savetxt(f'{path_to_file}/pareto_front.csv', pareto_table, delimiter=',', fmt='%s')
    
    def tree_to_string(self, tree: Array) -> str:
        """
        Maps tree to string.

        Parameters
        ----------
        tree : Array
            Tree to be converted to string.

        Returns
        -------
        str
            String representation of tree.
        """

        root = tree[-1]
        root_idx = root[0].astype(int).item()

        if root_idx == 1:  # constant
            return str(root[-1])

        child_indices = root[1:-1].astype(int)
        valid_children = child_indices[child_indices >= 0]

        if valid_children.shape[0] == 0:  # variable/leaf
            return self.node_to_string[root_idx]

        substrings = [self.tree_to_string(tree[:child_idx.astype(int).item() + 1]) for child_idx in valid_children]
        operator_string = self.node_to_string[root_idx]

        if len(substrings) == 1:
            substring = substrings[0]
            if operator_string[0].isalpha() or operator_string[0].isdigit():
                return f"{operator_string}({substring})"
            return f"({substring}){operator_string}"

        if operator_string in ["+", "-", "*", "/", "**"]:
            return operator_string.join([f"({substring})" for substring in substrings])

        return f"{operator_string}({', '.join(substrings)})"

    def expression_to_string(self, candidate: Array) -> str:
        """
        Maps trees in a candidate to string.

        Parameters
        ----------
        candidate : Array
            Candidate to be converted to string.

        Returns
        -------
        str
            String representation of candidate.
        """
        if self.num_trees == 1:
            simplified_expression = sympy.parsing.sympy_parser.parse_expr(self.tree_to_string(candidate[0]))

            rounded_expression = simplified_expression

            for a in sympy.preorder_traversal(simplified_expression):
                if isinstance(a, sympy.Float):
                    rounded_expression = rounded_expression.subs(a, sympy.Float(a, 3))

            return rounded_expression

        string_output = []
        for tree in candidate:
            simplified_expression = sympy.parsing.sympy_parser.parse_expr(self.tree_to_string(tree))

            rounded_expression = simplified_expression

            for a in sympy.preorder_traversal(simplified_expression):
                if isinstance(a, sympy.Float):
                    rounded_expression = rounded_expression.subs(a, sympy.Float(a, 3))

            string_output.append(rounded_expression)

        return string_output