from trajectory_solver import PrintAveragedTimes, PrintDifferences, TrajectorySolver, SolveInterleaved
from trajectory_visualizer import TrajectoryVisualizer
from pendulum_3d_model import Pendulum3DModel, SetupModel
import numpy as np
import yaml
import pickle

### Read config file
def read_config(config_file):
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    return config
config = read_config('config.yaml')

### Set up the model
model, q0, v0 = SetupModel(config)

### Set up the solver
solver = TrajectorySolver(model, config)
if config['scenario']['tracking']:
    solver.set_path_tracking_scenario()

T = config['scenario']['T']
N = config['scenario']['N']

### Solve methods
# solution.pkl: [T, explicit, reformulated, accelerated, implicit (all states), implicit restructured (positions
# implicit, obsolete: None in new files), implicit velocities (the next velocities implicit)]
if config['caching']['load']:
    with open('solution.pkl', 'rb') as f:
        T, result_expl, result_reform, result_accel, *result_implicit = pickle.load(f)
        # older caches do not contain (all) the implicit results
        result_implicit += [None]*(3 - len(result_implicit))
        result_impl, result_impl_restructured, result_impl_velocities = result_implicit
else:
    # all methods are solved once per repetition, in an order that rotates from one repetition to the next, after
    # nb_warmup repetitions that are not recorded (see SolveInterleaved); the explicit solver serves as a control for
    # changes of the machine speed
    results = SolveInterleaved(solver, ['explicit', 'normal', 'accelerated', 'implicit', 'implicit_velocities'],
                               q0, v0, T, N, nb_runs=config.get('nb_runs', 10), nb_warmup=config.get('nb_warmup', 1))
    result_expl = results['explicit']
    result_reform = results['normal']
    result_accel = results['accelerated']
    result_impl = results['implicit']
    # the restructured variant (positions implicit, J upper block-triangular) is rejected by the implicit recursion
    result_impl_restructured = None
    result_impl_velocities = results['implicit_velocities']

### Store solutions
if config['caching']['store'] and not config['caching']['load']:
    with open('solution.pkl', 'wb') as f:
        pickle.dump([T, result_expl, result_reform, result_accel, result_impl, result_impl_restructured,
                     result_impl_velocities], f)

### Print averaged computation times
if result_expl is not None:
    PrintAveragedTimes(result_expl, "Explicit")
if result_reform is not None:
    PrintAveragedTimes(result_reform, "Normal")
if result_accel is not None:
    PrintAveragedTimes(result_accel, "Accelerated")
if result_impl is not None:
    PrintAveragedTimes(result_impl, "Implicit")
if result_impl_restructured is not None:
    PrintAveragedTimes(result_impl_restructured, "Implicit (restructured)")
if result_impl_velocities is not None:
    PrintAveragedTimes(result_impl_velocities, "Implicit (velocities)")

PrintDifferences(result_reform, result_accel, "Normal", "Accelerated")
if result_impl is not None:
    PrintDifferences(result_reform, result_impl, "Normal", "Implicit")
if result_impl_restructured is not None:
    PrintDifferences(result_reform, result_impl_restructured, "Normal", "Implicit (restructured)")
if result_impl_velocities is not None:
    PrintDifferences(result_reform, result_impl_velocities, "Normal", "Implicit (velocities)")

### Visualize
if config['visualize']:
    visualizer = TrajectoryVisualizer(model, solver)
    if result_expl is not None:
        visualizer.visualize_result(T, result_expl, appendix="explicit")
    if result_reform is not None:
        visualizer.visualize_result(T, result_reform, appendix="normal")
    if result_accel is not None:
        visualizer.visualize_result(T, result_accel, appendix="accelerated")
    result_impl_shown = result_impl_velocities if result_impl_velocities is not None else result_impl_restructured
    if result_impl_shown is not None:
        visualizer.visualize_result(T, result_impl_shown, appendix="implicit")
