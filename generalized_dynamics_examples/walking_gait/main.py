from walking_gait import solve
from post_process_test_gait import print_minimal_table
import copy
import datetime
import os
import pickle as pkl
import platform
import subprocess
import sys
import time
import yaml
import casadi

BENCHMARK_FOLDER = 'benchmark_results'


def git_info(path):
    # commit and dirty flag of a git repository (None if unavailable)
    try:
        commit = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, check=True).stdout.strip() != ''
        return {'commit': commit, 'dirty': dirty}
    except Exception:
        return None


def loaded_libraries(names=('libfatrop', 'libcasadi_nlpsol_fatrop')):
    # paths (and modification times) of the shared libraries that are actually loaded in this process
    libs = {}
    try:
        with open('/proc/self/maps') as f:
            paths = {line.split()[-1] for line in f if line.rstrip().endswith('.so') or '.so.' in line}
        for path in sorted(paths):
            if any(os.path.basename(path).startswith(n) for n in names):
                libs[path] = datetime.datetime.fromtimestamp(os.path.getmtime(path)).isoformat()
    except Exception:
        pass
    return libs


def save(benchmark, path):
    # rewrite the whole file after every solve: an interrupted benchmark keeps the solves so far
    with open(path, 'wb') as f:
        pkl.dump(benchmark, f)


if __name__ == '__main__':
    nb_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 7  # run 0 is a warm-up run, the others are averaged

    # load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # set default settings
    config['store_solution'] = False # skip first run (also absorbs the one-time setup cost)

    # build each Opti problem and solver only once, reuse it for all runs
    problem_cache = {}
    problem_types = ['ocp_type', 'accelerated_ocp_type', 'implicit_ocp_type']
    failed = set()

    # all measurements of this benchmark run go into one file, from which the tables can be recomputed
    # (python post_process_test_gait.py <file>)
    os.makedirs(BENCHMARK_FOLDER, exist_ok=True)
    started = datetime.datetime.now()
    benchmark_file = f"{BENCHMARK_FOLDER}/benchmark_{started.strftime('%Y%m%d_%H%M%S')}.pkl"
    benchmark = {
        'metadata': {
            'started': started.isoformat(),
            'nb_runs': nb_runs,
            'warmup_runs': [0],
            'problem_types': problem_types,
            'config': copy.deepcopy(config),
            'host': platform.node(),
            'platform': platform.platform(),
            'processor': platform.processor(),
            'python': sys.version,
            'casadi_version': casadi.__version__,
            'fatrop_git': git_info('/fatrop'),  # fatrop source in the docker container
            'ld_library_path': os.environ.get('LD_LIBRARY_PATH', ''),
        },
        'solves': [],
    }
    print(f"Storing the benchmark results in {benchmark_file}")

    for i in range(nb_runs):
        if i > 0:
            config['store_solution'] = True

        config['file_name_appendix'] = f"_{i}"

        # rotate the order of the problem types every run: the machine speed varies over time, so a fixed order
        # would systematically favour the problem types that are solved first
        shift = i % len(problem_types)
        for position, problem_type in enumerate(problem_types[shift:] + problem_types[:shift]):
            if problem_type in failed:
                continue
            config['problem_type'] = problem_type
            entry = {'run': i, 'warmup': i == 0, 'position': position, 'problem_type': problem_type,
                     'start': time.time()}
            try:
                _, _, stats = solve(config, problem_cache)
                entry.update(status='success', stats=stats)
            except RuntimeError as e:
                # e.g. the solver did not converge: skip this problem type in the remaining runs
                print(f"{problem_type} failed, it is skipped in the remaining runs: {str(e).splitlines()[-1]}")
                failed.add(problem_type)
                entry.update(status='failed', error=str(e), stats=None)
            entry['end'] = time.time()
            benchmark['solves'].append(entry)
            benchmark['metadata']['loaded_libraries'] = loaded_libraries()
            save(benchmark, benchmark_file)

    benchmark['metadata']['finished'] = datetime.datetime.now().isoformat()
    save(benchmark, benchmark_file)

    # print post_processing table
    print_minimal_table(benchmark_file)
