# LaTeX table (for the thesis) of the pendulum benchmark stored by main.py in solution.pkl
#   python latex_table.py [results.pkl] [--implicit velocities|restructured|full|both] [--title "8-pendulum"] [--out table.tex]
#   (default file: ocp_examples_pendulum.pkl, the run behind tab:ocp_results in the thesis; the output is the table
#   as it is in the thesis: booktabs rules, empty top left cell)
#   (default: only the implicit recursion with the next velocities as implicit states; files written before
#   December 2026 only contain the obsolete restructured variant: use --implicit restructured for those)
# Values are means over the nb_runs recorded solves of each method (the per-iteration value is mean(t_sd) /
# mean(iterations)). Since December 2026 main.py interleaves the methods (one solve of each per repetition, rotating
# order, nb_warmup repetitions not recorded, see SolveInterleaved); older files ran the methods one after the other.
# Relative differences are (value - reference) / reference, with the normal LU (reformulated problem, ocp_type) as
# the reference: the reference value is the denominator.
import argparse
import pickle
import numpy as np

# the entries of solution.pkl: [T, explicit, reformulated, accelerated, implicit, implicit restructured,
# implicit velocities] (older files stop after implicit restructured; newer files have None for it)
RESULT_INDEX = {'explicit': 1, 'normal': 2, 'accelerated': 3, 'implicit': 4, 'implicit_restructured': 5,
                'implicit_velocities': 6}
HEADERS = {'normal': ['Normal', 'recursion'],
           'accelerated': ['Structure-exploiting', 'LU'],
           'implicit': ['Implicit recursion', '(all states implicit)'],  # only shown with --implicit full/both
           'implicit_restructured': ['Implicit', 'recursion'],  # positions implicit (obsolete)
           'implicit_velocities': ['Implicit', 'recursion']}
REFERENCE = 'normal'
REFERENCE_LABEL = 'Normal LU'  # in the comment line of the table (as in the thesis)
THESIS_FILE = 'ocp_examples_pendulum.pkl'  # the results behind tab:ocp_results


def header_cell(lines):
    return r'\begin{tabular}{@{}c@{}}' + r'\\'.join(lines) + r'\end{tabular}'


def title_cell(title):
    # top left cell: empty by default (as in the thesis, where the subcaption names the example), else a bold title
    return f'\\textbf{{{title}}}' if title else ''


def relative_difference(reference, value):
    # the reference (normal LU) is the denominator
    d = (value - reference) / reference * 100
    if round(d, 2) == 0:
        return r'0\%'
    return f'{d:+.2f}' + r'\%'


def load_results(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    results = {}
    for method, index in RESULT_INDEX.items():
        # older files do not contain the implicit results
        results[method] = data[index] if index < len(data) else None
    return results


def latex_table(results, methods, title):
    missing = [m for m in methods if results.get(m) is None]
    if missing:
        raise RuntimeError(f'No results in the file for: {missing} (see --implicit)')

    def mean(m, key):
        return float(np.mean(results[m][key]))

    # rows: (label, value function, number format)
    rows = [(r'\# iterations', lambda m: mean(m, 'nb_iterations'),
             lambda v: f'{v:.0f}' if float(v).is_integer() else f'{v:.1f}'),
            (r'$t_\mathrm{total}$ (s)', lambda m: mean(m, 't_total'), lambda v: f'{v:.2f}'),
            (r'$t_\mathrm{sd}$ (s)', lambda m: mean(m, 't_search_direction'), lambda v: f'{v:.2f}'),
            (r'$t_\mathrm{sd}$ per iter. (ms)',
             lambda m: mean(m, 't_search_direction') / mean(m, 'nb_iterations') * 1e3, lambda v: f'{v:.1f}')]

    headers = [header_cell(HEADERS[m]) for m in methods]

    # one column per method: the value, followed by the relative difference with respect to the reference in
    # brackets (the reference column only has the values)
    out = [r'\begin{tabular}{l|' + 'c' * len(methods) + '}',
           f'    % in brackets: relative difference with respect to the {REFERENCE_LABEL} (denominator)',
           r'    \toprule',
           f'    {title_cell(title)} & ' + ' & '.join(headers) + r' \\',
           r'    \midrule']
    for label, value, fmt in rows:
        cells = [fmt(value(m)) if m == REFERENCE
                 else f'{fmt(value(m))} ({relative_difference(value(REFERENCE), value(m))})' for m in methods]
        out.append(f'    {label} & ' + ' & '.join(cells) + r' \\')
    out.append(r'    \bottomrule')
    out.append(r'\end{tabular}')
    return '\n'.join(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LaTeX table of the pendulum benchmark (solution.pkl of main.py)')
    parser.add_argument('file', nargs='?', default=THESIS_FILE, help=f'results file (default: {THESIS_FILE})')
    parser.add_argument('--implicit', choices=['velocities', 'both', 'restructured', 'full'], default='velocities',
                        help='implicit columns: the implicit recursion with the next velocities implicit (default), '
                             'the obsolete restructured one (only the positions implicit, in files written before '
                             'December 2026), the full one (all states implicit), or both (full and velocities)')
    parser.add_argument('--title', default='', help='bold label in the top left cell (default: empty)')
    parser.add_argument('--out', default=None, help='also write the table to this file')
    args = parser.parse_args()

    methods = ['normal', 'accelerated']
    if args.implicit in ('both', 'full'):
        methods.append('implicit')
    if args.implicit in ('both', 'velocities'):
        methods.append('implicit_velocities')
    if args.implicit == 'restructured':
        methods.append('implicit_restructured')

    results = load_results(args.file)
    table = latex_table(results, methods, args.title)
    runs = {m: len(results[m]['t_total']) for m in methods}
    print(f'% {args.file}: means over {runs} runs')
    print(table)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(table + '\n')
