# LaTeX table (for the thesis) of a benchmark run of main.py
#   python latex_table.py [benchmark_file | latest] [--title "Walking gait"] [--out table.tex]
# The numbers are the same as in the minimal table of post_process_test_gait.py: means over the averaged
# (non warm-up) runs, per-iteration values are mean(time) / mean(iterations), relative differences are
# with respect to the normal LU (ocp_type).
import argparse
from post_process_test_gait import load_benchmark, get_benchmark_stats, filter

# columns: (problem type, header lines)
COLUMNS = [('ocp_type', ['Normal', 'LU']),
           ('accelerated_ocp_type', ['Structure-exploiting', 'LU']),
           ('implicit_ocp_type', ['Implicit', 'recursion'])]
REFERENCE = 'ocp_type'


def header_cell(lines):
    return r'\begin{tabular}{@{}c@{}}' + r'\\'.join(lines) + r'\end{tabular}'


def relative_difference(reference, value):
    d = (value - reference) / reference * 100
    if round(d, 2) == 0:
        return r'0\%'
    return f'{d:+.2f}' + r'\%'


def latex_table(benchmark, title):
    stats = {t: filter(s)['fatrop'] for t, s in get_benchmark_stats(benchmark).items()}
    missing = [t for t, _ in COLUMNS if t not in stats]
    if missing:
        raise RuntimeError(f'No successful solves in the benchmark for: {missing}')

    def mean(t, key):
        return stats[t][key]['mean']

    # rows: (label, value function, number format)
    rows = [(r'\# iterations', lambda t: mean(t, 'iterations_count'),
             lambda v: f'{v:.0f}' if float(v).is_integer() else f'{v:.1f}'),
            (r'$t_\mathrm{total}$ (s)', lambda t: mean(t, 'time_total'), lambda v: f'{v:.2f}'),
            (r'$t_\mathrm{sd}$ (s)', lambda t: mean(t, 'compute_sd_time'), lambda v: f'{v:.2f}'),
            (r'$t_\mathrm{sd}$ per iter. (ms)',
             lambda t: mean(t, 'compute_sd_time') / mean(t, 'iterations_count') * 1e3, lambda v: f'{v:.0f}')]

    ref_label = ' '.join(dict(COLUMNS)[REFERENCE])
    headers = [header_cell(lines) for _, lines in COLUMNS]

    # one column per method: the value, followed by the relative difference with respect to the reference in
    # brackets (the reference column only has the values)
    out = [r'\begin{tabular}{l|' + 'c' * len(COLUMNS) + '}',
           f'    % in brackets: relative difference with respect to the {ref_label}',
           f'    \\textbf{{{title}}} & ' + ' & '.join(headers) + r' \\',
           r'    \hline']
    for i, (label, value, fmt) in enumerate(rows):
        cells = [fmt(value(t)) if t == REFERENCE
                 else f'{fmt(value(t))} ({relative_difference(value(REFERENCE), value(t))})' for t, _ in COLUMNS]
        out.append(f'    {label} & ' + ' & '.join(cells) + (r' \\' if i < len(rows) - 1 else ''))
    out.append(r'\end{tabular}')
    return '\n'.join(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LaTeX table of a benchmark run of main.py')
    parser.add_argument('benchmark', nargs='?', default='latest', help="benchmark file, or 'latest' (default)")
    parser.add_argument('--title', default='Walking gait', help='bold label in the top left cell')
    parser.add_argument('--out', default=None, help='also write the table to this file')
    args = parser.parse_args()

    benchmark, path = load_benchmark(None if args.benchmark == 'latest' else args.benchmark)
    table = latex_table(benchmark, args.title)
    meta = benchmark['metadata']
    print(f"% {path} (started {meta['started']}, fatrop {(meta.get('fatrop_git') or {}).get('commit', '?')})")
    print(table)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(table + '\n')
