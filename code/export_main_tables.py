"""Refresh manuscript tables from a completed run_experiments.py campaign."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = (('imex', 'I', 'I'), ('positive', '$P_0$', 'Old'), ('flux', '$P_1$', 'Flux'))
METHODS = ('L-BFGS-B', 'FBS', 'Anderson-FBS', 'SPG')
BEGIN = '% BEGIN GENERATED MAIN RESULTS'
END = '% END GENERATED MAIN RESULTS'


def scientific(value):
    if value is None:
        return '--'
    if value == 0:
        return '$0$'
    coefficient, exponent = f'{value:.2e}'.split('e')
    return rf'${coefficient}\times10^{{{int(exponent)}}}$'


def format_rows(rows):
    return ''.join(' & '.join(row) + r' \\' + '\n' for row in rows)


def render(results):
    def load(stem):
        return json.loads((results / f'{stem}.json').read_text())

    reference, grid, spectra, algorithms = map(load, ('reference', 'time_grid', 'spectra', 'algorithms'))
    tables = {name: [] for name in ('reference', 'grid', 'spectra', 'spectra-diagnostics', 'algorithms')}
    macros = {}

    for scheme, label, name in SCHEMES:
        r, s = reference[scheme], spectra[scheme]
        tables['reference'].append([
            label, f"{r['objective']:.4f}", f"{r['validation_objective']:.4f}", scientific(r['residual']),
            str(s['free']), f"{r['temporal_variation']:.3f}", f"{r['min_state']:.5f}",
        ])
        tables['spectra'].append([
            label, *[f"{s[key]:.5g}" for key in ('mu_min', 'mu_max', 'theta_max', 'theta_opt')],
            f"{s['rho_opt']:.4f}",
        ])
        tables['spectra-diagnostics'].append([
            label, *[scientific(s[key]) for key in ('min_eigen_residual', 'max_eigen_residual',
                                                     'lower_gradient_margin', 'upper_gradient_margin')],
        ])
        for method in METHODS:
            a = algorithms[scheme][method]
            tables['algorithms'].append([
                label, method, f"{a['objective']:.4f}", str(a['iterations']), str(a['forward']),
                str(a['adjoint']), scientific(a['residual']), 'yes' if a['accepted'] else 'no',
            ])
        macros['Free' + name] = str(s['free'])
        macros['TV' + name] = f"{r['temporal_variation']:.4g}"
        macros['RhoOpt' + name] = f"{s['rho_opt']:.4f}"

    for g in grid:
        tables['grid'].append([
            str(g['N']), *[f"{g[s]['objective']:.4f}" for s, _, _ in SCHEMES],
            f"{g['control_distance_positive']:.5f}", f"{g['control_distance_flux']:.5f}",
            scientific(g['positive']['residual']),
        ])

    s = spectra['positive']
    theta = algorithms['positive']['FBS']['theta']
    # theta_max = 2 lambda / mu_max.
    normalized = 2 * theta / s['theta_max']
    rho = max(abs(1 - normalized * s['mu_min'] / s['mu_max']), abs(1 - normalized))
    macros['ThetaOptOld'] = f"{s['theta_opt']:.5g}"
    macros['SharedRhoOld'] = f'{rho:.4f}'
    macros['UnrelaxedI'] = f"{1 - 2 / spectra['imex']['theta_max']:.1f}"
    macros['ControlCount'] = str(sum(s[k] for k in ('lower', 'free', 'upper')))
    definitions = '\n'.join(rf'\newcommand{{\lv{k}}}{{{value}}}' for k, value in macros.items())
    return {k: format_rows(v) for k, v in tables.items()}, f'{BEGIN}\n{definitions}\n{END}\n'


def refresh(source, tables, definitions):
    marker = re.compile(r'^' + re.escape(BEGIN) + r'\n.*?^' + re.escape(END) + r'\n', re.M | re.S)
    if BEGIN in source:
        if len(marker.findall(source)) != 1:
            raise ValueError('Expected one complete generated macro block in the preamble.')
        source = marker.sub(lambda _: definitions, source)
    else:
        pos = source.index(r'\begin{document}')
        source = source[:pos] + definitions + source[pos:]
    for label in ('reference', 'grid', 'spectra', 'algorithms'):
        start = source.index(r'\label{tab:' + label + '}')
        end = source.index(r'\end{table', start)
        table = source[start:end]
        keys = [label, 'spectra-diagnostics'] if label == 'spectra' else [label]
        pattern = re.compile(r'(\\midrule\n).*?(?=\\bottomrule)', re.S)
        if len(pattern.findall(table)) != len(keys):
            raise ValueError(f'Unexpected structure for table {label}. Use the revised manuscript.')
        fragments = iter(tables[key] for key in keys)
        table = pattern.sub(lambda m: m.group(1) + next(fragments), table)
        source = source[:start] + table + source[end:]
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument('--paper', type=Path, help='refresh the four tables and numeric macros in a revised .tex file')
    out.add_argument('--output-dir', type=Path, help='write the five row fragments and the TeX definitions separately')
    parser.add_argument('--check', action='store_true', help='exit with nonzero status if the TeX content is stale')
    args = parser.parse_args()
    tables, defs = render(args.results)
    if args.paper:
        outputs = {args.paper: refresh(args.paper.read_text(), tables, defs)}
    else:
        outputs = {args.output_dir / (name + '.tex'): rows for name, rows in tables.items()}
        outputs[args.output_dir / 'values.tex'] = defs
    for target, content in outputs.items():
        if target.exists() and target.read_text() == content:
            continue
        if args.check:
            print(f'Out of date: {target}', file=sys.stderr)
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
