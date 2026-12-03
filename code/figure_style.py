PROBLEM_LABELS = {
    'imex': 'IMEX',
    'positive': r'Old-state ($P_0$)',
    'flux': r'Flux ($P_1$)',
}
PROBLEM_COLORS = {'imex': '#0072B2', 'positive': '#D55E00', 'flux': '#009E73'}
STATE_LABELS = {'imex': PROBLEM_LABELS['imex'], 'positive': r'Positive ($P_0$, $P_1$)'}
STATE_COLORS = {'imex': PROBLEM_COLORS['imex'], 'positive': PROBLEM_COLORS['positive']}
GUIDE_COLOR = '#696969'
METHOD_STYLES = {
    'FBS': ('#244e7d', (0, (4, 3))),
    'Anderson-FBS': ('#b47a23', (0, (1, 1.5))),
    'SPG': ('#008c86', '-'),
    'L-BFGS-B': ('#c3493f', (0, (4, 2, 1, 2))),
}
