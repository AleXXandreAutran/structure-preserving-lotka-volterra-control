"""Evaluate the P0 cost and full Hessian along the segment between two Table 6 controls.

Use the archived controls by default or pass --refit to recompute them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import __version__ as scipy_version
from scipy.fft import dct
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh


def control_digest(u):
    return hashlib.sha256(np.ascontiguousarray(u, dtype='<f8').tobytes()).hexdigest()


def high_frequency_fraction(mass_coordinates):
    """Energy in DCT-II temporal indices k >= N/2, with orthonormal scaling.

    The input is sqrt(W) times the physical direction, with time in rows.
    For these even N, the high band begins at angular frequency pi/2 per step.
    """
    coefficients = dct(mass_coordinates, type=2, axis=0, norm='ortho')
    high_band = coefficients[(coefficients.shape[0] + 1) // 2:]
    return float(np.sum(high_band**2) / np.sum(coefficients**2))


def mass_scaled_action(problem, u, state, adjoint):
    root = np.sqrt(problem.W)

    def action(x):
        direction = x.reshape(problem.shape) / root
        return (root * problem.hessian(u, direction, state, adjoint)).ravel()

    return action


def lanczos(action, shape, which, seed):
    dimension = int(np.prod(shape))
    op = LinearOperator((dimension, dimension), matvec=action, dtype=float)
    start = np.random.default_rng(seed).standard_normal(dimension)
    values, vectors = eigsh(op, k=1, which=which, v0=start, tol=1e-9, ncv=32, maxiter=3000)
    y = vectors[:, 0]
    y = y / np.linalg.norm(y)
    Hy = action(y)
    rayleigh = float(y @ Hy)
    return {
        'ritz_value': float(values[0]),
        'rayleigh': rayleigh,
        'residual_l2': float(np.linalg.norm(Hy - values[0] * y)),
        'high_frequency_energy_fraction': high_frequency_fraction(y.reshape(shape)),
    }


def compare_hessians(p0, p1, u, seed):
    _, _, state, a0 = p0.evaluate(u)
    a1 = p1.adjoint(u, state)
    h0 = mass_scaled_action(p0, u, state, a0)
    h1 = mass_scaled_action(p1, u, state, a1)
    mode = lanczos(lambda x: h0(x) - h1(x), u.shape, 'LM', seed)
    return {
        'M': p0.M, 'N': p0.N, 'dimension': u.size,
        'norm_estimate': abs(mode['ritz_value']), **mode,
    }


def alternating_curvature(p0, p1, u):
    direction = np.broadcast_to(
        (-1.)**np.arange(p0.N)[:, None] / np.sqrt(p0.par.T), p0.shape
    ).copy()
    report = {'M': p0.M, 'N': p0.N, 'direction_weighted_norm': p0.norm(direction)}
    for label, model in [('P0', p0), ('P1', p1)]:
        _, _, state, adjoint = model.evaluate(u)
        Hd = model.hessian(u, direction, state, adjoint)
        report[label] = float(model.inner(direction, Hd))
    return report


def endpoint_summary(p, u):
    f, g, _, _ = p.evaluate(u)
    return {
        'objective': float(f),
        'residual_inf': float(p.residual(u, g)),
        'free_coordinates': int(np.sum((u > 1e-8) & (u < p.par.umax - 1e-8))),
        'temporal_variation': float(np.sum(p.w * np.abs(np.diff(u, axis=0)))),
        'sha256_float64_little_endian': control_digest(u),
    }


def segment_study(p, a, b, seed):
    d = b - a
    weighted_d = np.sqrt(p.W) * d
    norm = p.norm(d)
    if norm == 0:
        raise ValueError('The segment endpoints coincide.')
    fa, fb = float(p.objective(a)), float(p.objective(b))

    def cost_slope(t):
        f, g, _, _ = p.evaluate(a + t * d)
        return float(f), float(p.inner(g, d))

    def record(t):
        f, slope = cost_slope(t)
        return {
            't': float(t), 'objective': f, 'slope': slope,
            'above_linear_chord': f - ((1 - t) * fa + t * fb),
            'above_higher_endpoint': f - max(fa, fb),
        }

    samples = [record(t) for t in np.linspace(0, 1, 101)]
    roots = []
    for left, right in zip(samples, samples[1:]):
        if left['slope'] == 0:
            roots.append(left['t'])
        elif left['slope'] * right['slope'] < 0:
            roots.append(brentq(lambda t: cost_slope(t)[1], left['t'], right['t'],
                                xtol=1e-13, rtol=1e-13))
    stationary = [record(t) for t in roots]
    largest = max(samples + stationary, key=lambda row: row['objective'])
    spectra = []
    points = sorted(set([0., .1, .25, .5, .75, .9, 1., largest['t']]))
    for t in points:
        u = a + t * d
        _, _, state, adjoint = p.evaluate(u)
        action = mass_scaled_action(p, u, state, adjoint)
        curvature = float(p.inner(d, p.hessian(u, d, state, adjoint)))
        spectra.append({
            't': float(t),
            'smallest': lanczos(action, p.shape, 'SA', seed),
            'largest': lanczos(action, p.shape, 'LA', seed),
            'segment_second_derivative': curvature,
            'unit_chord_rayleigh': curvature / norm**2,
        })

    delta = 1e-4
    left_f, left_g = cost_slope(.5 - delta)
    right_f, right_g = cost_slope(.5 + delta)
    return {
        'dimension': int(a.size), 'distance': norm,
        'high_frequency_energy_fraction_chord': high_frequency_fraction(weighted_d),
        'midpoint': samples[50],
        'sign_changing_roots_or_exact_grid_zeros': stationary,
        'largest_value_found_on_segment': largest,
        'midpoint_central_difference': {
            'step': delta, 'slope_from_costs': (right_f - left_f) / (2 * delta),
            'curvature_from_slopes': (right_g - left_g) / (2 * delta),
        },
        'full_hessian_extremes': spectra, 'samples': samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--controls', type=Path, help='Archived segment_controls.npz')
    parser.add_argument('--output-dir', type=Path, help='Default: repository/research_results')
    parser.add_argument('--refit', action='store_true', help='Recompute and save Table 6 endpoints')
    args = parser.parse_args()
    root = args.repo_root.resolve()
    sys.path.insert(0, str(root / 'code'))
    from lotka import Problem, optimize

    out = args.output_dir or root / 'research_results'
    out.mkdir(parents=True, exist_ok=True)
    p = Problem(80, 120, 'positive', harvest_rule='left')
    random_seed, spectral_seed = 20260806, 20261204
    if args.refit:
        if args.controls is not None:
            parser.error('--controls and --refit are mutually exclusive')
        a, _ = optimize(p, start=np.zeros(p.shape), maxiter=1500)
        start = np.random.default_rng(random_seed).uniform(0, p.par.umax, p.shape)
        b, _ = optimize(p, start=start, maxiter=3000)
    else:
        source = args.controls or root / 'research_results' / 'segment_controls.npz'
        with np.load(source, allow_pickle=False) as archive:
            a = p.control(archive['zero_start']).copy()
            b = p.control(archive['random_start']).copy()
    ends = {}
    for label, u in [('zero_start', a), ('random_start', b)]:
        ends[label] = endpoint_summary(p, u)
        if np.any((u < 0) | (u > p.par.umax)) or ends[label]['residual_inf'] > 1e-6:
            raise ValueError(f'{label} fails the box or stationarity check.')
    if args.refit:
        np.savez_compressed(out / 'segment_controls.npz', zero_start=a, random_start=b)

    q0 = Problem(32, 120, 'positive', harvest_rule='left')
    q1 = Problem(32, 120, 'positive', harvest_rule='flux')
    smooth = .7 + .2 * np.cos(2*np.pi*q0.x[None, :]) * np.cos(2*np.pi*q0.t[:, None]/q0.par.T)
    flux = Problem(80, 120, 'positive', harvest_rule='flux')
    result = {
        'numpy': np.__version__, 'scipy': scipy_version,
        'lotka_py_sha256': hashlib.sha256((root / 'code' / 'lotka.py').read_bytes()).hexdigest(),
        'uniform_start_seed': random_seed, 'lanczos_start_seed': spectral_seed,
        'temporal_band': 'orthonormal DCT-II in time of sqrt(W)d, k >= N/2',
        'endpoints': ends, 'segment': segment_study(p, a, b, spectral_seed),
        'alternating_at_smooth_control': alternating_curvature(q0, q1, smooth),
        'alternating_at_zero_start_P0_candidate': alternating_curvature(p, flux, a),
        'hessian_difference_P0_minus_P1': {
            'zero_start_P0_candidate': compare_hessians(p, flux, a, spectral_seed),
            'smooth_control': compare_hessians(q0, q1, smooth, spectral_seed),
        },
    }
    output = out / 'segment_landscape.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(output)


if __name__ == '__main__':
    main()
