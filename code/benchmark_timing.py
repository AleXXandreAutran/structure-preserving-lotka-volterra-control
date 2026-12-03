"""Measure the 12 reference solvers sequentially over five repetitions."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter

THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS")
for variable in THREAD_LIMITS:
    os.environ[variable] = "1"

import numba
import numpy as np
import scipy

import lotka
from lotka import Parameters, Problem, optimize, spg, sweep


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "L-BFGS-B": {"tol": 1e-7, "maxiter": 1500, "maxcor": 38},
    "FBS": {"theta": 0.0093, "maxiter": 12000},
    "Anderson-FBS": {"theta": 0.01, "maxiter": 12000, "depth": 10,
                     "omega": 0.8, "regularization": 1e-10},
    "SPG": {"maxiter": 10000},
}
PROBLEMS = {"I": ("imex", "left"), "P0": ("positive", "left"), "P1": ("positive", "flux")}
THRESHOLD = 1e-6


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class TimedProblem(Problem):
    """Timestamp the solvers' existing residual evaluations, including diagnostics."""

    def residual(self, u, g):
        value = super().residual(u, g)
        self.samples.append((perf_counter() - self.started, value))
        return value


def run_solver(label, method, folder):
    scheme, rule = PROBLEMS[label]
    kwargs = dict(M=80, N=120, scheme=scheme, harvest_rule=rule)
    problem = TimedProblem(**kwargs)
    verifier = Problem(**kwargs)
    initial = np.zeros(problem.shape)
    _, gradient, _, _ = verifier.evaluate(initial)
    problem.samples = [(0.0, verifier.residual(initial, gradient))]
    settings = SETTINGS[method]
    problem.started = perf_counter()
    if method == "L-BFGS-B":
        u, report = optimize(problem, start=initial, **settings)
    elif method == "SPG":
        u, report = spg(problem, start=initial, **settings)
    else:
        u, report = sweep(problem, start=initial, anderson=(method == "Anderson-FBS"), **settings)
    total = perf_counter() - problem.started

    _, gradient, _, _ = verifier.evaluate(u)
    final = verifier.residual(u, gradient)
    accepted = final <= THRESHOLD
    if not math.isclose(final, problem.samples[-1][1], rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"{label} {method}: independently computed residual differs")
    if report["accepted"] != accepted:
        raise ValueError(f"{label} {method}: acceptance mismatch")
    report.pop("history")
    report.update(label=label, method=method, timed_seconds=total, verified_residual=final,
                  samples=len(problem.samples), accepted=accepted,
                  first_accepted_seconds=next((t for t, r in problem.samples if r <= THRESHOLD), None))
    tag = label + "_" + method.replace("-", "_")
    with (folder / (tag + ".csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("elapsed_seconds", "stationarity_residual"))
        writer.writerows(problem.samples)
    save_json(folder / (tag + ".json"), report)
    return tag, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "timing_rerun",
                        help="New or empty destination directory.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"Choose a new or empty output directory: {output}")
    metadata = dict(
        M=80, N=120, parameters=asdict(Parameters()), initial_control=0,
        acceptance_tolerance=THRESHOLD, single_thread_limits=True, jit_warmup_excluded=True,
        thread_environment={name: os.environ[name] for name in THREAD_LIMITS},
        lotka_sha256=hashlib.sha256(Path(lotka.__file__).read_bytes()).hexdigest(),
        timing="perf_counter on each unmodified solver call, including final diagnostics. "
               "The initial residual is shown at time zero. Verification uses a separate problem "
               "after stopping the clock. All runs execute sequentially.",
        settings=SETTINGS, problem_order=list(PROBLEMS), method_order=list(SETTINGS),
        machine=platform.machine(), platform=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
    )
    for repetition in range(1, 6):
        folder = output if repetition == 1 else output / f"repeat_{repetition}"
        folder.mkdir(exist_ok=True)
        save_json(folder / "metadata.json", dict(metadata, repetition=repetition,
                  date_utc=datetime.now(timezone.utc).isoformat()))
        reports = {}
        for label in PROBLEMS:
            for method in SETTINGS:
                tag, report = run_solver(label, method, folder)
                reports[tag] = report
                print(f"{repetition}/5 {tag}: {report['timed_seconds']:.4g}s, "
                      f"residual={report['verified_residual']:.5g}", flush=True)
        save_json(folder / "summary.json", reports)
    files = {path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(output.rglob("*")) if path.is_file()}
    save_json(output / "archive_manifest.json", dict(format=1, repetitions=5, histories=60,
              lotka_sha256=metadata["lotka_sha256"], provenance="Fresh sequential measurements.",
              files=files))


if __name__ == "__main__":
    main()
