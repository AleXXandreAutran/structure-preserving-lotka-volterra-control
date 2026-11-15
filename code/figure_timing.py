from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("FBS", "Anderson-FBS", "SPG", "L-BFGS-B")
PROBLEMS = ("I", "P0", "P1")
THRESHOLD = 1e-6


def read_runs(directory):
    manifest_path = directory / "archive_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for relative, expected in manifest["files"].items():
            path = directory / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Archived file has changed: {relative}")

    folders = [directory] + [directory / f"repeat_{n}" for n in range(2, 6)]
    reference = json.loads((folders[0] / "metadata.json").read_text())
    keys = ("M", "N", "parameters", "initial_control", "acceptance_tolerance",
            "lotka_sha256", "settings", "python", "numpy", "scipy", "numba")
    for folder in folders:
        metadata = json.loads((folder / "metadata.json").read_text())
        if any(metadata[key] != reference[key] for key in keys):
            raise ValueError(f"Inconsistent experiment metadata: {folder}")
    if reference["acceptance_tolerance"] != THRESHOLD:
        raise ValueError("Expected the article's acceptance threshold of 1e-6.")

    selected = {}
    for problem in PROBLEMS:
        for method in METHODS:
            tag = problem + "_" + method.replace("-", "_")
            runs = []
            for folder in folders:
                report = json.loads((folder / f"{tag}.json").read_text())
                with (folder / f"{tag}.csv").open(newline="") as handle:
                    samples = [(float(row["elapsed_seconds"]),
                                float(row["stationarity_residual"]))
                               for row in csv.DictReader(handle)]
                total = float(report["timed_seconds"])
                residual = float(report["verified_residual"])
                if not math.isfinite(total) or total < 0:
                    raise ValueError(f"Invalid total runtime: {folder.name}/{tag}")
                if not samples or len(samples) != report["samples"] or samples[0][0] != 0:
                    raise ValueError(f"Incomplete history: {folder.name}/{tag}")
                if any(not math.isfinite(t) or not math.isfinite(r) or t < 0 or r <= 0
                       for t, r in samples):
                    raise ValueError(f"Invalid logarithmic plot data: {folder.name}/{tag}")
                if any(a[0] > b[0] for a, b in zip(samples, samples[1:])):
                    raise ValueError(f"Nonmonotone timestamps: {folder.name}/{tag}")
                if total < samples[-1][0] or not math.isclose(
                        residual, samples[-1][1], rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"Final residual mismatch: {folder.name}/{tag}")
                if bool(report["accepted"]) != (residual <= THRESHOLD):
                    raise ValueError(f"Acceptance mismatch: {folder.name}/{tag}")
                first = next((t for t, r in samples if r <= THRESHOLD), None)
                if first != report["first_accepted_seconds"]:
                    raise ValueError(f"Threshold crossing mismatch: {folder.name}/{tag}")
                runs.append((total, samples, bool(report["accepted"])))
            median = statistics.median(run[0] for run in runs)
            selected[problem, method] = min(runs, key=lambda run: abs(run[0] - median))
    return selected


def thin(samples):
    keep = {0, len(samples) - 1}
    bins = min(550, len(samples))
    for k in range(bins):
        indices = range(k * len(samples) // bins, (k + 1) * len(samples) // bins)
        keep.update((indices[0], indices[-1],
                     min(indices, key=lambda i: samples[i][1]),
                     max(indices, key=lambda i: samples[i][1])))
    for i in range(1, len(samples)):
        if (samples[i - 1][1] > THRESHOLD) != (samples[i][1] > THRESHOLD):
            keep.update((i - 1, i))
    return [samples[i] for i in sorted(keep)]


def draw(selected, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, MaxNLocator, NullLocator

    colors = ("#244e7d", "#b47a23", "#008c86", "#c3493f")
    styles = ((0, (4, 3)), (0, (1, 1.5)), "-", (0, (4, 2, 1, 2)))
    titles = ("I (IMEX)", r"$P_0$ (old state)", r"$P_1$ (new state)")
    settings = {"font.family": "serif", "font.serif": ["cmr10"],
                "mathtext.fontset": "cm", "font.size": 11,
                "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                "pdf.fonttype": 42, "text.usetex": False}
    with plt.rc_context(settings):
        figure, axes = plt.subplots(1, 3, figsize=(12, 5.4), sharey=True)
        figure.subplots_adjust(left=0.075, right=0.99, bottom=0.21,
                               top=0.82, wspace=0.14)
        handles = []
        for index, (axis, problem, title) in enumerate(zip(axes, PROBLEMS, titles)):
            for method, color, style in zip(METHODS, colors, styles):
                _, samples, accepted = selected[problem, method]
                times, residuals = zip(*thin(samples))
                line, = axis.plot(times, residuals, color=color, linestyle=style,
                                  linewidth=1.05, label=method)
                if index == 0:
                    handles.append(line)
                axis.plot(*samples[-1], marker="o" if accepted else "x",
                          color=color, markersize=4.5, linestyle="none")
            maximum = max(selected[problem, method][1][-1][0] for method in METHODS)
            axis.set_xlim(0, 1.08 * maximum)
            axis.set_yscale("log")
            axis.set_ylim(1e-8, 3)
            axis.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
            axis.yaxis.set_major_formatter(LogFormatterMathtext())
            axis.yaxis.set_minor_locator(NullLocator())
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
            axis.tick_params(which="major", direction="in", top=True, right=True,
                             color="0.5", labelsize=10)
            axis.grid(which="major", color="0.9", linewidth=0.6)
            axis.axhline(THRESHOLD, color="0.5", linestyle=(0, (5, 4)), linewidth=0.8)
            for spine in axis.spines.values():
                spine.set_color("0.5")
                spine.set_linewidth(0.8)
            axis.set_title(title, pad=13, fontsize=12)
            axis.set_xlabel("Elapsed time (s)", labelpad=8)
        axes[0].set_ylabel(r"$\|R(u_k)\|_\infty$", labelpad=7)
        figure.legend(handles, METHODS, loc="upper center", bbox_to_anchor=(0.53, 0.99),
                      ncol=4, frameon=False, columnspacing=3.6, handlelength=2.3)
        figure.text(0.53, 0.045,
                    r"Dashed horizontal line: $10^{-6}$ acceptance threshold."
                    r"    $\times$: iteration limit reached.",
                    ha="center", color="0.25", fontsize=10)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.08,
                       metadata={"Title": "Stationarity residual against elapsed time"})
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/timing",
                        help="Folder containing the five archived repetitions.")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/algorithm_timing.pdf",
                        help="Output PDF path.")
    args = parser.parse_args()
    if not (args.data / "metadata.json").is_file():
        parser.error(f"Timing data missing in {args.data}. Copy the archived results/timing/ folder first.")
    try:
        selected = read_runs(args.data)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    draw(selected, args.output)
    print(f"Saved {args.output}. Each curve is one run with median total runtime over five repetitions.")


if __name__ == "__main__":
    main()
