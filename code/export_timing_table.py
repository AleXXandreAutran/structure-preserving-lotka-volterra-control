import argparse
import json
from pathlib import Path
import re
from statistics import median

from figure_timing import METHODS, PROBLEMS, read_runs


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"I": "I", "P0": r"$P_0$", "P1": r"$P_1$"}


def load_campaign(directory):
    # This also validates the histories, their checksums and the independent residuals.
    read_runs(directory)
    folders = [directory] + [directory / f"repeat_{n}" for n in range(2, 6)]
    metadata = json.loads((directory / "metadata.json").read_text())
    reports = {(method, problem): [] for method in METHODS for problem in PROBLEMS}
    for folder in folders:
        current = json.loads((folder / "metadata.json").read_text())
        for field in ("machine", "platform", "thread_environment", "single_thread_limits",
                      "jit_warmup_excluded"):
            if metadata.get(field) != current.get(field):
                raise ValueError(f"{field} changed between repetitions")
        summary = json.loads((folder / "summary.json").read_text())
        for (method, problem), runs in reports.items():
            tag = problem + "_" + method.replace("-", "_")
            report = json.loads((folder / f"{tag}.json").read_text())
            if summary[tag] != report:
                raise ValueError(f"Summary and run report differ in {folder.name}/{tag}")
            runs.append(report)
    return metadata, reports


def tex_text(value):
    replacements = {"\\": r"\textbackslash{}", "_": r"\_", "#": r"\#", "%": r"\%",
                    "&": r"\&", "{": r"\{", "}": r"\}", "$": r"\$",
                    "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(replacements.get(c, c) for c in value)


def platform_text(metadata):
    system = metadata["platform"]
    if system.startswith("macOS-"):
        system = "macOS " + system.split("-")[1]
    elif system.startswith("Linux-"):
        system = "Linux " + system.split("-")[1]
    elif system.startswith("Windows-"):
        system = "Windows " + system.split("-")[1]
    return (tex_text(metadata["machine"].upper()) + " " + tex_text(system)
            + ", Python~" + tex_text(metadata["python"])
            + ", NumPy~" + tex_text(metadata["numpy"])
            + ", SciPy~" + tex_text(metadata["scipy"])
            + " and Numba~" + tex_text(metadata["numba"]))


def summarize(reports):
    medians = {}
    rows = []
    has_failed = has_mixed = False
    for method in METHODS:
        cells = [method]
        for problem in PROBLEMS:
            records = reports[method, problem]
            times = [run["timed_seconds"] for run in records]
            accepted = sum(run["accepted"] for run in records)
            center = median(times)
            cell = f"{center:.4g} [{min(times):.4g}, {max(times):.4g}]"
            if accepted == len(records):
                medians[problem, method] = center
            elif accepted == 0:
                has_failed = True
                cell += r"$^{\dagger}$"
            else:
                has_mixed = True
                cell += rf"$^{{{accepted}/{len(records)}}}$"
            cells.append(cell)
        rows.append(" & ".join(cells) + r" \\")
    caption = "Total runtimes in seconds over five repetitions, shown as median [minimum, maximum]."
    if has_failed:
        caption += " A dagger marks a method that failed the residual test in all five repetitions."
    if has_mixed:
        caption += " A superscript fraction gives the number of accepted runs out of five."
    winners = {}
    missing = []
    for case in PROBLEMS:
        eligible = {method: value for (problem, method), value in medians.items() if problem == case}
        if not eligible:
            missing.append(LABELS[case])
            continue
        best = min(eligible.values())
        names = tuple(name for name, value in eligible.items() if value == best)
        winners.setdefault(names, []).append(LABELS[case])
    statements = []
    for names, cases in winners.items():
        subjects = " and ".join(names)
        verb = " has" if len(names) == 1 else " tie for"
        cases_text = cases[0] if len(cases) == 1 else ", ".join(cases[:-1]) + " and " + cases[-1]
        statements.append(subjects + verb + " the shortest median time for " + cases_text)
    if statements:
        finding = "Among methods accepted in all five repetitions, " + ", and ".join(statements) + "."
    else:
        finding = ""
    if missing:
        finding += " No method passed all five repetitions for " + " and ".join(missing) + "."
    return "\n".join(rows) + "\n", caption, finding


def render(paper, directory):
    metadata, reports = load_campaign(directory)
    rows, caption, finding = summarize(reports)
    if not metadata["jit_warmup_excluded"] or not metadata["single_thread_limits"]:
        raise ValueError("The reference protocol requires JIT warmup and single-thread timing.")
    settings = metadata["settings"]
    grid = rf"$M={metadata['M']}$, $N={metadata['N']}$"
    initial = metadata["initial_control"]
    threshold = f"{metadata['acceptance_tolerance']:.0e}".split("e")
    tol_tex = rf"$10^{{{int(threshold[1])}}}$" if threshold[0] == "1" else str(metadata["acceptance_tolerance"])
    intro = (
        rf"Figure~\ref{{fig:algorithm-timing}} shows the stationarity residual against elapsed time on the grid {grid}. "
        rf"Each solver starts from $u\equiv {initial}$ and runs five times per problem. "
        "All 60 calls run sequentially with one thread for the numerical libraries. A preliminary evaluation at the "
        "initial control warms up the compiled state and adjoint routines and gives the residual plotted at time zero. "
        "A monotonic clock measures the solver call, including final diagnostics. After stopping the clock, we recompute "
        "the residual from the returned control with a separate problem instance. Each curve shows the run with the median total time."
        "\n\n"
        rf"Table~\ref{{tab:algorithm-timing}} reports total solver times. The final acceptance threshold is {tol_tex}. "
        rf"FBS and Anderson-FBS use relaxation factors {settings['FBS']['theta']:g} and {settings['Anderson-FBS']['theta']:g}. "
        rf"The runs used {platform_text(metadata)}. "
        rf"The accompanying driver \texttt{{code/benchmark\_timing.py}} records the settings and residual histories for each repetition. "
        + finding + "\n"
    )
    section_pattern = r"(\\label\{app:algorithm-timing-details\}\s*\n)(.*?)(?=\\subsection\{)"
    matches = list(re.finditer(section_pattern, paper, flags=re.DOTALL))
    if len(matches) != 1:
        raise ValueError("Expected one timing subsection immediately before the next subsection.")
    section = matches[0]
    old = section.group(2)
    fig_start = old.index(r"\begin{figure}")
    updated = intro + old[fig_start:]
    figure_caption = (rf"Stationarity residual $\|R(u_k)\|_\infty$ against elapsed time for {grid} and initial control $u\equiv {initial}$. "
                      "Each curve shows the run with median total runtime among five sequential repetitions. "
                      rf"Horizontal scales differ between panels. The dashed line marks the {tol_tex} acceptance threshold. "
                      "Crosses mark final controls that fail this test.")
    for label, replacement in (("fig:algorithm-timing", figure_caption), ("tab:algorithm-timing", caption)):
        pattern = r"\\caption\{[^\n]*?\}\\label\{" + re.escape(label) + r"\}"
        updated, count = re.subn(pattern, lambda _: r"\caption{" + replacement + r"}\label{" + label + "}", updated)
        if count != 1:
            raise ValueError(f"Could not identify caption for {label}")
    row_start = updated.index("\n", updated.index(r"\midrule", updated.index(r"\label{tab:algorithm-timing}"))) + 1
    row_end = updated.index(r"\bottomrule", row_start)
    updated = updated[:row_start] + rows + updated[row_end:]
    return paper[:section.start(2)] + updated + paper[section.end(2):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "results/timing_rerun")
    parser.add_argument("--check", action="store_true", help="Check agreement without writing.")
    args = parser.parse_args()
    try:
        old = args.paper.read_text(encoding="utf-8")
        new = render(old, args.data)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    if old != new:
        if args.check:
            parser.exit(1, "The timing section differs from the measured data.\n")
        args.paper.write_text(new, encoding="utf-8")
    print("The timing table and protocol match all five repetitions.")


if __name__ == "__main__":
    main()
