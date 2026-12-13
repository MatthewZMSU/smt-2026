#!/usr/bin/env python3
"""Build the OpenMP and MPI tables and figures for the Alpha report."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import median

from analyze_results import METRICS, percentile, reject_constant, tex_number, unique_object
from plot_results import PALETTE
from run_mpi_alpha import DIMS_PI_VALUES, LAYOUTS, N_VALUES, REPEATS, STEPS, TAU


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "texs" / "mpi-alpha-data"
GEOMETRIES = tuple(int(value) for value in DIMS_PI_VALUES)
SIZES = N_VALUES
ONE_NODE = tuple(layout for layout in LAYOUTS if layout[0] == 1)
MULTIPLE_NODES = tuple(layout for layout in LAYOUTS if layout[0] > 1)
COMPARABLE = (ONE_NODE[-1], MULTIPLE_NODES[0])
# The two saved OpenMP series use different physical-core layouts.
OPENMP_THREADS = (range(1, 49), range(1, 41))


@dataclass(frozen=True)
class OpenMP:
    smt: int
    threads: int

    @property
    def cores(self):
        return (self.threads + 1) // 2 if self.smt else self.threads


OPENMP_LAYOUTS = tuple(OpenMP(smt, threads) for smt, counts in enumerate(OPENMP_THREADS)
                       for threads in counts)


@dataclass
class Measurements:
    layers: list
    times: list

    @property
    def time(self):
        return median(self.times)

    @property
    def error(self):
        return max(layer["max_error"] for run in self.layers for layer in run)


def file_stem(dims, n, layout):
    if layout is None:
        config = "1-1-sequential"
    elif isinstance(layout, OpenMP):
        return f"alpha-{n}-{layout.cores}-{layout.threads}-openmp-smt{layout.smt}-dims_pi{dims}"
    else:
        nodes, ppn, px, py, pz = layout
        config = f"nodes{nodes}-ppn{ppn}-p{nodes * ppn}-px{px}-py{py}-pz{pz}-mpi"
    return f"alpha-{n}-{config}-smt0-dims_pi{dims}"


def read_layers(path):
    layers = json.loads(path.read_text(encoding="utf-8"),
                        object_pairs_hook=unique_object, parse_constant=reject_constant)
    if not isinstance(layers, list) or len(layers) != STEPS + 1:
        raise ValueError(f"{path}: expected {STEPS + 1} layers")
    for step, layer in enumerate(layers):
        if not isinstance(layer, dict) or type(layer.get("step")) is not int or layer["step"] != step:
            raise ValueError(f"{path}: invalid layer {step}")
        for key in ("time", *METRICS):
            value = layer.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{path}: invalid {key} at layer {step}")
    return layers


def load_measurements(directory):
    expected = {}
    for dims, n, layout in product(GEOMETRIES, SIZES, (None, *LAYOUTS, *OPENMP_LAYOUTS)):
        stem = file_stem(dims, n, layout)
        expected[dims, n, layout] = [f"{stem}-run{r}.json" for r in range(1, REPEATS + 1)]
    filenames = {name for names in expected.values() for name in names}
    present = {path.name for version in ("mpi", "openmp", "sequential")
               for path in directory.glob(f"alpha-*-{version}-*.json")}
    if filenames != present:
        raise ValueError(f"Missing files: {sorted(filenames - present)}\n"
                         f"Unexpected files: {sorted(present - filenames)}")

    results = {}
    comparisons = {"MPI": 0, "OpenMP": 0}
    for key, names in expected.items():
        dims, n, layout = key
        layers = [read_layers(directory / name) for name in names]
        times = [math.fsum(layer["time"] for layer in run) for run in layers]
        if not all(math.isfinite(time) and time > 0 for time in times):
            raise ValueError(f"Invalid total time: {names}")
        results[key] = Measurements(layers, times)
        if layout is None:
            continue
        baseline = results[dims, n, None]
        version = "OpenMP" if isinstance(layout, OpenMP) else "MPI"
        for name, run in zip(names, layers):
            for step, layer in enumerate(run):
                for metric in METRICS:
                    reference = median(repeat[step][metric] for repeat in baseline.layers)
                    if layer[metric] != reference:
                        raise ValueError(f"{name}: {metric} differs at layer {step}")
                    comparisons[version] += 1

    print(f"{len(present)} runs, {comparisons['OpenMP']} matching OpenMP error values, "
          f"{comparisons['MPI']} matching MPI error values")
    return results


def table_body(path, rows):
    body = "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    path.write_text(body + "\\bottomrule\n", encoding="utf-8")


def write_tables(results, output):
    def elapsed(dims, n, layout=None):
        return results[dims, n, layout].time

    def geometry(dims):
        return r"$\pi$" if dims else "$1$"

    def error(dims, n):
        return tex_number(results[dims, n, None].error)

    table_body(output / "baseline.tex", (
        (n, f"{elapsed(0, n):.6f}", error(0, n), f"{elapsed(1, n):.6f}", error(1, n))
        for n in SIZES
    ))
    table_body(output / "layouts.tex", (
        (nodes, ppn, nodes * ppn, rf"${px}\times{py}\times{pz}$")
        for nodes, ppn, px, py, pz in LAYOUTS
    ))
    best = []
    for dims, n in product(GEOMETRIES, SIZES):
        layout = min(LAYOUTS, key=lambda choice: elapsed(dims, n, choice))
        nodes, ppn, *_ = layout
        p = nodes * ppn
        time = elapsed(dims, n, layout)
        speedup = elapsed(dims, n) / time
        best.append((geometry(dims), n, nodes, p, f"{time:.6f}",
                     f"{speedup:.2f}", f"{100 * speedup / p:.1f}"))
    table_body(output / "best.tex", best)

    best_openmp = []
    for dims, n in product(GEOMETRIES, SIZES):
        row = [geometry(dims), n]
        for smt, counts in enumerate(OPENMP_THREADS):
            threads = min(counts, key=lambda t: elapsed(dims, n, OpenMP(smt, t)))
            time = elapsed(dims, n, OpenMP(smt, threads))
            speedup = elapsed(dims, n) / time
            row.extend((threads, f"{time:.6f}", f"{speedup:.2f}", f"{100 * speedup / threads:.1f}"))
        best_openmp.append(row)
    table_body(output / "openmp-best.tex", best_openmp)

    for dims in GEOMETRIES:
        rows = []
        for layout in LAYOUTS:
            nodes, ppn, *_ = layout
            cells = []
            for n in SIZES:
                time = elapsed(dims, n, layout)
                speedup = elapsed(dims, n) / time
                cells.append(f"{time:.6f} / {speedup:.2f}")
            rows.append((nodes, nodes * ppn, *cells))
        table_body(output / f"results-{dims}.tex", rows)

        for smt, counts in enumerate(OPENMP_THREADS):
            rows = []
            for threads in (1, 2, 4, 8, 16, 20, 32, 40, 48):
                if threads not in counts:
                    continue
                layout = OpenMP(smt, threads)
                cells = [f"{elapsed(dims, n, layout):.6f} / "
                         f"{elapsed(dims, n) / elapsed(dims, n, layout):.2f}" for n in SIZES]
                rows.append((layout.cores, threads, *cells))
            table_body(output / f"openmp-results-{dims}-{smt}.tex", rows)


def write_figures(results, output):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results" / "mpi" / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
        "axes.labelcolor": "#334155", "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "text.color": "#0f172a", "xtick.color": "#475569", "ytick.color": "#475569",
        "grid.color": "#e2e8f0", "grid.linewidth": .7, "legend.frameon": False,
        "lines.linewidth": 1.8, "lines.markersize": 4.8,
    })
    colors = dict(zip(SIZES, PALETTE))
    markers = dict(zip(SIZES, ("o", "s", "^", "D", "P")))

    def panels(height=3.55):
        fig, axes = plt.subplots(1, len(GEOMETRIES), figsize=(10.2, height), layout="constrained")
        for dims, ax in zip(GEOMETRIES, axes):
            ax.set_title(r"$L=pi$" if dims else "$L=1$")
            ax.grid(axis="y", which="major")
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=5)
        return fig, axes

    def save(fig, name, handles=()):
        if handles:
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
        fig.savefig(output / f"{name}.pdf")
        plt.close(fig)

    def positions(ax, start=0):
        ax.set_xticks(range(start, len(LAYOUTS)), [
            f"{nodes * ppn}\n({nodes})" if nodes * ppn == 48 else f"{nodes * ppn}"
            for nodes, ppn, *_ in LAYOUTS[start:]
        ], fontsize=9)
        ax.set_xlabel("Число процессов (для 48 указано число узлов)")
        ax.axvline(len(ONE_NODE) - .5, color="#94a3b8", lw=.9, ls=":")

    n_handles = [Line2D([], [], label=f"$N={n}$", color=colors[n], marker=markers[n])
                 for n in SIZES]
    smt_handles = [Line2D([], [], label=f"SMT{smt}", color="#334155", ls=style)
                   for smt, style in enumerate(("-", "--"))]

    for kind, ylabel in (("time", "Время, с"), ("speedup", "Ускорение")):
        fig, axes = panels(3.75)
        for dims, ax in zip(GEOMETRIES, axes):
            ax.set_xlabel("Число потоков OpenMP")
            ax.set_ylabel(ylabel)
            ax.set_xticks([1, 8, 16, 24, 32, 40, 48])
            ax.set_yscale("log")
            if kind == "speedup":
                ax.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
            for n in SIZES:
                reference = results[dims, n, None].time
                for smt, counts in enumerate(OPENMP_THREADS):
                    series = [results[dims, n, OpenMP(smt, threads)] for threads in counts]
                    y = [sample.time if kind == "time" else reference / sample.time
                         for sample in series]
                    if kind == "time" and smt == 0:
                        ax.fill_between(counts, [percentile(sample.times, .25) for sample in series],
                                        [percentile(sample.times, .75) for sample in series],
                                        color=colors[n], alpha=.13, linewidth=0)
                    ax.plot(counts, y, color=colors[n], ls="--" if smt else "-",
                            marker=markers[n], markevery=6, ms=3.8)
        save(fig, f"openmp-{kind}", [*n_handles, *smt_handles])

    fig, axes = panels(3.35)
    for dims, ax in zip(GEOMETRIES, axes):
        cores = range(1, OPENMP_THREADS[1].stop // 2 + 1)
        ax.set_xlabel("Число физических ядер")
        ax.set_ylabel("Время SMT1 / время SMT0")
        ax.axhline(1, color="#64748b", lw=1, ls="--")
        ax.set_xticks([1, 4, 8, 12, 16, 20])
        for n in SIZES:
            ratios = [results[dims, n, OpenMP(1, 2*c)].time / results[dims, n, OpenMP(0, c)].time
                      for c in cores]
            ax.plot(cores, ratios, color=colors[n], marker=markers[n], markevery=3, ms=4)
    save(fig, "openmp-smt", n_handles)

    fig, axes = panels(3.35)
    counts = [layout[1] for layout in ONE_NODE]
    for dims, ax in zip(GEOMETRIES, axes):
        ax.set_xlabel("Число физических ядер")
        ax.set_ylabel("Время MPI / время OpenMP")
        ax.set_xticks(range(len(counts)), counts)
        ax.axhline(1, color="#64748b", lw=1, ls="--")
        for n in SIZES:
            ratios = [results[dims, n, layout].time / results[dims, n, OpenMP(0, p)].time
                      for layout, p in zip(ONE_NODE, counts)]
            ax.plot(range(len(counts)), ratios, color=colors[n], marker=markers[n])
    save(fig, "openmp-mpi", n_handles)

    for kind, ylabel in (("time", "Время, с"), ("speedup", "Ускорение"),
                         ("efficiency", "Эффективность, %")):
        fig, axes = panels(3.75)
        for dims, ax in zip(GEOMETRIES, axes):
            positions(ax)
            ax.set_ylabel(ylabel)
            if kind != "efficiency":
                ax.set_yscale("log")
            if kind == "speedup":
                ax.yaxis.set_major_locator(FixedLocator([.3, 1, 3, 10, 30, 100, 240]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.plot(range(len(LAYOUTS)), [nodes * ppn for nodes, ppn, *_ in LAYOUTS],
                        color="#64748b", ls="--", lw=1)
            if kind == "efficiency":
                ax.set_ylim(0, 105)
                ax.set_yticks(range(0, 101, 20))
            for n in SIZES:
                reference = results[dims, n, None].time
                for layouts, offset, linestyle in ((ONE_NODE, 0, "-"),
                                                   (MULTIPLE_NODES, len(ONE_NODE), "--")):
                    x = list(range(offset, offset + len(layouts)))
                    repeats = [results[dims, n, layout] for layout in layouts]
                    y = [repeat.time for repeat in repeats]
                    if kind == "time":
                        ax.fill_between(x, [percentile(item.times, .25) for item in repeats],
                                        [percentile(item.times, .75) for item in repeats],
                                        color=colors[n], alpha=.15, linewidth=0)
                    elif kind == "speedup":
                        y = [reference / time for time in y]
                    else:
                        y = [100 * reference / (time * layout[0] * layout[1])
                             for time, layout in zip(y, layouts)]
                    ax.plot(x, y, color=colors[n], marker=markers[n], ls=linestyle)
        handles = n_handles
        if kind == "speedup":
            handles = [*handles, Line2D([], [], label="$S=p$", color="#64748b", ls="--", lw=1)]
        save(fig, kind, handles)

    fig, axes = panels(3.25)
    for dims, ax in zip(GEOMETRIES, axes):
        ratio = [results[dims, n, COMPARABLE[1]].time / results[dims, n, COMPARABLE[0]].time
                 for n in SIZES]
        ax.axhline(1, color="#64748b", lw=1, ls="--")
        ax.bar(range(len(SIZES)), ratio, color=[colors[n] for n in SIZES], width=.55, alpha=.85)
        for index, value in enumerate(ratio):
            ax.annotate(f"{value:.2f}", (index, value), xytext=(0, 4),
                        textcoords="offset points", ha="center")
        ax.set_ylim(0, 4.2)
        ax.set_xticks(range(len(SIZES)), SIZES)
        ax.set_xlabel("Число интервалов по оси $N$")
        ax.set_ylabel("Время на двух узлах / время на одном")
    save(fig, "placement")

    fig, axes = panels(3.2)
    layouts = (*COMPARABLE, *MULTIPLE_NODES[1:])
    for dims, ax in zip(GEOMETRIES, axes):
        for x, layout in enumerate(layouts):
            repeat = results[dims, 256, layout]
            color = PALETTE[0] if layout[0] == 1 else PALETTE[2]
            offsets = (-.12, -.06, 0, .06, .12)
            ax.scatter([x + offset for offset in offsets], sorted(repeat.times),
                       color=color, alpha=.8, s=20)
            ax.hlines(repeat.time, x - .27, x + .27, color="#0f172a", linewidth=1.8)
        ax.set_xticks(range(len(layouts)), [f"{nodes * ppn}\n({nodes})" for nodes, ppn, *_ in layouts])
        ax.set_xlabel("Число процессов (число узлов)")
        ax.set_ylabel("Время, с")
        ax.set_ylim(.01, .185)
    save(fig, "repeats")

    fig, axes = panels(3.45)
    for dims, ax in zip(GEOMETRIES, axes):
        for n in SIZES:
            layers = results[dims, n, None].layers[0][1:]
            ax.plot([layer["step"] * TAU * 1000 for layer in layers],
                    [layer["max_error"] for layer in layers],
                    color=colors[n], marker=markers[n], markevery=3)
        ax.set_yscale("log")
        ax.set_ylim(1e-10, 4e-4)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_xlabel("Физическое время, мс")
        ax.set_ylabel(r"Максимальная ошибка $\delta_n$")
    save(fig, "error-time", n_handles)


def main():
    default_input = ROOT / "metrics" / "alpha"
    if not default_input.is_dir():
        default_input = ROOT / "alpha"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    results = load_measurements(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(results, args.output)
    write_figures(results, args.output)


if __name__ == "__main__":
    main()
