#!/usr/bin/env python3
"""Generate tables and vector figures for texs/final-report.tex."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json
from math import fsum, isclose, isfinite, prod
from pathlib import Path
import re
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_results import METRICS, tex_number
from build_mpi_report import file_stem, read_layers
from plot_results import PALETTE
from run_mpi_alpha import LAYOUTS
from run_mpi_cuda import compare_metrics
from run_mpi_openmp_alpha import N_VALUES, PROCESS_GRIDS, REPEATS, STEPS, THREADS


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "texs" / "final-report-data"
ALPHA = ROOT / "alpha"
POLUS = ROOT / "polus"
CUDA = ROOT / "metrics" / "polus-mpi-cuda"
MPI_COUNTS = (1, 4, 8, 16, 32)
STANDARD_SIZES = (128, 256, 512)
CUDA_SIZES = (*STANDARD_SIZES, 864, 1088)
GEOMETRIES = (0, 1)
GEOMETRY_LABELS = ("$L=1$", r"$L=\pi$")
GPU_COLORS = PALETTE[:2]

CUDA_FILENAME = re.compile(
    r"polus-mpi_cuda-n(\d+)-p([12])-t1-g\2-k(10|20)-pi([01])-job(\d+)\.json"
)
GPU_COMPUTE_FIELDS = (
    "update_kernel", "error_kernel", "halo_pack_kernel", "halo_unpack_and_local_copy_kernels",
    "halo_device_to_host", "halo_host_to_device", "mpi_halo",
)
GPU_RUN_FIELDS = (
    "initialization_max", "initial_factor_host_to_device_max", "cuda_cleanup_max",
    "mpi_finalize_rank0", "write_metrics_rank0",
)
GPU_OTHER_FIELDS = ("error_device_to_host", "error_host_reduction", "mpi_metrics", "barrier", "layer_wall")


@dataclass(frozen=True)
class AlphaMeasurement:
    time: float
    error: float
    runs: list


@dataclass(frozen=True)
class CudaMeasurement:
    n: int
    gpus: int
    steps: int
    geometry: int
    job: int
    rows: list
    real: float

    @property
    def time(self):
        return fsum(row["time"] for row in self.rows)

    @property
    def error(self):
        return max(row["max_error"] for row in self.rows)

    @property
    def summary(self):
        return self.rows[-1]["run_timings"]

    def phase(self, field):
        return fsum(row["timings"][field] for row in self.rows)


def steps_file(path, steps):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if [row["step"] for row in rows] != list(range(steps + 1)):
        raise ValueError(f"{path}: unexpected steps")
    for row in rows:
        for field in ("time", *METRICS):
            if not isinstance(row[field], (int, float)) or not isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"{path}: invalid {field} at step {row['step']}")
    return rows


def alpha_run(stem):
    runs = [read_layers(ALPHA / f"{stem}-run{r}.json") for r in range(1, REPEATS + 1)]
    return AlphaMeasurement(
        median(fsum(row["time"] for row in run) for run in runs),
        max(row["max_error"] for run in runs for row in run),
        runs,
    )


def load_alpha():
    seq, mpi, hybrid = {}, {}, {}
    same = 0
    layouts = {layout[1]: layout for layout in LAYOUTS if layout[0] == 1}
    for d, n in product(GEOMETRIES, N_VALUES):
        seq[d, n] = alpha_run(file_stem(d, n, None))
        for p in MPI_COUNTS:
            mpi[d, n, p] = alpha_run(file_stem(d, n, layouts[p]))
        for px, py, pz in PROCESS_GRIDS:
            p = prod((px, py, pz))
            config = f"nodes1-ppn{p}-p{p}-px{px}-py{py}-pz{pz}-t{THREADS}"
            stem = f"alpha-{n}-{config}-mpi_openmp-smt0-dims_pi{d}"
            hybrid[d, n, p] = alpha_run(stem)
            reference = seq[d, n].runs[0]
            for run in hybrid[d, n, p].runs:
                for measured, expected in zip(run, reference):
                    for field in METRICS:
                        if measured[field] != expected[field]:
                            raise ValueError(f"{stem}: {field} at step {measured['step']} differs from sequential")
                        same += 1
    print(f"Alpha: {len(hybrid) * REPEATS} hybrid runs, {same} matching error values")
    return seq, mpi, hybrid


def load_cuda():
    runs = []
    for path in CUDA.glob("polus-mpi_cuda-*.json"):
        n, gpus, steps, geometry, job = map(int, CUDA_FILENAME.fullmatch(path.name).groups())
        rows = steps_file(path, steps)
        for row in rows:
            for field in (*GPU_COMPUTE_FIELDS, *GPU_OTHER_FIELDS):
                value = row["timings"][field]
                if not isfinite(value) or value < 0:
                    raise ValueError(f"{path}: invalid timing {field} at step {row['step']}")
        for field in (*GPU_RUN_FIELDS, "wall_rank0", "gpu_memory_fraction_max", "allocated_gpu_bytes_max"):
            value = rows[-1]["run_timings"][field]
            if not isfinite(value) or value < 0:
                raise ValueError(f"{path}: invalid run timing {field}")
        values = dict(line.split() for line in path.with_suffix(".time.txt").read_text().splitlines() if line)
        runs.append(CudaMeasurement(n, gpus, steps, geometry, job, rows, float(values["real"])))

    grouped = defaultdict(list)
    for run in sorted(runs, key=lambda run: (run.steps, run.n, run.geometry, run.gpus, run.job)):
        grouped[run.steps, run.n, run.geometry, run.gpus].append(run)
    expected = {(steps, n, d, g) for steps, n, d, g in product((10, 20), CUDA_SIZES, GEOMETRIES, (1, 2))
                if n != 1088 or g == 2}
    if set(grouped) != expected:
        raise ValueError(f"CUDA cases missing: {sorted(expected - grouped.keys())}; "
                         f"unexpected: {sorted(grouped.keys() - expected)}")

    largest_difference = 0.0
    for (steps, n, d, g), samples in grouped.items():
        reference = grouped[steps, n, d, 1][0] if n != 1088 else samples[0]
        for run in samples:
            for left, right in zip(reference.rows, run.rows):
                for field in METRICS:
                    largest_difference = max(largest_difference, abs(left[field] - right[field]))
                    if not isclose(left[field], right[field], rel_tol=6e-6, abs_tol=1e-12):
                        raise ValueError(f"CUDA job {run.job}: {field} differs at step {right['step']}")

    smoke_ref = CUDA / "smoke" / "polus-mpi_cuda-n32-p1-t1-g1-k3-pi0-job1653044.ref.json"
    smoke_gpu = smoke_ref.with_name(smoke_ref.name.replace(".ref.json", ".json"))
    compare_metrics(smoke_ref, smoke_gpu, 3)
    print(f"Polus: {len(runs)} successful CUDA runs, maximum absolute difference {largest_difference:.3g}")
    return grouped, largest_difference


def historic_cpu():
    timings = {}
    for d, n in product(GEOMETRIES, STANDARD_SIZES):
        stem = f"polus-{n}-1-1-sequential-dims_pi{d}"
        runs = [steps_file(POLUS / f"{stem}-run{r}.json", STEPS) for r in range(1, REPEATS + 1)]
        timings[d, n] = median(fsum(row["time"] for row in run) for run in runs)
    return timings


def polus_openmp_tables():
    source = ROOT / "results" / "openmp" / "tables"
    for version, title in (("sequential", "Последовательная версия"), ("openmp", "OpenMP")):
        for geometry in ("unit", "pi"):
            name = f"{version}-{geometry}.tex"
            table = (source / name).read_text(encoding="utf-8")
            table = table.replace(rf"\caption{{{version},", rf"\caption{{{title} при", 1)
            (OUTPUT / f"polus-{name}").write_text(table, encoding="utf-8")


def write_rows(name, groups, bottom_rule=False):
    content = []
    for index, rows in enumerate(groups):
        if index:
            content.append(r"\addlinespace[2pt]" + "\n")
        content.extend(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    if bottom_rule:
        content.append("\\bottomrule\n")
    (OUTPUT / f"{name}.tex").write_text("".join(content), encoding="utf-8")


def alpha_tables(seq, mpi, hybrid):
    small_sizes = tuple(n for n in N_VALUES if n not in STANDARD_SIZES)
    for d in GEOMETRIES:
        mpi_groups = {}
        hybrid_groups = {}
        for n in N_VALUES:
            base = seq[d, n].time
            mpi_groups[n] = [
                (p, f"${n}^3$", f"{run.time:.6f}", f"{base / run.time:.2f}", tex_number(run.error))
                for p in MPI_COUNTS for run in (mpi[d, n, p],)
            ]
            hybrid_groups[n] = [
                (p, THREADS, f"${n}^3$", f"{run.time:.6f}", f"{base / run.time:.2f}", tex_number(run.error))
                for p in map(prod, PROCESS_GRIDS) for run in (hybrid[d, n, p],)
            ]
        for suffix, sizes in (("", STANDARD_SIZES), ("-small", small_sizes)):
            write_rows(f"mpi{suffix}-{d}", [mpi_groups[n] for n in sizes], bottom_rule=True)
            write_rows(f"hybrid{suffix}-{d}", [hybrid_groups[n] for n in sizes], bottom_rule=True)

    write_rows("alpha-equal-cores", [[
        (n, *(f"{mpi[d, n, p * THREADS].time / hybrid[d, n, p].time:.2f}"
              for d in GEOMETRIES for p in map(prod, PROCESS_GRIDS)))
        for n in N_VALUES
    ]], bottom_rule=True)


def cuda_tables(grouped, cpu):
    write_rows("cuda-main", [[
        (f"${n}^3$", GEOMETRY_LABELS[d], run.gpus, f"{run.time:.6f}", f"{run.real:.2f}",
         tex_number(run.error), f"{100 * run.summary['gpu_memory_fraction_max']:.1f}")
        for d in GEOMETRIES for g in (1, 2) for run in grouped.get((20, n, d, g), ())
    ] for n in CUDA_SIZES], bottom_rule=True)
    write_rows("cuda-historic-cpu", [[
        (n, GEOMETRY_LABELS[d], f"{cpu[d, n]:.6f}",
         *(f"{cpu[d, n] / grouped[20, n, d, g][0].time:.1f}" for g in (1, 2)))
        for d in GEOMETRIES
    ] for n in STANDARD_SIZES], bottom_rule=True)

    samples = [run for runs in grouped.values() for run in runs]
    write_rows("cuda-all-times", [[
        (index, run.n, GEOMETRY_LABELS[run.geometry], run.steps, run.gpus, f"{run.time:.6f}",
         f"{run.summary['wall_rank0']:.4f}", f"{run.real:.2f}", tex_number(run.error))
        for index, run in enumerate(samples, start=1) if run.steps == steps
    ] for steps in (10, 20)])
    for name, fields, field_time in (
        ("cuda-computation", GPU_COMPUTE_FIELDS, lambda run, field: run.phase(field)),
        ("cuda-other", GPU_OTHER_FIELDS, lambda run, field: run.phase(field)),
        ("cuda-run", GPU_RUN_FIELDS, lambda run, field: run.summary[field]),
    ):
        write_rows(name, [[
            (index, *(f"{1000 * field_time(run, field):.3f}" for field in fields))
            for index, run in enumerate(samples, start=1) if run.steps == steps
        ] for steps in (10, 20)])


def style_axis(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def save_figure(fig, name, handles, labels):
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.915))
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def alpha_figure(seq, mpi, hybrid):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    cores = [prod(grid) * THREADS for grid in PROCESS_GRIDS]
    for d, row in enumerate(axes):
        for n, color in zip(N_VALUES, PALETTE):
            times = [hybrid[d, n, c // THREADS].time for c in cores]
            speed = [seq[d, n].time / time for time in times]
            values = (
                speed,
                [100 * value / c for c, value in zip(cores, speed)],
                [mpi[d, n, c].time / time for c, time in zip(cores, times)],
            )
            for ax, series in zip(row, values):
                ax.plot(range(len(cores)), series, color=color, marker="o", label=f"$N={n}$")
        for ax, ylabel in zip(row, ("Ускорение $S$", "Эффективность $E$, %", r"$T_{\rm MPI}/T_{\rm hybrid}$")):
            style_axis(ax, "Физические ядра" if d == 1 else "", ylabel)
            ax.set_title(GEOMETRY_LABELS[d], loc="left")
            ax.set_xticks(range(len(cores)), cores)
        row[2].axhline(1, color="#94a3b8", linestyle="--", linewidth=0.8)
    save_figure(fig, "alpha-hybrid", *axes[0, 0].get_legend_handles_labels())


def cuda_figure(grouped):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    for d, row in enumerate(axes):
        for gpu, color, marker in zip((1, 2), GPU_COLORS, ("o", "s")):
            values = [grouped[20, n, d, gpu][0].time for n in CUDA_SIZES if (20, n, d, gpu) in grouped]
            row[0].plot(range(len(values)), values, color=color, marker=marker, label=f"{gpu} GPU")
        gain = [grouped[20, n, d, 1][0].time / grouped[20, n, d, 2][0].time for n in CUDA_SIZES[:-1]]
        row[1].plot(range(len(gain)), gain, color=GPU_COLORS[0], marker="o")
        row[2].plot(range(len(gain)), [50 * value for value in gain], color=GPU_COLORS[0], marker="o")
        row[0].set_yscale("log")
        row[1].axhline(1, color="#94a3b8", linestyle="--", linewidth=0.8)
        row[2].axhline(100, color="#94a3b8", linestyle="--", linewidth=0.8)
        for index, (ax, ylabel) in enumerate(zip(row, ("Время $T$, с", "Ускорение $S_{1/2}$", "Эффективность, %"))):
            style_axis(ax, "$N$" if d == 1 else "", ylabel)
            ax.set_title(GEOMETRY_LABELS[d], loc="left")
            sizes = CUDA_SIZES if index == 0 else CUDA_SIZES[:-1]
            ax.set_xticks(range(len(sizes)), sizes)
    save_figure(fig, "cuda-scaling", *axes[0, 0].get_legend_handles_labels())


def historic_figure(grouped, cpu):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
    for d, ax in enumerate(axes):
        for gpu, color, marker in zip((1, 2), GPU_COLORS, ("o", "s")):
            ratios = [cpu[d, n] / grouped[20, n, d, gpu][0].time for n in STANDARD_SIZES]
            ax.plot(range(len(ratios)), ratios, color=color, marker=marker, label=f"{gpu} GPU")
        ax.set_title(GEOMETRY_LABELS[d], loc="left")
        ax.set_xticks(range(len(STANDARD_SIZES)), STANDARD_SIZES)
        style_axis(ax, "$N$", r"$T_{\rm seq}/T_{\rm GPU}$")
    save_figure(fig, "cuda-historic-cpu", *axes[0].get_legend_handles_labels())


def main():
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
        "axes.labelcolor": "#334155", "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "text.color": "#0f172a", "xtick.color": "#475569", "ytick.color": "#475569",
        "grid.color": "#e2e8f0", "grid.linewidth": .7, "legend.frameon": False,
        "lines.linewidth": 1.8, "lines.markersize": 4.8,
    })
    seq, mpi, hybrid = load_alpha()
    cuda, difference = load_cuda()
    cpu = historic_cpu()
    polus_openmp_tables()
    alpha_tables(seq, mpi, hybrid)
    cuda_tables(cuda, cpu)
    alpha_figure(seq, mpi, hybrid)
    cuda_figure(cuda)
    historic_figure(cuda, cpu)
    (OUTPUT / "facts.tex").write_text(
        rf"\newcommand{{\CudaErrorDifference}}{{{tex_number(difference)}}}" + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
