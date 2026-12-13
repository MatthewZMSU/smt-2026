#!/usr/bin/env python3
"""Графики для отчёта из сводки analyze_results.py; требуется Matplotlib."""

import argparse
import csv
import json
from importlib.metadata import version
import math
import os
from pathlib import Path
import sys

from analyze_results import DEFAULT_OUTPUT, FIGURE_NAMES, best_configurations


PALETTE = ("#2563eb", "#d97706", "#0d9488", "#7c3aed", "#e11d48", "#475569")
INTEGER_FIELDS = {"dims_pi", "n", "threads", "cores", "repeats", "steps", "nodes", "step", "metric_mismatches"}
STRING_FIELDS = {"version", "comparison_status"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        rows = []
        for raw in csv.DictReader(source):
            row = {}
            for key, value in raw.items():
                if key in STRING_FIELDS:
                    row[key] = value
                else:
                    row[key] = None if value == "" else (int(value) if key in INTEGER_FIELDS else float(value))
                    if row[key] is not None and not math.isfinite(row[key]):
                        raise ValueError(f"{path}: неконечное значение {key}")
            rows.append(row)
        return rows


def load_analysis(directory):
    report = json.loads((directory/"analysis.json").read_text(encoding="utf-8"))
    if report.get("schema_version") != 1:
        raise ValueError("неподдерживаемая версия сводки; запустите analyze_results.py заново")
    summary = read_csv(directory/"summary.csv")
    layers = read_csv(directory/"layers.csv")
    if not summary or not layers:
        raise ValueError("пустая сводка результатов")
    return summary, layers, report


class Figures:
    def __init__(self, summary, layers, report, output, formats, dpi, selected_threads):
        # Отложенный импорт: --help и разбор CSV работают без Matplotlib.
        os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUTPUT/".matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Rectangle
        from matplotlib.ticker import MaxNLocator

        self.plt, self.Line2D, self.Rectangle = plt, Line2D, Rectangle
        self.MaxNLocator = MaxNLocator
        self.matplotlib_version = matplotlib.__version__
        self.summary, self.layers, self.report = summary, layers, report
        self.output, self.formats, self.dpi = output, formats, dpi
        self.selected_threads = selected_threads
        self.dimensions = sorted({row["dims_pi"] for row in summary})
        self.sizes = sorted({row["n"] for row in summary})
        self.colors = {n: PALETTE[index % len(PALETTE)] for index, n in enumerate(self.sizes)}
        self.created = []
        self.pdf = None
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 11,
            "axes.titlesize": 13, "axes.titleweight": "bold",
            "axes.labelsize": 11, "axes.labelcolor": "#334155",
            "axes.edgecolor": "#cbd5e1", "axes.spines.top": False,
            "axes.spines.right": False, "axes.facecolor": "white",
            "figure.facecolor": "white", "text.color": "#0f172a",
            "xtick.color": "#64748b", "ytick.color": "#64748b",
            "grid.color": "#e2e8f0", "grid.linewidth": .7,
            "legend.frameon": False, "legend.fontsize": 9,
            "lines.linewidth": 2.1, "lines.markersize": 4,
            "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
            "svg.fonttype": "none", "axes.formatter.use_mathtext": True,
        })

    def panels(self, title, subtitle):
        fig, axes = self.plt.subplots(1, len(self.dimensions), squeeze=False,
                                      figsize=(5.8*len(self.dimensions), 4.7), layout="constrained")
        fig.suptitle(title, fontsize=16, fontweight="bold")
        warning = ""
        if self.report["metric_mismatches"]:
            warning += " · ЕСТЬ РАСХОЖДЕНИЯ МЕТРИК"
        if self.report["missing_files"]:
            warning += " · неполная серия"
        fig.text(.5, -.025, subtitle + warning, ha="center", fontsize=9, color="#64748b")
        for dims, ax in zip(self.dimensions, axes[0]):
            ax.set_title(r"$L_x=L_y=L_z=" + (r"\pi$" if dims else "1$"), pad=12)
            ax.grid(axis="both", which="major")
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7)
        return fig, list(axes[0])

    def save(self, fig, name):
        self.output.mkdir(parents=True, exist_ok=True)
        for extension in self.formats:
            path = self.output/f"{name}.{extension}"
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight", pad_inches=.16)
            self.created.append(path)
        if self.pdf is not None:
            self.pdf.savefig(fig, bbox_inches="tight", pad_inches=.16)
        self.plt.close(fig)

    def cover(self):
        fig = self.plt.figure(figsize=(11.69, 8.27), facecolor="#f8fafc")
        fig.text(.055, .95, "IBM POLUS  /  OPENMP  /  2026", fontsize=11, color="#2563eb", weight="bold")
        fig.text(.055, .895, "Результаты вычислительных экспериментов", fontsize=22, weight="bold")
        fig.text(.055, .85, f"Слоёв: 0…{self.report['steps']}  ·  τ = {self.report['tau']:g}  ·  "
                 f"Повторов: {self.report['repeats_expected']}  ·  Геометрии: L = 1 и L = π", fontsize=11, color="#64748b")
        best = best_configurations(self.summary)
        peak = max((row["seq_speedup"] for row in best if row["seq_speedup"] is not None), default=None)
        fig.text(.055, .755, f"{peak:.2f}×" if peak is not None else "—", fontsize=36, color="#0f172a", weight="bold")
        fig.text(.055, .714, "Максимальное измеренное ускорение", fontsize=10, color="#64748b")
        fig.text(.47, .755, f"{self.report['actual_files']}", fontsize=36, color="#0f172a", weight="bold")
        fig.text(.47, .714, "Обработанных запусков", fontsize=10, color="#64748b")
        fig.text(.75, .755, str(self.report["metric_mismatches"]), fontsize=36,
                 color="#0d9488" if not self.report["metric_mismatches"] else "#e11d48", weight="bold")
        fig.text(.75, .714, "Расхождений метрик", fontsize=10, color="#64748b")
        baseline = {(row["dims_pi"], row["n"]): row for row in self.summary if row["version"] == "sequential"}
        data = []
        for row in best:
            seq = baseline.get((row["dims_pi"], row["n"]))
            data.append(["π" if row["dims_pi"] else "1", str(row["n"]),
                         f"{seq['time_median_s']:.5g}" if seq else "—", str(row["threads"]),
                         f"{row['time_median_s']:.5g}", f"{row['seq_speedup']:.2f}×" if seq else "—",
                         f"{100*row['efficiency']:.1f}%" if seq else "—", f"{row['max_error']:.3g}"])
        ax = fig.add_axes((.05, .205, .90, .435))
        ax.axis("off")
        if data:
            table = ax.table(cellText=data, colLabels=("L", "N", "Послед., с", "Лучшее p", "OpenMP, с", "Ускорение", "Эффект.", "Ошибка δ"),
                             colWidths=(.05, .07, .14, .09, .14, .13, .12, .16), cellLoc="right", bbox=(0, 0, 1, 1))
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            for (i, j), cell in table.get_celld().items():
                cell.set_edgecolor("#e2e8f0")
                cell.set_linewidth(.45)
                cell.set_facecolor("#eaf1ff" if i == 0 else ("white" if i % 2 else "#f1f5f9"))
                cell.set_text_props(color="#334155", weight="bold" if i == 0 else "normal")
        fig.text(.055, .143, "Время — медиана полных времён повторов; база ускорения — последовательная программа.", fontsize=10, color="#64748b")
        fig.text(.055, .112, "Лучшее p выбрано по измеренной медиане; близкие значения могут различаться в пределах шума.", fontsize=10, color="#64748b")
        fig.text(.055, .081, f"Всплески времени сохранены. Конфигураций с разбросом max/min ≥ 2: {self.report.get('variable_configurations', 0)}.", fontsize=10, color="#64748b")
        self.save(fig, "overview")

    def rows(self, dims, version="openmp", n=None):
        return sorted((row for row in self.summary if row["dims_pi"] == dims
                       and row["version"] == version and (n is None or row["n"] == n)),
                      key=lambda row: (row["n"], row["threads"]))

    def thread_axis(self, ax, dims):
        threads = sorted({row["threads"] for row in self.rows(dims)})
        ticks = [p for p in threads if p in (1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40)]
        if threads:
            ax.set_xticks(sorted(set(ticks + [threads[0], threads[-1]])))
        ax.set_xlabel("Число потоков, p")

    def versus_threads(self, metric, name, title, ylabel, *, bands=False, ideal=False, percent=False):
        subtitle = "База ускорения: последовательная версия"
        if metric == "time_median_s":
            subtitle = "Медиана суммы времён слоёв 0…K · полоса: 25–75-й процентили повторов"
        elif metric == "seq_speedup":
            subtitle += " · полоса: межквартильный разброс знаменателя при фиксированной базе"
        elif metric == "efficiency":
            subtitle += " · эффективность S/p"
        if metric == "omp_speedup":
            subtitle = "База ускорения: OpenMP с одним потоком при тех же N и L"
        fig, axes = self.panels(title, subtitle)
        for dims, ax in zip(self.dimensions, axes):
            maximum_p = 1
            has_data = False
            for n in self.sizes:
                rows = [row for row in self.rows(dims, n=n) if row[metric] is not None]
                if not rows:
                    continue
                has_data = True
                p = [row["threads"] for row in rows]
                maximum_p = max(maximum_p, max(p))
                factor = 100 if percent else 1
                y = [row[metric]*factor for row in rows]
                ax.plot(p, y, color=self.colors[n], marker="o", markevery=max(1, len(p)//9), label=f"N = {n}")
                if bands:
                    low = "time_q25_s" if metric == "time_median_s" else "seq_speedup_low"
                    high = "time_q75_s" if metric == "time_median_s" else "seq_speedup_high"
                    ax.fill_between(p, [row[low] for row in rows], [row[high] for row in rows],
                                    color=self.colors[n], alpha=.11, linewidth=0)
            if metric == "time_median_s":
                ax.set_yscale("log")
            if ideal and has_data:
                ax.plot([1, maximum_p], [1, maximum_p], linestyle="--", color="#94a3b8", linewidth=1.2, label="Идеальное S = p")
            if percent and has_data:
                ax.axhline(100, linestyle="--", color="#94a3b8", linewidth=1.2, label="100 %")
            if metric != "time_median_s":
                ax.set_ylim(bottom=0)
            if not has_data:
                ax.text(.5, .5, "Недостаточно данных для расчёта", transform=ax.transAxes,
                        ha="center", color="#64748b")
            self.thread_axis(ax, dims)
            ax.set_ylabel(ylabel)
            if ax.lines:
                ax.legend(loc="best", ncol=2)
        self.save(fig, name)

    def time_by_size(self):
        fig, axes = self.panels("Время вычисления и размер сетки", "Медиана повторов · логарифмические шкалы · начальный слой включён")
        for dims, ax in zip(self.dimensions, axes):
            sequential = self.rows(dims, "sequential")
            if sequential:
                ax.plot([row["n"] for row in sequential], [row["time_median_s"] for row in sequential],
                        color="#0f172a", marker="s", linestyle="--", label="Последовательно")
            for index, p in enumerate(self.selected_threads):
                rows = [row for row in self.rows(dims) if row["threads"] == p]
                if rows:
                    ax.plot([row["n"] for row in rows], [row["time_median_s"] for row in rows],
                            color=PALETTE[index % len(PALETTE)], marker="o", label=f"OpenMP · p = {p}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(self.sizes, [str(n) for n in self.sizes])
            ax.set_xlabel("Число интервалов по оси, N")
            ax.set_ylabel("Время вычисления, с")
            if ax.lines:
                ax.legend(loc="best", ncol=2)
        self.save(fig, "time_size")

    def error_time(self):
        fig, axes = self.panels("Погрешность на временных слоях", "Линии: последовательно · круги: OpenMP с максимальным p · показаны слои 1…K")
        for dims, ax in zip(self.dimensions, axes):
            present_sizes = set()
            values = []
            for n in self.sizes:
                omp = self.rows(dims, n=n)
                max_p = max((row["threads"] for row in omp), default=None)
                for version, p, linestyle in (("sequential", 1, "-"), ("openmp", max_p, "--")):
                    rows = sorted((row for row in self.layers if row["dims_pi"] == dims
                                   and row["n"] == n and row["version"] == version
                                   and row["threads"] == p and row["step"] > 0), key=lambda row: row["step"])
                    if rows:
                        present_sizes.add(n)
                        values.extend(row["max_error"] for row in rows)
                        markers = dict(marker="o", markerfacecolor="white", markeredgewidth=1.2,
                                       markevery=max(1, len(rows)//5)) if version == "openmp" else {}
                        ax.plot([1000*row["physical_time_s"] for row in rows], [row["max_error"] for row in rows],
                                color=self.colors[n], linestyle=linestyle, linewidth=2 if version == "sequential" else 1.4,
                                **markers)
            if values and min(values) > 0:
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=1e-14)
            ax.xaxis.set_major_locator(self.MaxNLocator(nbins=5))
            ax.set_xlabel("Физическое время, мс")
            ax.set_ylabel(r"Максимальная ошибка слоя, $\delta_n$")
            handles = [self.Line2D([], [], color=self.colors[n], label=f"N = {n}") for n in sorted(present_sizes)]
            if handles:
                ax.legend(handles=handles, loc="best", ncol=2)
        self.save(fig, "error_time")

    def error_by_size(self):
        fig, axes = self.panels("Погрешность и размер сетки", "Максимум по слоям и повторам · сравнение при одинаковых K и τ; это не оценка порядка сходимости")
        for dims, ax in zip(self.dimensions, axes):
            for version, color, marker in (("sequential", "#0f172a", "s"), ("openmp", "#2563eb", "o")):
                rows = []
                for n in self.sizes:
                    candidates = self.rows(dims, version, n)
                    if candidates:
                        rows.append(max(candidates, key=lambda row: row["threads"]))
                if rows:
                    ax.plot([row["n"] for row in rows], [row["max_error"] for row in rows],
                            color=color, marker=marker, linestyle="--" if version == "openmp" else "-",
                            label="Последовательно" if version == "sequential" else "OpenMP · максимальное p")
            ax.set_xscale("log", base=2)
            ax.set_yscale("symlog", linthresh=1e-14)
            ax.set_xticks(self.sizes, [str(n) for n in self.sizes])
            ax.set_xlabel("Число интервалов по оси, N")
            ax.set_ylabel(r"Максимальная ошибка, $\delta$")
            if ax.lines:
                ax.legend(loc="best")
        self.save(fig, "error_size")

    def heatmap(self):
        values = [row["seq_speedup"] for row in self.summary if row["version"] == "openmp" and row["seq_speedup"] is not None]
        fig, axes = self.panels("Карта ускорения OpenMP", "База: последовательная версия · рамка отмечает лучшее измеренное ускорение в строке")
        if not values:
            for ax in axes:
                ax.text(.5, .5, "Нет данных для вычисления ускорения", transform=ax.transAxes,
                        ha="center", color="#64748b")
            self.save(fig, "speedup_heatmap")
            return
        cmap = self.plt.get_cmap("viridis").copy()
        cmap.set_bad("#edf2f7")
        vmax = max(values)
        image = None
        for dims, ax in zip(self.dimensions, axes):
            rows = self.rows(dims)
            threads = sorted({row["threads"] for row in rows})
            if not threads:
                ax.text(.5, .5, "Нет запусков OpenMP", transform=ax.transAxes, ha="center")
                continue
            lookup = {(row["n"], row["threads"]): row["seq_speedup"] for row in rows}
            matrix = [[lookup.get((n, p)) if lookup.get((n, p)) is not None else math.nan for p in threads] for n in self.sizes]
            ax.grid(False)
            image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=vmax)
            indices = sorted(set([0, len(threads)-1] + [i for i, p in enumerate(threads) if p % 8 == 0]))
            ax.set_xticks(indices, [str(threads[i]) for i in indices])
            ax.set_yticks(range(len(self.sizes)), [str(n) for n in self.sizes])
            ax.set_xlabel("Число потоков, p")
            ax.set_ylabel("Размер сетки, N")
            for i, row in enumerate(matrix):
                present = [(j, value) for j, value in enumerate(row) if math.isfinite(value)]
                if not present:
                    continue
                j, value = max(present, key=lambda item: item[1])
                ax.add_patch(self.Rectangle((j-.5, i-.5), 1, 1, fill=False, edgecolor="#f43f5e", linewidth=2))
                # В узкой ячейке полный текст не помещается; значение вынесено вправо.
                ax.text(1.02, 1-(i+.5)/len(self.sizes), f"{value:.2f}×", transform=ax.transAxes,
                        va="center", fontsize=9, color="#334155")
        if image is not None:
            fig.colorbar(image, ax=axes, label="Ускорение, S", fraction=.025, pad=.10)
        self.save(fig, "speedup_heatmap")

    def variability(self):
        fig, axes = self.panels("Стабильность измерений времени", "Все повторы сохранены · отношение максимального полного времени к минимальному")
        for dims, ax in zip(self.dimensions, axes):
            for n in self.sizes:
                rows = self.rows(dims, n=n)
                if rows:
                    ratios = [row.get("time_max_min_ratio", row["time_max_s"]/row["time_min_s"]) for row in rows]
                    ax.plot([row["threads"] for row in rows], ratios,
                            color=self.colors[n], marker="o", markevery=max(1, len(rows)//9), label=f"N = {n}")
            ax.axhline(2, color="#94a3b8", linestyle="--", linewidth=1.2, label="Разброс 2×")
            ax.set_yscale("log")
            ax.set_ylim(bottom=.9)
            self.thread_axis(ax, dims)
            ax.set_ylabel(r"Разброс времени, $t_{\max}/t_{\min}$")
            ax.legend(loc="best", ncol=2)
        self.save(fig, "runtime_variability")

    def build(self):
        from matplotlib.backends.backend_pdf import PdfPages
        self.output.mkdir(parents=True, exist_ok=True)
        with PdfPages(self.output.parent/"openmp-results.pdf", metadata={
                "Title": "IBM Polus: последовательная версия и OpenMP",
                "Subject": "Сводка измерений и графики", "Author": "analyze_results.py / plot_results.py"}) as pdf:
            self.pdf = pdf
            try:
                self.cover()
                self.versus_threads("time_median_s", "time_threads", "Время вычисления и число потоков", "Время вычисления, с", bands=True)
                self.time_by_size()
                self.versus_threads("seq_speedup", "speedup", "Ускорение относительно последовательной версии", "Ускорение, S", bands=True, ideal=True)
                self.versus_threads("omp_speedup", "omp_speedup", "Масштабирование OpenMP", "Ускорение относительно p = 1", ideal=True)
                self.versus_threads("efficiency", "efficiency", "Эффективность использования потоков", "Эффективность, %", percent=True)
                self.error_time()
                self.error_by_size()
                self.heatmap()
                self.variability()
            finally:
                self.pdf = None
        environment = dict(python=sys.version, matplotlib=self.matplotlib_version,
                           dependencies={name: version(name) for name in ("matplotlib", "numpy", "pillow", "contourpy", "fonttools", "kiwisolver")},
                           backend="Agg", dpi=self.dpi, formats=list(self.formats),
                           figures=[name for name, _ in FIGURE_NAMES])
        (self.output/"environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return self.created


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT, help="каталог сводки analyze_results.py")
    parser.add_argument("--output", type=Path, help="каталог графиков; по умолчанию INPUT/figures")
    parser.add_argument("--formats", choices=("png", "pdf", "svg"), nargs="+", default=("png", "pdf"))
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--threads", type=int, nargs="+", default=(1, 4, 8, 16, 32, 40), help="кривые на графике времени от N")
    args = parser.parse_args(argv)
    if args.dpi <= 0 or any(p < 1 for p in args.threads):
        parser.error("нужны dpi>0 и threads>=1")
    try:
        summary, layers, report = load_analysis(args.input)
        figures = Figures(summary, layers, report, args.output or args.input/"figures",
                          args.formats, args.dpi, args.threads)
        paths = figures.build()
    except ImportError:
        print("Для построения нужен Matplotlib. Запустите скрипт в окружении, где он уже доступен.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as error:
        print(f"Ошибка: {error}. Сначала выполните analyze_results.py.", file=sys.stderr)
        return 1
    print(f"Сохранено {len(paths)} файлов: {(args.output or args.input/'figures').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
