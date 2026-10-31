#!/usr/bin/env python3
"""Разбор результатов Polus без внешних зависимостей (Python >=3.10)."""

import argparse
import csv
from dataclasses import dataclass
from itertools import product
from html import escape
import json
import math
from pathlib import Path
import re
from statistics import median, stdev
import sys


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT_DIR / "results" / "openmp"
SIZES = (32, 64, 128, 256, 512)
TABLE_THREADS = (1, 2, 4, 8, 16, 20, 32, 40)
METRICS = ("max_error", "mae", "rmse")
FIGURE_NAMES = (
    ("overview", "Сводка экспериментов"),
    ("time_threads", "Время и число потоков"),
    ("time_size", "Время и размер сетки"),
    ("speedup", "Ускорение относительно последовательной версии"),
    ("omp_speedup", "Масштабирование OpenMP"),
    ("efficiency", "Эффективность потоков"),
    ("error_time", "Погрешность по времени"),
    ("error_size", "Погрешность и размер сетки"),
    ("speedup_heatmap", "Карта ускорения"),
    ("runtime_variability", "Разброс времени между повторами"),
)
NAME = re.compile(
    r"polus-(?P<n>\d+)-(?P<cores>\d+)-(?P<threads>\d+)-"
    r"(?P<version>sequential|openmp)-dims_pi(?P<dims_pi>[01])-run(?P<run>\d+)\.json"
)


def default_input():
    """Поддержать как каталог скриптов запуска, так и загруженный polus/."""
    for candidate in (PROJECT_DIR/"metrics"/"polus", PROJECT_DIR/"polus"):
        if candidate.is_dir() and any(candidate.glob("polus-*.json")):
            return candidate
    return PROJECT_DIR/"metrics"/"polus"


@dataclass(frozen=True, order=True)
class Case:
    dims_pi: int
    n: int
    version: str
    threads: int
    cores: int

    def fields(self):
        return dict(dims_pi=self.dims_pi, n=self.n, version=self.version,
                    threads=self.threads, cores=self.cores)

    def filename(self, run):
        return (f"polus-{self.n}-{self.cores}-{self.threads}-{self.version}"
                f"-dims_pi{self.dims_pi}-run{run}.json")


@dataclass
class Run:
    case: Case
    repeat: int
    path: Path
    layers: list

    @property
    def duration(self):
        return math.fsum(layer["time"] for layer in self.layers)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"повторяющийся JSON-ключ {key!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"недопустимая JSON-константа {value}")


def read_run(path, steps=20):
    match = NAME.fullmatch(path.name)
    if not match:
        raise ValueError(f"неизвестный формат имени: {path.name}")
    values = match.groupdict()
    version = values.pop("version")
    values = {key: int(value) for key, value in values.items()}
    repeat = values.pop("run")
    case = Case(version=version, **values)
    expected_cores = 1 if version == "sequential" else (case.threads + 1) // 2
    if (case.n < 2 or case.threads < 1 or repeat < 1 or
            case.cores != expected_cores or
            (version == "sequential" and case.threads != 1)):
        raise ValueError(f"параметры имени не соответствуют скриптам запуска: {path.name}")
    try:
        layers = json.loads(path.read_text(encoding="utf-8"),
                            object_pairs_hook=unique_object, parse_constant=reject_constant)
        if not isinstance(layers, list) or len(layers) != steps + 1:
            raise ValueError(f"ожидается {steps + 1} слоёв, от 0 до {steps}")
        for step, layer in enumerate(layers):
            if not isinstance(layer, dict) or type(layer.get("step")) is not int:
                raise ValueError(f"слой {step}: некорректный объект или номер слоя")
            if layer["step"] != step:
                raise ValueError(f"нарушен порядок слоёв: ожидается {step}")
            for key in ("time",) + METRICS:
                value = layer.get(key)
                if (type(value) not in (int, float) or
                        not math.isfinite(value) or value < 0):
                    raise ValueError(f"слой {step}: {key} должен быть конечным числом >=0")
        run = Run(case, repeat, path, layers)
        if not math.isfinite(run.duration) or run.duration <= 0:
            raise ValueError("суммарное время должно быть конечным числом >0")
        return run
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{path}: {error}") from error


def load_runs(directory, steps=20):
    if not directory.is_dir():
        raise ValueError(f"каталог результатов не найден: {directory}")
    paths = sorted(directory.rglob("*.json"))
    if not paths:
        raise ValueError(f"в {directory} нет JSON-файлов")
    runs, seen = [], set()
    for path in paths:
        run = read_run(path, steps)
        identity = run.case, run.repeat
        if identity in seen:
            raise ValueError(f"дублирующийся повтор: {path}")
        seen.add(identity)
        runs.append(run)
    return runs


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def aggregate(runs, tau=.001, rtol=6e-6, atol=2e-13):
    groups = {}
    for run in runs:
        groups.setdefault(run.case, []).append(run)
    summary, layers, details = [], [], []
    lookup = {}
    for case, repeats in sorted(groups.items()):
        times = [run.duration for run in repeats]
        row = dict(case.fields(), repeats=len(repeats), steps=len(repeats[0].layers)-1,
                   tau=tau, nodes=(case.n+1)**3,
                   time_median_s=median(times), time_q25_s=percentile(times, .25),
                   time_q75_s=percentile(times, .75), time_min_s=min(times),
                   time_max_s=max(times), time_stdev_s=stdev(times) if len(times)>1 else 0.,
                   time_iqr_fraction=(percentile(times, .75)-percentile(times, .25))/median(times),
                   time_max_min_ratio=max(times)/min(times),
                   max_error=max(layer["max_error"] for run in repeats for layer in run.layers),
                   final_max_error=max(run.layers[-1]["max_error"] for run in repeats),
                   final_mae=max(run.layers[-1]["mae"] for run in repeats),
                   final_rmse=max(run.layers[-1]["rmse"] for run in repeats))
        lookup[case] = row
        summary.append(row)
        for step in range(len(repeats[0].layers)):
            layer = dict(case.fields(), step=step, physical_time_s=step*tau)
            for key in ("time",) + METRICS:
                values = [run.layers[step][key] for run in repeats]
                layer[key] = median(values)
                layer[key + "_min"] = min(values)
                layer[key + "_max"] = max(values)
            layers.append(layer)

    for case, row in lookup.items():
        sequential_case = Case(case.dims_pi, case.n, "sequential", 1, 1)
        sequential = lookup.get(sequential_case)
        omp_one = lookup.get(Case(case.dims_pi, case.n, "openmp", 1, 1))
        elapsed = row["time_median_s"]
        row["seq_speedup"] = sequential["time_median_s"]/elapsed if sequential else None
        row["omp_speedup"] = omp_one["time_median_s"]/elapsed if omp_one and case.version == "openmp" else None
        row["efficiency"] = row["seq_speedup"]/case.threads if sequential else None
        # Разброс знаменателя при фиксированной медиане базовой версии; не доверительный интервал.
        row["seq_speedup_low"] = sequential["time_median_s"]/row["time_q75_s"] if sequential else None
        row["seq_speedup_high"] = sequential["time_median_s"]/row["time_q25_s"] if sequential else None
        row["metric_mismatches"] = 0
        row["metric_max_abs_difference"] = None
        row["comparison_status"] = "reference" if case.version == "sequential" else "missing_baseline"
        if case.version != "openmp" or sequential is None:
            continue
        reference = groups[sequential_case]
        row["metric_max_abs_difference"] = 0.
        for run in groups[case]:
            for step, layer in enumerate(run.layers):
                for metric in METRICS:
                    expected = median(item.layers[step][metric] for item in reference)
                    difference = abs(layer[metric]-expected)
                    row["metric_max_abs_difference"] = max(row["metric_max_abs_difference"], difference)
                    if not math.isclose(layer[metric], expected, rel_tol=rtol, abs_tol=atol):
                        row["metric_mismatches"] += 1
                        details.append(dict(case.fields(), run=run.repeat, step=step,
                                            metric=metric, sequential=expected,
                                            openmp=layer[metric], difference=abs(layer[metric]-expected)))
        row["comparison_status"] = "mismatch" if row["metric_mismatches"] else "ok"
    return summary, layers, details


def best_configurations(summary):
    groups = {}
    for row in summary:
        if row["version"] == "openmp":
            groups.setdefault((row["dims_pi"], row["n"]), []).append(row)
    return [min(rows, key=lambda row: row["time_median_s"]) for _, rows in sorted(groups.items())]


def coverage(runs, sizes, threads, repeats):
    expected = set()
    for dims, n, repeat in product((0, 1), sizes, range(1, repeats+1)):
        expected.add(Case(dims, n, "sequential", 1, 1).filename(repeat))
        for count in threads:
            expected.add(Case(dims, n, "openmp", count, (count+1)//2).filename(repeat))
    actual = {run.path.name for run in runs}
    return dict(expected_files=len(expected), actual_files=len(actual),
                missing_files=sorted(expected-actual), unexpected_files=sorted(actual-expected))


def audit_logs(directory, steps, tau):
    logs = sorted((directory/"logs").glob("*.out"))
    settings_mismatches, unverified, hosts = [], [], set()
    successful = 0
    for path in logs:
        text = path.read_text(encoding="utf-8", errors="replace")
        successful += "Successfully completed." in text
        hosts.update(re.findall(r"Job was executed on host\(s\) <([^>]+)>", text))
        saved_steps = re.findall(r"--steps (\d+)", text)
        saved_tau = re.findall(r"--tau ([\d.eE+-]+)", text)
        if not saved_steps or not saved_tau:
            unverified.append(path.name)
        elif (any(int(value) != steps for value in saved_steps) or
              any(not math.isclose(float(value), tau, rel_tol=1e-12, abs_tol=0) for value in saved_tau)):
            settings_mismatches.append(path.name)
    return dict(stdout_files=len(logs), successful_jobs=successful, hosts=sorted(hosts),
                unverified_settings=unverified, settings_mismatches=settings_mismatches,
                nonempty_stderr=[path.name for path in sorted((directory/"logs").glob("*.err")) if path.stat().st_size])


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tex_number(value):
    if value is None:
        return r"\textemdash"
    if value == 0:
        return "$0$"
    mantissa, exponent = f"{value:.3e}".split("e")
    return rf"${mantissa}\cdot 10^{{{int(exponent)}}}$"


def write_tables(directory, summary):
    directory.mkdir(parents=True, exist_ok=True)
    for dims, geometry in ((0, "unit"), (1, "pi")):
        for version in ("sequential", "openmp"):
            rows = [row for row in summary if row["dims_pi"] == dims and row["version"] == version]
            if version == "openmp":
                rows = [row for row in rows if row["threads"] in TABLE_THREADS]
            rows.sort(key=lambda row: (row["n"], row["threads"]))
            length = "1" if dims == 0 else r"\pi"
            if version == "sequential":
                header = r"$N$ & $(N+1)^3$ & $t_{\mathrm{seq}}$, с & $\delta$ & $\mathrm{MAE}_K$ & $\mathrm{RMSE}_K$"
                alignment, columns = "rrcccc", 6
            else:
                header = r"$N$ & $p$ & $C$ & $t_{\mathrm{omp}}$, с & $S_{\mathrm{seq}}$ & $S_{\mathrm{omp}}$ & $E_{\mathrm{seq}}$ & $\delta$"
                alignment, columns = "rrrccccc", 8
            lines = [r"% Generated by analyze_results.py; time includes layers 0..K.",
                     r"\begingroup\small", rf"\begin{{longtable}}{{@{{}}{alignment}@{{}}}}",
                     rf"\caption{{{version}, $L_x=L_y=L_z={length}$.}}",
                     rf"\label{{tab:auto-{version}-{geometry}}} \\",
                     r"\toprule", header + r" \\", r"\midrule", r"\endfirsthead",
                     r"\toprule", header + r" \\", r"\midrule", r"\endhead",
                     rf"\multicolumn{{{columns}}}{{r}}{{Продолжение на следующей странице}} \\",
                     r"\endfoot", r"\bottomrule", r"\endlastfoot"]
            if not rows:
                lines.append(rf"\multicolumn{{{columns}}}{{c}}{{Нет данных}} \\")
            for row in rows:
                if version == "sequential":
                    values = [str(row["n"]), str(row["nodes"])]
                    keys = ("time_median_s", "max_error", "final_mae", "final_rmse")
                else:
                    values = [str(row[key]) for key in ("n", "threads", "cores")]
                    keys = ("time_median_s", "seq_speedup", "omp_speedup", "efficiency", "max_error")
                values.extend(tex_number(row[key]) if key in ("time_median_s", "max_error", "final_mae", "final_rmse")
                              else (r"\textemdash" if row[key] is None else f"{row[key]:.3f}") for key in keys)
                lines.append(" & ".join(values) + r" \\")
            lines.extend((r"\end{longtable}", r"\endgroup", ""))
            (directory / f"{version}-{geometry}.tex").write_text("\n".join(lines), encoding="utf-8")
    best_lines = [r"\begingroup\small",
                  r"\begin{longtable}{@{}rrrrcccc@{}}",
                  r"\caption{Лучшие измеренные конфигурации по медиане времени.}",
                  r"\label{tab:auto-best} \\", r"\toprule",
                  r"$L$ & $N$ & $p$ & $C$ & $t_{\mathrm{seq}}$, с & $t_{\mathrm{omp}}$, с & $S_{\mathrm{seq}}$ & $E_{\mathrm{seq}}$ \\",
                  r"\midrule\endhead", r"\bottomrule\endfoot"]
    sequential = {(row["dims_pi"], row["n"]): row for row in summary if row["version"] == "sequential"}
    for row in best_configurations(summary):
        baseline = sequential.get((row["dims_pi"], row["n"]))
        values = [r"$\pi$" if row["dims_pi"] else "$1$", str(row["n"]), str(row["threads"]), str(row["cores"]),
                  tex_number(baseline["time_median_s"] if baseline else None), tex_number(row["time_median_s"]),
                  f"{row['seq_speedup']:.3f}" if baseline else r"\textemdash",
                  f"{row['efficiency']:.3f}" if baseline else r"\textemdash"]
        best_lines.append(" & ".join(values) + r" \\")
    best_lines.extend((r"\end{longtable}", r"\endgroup", ""))
    (directory/"best.tex").write_text("\n".join(best_lines), encoding="utf-8")


def write_overview(directory, summary, report):
    best = best_configurations(summary)
    write_csv(directory/"best.csv", best, fields=list(summary[0]))
    variable = [row for row in summary if row["time_max_min_ratio"] >= 2]
    write_csv(directory/"variability.csv", variable, fields=list(summary[0]))
    seq = {(row["dims_pi"], row["n"]): row for row in summary if row["version"] == "sequential"}
    header = ["L", "N", "Последовательно, с", "Лучшее p", "OpenMP, с", "Ускорение", "Эффективность", "Ошибка δ"]
    values = []
    for row in best:
        baseline = seq.get((row["dims_pi"], row["n"]))
        values.append([
            "π" if row["dims_pi"] else "1", str(row["n"]),
            f"{baseline['time_median_s']:.6g}" if baseline else "—",
            str(row["threads"]), f"{row['time_median_s']:.6g}",
            f"{row['seq_speedup']:.2f}×" if row["seq_speedup"] is not None else "—",
            f"{100*row['efficiency']:.1f}%" if row["efficiency"] is not None else "—",
            f"{row['max_error']:.4g}",
        ])
    status = (f"Обработано {report['actual_files']} из {report['expected_files']} ожидаемых файлов. "
              f"Расхождений метрик: {report['metric_mismatches']}. "
              f"Конфигураций с отношением максимального времени к минимальному ≥2: {len(variable)}.")
    logs = report.get("log_audit", {})
    if logs.get("stdout_files"):
        status += f" Журналы LSF: {logs['successful_jobs']} успешных из {logs['stdout_files']}."
    notes = (
        "Время — медиана суммы времён слоёв 0…K по повторам. "
        "База ускорения — отдельная последовательная программа. "
        "Ошибка δ — максимум по слоям и повторам. "
        "Лучшее p выбрано по минимальной измеренной медиане; соседние результаты могут различаться в пределах шума. "
        "Всплески времени сохранены; никакие повторы не исключались. "
        "Причина нестабильности по имеющимся метрикам не устанавливается."
    )
    markdown = ["# Результаты Polus: последовательная версия и OpenMP", "", status, "", notes, "",
                "| " + " | ".join(header) + " |", "| " + " | ".join(["---"]*len(header)) + " |"]
    markdown.extend("| " + " | ".join(row) + " |" for row in values)
    markdown.extend(("", "Графики: [галерея](index.html). Таблицы: [summary.csv](summary.csv), "
                     "[best.csv](best.csv), [variability.csv](variability.csv).", ""))
    for name, title in FIGURE_NAMES:
        markdown.extend((f"## {title}", "", f"![{title}](figures/{name}.png)", ""))
    (directory/"README.md").write_text("\n".join(markdown), encoding="utf-8")

    table = "<thead><tr>" + "".join(f"<th>{escape(value)}</th>" for value in header) + "</tr></thead><tbody>"
    table += "".join("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>" for row in values) + "</tbody>"
    gallery = "".join(
        f'<article><h2>{escape(title)}</h2><a href="figures/{name}.png">'
        f'<img src="figures/{name}.png" loading="lazy" alt="{escape(title)}"></a>'
        f'<p><a href="figures/{name}.pdf">PDF</a> · <a href="figures/{name}.svg">SVG</a></p></article>'
        for name, title in FIGURE_NAMES)
    html = '''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Polus · результаты OpenMP</title><style>
body{margin:0;background:#f5f7fb;color:#172033;font:16px/1.6 system-ui,sans-serif}
main{max-width:1280px;margin:48px auto;padding:0 24px}h1{font-size:36px;line-height:1.2;letter-spacing:-1px}
.eyebrow{color:#2563eb;font-size:13px;font-weight:700;letter-spacing:2px}h2{font-size:20px;margin:0 0 20px}
.intro{max-width:1000px;color:#526176}a{color:#2563eb}article,.table{background:white;border:1px solid #e2e8f0;border-radius:16px;padding:24px;margin:24px 0}
article img{display:block;width:100%;height:auto}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:12px 10px;border-bottom:1px solid #edf1f7;white-space:nowrap}th{color:#64748b;font-weight:600}
tbody tr:hover{background:#f8fafc}.links{display:flex;gap:20px;flex-wrap:wrap}.status{padding:16px 20px;background:#eaf1ff;border-radius:12px}
</style><main><p class="eyebrow">IBM POLUS · OPENMP · 2026</p>
<h1>Результаты вычислительных экспериментов</h1>'''
    html += f'<p class="status">{escape(status)}</p><p class="intro">{escape(notes)}</p>'
    html += '<p class="links"><a href="summary.csv">Все результаты · CSV</a><a href="best.csv">Лучшие конфигурации · CSV</a><a href="variability.csv">Разброс повторов · CSV</a><a href="analysis.json">Диагностика · JSON</a></p>'
    html += '<p class="links"><a href="openmp-results.pdf">Альбом результатов · PDF</a><a href="tables/best.tex">Таблица для LaTeX</a></p>'
    html += '<section class="table"><h2>Лучшие измеренные конфигурации</h2><table>' + table + '</table></section>'
    html += gallery + '</main></html>\n'
    (directory/"index.html").write_text(html, encoding="utf-8")


def analyze(input_dir, output_dir, *, steps=20, tau=.001, repeats=5,
            sizes=SIZES, threads=range(1, 41), strict=False, rtol=6e-6, atol=2e-13):
    if output_dir.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError("выходной каталог должен находиться за пределами входного каталога")
    if steps < 0 or repeats < 1 or not math.isfinite(tau) or tau <= 0:
        raise ValueError("нужны steps>=0, repeats>=1, tau>0")
    if not sizes or not threads or any(n < 2 for n in sizes) or any(p < 1 for p in threads):
        raise ValueError("нужны непустые наборы N>=2 и threads>=1")
    if any(not math.isfinite(value) or value < 0 for value in (rtol, atol)):
        raise ValueError("допуски должны быть конечными и неотрицательными")
    runs = load_runs(input_dir, steps)
    report = coverage(runs, sizes, threads, repeats)
    if strict and (report["missing_files"] or report["unexpected_files"]):
        raise ValueError(f"неполная серия: отсутствует {len(report['missing_files'])} файлов, "
                         f"неожиданных {len(report['unexpected_files'])}")
    summary, layers, details = aggregate(runs, tau, rtol, atol)
    report.update(schema_version=1, input_dir=str(input_dir.resolve()),
                  steps=steps, tau=tau, repeats_expected=repeats, rtol=rtol, atol=atol,
                  metric_mismatches=len(details),
                  missing_sequential_baselines=sum(row["comparison_status"] == "missing_baseline" for row in summary),
                  missing_omp_baselines=sum(row["version"] == "openmp" and row["omp_speedup"] is None for row in summary))
    report["variable_configurations"] = sum(row["time_max_min_ratio"] >= 2 for row in summary)
    report["log_audit"] = audit_logs(input_dir, steps, tau)
    if report["log_audit"]["settings_mismatches"]:
        raise ValueError("параметры --steps/--tau не совпадают с сохранёнными журналами LSF")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_rows = [dict(run.case.fields(), run=run.repeat, path=str(run.path.resolve()),
                     total_time_s=run.duration,
                     max_error=max(layer["max_error"] for layer in run.layers),
                     final_mae=run.layers[-1]["mae"], final_rmse=run.layers[-1]["rmse"]) for run in runs]
    write_csv(output_dir/"runs.csv", run_rows)
    write_csv(output_dir/"summary.csv", summary)
    write_csv(output_dir/"layers.csv", layers)
    write_csv(output_dir/"mismatches.csv", details,
              fields=list(Case(0, 0, "", 0, 0).fields()) + ["run", "step", "metric", "sequential", "openmp", "difference"])
    write_tables(output_dir/"tables", summary)
    (output_dir/"analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    write_overview(output_dir, summary, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_input(), help="каталог исходных JSON; автоматически metrics/polus или polus")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="каталог сводных результатов")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--tau", type=float, default=.001, help="шаг времени; в исходных JSON он не записан")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--threads", type=int, nargs="+", default=list(range(1, 41)))
    parser.add_argument("--strict", action="store_true", help="требовать всю ожидаемую серию файлов")
    parser.add_argument("--rtol", type=float, default=6e-6)
    parser.add_argument("--atol", type=float, default=2e-13)
    args = parser.parse_args(argv)
    try:
        report = analyze(args.input, args.output, steps=args.steps, tau=args.tau,
                         repeats=args.repeats, sizes=args.sizes, threads=args.threads,
                         strict=args.strict, rtol=args.rtol, atol=args.atol)
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    print(f"Обработано {report['actual_files']} файлов. Результаты: {args.output.resolve()}")
    for key, label in (("missing_files", "Отсутствуют файлы"), ("unexpected_files", "Неожиданные файлы")):
        if report[key]:
            print(f"{label}: {len(report[key])}. Список в analysis.json.", file=sys.stderr)
    if report["missing_sequential_baselines"] or report["missing_omp_baselines"]:
        print("Часть базовых запусков отсутствует; соответствующие ускорения оставлены пустыми.", file=sys.stderr)
    if report["metric_mismatches"]:
        print(f"Расхождения метрик: {report['metric_mismatches']}. См. mismatches.csv.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
