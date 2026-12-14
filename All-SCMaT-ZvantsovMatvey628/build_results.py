#!/usr/bin/env python3
"""Полная обработка результатов: CSV, LaTeX, графики и HTML-галерея."""

import argparse
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from analyze_results import DEFAULT_OUTPUT, PROJECT_DIR, analyze, default_input, write_overview
from plot_results import Figures, load_analysis


def make_archive(source, output):
    archive = output.parent/f"{output.name}-results.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and not any(part.startswith(".") for part in path.relative_to(output).parts):
                bundle.write(path, str(Path("results/openmp")/path.relative_to(output)))
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix in (".json", ".out", ".err"):
                bundle.write(path, str(Path("polus")/path.relative_to(source)))
        for name in ("analyze_results.py", "plot_results.py", "build_results.py", "pyproject.toml",
                     "README.md", "docs/RESULTS.md", "docs/TESTING.md", "texs/openmp.tex",
                     "sequential_solver.cpp", "openmp_solver.cpp", "ai_code.cpp", "run_sequential.py",
                     "run_openmp.py", "Makefile", "task2.pdf", "TASK_HELPER.md"):
            path = PROJECT_DIR/name
            if path.is_file():
                bundle.write(path, name)
        for path in sorted((PROJECT_DIR/"tests").glob("*.py")):
            bundle.write(path, str(path.relative_to(PROJECT_DIR)))
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_input())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--tau", type=float, default=.001)
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--strict", action="store_true", help="требовать полную серию из 2050 файлов")
    parser.add_argument("--formats", choices=("png", "pdf", "svg"), nargs="+", default=("png", "pdf", "svg"))
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("нужен dpi>0")
    try:
        report = analyze(args.input, args.output, steps=args.steps, tau=args.tau, strict=args.strict)
        print(f"Обработано JSON: {report['actual_files']}; расхождений метрик: {report['metric_mismatches']}.", flush=True)
        summary, layers, report = load_analysis(args.output)
        figures = Figures(summary, layers, report, args.output/"figures", args.formats,
                          args.dpi, (1, 4, 8, 16, 32, 40)).build()
        write_overview(args.output, summary, report)
        archive = make_archive(args.input, args.output)
    except ImportError:
        print("Для графиков нужен Matplotlib в текущем Python-окружении.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    print(f"Графиков: {len(figures)} файлов. Галерея: {(args.output/'index.html').resolve()}")
    print(f"Сводка и таблицы: {args.output.resolve()}")
    print(f"Архив: {archive.resolve()}")
    return 1 if report["metric_mismatches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
