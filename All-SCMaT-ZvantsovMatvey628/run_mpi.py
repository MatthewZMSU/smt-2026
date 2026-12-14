#!/usr/bin/env python3
"""Отправить MPI-эксперименты на Polus через LSF (Python >=3.6)."""

import argparse
from itertools import product
import os
from pathlib import Path
import shlex
import subprocess
import sys


N_VALUES = (32, 64, 128, 256, 512)
# (число узлов, MPI-процессов на узел, PX, PY, PZ).
# На вычислительном узле Polus 20 физических ядер.
LAYOUTS = (
    (1, 1, 1, 1, 1),
    (1, 2, 2, 1, 1),
    (1, 4, 2, 2, 1),
    (1, 8, 2, 2, 2),
    (1, 16, 4, 2, 2),
    (1, 20, 5, 2, 2),
    (2, 10, 5, 2, 2),
    (2, 16, 4, 4, 2),
    (2, 20, 5, 4, 2),
    (3, 20, 5, 4, 3),
    (4, 20, 5, 4, 4),
)
STEPS = 20
TAU = 0.001
DIMS_PI_VALUES = (False, True)
REPEATS = 5
QUEUE = "short"
TIME_LIMIT = "0:30"
SMPI_SETUP = "/polusfs/setenv/setup.SMPI"

PROJECT_DIR = Path(__file__).resolve().parent
BINARY = PROJECT_DIR / "mpi"
OUTPUT_DIR = PROJECT_DIR / "metrics" / "polus-mpi"


def build_job(n, layout, dims_pi, *, steps, repeats, time_limit, output_dir):
    nodes, ppn, px, py, pz = layout
    processes = nodes * ppn
    if min(nodes, ppn, px, py, pz) < 1 or px * py * pz != processes:
        raise ValueError(f"LAYOUTS {layout}: PX × PY × PZ должно равняться числу процессов")
    if max(px, py, pz) > n + 1:
        raise ValueError(f"LAYOUTS {layout}: пустые блоки для N={n}")

    name = f"polus-{n}-nodes{nodes}-ppn{ppn}-p{processes}-px{px}-py{py}-pz{pz}-mpi-dims_pi{int(dims_pi)}"
    command = [
        "mpiexec", str(BINARY),
        "--px", str(px), "--py", str(py), "--pz", str(pz),
        "--n", str(n), "--steps", str(steps), "--tau", str(TAU),
        "--log-level", "WARNING",
    ]
    if dims_pi:
        command.append("--dims-pi")
    solver = " ".join(shlex.quote(arg) for arg in command)
    output_prefix = shlex.quote(str(output_dir / name))
    stdout = shlex.quote(str(output_dir / "logs" / f"{name}-%J.out"))
    stderr = shlex.quote(str(output_dir / "logs" / f"{name}-%J.err"))
    script = f"""#!/bin/bash
#BSUB -J {name}
#BSUB -q {QUEUE}
#BSUB -W {time_limit}
#BSUB -n {processes}
#BSUB -R "span[ptile={ppn}] affinity[core(1)]"
#BSUB -o {stdout}
#BSUB -e {stderr}

set -e
source {shlex.quote(SMPI_SETUP)}
cd -- {shlex.quote(str(PROJECT_DIR))}
export OMP_NUM_THREADS=1
for ((run = 1; run <= {repeats}; run++)); do
    printf 'Run %s/{repeats}\\n' "$run"
    {solver} --json-outputfile {output_prefix}"-run${{run}}.json"
done
"""
    return name, script


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="вывести задания без отправки")
    parser.add_argument("--smoke", action="store_true", help="одно короткое задание на 4 процессах")
    args = parser.parse_args()

    output_dir = OUTPUT_DIR
    if args.smoke:
        configurations = [(32, (1, 4, 2, 2, 1), False)]
        steps, repeats, time_limit = 2, 1, "0:05"
        output_dir = OUTPUT_DIR / "smoke"
    else:
        configurations = product(N_VALUES, LAYOUTS, DIMS_PI_VALUES)
        steps, repeats, time_limit = STEPS, REPEATS, TIME_LIMIT

    completed = 0
    try:
        jobs = [
            build_job(n, layout, dims_pi, steps=steps, repeats=repeats,
                      time_limit=time_limit, output_dir=output_dir)
            for n, layout, dims_pi in configurations
        ]
        if args.dry_run:
            for _, script in jobs:
                print(script)
            return 0

        if not BINARY.is_file() or not os.access(str(BINARY), os.X_OK):
            raise OSError(f"Требуется исполняемый файл {BINARY}. Соберите его на Polus: make -B mpi")
        (output_dir / "logs").mkdir(parents=True, exist_ok=True)
        for name, script in jobs:
            print(f"[{completed + 1}/{len(jobs)}] {name}", flush=True)
            subprocess.run(
                ["bash", "-c", 'source "$1" && exec bsub -K', "bash", SMPI_SETUP],
                input=script,
                universal_newlines=True,
                check=True,
            )
            completed += 1
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Серия остановлена ({error}). Успешно завершено заданий: {completed}.", file=sys.stderr)
        return 1

    print(f"Завершено заданий: {completed}. Результаты: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
