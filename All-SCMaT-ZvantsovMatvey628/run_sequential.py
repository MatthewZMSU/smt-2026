#!/usr/bin/env python3
"""Отправить последовательные задания для всех N и геометрий в LSF на Polus (C=T=1)."""

from itertools import product
from pathlib import Path
import shlex
import subprocess
import sys


# Все настройки задаются здесь; аргументы командной строки не нужны.
N_VALUES = (32, 64, 128, 256, 512)
STEPS = 20
TAU = 0.001
DIMS_PI_VALUES = (False, True)
REPEATS = 5
DRY_RUN = False  # True: только вывести задания, без отправки и создания каталогов.

PROJECT_DIR = Path(__file__).resolve().parent
BINARY = PROJECT_DIR / "sequential"
OUTPUT_DIR = PROJECT_DIR / "metrics" / "polus"


def build_job(n, dims_pi):
    name = f"polus-{n}-1-1-sequential-dims_pi{int(dims_pi)}"
    params = [
        "--n", str(n),
        "--steps", str(STEPS),
        "--tau", str(TAU),
        "--log-level", "WARNING",
    ]
    if dims_pi:
        params.append("--dims_pi")
    command = " ".join(shlex.quote(arg) for arg in [
        "/polusfs/lsf/openmp/launchOpenMP.py",
        str(BINARY),
        *params,
    ])
    output_prefix = shlex.quote(str(OUTPUT_DIR / name))
    return f"""#!/bin/bash
#BSUB -J {name}
#BSUB -W 0:30
#BSUB -o {shlex.quote(str(OUTPUT_DIR / 'logs' / f'{name}-%J.out'))}
#BSUB -e {shlex.quote(str(OUTPUT_DIR / 'logs' / f'{name}-%J.err'))}
#BSUB -m "polus-c3-ib"
#BSUB -R "affinity[core(1)]"

set -e
source /polusfs/setenv/setup.SMPI
cd -- {shlex.quote(str(PROJECT_DIR))}
export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
for ((run = 1; run <= {REPEATS}; run++)); do
    printf 'Run %s/{REPEATS}\\n' "$run"
    {command} --json-outputfile {output_prefix}"-run${{run}}.json"
done
"""


def main():
    if len(sys.argv) != 1:
        print("Скрипт запускается без аргументов. Настройки находятся в начале файла.", file=sys.stderr)
        return 2

    total = len(N_VALUES) * len(DIMS_PI_VALUES)
    submitted = 0
    try:
        if not DRY_RUN:
            (OUTPUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
        for index, (n, dims_pi) in enumerate(product(N_VALUES, DIMS_PI_VALUES), start=1):
            script = build_job(n, dims_pi)
            if DRY_RUN:
                print(script, end="\n")
                continue
            print(f"[{index}/{total}] sequential: N={n}, C=1, T=1, dims_pi={dims_pi}, repeats={REPEATS}", flush=True)
            # source нужен и на узле отправки, чтобы bsub появился в PATH.
            subprocess.run(
                ["bash", "-c", "source /polusfs/setenv/setup.SMPI && exec bsub"],
                input=script,
                universal_newlines=True,
                check=True,
            )
            submitted += 1
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Отправка остановлена: {error}. Уже отправлено заданий: {submitted}.", file=sys.stderr)
        return 1

    if not DRY_RUN:
        print(f"Отправлено заданий: {submitted}. Результаты: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
