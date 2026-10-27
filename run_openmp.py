#!/usr/bin/env python3
"""Отправить OpenMP-задания для всех N и T в LSF на Polus."""

from pathlib import Path
import shlex
import subprocess
import sys


# Все настройки задаются здесь; аргументы командной строки не нужны.
N_VALUES = (32, 64, 128, 256, 512)
T_VALUES = range(1, 41)
STEPS = 20
TAU = 0.001
DIMS_PI = False
DRY_RUN = False  # True: только вывести задания, без отправки и создания каталогов.

PROJECT_DIR = Path(__file__).resolve().parent
BINARY = PROJECT_DIR / "openmp"
OUTPUT_DIR = PROJECT_DIR / "metrics" / "polus"


def build_job(n, threads):
    cores = (threads + 1) // 2  # ceil(T / 2): максимум два потока на ядро.
    name = f"polus-{n}-{cores}-{threads}-openmp"
    params = [
        "--n", str(n),
        "--steps", str(STEPS),
        "--tau", str(TAU),
        "--json-outputfile", str(OUTPUT_DIR / f"{name}.json"),
        "--log-level", "WARNING",
    ]
    if DIMS_PI:
        params.append("--dims_pi")
    command = shlex.join([
        "/polusfs/lsf/openmp/launchOpenMP.py",
        str(BINARY),
        *params,
    ])
    return f"""#!/bin/bash
#BSUB -J {name}
#BSUB -W 0:30
#BSUB -o {shlex.quote(str(OUTPUT_DIR / 'logs' / f'{name}-%J.out'))}
#BSUB -e {shlex.quote(str(OUTPUT_DIR / 'logs' / f'{name}-%J.err'))}
#BSUB -m "polus-c3-ib"
#BSUB -R "affinity[core({cores})]"

set -e
source /polusfs/setenv/setup.SMPI
cd -- {shlex.quote(str(PROJECT_DIR))}
export OMP_NUM_THREADS={threads}
export OMP_DYNAMIC=FALSE
exec {command}
"""


def main():
    if len(sys.argv) != 1:
        print("Скрипт запускается без аргументов. Настройки находятся в начале файла.", file=sys.stderr)
        return 2

    total = len(N_VALUES) * len(T_VALUES)
    submitted = 0
    try:
        if not DRY_RUN:
            (OUTPUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
        for n in N_VALUES:
            for threads in T_VALUES:
                script = build_job(n, threads)
                if DRY_RUN:
                    print(script, end="\n")
                    continue
                cores = (threads + 1) // 2
                print(f"[{submitted + 1}/{total}] openmp: N={n}, C={cores}, T={threads}", flush=True)
                # source нужен и на узле отправки, чтобы bsub появился в PATH.
                subprocess.run(
                    ["bash", "-c", "source /polusfs/setenv/setup.SMPI && exec bsub"],
                    input=script,
                    text=True,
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
