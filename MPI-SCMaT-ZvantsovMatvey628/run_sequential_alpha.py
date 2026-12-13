#!/usr/bin/env python3
"""Последовательные задания для кластера «Альфа» / Slurm (Python >=3.9)."""

from itertools import product
from pathlib import Path

from slurm_jobs import build_job as build_slurm_job, submit_jobs


# Все настройки здесь. --dry-run выводит задания без отправки.
N_VALUES = (32, 64, 128, 256, 512)
STEPS = 20
TAU = 0.001
DIMS_PI_VALUES = (False, True)
REPEATS = 5
PARTITION = "high"
TIME_LIMIT = "00:15:00"  # high: максимум 15 минут; low: максимум 6 часов.
DRY_RUN = False

PROJECT_DIR = Path(__file__).resolve().parent
BINARY = PROJECT_DIR / "sequential"
OUTPUT_DIR = PROJECT_DIR / "metrics" / "alpha"


def build_job(n, dims_pi):
    return build_slurm_job(
        version="sequential", n=n, dims_pi=dims_pi,
        project_dir=PROJECT_DIR, binary=BINARY, output_dir=OUTPUT_DIR,
        partition=PARTITION, time_limit=TIME_LIMIT,
        steps=STEPS, tau=TAU, repeats=REPEATS,
    )


def main():
    jobs = (build_job(n, dims_pi)
            for n, dims_pi in product(N_VALUES, DIMS_PI_VALUES))
    return submit_jobs(jobs, binary=BINARY, output_dir=OUTPUT_DIR,
                       project_dir=PROJECT_DIR, dry_run=DRY_RUN)


if __name__ == "__main__":
    raise SystemExit(main())
