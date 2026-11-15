#!/usr/bin/env python3
"""OpenMP-задания для кластера «Альфа» / Slurm (Python >=3.9)."""

from itertools import product
from pathlib import Path

from slurm_jobs import build_job as build_slurm_job, submit_jobs


N_VALUES = (32, 64, 128, 256, 512)
T_VALUES = range(1, 41)  # Та же серия T=1...40, что и на Polus.
USE_SMT = True  # Ровно ceil(T/2) ядер, по два соседних аппаратных потока на ядро.
STEPS = 20
TAU = 0.001
DIMS_PI_VALUES = (False, True)
REPEATS = 5
PARTITION = "high"
TIME_LIMIT = "00:15:00"
DRY_RUN = False

PROJECT_DIR = Path(__file__).resolve().parent
BINARY = PROJECT_DIR / "openmp"
OUTPUT_DIR = PROJECT_DIR / "metrics" / "alpha"


def build_job(n, threads, dims_pi):
    return build_slurm_job(
        version="openmp", n=n, dims_pi=dims_pi, threads=threads, use_smt=USE_SMT,
        project_dir=PROJECT_DIR, binary=BINARY, output_dir=OUTPUT_DIR,
        partition=PARTITION, time_limit=TIME_LIMIT,
        steps=STEPS, tau=TAU, repeats=REPEATS,
    )


def main():
    jobs = (build_job(n, threads, dims_pi)
            for n, threads, dims_pi in product(N_VALUES, T_VALUES, DIMS_PI_VALUES))
    return submit_jobs(jobs, binary=BINARY, output_dir=OUTPUT_DIR,
                       project_dir=PROJECT_DIR, dry_run=DRY_RUN)


if __name__ == "__main__":
    raise SystemExit(main())
