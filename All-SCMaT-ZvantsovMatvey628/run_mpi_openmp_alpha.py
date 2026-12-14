#!/usr/bin/env python3
"""Гибридная серия MPI+OpenMP для «Альфы» / Slurm с сетками от 32 до 512."""

from itertools import product
from pathlib import Path

from slurm_jobs import build_job as build_slurm_job, submit_jobs


N_VALUES = (32, 64, 128, 256, 512)
# (PX, PY, PZ). Все процессы размещаются на одном узле.
PROCESS_GRIDS = ((1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2))
THREADS = 4
MPI_LAUNCHER = "hydra"
STEPS = 20
TAU = 0.001
DIMS_PI_VALUES = (False, True)
REPEATS = 5
PARTITION = "high"
TIME_LIMIT = "00:15:00"
DRY_RUN = False

PROJECT_DIR = Path(__file__).resolve().parent
BINARY = PROJECT_DIR / "mpi_openmp"
OUTPUT_DIR = PROJECT_DIR / "metrics" / "alpha"


def build_job(n, process_dims, dims_pi):
    px, py, pz = process_dims
    return build_slurm_job(
        version="mpi_openmp", n=n, dims_pi=dims_pi,
        threads=THREADS, tasks_per_node=px * py * pz, mpi_launcher=MPI_LAUNCHER,
        process_dims=process_dims, project_dir=PROJECT_DIR, binary=BINARY,
        output_dir=OUTPUT_DIR, partition=PARTITION, time_limit=TIME_LIMIT,
        steps=STEPS, tau=TAU, repeats=REPEATS,
    )


def main():
    jobs = (build_job(n, process_dims, dims_pi)
            for n, process_dims, dims_pi in product(N_VALUES, PROCESS_GRIDS, DIMS_PI_VALUES))
    return submit_jobs(jobs, binary=BINARY, output_dir=OUTPUT_DIR,
                       project_dir=PROJECT_DIR, dry_run=DRY_RUN)


if __name__ == "__main__":
    raise SystemExit(main())
