#!/usr/bin/env python3
"""MPI-задания на 1–5 узлах кластера «Альфа» / Slurm (Python >=3.9)."""

from itertools import product
from pathlib import Path

from slurm_jobs import build_job as build_slurm_job, submit_jobs


N_VALUES = (32, 64, 128, 256, 512)
# (число узлов, процессов на узел, PX, PY, PZ).
# Все три размера заданы явно; один процесс на физическое ядро.
LAYOUTS = (
    (1, 1, 1, 1, 1), (1, 2, 2, 1, 1), (1, 4, 2, 2, 1),
    (1, 8, 2, 2, 2), (1, 16, 4, 2, 2), (1, 24, 4, 3, 2),
    (1, 32, 4, 4, 2), (1, 48, 4, 4, 3), (2, 24, 4, 4, 3),
    (2, 48, 6, 4, 4), (3, 48, 6, 6, 4), (4, 48, 8, 6, 4),
    (5, 48, 8, 6, 5),
)
MPI_LAUNCHER = "hydra"  # mpiexec -launcher slurm; "srun" включает --mpi=pmi2.
STEPS = 20
TAU = 0.001
DIMS_PI_VALUES = (False, True)
REPEATS = 5
PARTITION = "high"
TIME_LIMIT = "00:15:00"
DRY_RUN = False

PROJECT_DIR = Path(__file__).resolve().parent
BINARY = PROJECT_DIR / "mpi"
OUTPUT_DIR = PROJECT_DIR / "metrics" / "alpha"


def build_job(n, nodes, tasks_per_node, dims_pi, *, px, py, pz):
    return build_slurm_job(
        version="mpi", n=n, dims_pi=dims_pi,
        nodes=nodes, tasks_per_node=tasks_per_node, mpi_launcher=MPI_LAUNCHER,
        process_dims=(px, py, pz),
        project_dir=PROJECT_DIR, binary=BINARY, output_dir=OUTPUT_DIR,
        partition=PARTITION, time_limit=TIME_LIMIT,
        steps=STEPS, tau=TAU, repeats=REPEATS,
    )


def main():
    jobs = (build_job(n, nodes, tasks_per_node, dims_pi, px=px, py=py, pz=pz)
            for n, (nodes, tasks_per_node, px, py, pz), dims_pi
            in product(N_VALUES, LAYOUTS, DIMS_PI_VALUES))
    return submit_jobs(jobs, binary=BINARY, output_dir=OUTPUT_DIR,
                       project_dir=PROJECT_DIR, dry_run=DRY_RUN)


if __name__ == "__main__":
    raise SystemExit(main())
