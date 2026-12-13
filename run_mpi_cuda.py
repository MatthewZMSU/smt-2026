#!/usr/bin/env python3
"""Запуск серии для Task_GPU_2026.pdf на Polus через LSF (Python >=3.6)."""

import argparse
from contextlib import ExitStack
from itertools import product
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "metrics" / "polus-mpi-cuda"
SMPI_SETUP = "/polusfs/setenv/setup.SMPI"
OPENMP_LAUNCHER = "/polusfs/lsf/openmp/launchOpenMP.py"
N_ONE_GPU = 864
N_TWO_GPUS = 1088
STANDARD_SIZES = (128, 256, 512)
STEPS = 10
TAU = 0.0005
TIME_LIMIT = "0:05"
TWO_GPU_REQUEST = "num=2:mode=shared:mps=no:j_exclusive=yes"


class Mode(NamedTuple):
    binary: str
    ranks: int
    threads: int
    cores_per_rank: int
    layout: tuple
    gpus: int = 0


CPU_MODES = (
    Mode("sequential", 1, 1, 1, ()),
    Mode("openmp", 1, 160, 20, ()),
    Mode("mpi", 20, 1, 1, (5, 2, 2)),
    Mode("mpi_openmp", 20, 8, 1, (5, 2, 2)),
)
GPU_MODES = (
    Mode("mpi_cuda", 1, 1, 1, (1, 1, 1), 1),
    Mode("mpi_cuda", 2, 1, 1, (2, 1, 1), 2),
)

# On Polus, LSF dispatches a job requesting two dedicated GPUs on one host
# with both physical cards reserved for the job.
TWO_GPU_SETUP = r"""gpu_uuids=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
mapfile -t gpu_uuid <<< "$gpu_uuids"
if [[ ${#gpu_uuid[@]} != 2 || ${gpu_uuid[0]} != GPU-* || ${gpu_uuid[1]} != GPU-* ||
      ${gpu_uuid[0]} == "${gpu_uuid[1]}" ]]; then
    printf 'Expected two distinct physical GPU UUIDs; nvidia-smi returned:\n%s\n' "$gpu_uuids" >&2
    exit 1
fi
export POLUS_GPU_UUID_0="${gpu_uuid[0]}" POLUS_GPU_UUID_1="${gpu_uuid[1]}"
"""

BIND_GPU_BY_LOCAL_RANK = r"""case "${OMPI_COMM_WORLD_LOCAL_RANK:-}" in
    0) export CUDA_VISIBLE_DEVICES="${POLUS_GPU_UUID_0:?Missing UUID for rank 0}" ;;
    1) export CUDA_VISIBLE_DEVICES="${POLUS_GPU_UUID_1:?Missing UUID for rank 1}" ;;
    *) printf 'Expected a local MPI rank of 0 or 1, got %s\n' "${OMPI_COMM_WORLD_LOCAL_RANK:-unset}" >&2
       exit 1 ;;
esac
printf 'MPI local rank %s uses %s\n' "$OMPI_COMM_WORLD_LOCAL_RANK" "$CUDA_VISIBLE_DEVICES"
exec "$@"
"""


def command(mode, n, steps, tau, dims_pi):
    args = [str(PROJECT_DIR / mode.binary), "--n", str(n), "--steps", str(steps),
            "--tau", str(tau), "--log-level", "WARNING"]
    if dims_pi:
        args.append("--dims_pi" if mode.binary == "openmp" else "--dims-pi")
    for axis, parts in zip("xyz", mode.layout):
        args.extend(("--p" + axis, str(parts)))
    if mode.gpus == 2:
        args[:0] = ["mpiexec", "-x", "POLUS_GPU_UUID_0", "-x", "POLUS_GPU_UUID_1",
                    "bash", "-c", BIND_GPU_BY_LOCAL_RANK, "mpi_cuda"]
    elif mode.layout:
        args.insert(0, "mpiexec")
    elif mode.binary == "openmp":
        args.insert(0, OPENMP_LAUNCHER)
    return " ".join(shlex.quote(s) for s in args)


def build_job(mode, n, steps, tau, dims_pi, output_dir, smoke):
    name = f"polus-{mode.binary}-n{n}-p{mode.ranks}-t{mode.threads}-g{mode.gpus}-k{steps}-pi{int(dims_pi)}"
    stdout = shlex.quote(str(output_dir / "logs" / (name + "-%J.out")))
    stderr = shlex.quote(str(output_dir / "logs" / (name + "-%J.err")))
    prefix = shlex.quote(str(output_dir / name))
    gpu_request = f'#BSUB -gpu "num={mode.gpus}:mode=exclusive_process"\n' if mode.gpus else ""
    gpu_setup = ""
    if mode.gpus == 2:
        gpu_request = f'#BSUB -gpu "{TWO_GPU_REQUEST}"\n'
        gpu_setup = TWO_GPU_SETUP
    omp_binding = "export OMP_PLACES=threads OMP_PROC_BIND=close\n" if mode.threads > 1 else ""
    solver = command(mode, n, steps, tau, dims_pi)
    reference_run = ""
    if smoke:
        reference = Mode("mpi", mode.ranks, 1, 1, mode.layout)
        reference_run = f'{command(reference, n, steps, tau, dims_pi)} --json-outputfile "$prefix.ref.json"\n'
    return name, f"""#!/bin/bash
#BSUB -J {name}
#BSUB -q short
#BSUB -W {TIME_LIMIT}
#BSUB -n {mode.ranks}
#BSUB -R "span[hosts=1] affinity[core({mode.cores_per_rank}):cpubind=core]"
{gpu_request}#BSUB -o {stdout}
#BSUB -e {stderr}

set -e
source {shlex.quote(SMPI_SETUP)}
cd -- {shlex.quote(str(PROJECT_DIR))}
export OMP_NUM_THREADS={mode.threads} OMP_DYNAMIC=FALSE
{omp_binding}prefix={prefix}"-job${{LSB_JOBID:?LSF job ID is required}}"
{gpu_setup}# Keep solver diagnostics in the LSF log and write only timing to the file.
{{ time -p {solver} --json-outputfile "$prefix.json" 2>&3; }} 3>&2 2>"$prefix.time.txt"
{reference_run}"""


def compare_metrics(reference, actual, steps):
    if steps < 0:
        raise ValueError("Для сравнения число шагов должно быть неотрицательным")
    with open(reference) as file:
        expected = json.load(file)
    with open(actual) as file:
        measured = json.load(file)
    for name, layers in (("MPI", expected), ("CUDA", measured)):
        if not isinstance(layers, list):
            raise ValueError(f"В результатах {name} ожидается массив слоёв")
        if len(layers) != steps + 1:
            raise ValueError(f"Число слоёв {name} должно быть {steps + 1}, получено {len(layers)}")
    for step, (cpu, gpu) in enumerate(zip(expected, measured)):
        for name, layer in (("MPI", cpu), ("CUDA", gpu)):
            layer_step = layer.get("step") if isinstance(layer, dict) else None
            if type(layer_step) is not int or layer_step != step:
                raise ValueError(f"Ожидался слой {step} в результатах {name}, получено {layer_step!r}")
        for field in ("max_error", "mae", "rmse"):
            expected_value, actual_value = float(cpu[field]), float(gpu[field])
            # The original MPI solver writes six significant digits to JSON.
            if not (math.isfinite(expected_value) and math.isfinite(actual_value)
                    and math.isclose(expected_value, actual_value, rel_tol=6e-6, abs_tol=1e-12)):
                raise ValueError(f"Слой {step}, {field}: MPI={cpu[field]}, CUDA={gpu[field]}")
    print(f"Метрики MPI и CUDA совпали с учётом допуска для всех {len(measured)} слоёв.")


def configurations(args):
    if args.smoke:
        return [(mode, 32, dims_pi) for mode, dims_pi in product(GPU_MODES, (False, True))]
    cases = []
    if not args.standard_only:
        sizes = dict.fromkeys((args.n_one_gpu, args.n_two_gpus))
        if args.only != "cpu":
            cases.extend((mode, args.n_one_gpu, dims) for mode, dims in product(GPU_MODES, (False, True)))
            if args.n_two_gpus != args.n_one_gpu:
                cases.extend((GPU_MODES[1], args.n_two_gpus, dims) for dims in (False, True))
        if args.only != "cuda":
            cases.extend((mode, n, dims) for n, mode, dims in product(sizes, CPU_MODES, (False, True)))

    if args.only != "cpu":
        cases.extend((mode, n, dims) for n, mode, dims in product(STANDARD_SIZES, GPU_MODES, (False, True)))
    if args.only != "cuda":
        cases.extend((mode, n, dims) for n, mode, dims in product(STANDARD_SIZES, CPU_MODES, (False, True)))
    return list(dict.fromkeys(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="показать задания без отправки")
    parser.add_argument("--smoke", action="store_true", help="малые CUDA-запуски со сверкой против MPI")
    parser.add_argument("--only", choices=("all", "cuda", "cpu"), default="all")
    parser.add_argument("--standard-only", action="store_true", help="серия только для N = 128, 256, 512")
    parser.add_argument("--start-at", type=int, default=1,
                        help="номер первого задания в выбранной серии, начиная с 1")
    parser.add_argument("--n-one-gpu", type=int, default=N_ONE_GPU)
    parser.add_argument("--n-two-gpus", type=int, default=N_TWO_GPUS)
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="число шагов для запуска или сравнения JSON, по умолчанию %(default)s")
    parser.add_argument("--tau", type=float, default=TAU)
    parser.add_argument("--compare", nargs=2, metavar=("MPI_JSON", "CUDA_JSON"))
    args = parser.parse_args()

    completed = 0
    try:
        if args.compare:
            compare_metrics(*args.compare, args.steps)
            return 0
        if args.smoke and args.only != "all":
            raise ValueError("--smoke сам выбирает CUDA и эталонный MPI; уберите --only")
        if args.smoke and args.standard_only:
            raise ValueError("--smoke использует N = 32; уберите --standard-only")

        specs = configurations(args)
        total_jobs = len(specs)
        if not 1 <= args.start_at <= total_jobs:
            raise ValueError(f"--start-at должен быть от 1 до {total_jobs}")
        specs = specs[args.start_at - 1:]
        steps = 3 if args.smoke else args.steps
        if steps < 1 or any(n < 5 and not args.smoke for _, n, _ in specs):
            raise ValueError("Для серии нужны N >= 5 и положительное число шагов")
        if not math.isfinite(args.tau) or args.tau <= 0 or any(
                args.tau * n * math.sqrt(3) > 1 for _, n, _ in specs):
            raise ValueError("Шаг времени нарушает условие CFL для единичного куба")
        output_dir = OUTPUT_DIR / "smoke" if args.smoke else OUTPUT_DIR
        jobs = [(mode, *build_job(mode, n, steps, args.tau, dims, output_dir, args.smoke))
                for mode, n, dims in specs]
        if args.dry_run:
            for _, _, script in jobs:
                print(script)
            return 0

        required = {mode.binary for mode, _, _ in specs}
        if args.smoke:
            required.add("mpi")
        for binary in sorted(required):
            path = PROJECT_DIR / binary
            if not path.is_file() or not os.access(str(path), os.X_OK):
                raise OSError(f"Соберите исполняемый файл {path}: make -B {binary}")
        (output_dir / "logs").mkdir(parents=True, exist_ok=True)
        with ExitStack() as cleanup:
            job_id_dir = None
            if args.smoke:
                # The submit host and compute nodes share the output directory.
                job_id_dir = Path(cleanup.enter_context(
                    TemporaryDirectory(prefix=".job-ids-", dir=str(output_dir))))
            for mode, name, script in jobs:
                print(f"[{completed + args.start_at}/{total_jobs}] {name}", flush=True)
                if job_id_dir is not None:
                    job_id_file = job_id_dir / name
                    script += f'printf "%s\\n" "$LSB_JOBID" > {shlex.quote(str(job_id_file))}\n'
                bsub_options = ["-K"]
                if mode.gpus == 2:
                    bsub_options.extend(["-gpu", TWO_GPU_REQUEST])
                subprocess.run(
                    ["bash", "-c", 'source "$1" && shift && exec bsub "$@"',
                     "bash", SMPI_SETUP, *bsub_options],
                    input=script, universal_newlines=True, check=True,
                )
                if job_id_dir is not None:
                    job_id = job_id_file.read_text().strip()
                    if not job_id.isdecimal():
                        raise ValueError(f"Некорректный номер задания LSF для {name}: {job_id!r}")
                    prefix = output_dir / f"{name}-job{job_id}"
                    compare_metrics(f"{prefix}.ref.json", f"{prefix}.json", steps)
                completed += 1
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Серия остановлена ({error}). Успешно завершено заданий: {completed}.", file=sys.stderr)
        return 1

    print(f"Завершено заданий: {completed}. Результаты: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
