"""Общие генерация и отправка заданий для кластера «Альфа» (Python >=3.9)."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def build_job(*, version, n, dims_pi, project_dir, binary, output_dir,
              partition, time_limit, steps, tau, repeats, threads=1,
              nodes=1, tasks_per_node=1, use_smt=False, mpi_launcher="hydra",
              process_dims=None):
    """Вернуть bash-задание; все пути передаются абсолютными."""
    if version not in ("sequential", "openmp", "mpi", "mpi_openmp"):
        raise ValueError("Неизвестная версия решателя")
    uses_mpi = version in ("mpi", "mpi_openmp")
    if min(n, repeats, threads, nodes, tasks_per_node) < 1 or n < 2:
        raise ValueError("Размер сетки >=2; ресурсы и повторы должны быть положительными")
    if steps < 0 or tau <= 0:
        raise ValueError("STEPS >=0 и TAU >0")
    if not 1 <= nodes <= 5:
        raise ValueError("На кластере доступно от 1 до 5 узлов")
    capacity = 96 if use_smt else 48
    if threads * tasks_per_node > capacity:
        raise ValueError("Запрошено слишком много CPU на узел")
    if not uses_mpi and (nodes != 1 or tasks_per_node != 1):
        raise ValueError("Последовательная и OpenMP-версии используют один процесс на одном узле")
    if version in ("sequential", "mpi") and threads != 1:
        raise ValueError("Последовательная и MPI-версии используют один поток на процесс")
    if mpi_launcher not in ("hydra", "srun"):
        raise ValueError("MPI_LAUNCHER должен быть 'hydra' или 'srun'")

    # Запрет переносов строк также защищает блок директив #SBATCH.
    for value in (project_dir, binary, output_dir, partition, time_limit):
        if any(char in str(value) for char in ("\n", "\r", "\0")):
            raise ValueError("Пути и параметры Slurm не должны содержать переносы строк")
    if any("%" in str(path) for path in (project_dir, output_dir)):
        raise ValueError("Уберите % из путей: Slurm использует его в шаблонах логов")

    processes = nodes * tasks_per_node
    if uses_mpi:
        if not isinstance(process_dims, (tuple, list)) or len(process_dims) != 3:
            raise ValueError("Для MPI обязательно задать PX, PY и PZ")
        if any(type(value) is not int or not 1 <= value <= 2147483647
               for value in process_dims):
            raise ValueError("PX, PY и PZ должны быть целыми числами от 1 до INT_MAX")
        px, py, pz = process_dims
        if px * py * pz != processes:
            raise ValueError("PX * PY * PZ должно равняться числу MPI-процессов")
        if px > n + 1 or py > n or pz > n:
            raise ValueError("Разбиение MPI создаёт пустые блоки")
        resources = f"nodes{nodes}-ppn{tasks_per_node}-p{processes}-px{px}-py{py}-pz{pz}"
        if version == "mpi_openmp":
            resources += f"-t{threads}"
    else:
        cores = (threads + 1) // 2 if use_smt else threads
        resources = f"{cores}-{threads}"
    name = f"alpha-{n}-{resources}-{version}-smt{int(use_smt)}-dims_pi{int(dims_pi)}"
    params = [str(binary), "--n", str(n), "--steps", str(steps),
              "--tau", str(tau), "--log-level", "WARNING"]
    if uses_mpi:
        params += ["--px", str(px), "--py", str(py), "--pz", str(pz)]
    if dims_pi:
        params.append("--dims_pi" if version == "openmp" else "--dims-pi")

    binding = "threads" if use_smt else "cores"
    packed_openmp = version == "openmp" and use_smt
    # Reserve all hardware threads so the step's cgroup contains both siblings
    # of each core. The helper then narrows affinity to exactly T CPUs.
    cpus_per_task = 96 if packed_openmp else threads
    srun = ["srun", f"--nodes={nodes}", f"--ntasks={processes}",
            f"--ntasks-per-node={tasks_per_node}", f"--cpus-per-task={cpus_per_task}",
            f"--cpu-bind={'none' if packed_openmp else binding}", "--kill-on-bad-exit=1"]
    if uses_mpi and mpi_launcher == "hydra":
        rank_binding = "hwthread" if use_smt else "core"
        launcher = ["mpiexec", "-launcher", "slurm"]
        if version == "mpi_openmp":
            rank_binding += f":{threads}"
            launcher += ["-map-by", rank_binding]
        launcher += ["-bind-to", rank_binding, "-n", str(processes), "-ppn", str(tasks_per_node)]
    else:
        launcher = srun + ["--mpi=pmi2" if uses_mpi else "--mpi=none"]
    if packed_openmp:
        launcher += ["python3", str(Path(__file__).resolve()),
                     "--bind-openmp", "--threads", str(threads), "--"]
    command = shlex.join(launcher + params)
    output_prefix = shlex.quote(str(Path(output_dir) / name))
    module_setup = "module load mpi/mpich/4.3.0\n" if uses_mpi else ""
    return f"""#!/bin/bash -l
#SBATCH --job-name={name}
#SBATCH --partition={shlex.quote(partition)}
#SBATCH --time={shlex.quote(time_limit)}
#SBATCH --nodes={nodes}
#SBATCH --ntasks={processes}
#SBATCH --ntasks-per-node={tasks_per_node}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --hint={'multithread' if use_smt else 'nomultithread'}
#SBATCH --exclusive
#SBATCH --output={shlex.quote(str(Path(output_dir) / 'logs' / (name + '-%j.out')))}
#SBATCH --error={shlex.quote(str(Path(output_dir) / 'logs' / (name + '-%j.err')))}

set -euo pipefail
{module_setup}cd -- {shlex.quote(str(project_dir))}
export OMP_NUM_THREADS={threads}
export OMP_DYNAMIC=FALSE
export OMP_PLACES={binding}
export OMP_PROC_BIND=close
printf 'Job %s; nodes %s\\n' "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST"
printf '%s\\n' {shlex.quote('Parameters: --n ' + str(n) + ' --steps ' + str(steps) + ' --tau ' + str(tau) + ' repeats=' + str(repeats))}
for ((run = 1; run <= {repeats}; run++)); do
    printf 'Run %s/{repeats}\\n' "$run"
    printf '%s\\n' {shlex.quote('Command: ' + command)}
    {command} --json-outputfile {output_prefix}"-run${{run}}.json"
done
"""


def submit_jobs(jobs, *, binary, output_dir, project_dir, dry_run=False):
    """Проверить весь набор, затем отправить; при ошибке прекратить отправку."""
    parser = argparse.ArgumentParser(description="Настройки находятся в начале скрипта.")
    parser.add_argument("--dry-run", action="store_true",
                        help="вывести задания без отправки и создания каталогов")
    args = parser.parse_args()
    dry_run = dry_run or args.dry_run
    submitted = 0
    try:
        # Генератор полностью проверяется до первой отправки.
        scripts = list(jobs)
        if not scripts:
            raise ValueError("Набор заданий пуст")
        if dry_run:
            for script in scripts:
                print(script)
            return 0
        if not Path(binary).is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"Исполняемый файл не найден: {binary}. Сначала соберите его на кластере.")
        if shutil.which("sbatch") is None:
            raise ValueError("sbatch не найден. Запустите скрипт на head кластера.")
        (Path(output_dir) / "logs").mkdir(parents=True, exist_ok=True)
        for index, script in enumerate(scripts, start=1):
            result = subprocess.run(
                ["sbatch", "--parsable"], input=script, text=True,
                capture_output=True, check=True, cwd=project_dir,
            )
            submitted += 1
            print(f"[{index}/{len(scripts)}] Job {result.stdout.strip()}", flush=True)
            if result.stderr:
                print(result.stderr, end="", file=sys.stderr)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Отправка остановлена: {error}. Уже отправлено: {submitted}.", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, end="", file=sys.stderr)
        return 1
    print(f"Отправлено заданий: {submitted}. Результаты: {output_dir}")
    return 0


def select_smt_cpus(threads, allowed_cpus, topology_dir=Path("/sys/devices/system/cpu")):
    """Choose sibling pairs from allowed Linux CPUs, without assuming numbering."""
    if type(threads) is not int or not 1 <= threads <= 96:
        raise ValueError("OpenMP: число потоков должно быть от 1 до 96")
    cores = defaultdict(list)
    for cpu in sorted(allowed_cpus):
        topology = topology_dir / f"cpu{cpu}" / "topology"
        socket = int((topology / "physical_package_id").read_text())
        core = int((topology / "core_id").read_text())
        if socket < 0 or core < 0:
            raise ValueError("Ядро или сокет CPU не определены в sysfs")
        cores[socket, core].append(cpu)
    pairs = [(identity, cpus) for identity, cpus in sorted(cores.items()) if len(cpus) >= 2]
    if len(pairs) < threads // 2:
        raise ValueError("Недостаточно доступных пар SMT: проверьте выделение CPU в Slurm")
    chosen = [(identity, cpus[:2]) for identity, cpus in pairs[:threads // 2]]
    if threads % 2:
        used = {identity for identity, _ in chosen}
        remaining = [(identity, cpus) for identity, cpus in sorted(cores.items()) if identity not in used]
        if not remaining:
            raise ValueError("Недостаточно физических ядер для нечётного числа потоков")
        identity, cpus = remaining[0]
        chosen.append((identity, cpus[:1]))
    return chosen


def bind_openmp(threads, command):
    """Set and log the solver's CPU affinity and explicit OpenMP places."""
    if not command:
        raise ValueError("Не указана команда решателя")
    layout = select_smt_cpus(threads, os.sched_getaffinity(0))
    cpus = [cpu for _, siblings in layout for cpu in siblings]
    os.sched_setaffinity(0, cpus)
    actual = sorted(os.sched_getaffinity(0))
    if actual != sorted(cpus):
        raise ValueError("Фактическая маска CPU не совпадает с выбранной")
    os.environ.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE",
                      OMP_THREAD_LIMIT=str(threads), OMP_PROC_BIND="close",
                      OMP_PLACES=",".join("{" + str(cpu) + "}" for cpu in cpus))
    os.environ.pop("GOMP_CPU_AFFINITY", None)
    print(f"Affinity: threads={threads} physical_cores={len(layout)} allowed_cpus={actual}", flush=True)
    for (socket, core), siblings in layout:
        print(f"  socket={socket} core={core} cpus={siblings}", flush=True)
    print(f"OMP_PLACES={os.environ['OMP_PLACES']}; OMP_PROC_BIND=close", flush=True)
    print("Solver: " + shlex.join(command), flush=True)
    os.execvp(command[0], command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Внутренний запуск OpenMP с проверенной привязкой SMT.")
    parser.add_argument("--bind-openmp", action="store_true", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        bind_openmp(args.threads, command)
    except (OSError, ValueError) as error:
        print(f"Ошибка привязки OpenMP: {error}", file=sys.stderr)
        raise SystemExit(1)
