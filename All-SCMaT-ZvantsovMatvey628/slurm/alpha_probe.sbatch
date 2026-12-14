#!/bin/bash -l
#SBATCH --job-name=alpha-probe
#SBATCH --partition=high
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:03:00
#SBATCH --output=alpha-probe-%j.log

# Submit from a writable project directory: sbatch slurm/alpha_probe.sbatch
# Keep the log and alpha-probe-JOBID directory for inspection.
set -euo pipefail
module load mpi/mpich/4.3.0
cd -- "$SLURM_SUBMIT_DIR"
probe_dir="$SLURM_SUBMIT_DIR/alpha-probe-$SLURM_JOB_ID"
mkdir -- "$probe_dir"

printf 'Allocation: %s\nNodes: %s\nDirectory: %s\n' \
    "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" "$probe_dir"
module list
module show mpi/mpich/4.3.0
mpicxx -show
if command -v mpichversion >/dev/null 2>&1; then
    mpichversion
fi

cat > "$probe_dir/probe.cpp" <<'CPP'
#include <mpi.h>
#include <cstdio>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size, length, sum;
    char host[MPI_MAX_PROCESSOR_NAME];
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &length);
    MPI_Allreduce(&rank, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    std::printf("rank=%d size=%d host=%s sum=%d\n", rank, size, host, sum);
    std::fflush(stdout);
    const bool ok = size == 4 && sum == 6;
    MPI_Finalize();
    return ok ? 0 : 1;
}
CPP
mpicxx -O2 -std=c++11 "$probe_dir/probe.cpp" -o "$probe_dir/probe"

printf '\n=== Compute nodes and shared file access ===\n'
srun --mpi=none --nodes=2 --ntasks=2 --ntasks-per-node=1 \
    --cpu-bind=cores --label bash -c '
        set -e
        hostname
        lscpu
        free -h
        df -hT "$SLURM_SUBMIT_DIR" /tmp
        test -r "$1"
        test -x "$1"
        printf "Shared binary is accessible: %s\n" "$1"
    ' bash "$probe_dir/probe"

# Test both launchers even when the first fails. Each MPI test has a timeout;
# --kill-on-bad-exit also catches accidental groups of singleton MPI processes.
printf '\n=== Direct srun with PMI2 ===\n'
if timeout --kill-after=10s 45s srun --mpi=pmi2 --nodes=2 --ntasks=4 \
    --ntasks-per-node=2 --cpu-bind=cores --kill-on-bad-exit=1 \
    --label "$probe_dir/probe"; then
    direct_status=0
else
    direct_status=$?
fi
printf 'SRUN_PMI2_EXIT=%s\n' "$direct_status"

printf '\n=== MPICH Hydra with Slurm launcher ===\n'
if timeout --kill-after=10s 45s mpiexec -launcher slurm -n 4 -ppn 2 \
    "$probe_dir/probe"; then
    hydra_status=0
else
    hydra_status=$?
fi
printf 'HYDRA_SLURM_EXIT=%s\n' "$hydra_status"
printf '\nProbe complete: srun=%s hydra=%s\n' "$direct_status" "$hydra_status"
if (( direct_status != 0 && hydra_status != 0 )); then
    exit 1
fi
