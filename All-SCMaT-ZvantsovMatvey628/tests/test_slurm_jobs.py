"""Проверки отправки и исполнения Slurm-заданий без доступа к кластеру."""

from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_mpi_alpha
import run_mpi_openmp_alpha
import run_openmp_alpha
import run_sequential_alpha
import slurm_jobs


class SlurmJobsTests(unittest.TestCase):
    def test_default_sweeps_and_bash_syntax(self):
        scripts = [run_sequential_alpha.build_job(n, dims)
                   for n in run_sequential_alpha.N_VALUES for dims in (False, True)]
        scripts += [run_openmp_alpha.build_job(n, threads, dims)
                    for n in run_openmp_alpha.N_VALUES
                    for threads in run_openmp_alpha.T_VALUES for dims in (False, True)]
        scripts += [run_mpi_alpha.build_job(n, nodes, ppn, dims, px=px, py=py, pz=pz)
                    for n in run_mpi_alpha.N_VALUES
                    for nodes, ppn, px, py, pz in run_mpi_alpha.LAYOUTS
                    for dims in (False, True)]
        self.assertEqual(len(scripts), 540)
        names = [next(line for line in script.splitlines()
                      if line.startswith("#SBATCH --job-name=")) for script in scripts]
        self.assertEqual(len(set(names)), len(scripts))
        # Check each resource configuration; also check both geometries and edge N.
        for script in (scripts[0], scripts[9], scripts[10], scripts[409],
                       *scripts[410:436], scripts[-1]):
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        self.assertIn("#SBATCH --hint=multithread", scripts[409])
        self.assertIn("#SBATCH --cpus-per-task=96", scripts[409])
        self.assertIn("--bind-openmp --threads 40", scripts[409])
        self.assertIn("--cpu-bind=none", scripts[409])
        self.assertIn("alpha-512-20-40-openmp-smt1", scripts[409])
        self.assertIn("#SBATCH --nodes=5", scripts[-1])
        self.assertIn("-n 240 -ppn 48", scripts[-1])
        self.assertIn("--px 8 --py 6 --pz 5", scripts[-1])
        self.assertIn("--dims-pi", scripts[-1])
        self.assertNotIn("--dims_pi", scripts[-1])

    def test_resource_limits(self):
        with self.assertRaises(ValueError):
            run_openmp_alpha.build_job(32, 97, False)
        with patch.object(run_openmp_alpha, "USE_SMT", False), self.assertRaises(ValueError):
            run_openmp_alpha.build_job(32, 49, False)
        with self.assertRaises(ValueError):
            run_mpi_alpha.build_job(32, 6, 48, False, px=8, py=6, pz=6)
        with self.assertRaises(ValueError):
            run_mpi_alpha.build_job(32, 1, 49, False, px=7, py=7, pz=1)

    def test_hybrid_sweep_and_binding(self):
        runner = run_mpi_openmp_alpha
        with patch.object(sys, "argv", ["runner", "--dry-run"]), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(runner.main(), 0)
        scripts = ["#!/bin/bash" + body for body in output.getvalue().split("#!/bin/bash")[1:]]
        cases = list(product((32, 64, 128, 256, 512), (1, 2, 4, 8), (0, 1)))
        self.assertEqual(len(scripts), len(cases))
        for script, (n, processes, dims) in zip(scripts, cases):
            with self.subTest(n=n, processes=processes, dims=dims):
                subprocess.run(["bash", "-n"], input=script, text=True, check=True)
                self.assertIn(f"#SBATCH --job-name=alpha-{n}-nodes1-ppn{processes}-p{processes}-", script)
                self.assertIn(f"-t4-mpi_openmp-smt0-dims_pi{dims}", script)
                self.assertIn("#SBATCH --cpus-per-task=4\n", script)
                self.assertIn("#SBATCH --hint=nomultithread\n", script)
                self.assertIn("export OMP_NUM_THREADS=4\n", script)
                self.assertIn("export OMP_PLACES=cores\n", script)
                self.assertIn(f"-map-by core:4 -bind-to core:4 -n {processes} -ppn {processes}", script)
                self.assertIn(f"--n {n} --steps 20", script)
                self.assertEqual("--dims-pi" in script, bool(dims))

        with patch.object(runner, "MPI_LAUNCHER", "srun"):
            script = runner.build_job(128, (2, 2, 2), False)
        self.assertIn("--ntasks=8 --ntasks-per-node=8 --cpus-per-task=4 --cpu-bind=cores", script)
        self.assertIn("--kill-on-bad-exit=1 --mpi=pmi2", script)

    def test_srun_mpi_and_smt_options(self):
        script = run_sequential_alpha.build_job(32, True)
        self.assertIn("--dims-pi", script)
        self.assertNotIn("--dims_pi", script)
        with patch.object(run_mpi_alpha, "MPI_LAUNCHER", "srun"):
            script = run_mpi_alpha.build_job(32, 2, 24, True, px=4, py=4, pz=3)
        self.assertIn("--mpi=pmi2", script)
        self.assertIn("--ntasks=48", script)
        self.assertIn("--dims-pi", script)
        self.assertNotIn("--dims_pi", script)
        with patch.object(run_openmp_alpha, "USE_SMT", True):
            script = run_openmp_alpha.build_job(32, 96, False)
        self.assertIn("#SBATCH --hint=multithread", script)
        self.assertIn("export OMP_PLACES=threads", script)

    def test_smt_selection_uses_topology_and_handles_odd_threads(self):
        with tempfile.TemporaryDirectory() as directory:
            topology_dir = Path(directory)
            # CPUs are deliberately non-contiguous; core IDs repeat by socket.
            for cpu, socket, core in ((9, 0, 3), (41, 0, 3), (4, 1, 3),
                                      (77, 1, 3), (13, 1, 5), (88, 1, 5)):
                topology = topology_dir / f"cpu{cpu}" / "topology"
                topology.mkdir(parents=True)
                (topology / "physical_package_id").write_text(str(socket))
                (topology / "core_id").write_text(str(core))
            allowed = {4, 9, 13, 41, 77, 88}
            self.assertEqual(slurm_jobs.select_smt_cpus(3, allowed, topology_dir),
                             [((0, 3), [9, 41]), ((1, 3), [4])])
            self.assertEqual(slurm_jobs.select_smt_cpus(4, allowed, topology_dir),
                             [((0, 3), [9, 41]), ((1, 3), [4, 77])])
            # An incomplete pair must not silently become two separate cores.
            with self.assertRaisesRegex(ValueError, "пар SMT"):
                slurm_jobs.select_smt_cpus(4, {4, 9, 41}, topology_dir)
            with self.assertRaisesRegex(ValueError, "нечётного"):
                slurm_jobs.select_smt_cpus(3, {9, 41}, topology_dir)

    def test_smt_helper_executes_with_exact_affinity_and_places(self):
        self.check_helper_affinity(1)

    def test_smt_helper_executes_on_sibling_pairs(self):
        try:
            slurm_jobs.select_smt_cpus(3, os.sched_getaffinity(0))
        except (OSError, ValueError):
            self.skipTest("Host does not expose enough SMT siblings")
        self.check_helper_affinity(3)

    def check_helper_affinity(self, threads):
        expected = slurm_jobs.select_smt_cpus(threads, os.sched_getaffinity(0))
        cpus = [cpu for _, siblings in expected for cpu in siblings]
        probe = ("import json,os; print(json.dumps(dict(affinity=sorted(os.sched_getaffinity(0)), "
                 "places=os.environ['OMP_PLACES'], threads=os.environ['OMP_NUM_THREADS'], "
                 "limit=os.environ['OMP_THREAD_LIMIT'], dynamic=os.environ['OMP_DYNAMIC'])))")
        result = subprocess.run([sys.executable, str(Path(slurm_jobs.__file__).resolve()),
                                 "--bind-openmp", "--threads", str(threads), "--",
                                 sys.executable, "-c", probe], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(data['affinity'], sorted(cpus))
        self.assertEqual(data['places'], ','.join('{' + str(cpu) + '}' for cpu in cpus))
        self.assertEqual(data['threads'], str(threads))
        self.assertEqual(data['limit'], str(threads))
        self.assertEqual(data['dynamic'], 'FALSE')
        self.assertIn(f'physical_cores={(threads + 1) // 2}', result.stdout)

    def test_mpi_process_grid_validation(self):
        settings = dict(
            version="mpi", n=7, dims_pi=False, tasks_per_node=4,
            project_dir=Path.cwd(), binary=Path.cwd() / "mpi",
            output_dir=Path.cwd() / "metrics" / "alpha", partition="high",
            time_limit="00:15:00", steps=2, tau=.001, repeats=1)
        with self.assertRaisesRegex(ValueError, "обязательно"):
            slurm_jobs.build_job(**settings)
        for dims in ((1, 1), (1, 1, 1, 4), (None, 2, 2), (0, 2, 2),
                     (-1, 2, 2), (True, 2, 2), (1.0, 2, 2), (1, 1, 1),
                     (2, 2, 2), (2147483648, 1, 1)):
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                slurm_jobs.build_job(**settings, process_dims=dims)
        settings['n'] = 2
        for dims in ((4, 1, 1), (1, 4, 1), (1, 1, 4)):
            with self.subTest(dims=dims), self.assertRaisesRegex(ValueError, "пустые"):
                slurm_jobs.build_job(**settings, process_dims=dims)

    def test_mpi_grid_is_passed_and_output_names_are_distinct(self):
        scripts = [run_mpi_alpha.build_job(7, 1, 4, False, px=px, py=py, pz=pz)
                   for px, py, pz in ((4, 1, 1), (1, 4, 1), (1, 1, 4))]
        self.assertIn('--px 4 --py 1 --pz 1', scripts[0])
        self.assertIn('--px 1 --py 4 --pz 1', scripts[1])
        self.assertIn('--px 1 --py 1 --pz 4', scripts[2])
        outputs = [next(line for line in script.splitlines()
                        if '--json-outputfile' in line) for script in scripts]
        for output, dimensions in zip(outputs, ('px4-py1-pz1', 'px1-py4-pz1', 'px1-py1-pz4')):
            self.assertIn(dimensions + '-mpi-', output)

    def test_dry_run_has_no_side_effects(self):
        for runner in (run_sequential_alpha, run_openmp_alpha, run_mpi_alpha):
            with self.subTest(runner=runner.__name__), \
                    patch.object(sys, "argv", ["runner", "--dry-run"]), \
                    patch("slurm_jobs.subprocess.run") as submit, \
                    patch("slurm_jobs.Path.mkdir") as mkdir, \
                    redirect_stdout(io.StringIO()) as output:
                self.assertEqual(runner.main(), 0)
                self.assertIn("#SBATCH", output.getvalue())
                submit.assert_not_called()
                mkdir.assert_not_called()

    def test_invalid_later_job_prevents_all_submissions(self):
        def jobs():
            yield run_sequential_alpha.build_job(32, False)
            yield run_openmp_alpha.build_job(32, 100, False)

        with patch.object(sys, "argv", ["runner"]), \
                patch("slurm_jobs.subprocess.run") as submit, \
                redirect_stderr(io.StringIO()):
            status = slurm_jobs.submit_jobs(
                jobs(), binary=Path(sys.executable), output_dir=Path("unused"),
                project_dir=Path.cwd())
        self.assertEqual(status, 1)
        submit.assert_not_called()

    def test_failed_submission_stops_sweep(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sys, "argv", ["runner"]), \
                patch("slurm_jobs.shutil.which", return_value="/mock/sbatch"), \
                patch("slurm_jobs.subprocess.run", side_effect=[
                    subprocess.CompletedProcess([], 0, "123\n", ""),
                    subprocess.CalledProcessError(1, "sbatch", stderr="queue limit\n"),
                ]) as submit, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()) as errors:
            status = slurm_jobs.submit_jobs(
                ["job1", "job2", "job3"], binary=Path(sys.executable),
                output_dir=Path(directory), project_dir=Path(directory))
        self.assertEqual(status, 1)
        self.assertEqual(submit.call_count, 2)
        self.assertEqual(submit.call_args.args[0], ["sbatch", "--parsable"])
        self.assertIn("Уже отправлено: 1", errors.getvalue())
        self.assertIn("queue limit", errors.getvalue())

    def test_repeats_quoting_and_failure_stop(self):
        with tempfile.TemporaryDirectory(prefix="alpha jobs '") as directory:
            root = Path(directory)
            solver = root / "solver"
            solver.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
output = pathlib.Path(sys.argv[sys.argv.index('--json-outputfile') + 1])
output.write_text(json.dumps({'args': sys.argv[1:], 'threads': os.environ['OMP_NUM_THREADS']}))
sys.exit(7 if os.environ.get('FAIL_RUN2') and output.name.endswith('-run2.json') else 0)
''')
            solver.chmod(0o755)
            srun = root / "srun"
            srun.write_text('''#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
while args[0].startswith('--'):
    args.pop(0)
os.execv(args[0], args)
''')
            srun.chmod(0o755)
            output_dir = root / "metrics"
            output_dir.mkdir()
            settings = dict(
                version="openmp", n=7, dims_pi=True, threads=3,
                project_dir=root, binary=solver, output_dir=output_dir,
                partition="high", time_limit="00:15:00", steps=2, tau=.001,
                repeats=5)
            script = slurm_jobs.build_job(**settings)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'],
                       SLURM_JOB_ID="123", SLURM_JOB_NODELIST="pg4")
            result = subprocess.run(["bash"], input=script, text=True, env=env,
                                    capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs = sorted(output_dir.glob("*.json"))
            self.assertEqual(len(outputs), 5)
            payload = json.loads(outputs[0].read_text())
            self.assertEqual(payload['threads'], '3')
            self.assertIn('--dims_pi', payload['args'])
            self.assertIn('Run 5/5', result.stdout)
            # New output directory: ensure run3 is never reached after run2 fails.
            failed_dir = root / "failed"
            failed_dir.mkdir()
            settings['output_dir'] = failed_dir
            script = slurm_jobs.build_job(**settings)
            env['FAIL_RUN2'] = '1'
            result = subprocess.run(["bash"], input=script, text=True, env=env,
                                    capture_output=True)
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(len(list(failed_dir.glob("*.json"))), 2)
            self.assertNotIn('Run 3/5', result.stdout)


if __name__ == "__main__":
    unittest.main()
