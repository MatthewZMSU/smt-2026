"""MPI integration checks against the independent reference in tests/reference.py.

Run explicitly via make test-mpi; the default sequential suite needs no MPI.
SMT_MPI_LAUNCHER may override the launcher, e.g. '["mpiexec", "--oversubscribe"]'.
"""
import json
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from harness import arguments, run, validate
import test_solver


def command(processes, process_dims=()):
    launcher = json.loads(os.environ.get('SMT_MPI_LAUNCHER', '["mpiexec"]'))
    if not isinstance(launcher, list) or not launcher or any(
            not isinstance(arg, str) for arg in launcher):
        raise ValueError('SMT_MPI_LAUNCHER must be a nonempty JSON string array')
    dimensions = [arg for key, value in zip(('--px', '--py', '--pz'), process_dims)
                  for arg in (key, str(value))]
    return json.dumps(launcher + ['-n', str(processes), str(Path('./mpi').resolve())]
                      + dimensions)


class MPIInterfaceTests(test_solver.SequentialSolverTests):
    """Apply the shared numerical and CLI checks to a parallel solver."""

    def setUp(self):
        environment = patch.dict(os.environ, SMT_COMMAND=command(4, (2, 2, 1)))
        environment.start()
        self.addCleanup(environment.stop)

    def test_dims_pi_alias(self):
        args = arguments(dims_pi=True)
        args[args.index('--dims-pi')] = '--dims_pi'
        process, payload = run(args)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), '')
        validate(payload, dims_pi=True)

    def test_output_write_failure(self):
        # Opening /dev/full succeeds, but flushing JSON fails on rank 0.
        self.check_rejected(arguments(), outputfile='/dev/full')


class MPISolverTests(unittest.TestCase):
    def check(self, process_dims, n, steps, dims_pi=False):
        with patch.dict(os.environ, SMT_COMMAND=command(math.prod(process_dims), process_dims)):
            process, payload = run(arguments(n=n, steps=steps, dims_pi=dims_pi))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), '')
        return validate(payload, n=n, steps=steps, dims_pi=dims_pi)

    def test_decomposition_and_periodic_halos(self):
        # Odd process counts, 2D and 3D process grids, and uneven local blocks.
        for process_dims in ((1, 1, 1), (3, 1, 1), (2, 2, 1), (2, 2, 2),
                             (4, 1, 1), (1, 4, 1), (1, 1, 4),
                             (2, 4, 1), (1, 2, 4), (4, 1, 2)):
            for n, dims_pi in ((7, False), (8, True)):
                with self.subTest(process_dims=process_dims, n=n, dims_pi=dims_pi):
                    self.check(process_dims, n, 20, dims_pi)

    def test_initial_and_first_layer(self):
        for steps in (0, 1):
            for dims_pi in (False, True):
                with self.subTest(steps=steps, dims_pi=dims_pi):
                    self.check((2, 2, 2), 7, steps, dims_pi)

    def test_single_node_block_width(self):
        # N=2 has an almost zero field: retain it as a smallest-grid check.
        self.check((2, 2, 2), 2, 5)
        # A 3x3x1 process grid at N=4 has single-node blocks along periodic Y
        # and a nonzero field, so missing/incorrect halos affect the metrics.
        for process_dims in ((3, 3, 1), (1, 3, 3)):
            for dims_pi in (False, True):
                with self.subTest(process_dims=process_dims, dims_pi=dims_pi):
                    self.check(process_dims, 4, 5, dims_pi)

    def test_requested_axis_order(self):
        args = arguments()
        args[args.index('--log-level') + 1] = 'INFO'
        with patch.dict(os.environ, SMT_COMMAND=command(8, (1, 4, 2))):
            process, payload = run(args)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn('Process grid: 1x4x2', process.stdout)
        validate(payload)


class MPIConfigurationTests(unittest.TestCase):
    def check_rejected(self, processes, dims, diagnostic, *, n=7):
        with patch.dict(os.environ, SMT_COMMAND=command(processes)):
            process, payload = run(arguments(n=n, steps=0) + dims)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn(diagnostic, process.stderr)
        self.assertIsNone(payload)

    def test_all_dimensions_required(self):
        keys = ('--px', '--py', '--pz')
        # Every incomplete subset, including no dimensions and just one axis.
        for mask in range(7):
            dims = [arg for axis, key in enumerate(keys) if mask & (1 << axis)
                    for arg in (key, '1')]
            missing = next(key for key in keys if key not in dims)
            with self.subTest(dims=dims):
                self.check_rejected(1, dims, missing + ' is required')

    def test_invalid_dimensions(self):
        for key in ('--px', '--py', '--pz'):
            for value in ('0', '-1', '1.5', 'abc', '', '2147483648',
                          '999999999999999999999999999'):
                dims = ['--px', '1', '--py', '1', '--pz', '1']
                dims[dims.index(key) + 1] = value
                with self.subTest(key=key, value=value):
                    self.check_rejected(1, dims, key)

    def test_missing_dimension_values(self):
        for key in ('--px', '--py', '--pz'):
            with self.subTest(key=key):
                self.check_rejected(1, ['--px', '1', '--py', '1', '--pz', '1', key],
                                    'Missing value for ' + key)

    def test_dimension_product(self):
        for process_dims in ((1, 1, 1), (2, 2, 2), (3, 1, 1),
                             (2147483647, 2147483647, 2147483647)):
            dims = [arg for key, value in zip(('--px', '--py', '--pz'), process_dims)
                    for arg in (key, str(value))]
            with self.subTest(process_dims=process_dims):
                self.check_rejected(4, dims, 'must equal the MPI process count (4)')

    def test_empty_blocks_rejected(self):
        for process_dims in ((5, 1, 1), (1, 5, 1), (1, 1, 5)):
            dims = [arg for key, value in zip(('--px', '--py', '--pz'), process_dims)
                    for arg in (key, str(value))]
            with self.subTest(process_dims=process_dims):
                self.check_rejected(5, dims, 'empty blocks', n=2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
