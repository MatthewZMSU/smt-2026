import math
import unittest

from harness import arguments, run, validate
from reference import MODES, errors, initial, solve


class OracleTests(unittest.TestCase):
    def test_discrete_eigenmode(self):
        # Verify the oracle independently for all eight variants and every layer.
        n, dt, lengths = 9, .01, (1., 1.7, 2.3)
        for v, modes in MODES.items():
            lam = sum(4*(n/l)**2 * math.sin(m*math.pi/(2*n))**2
                      for m, l in zip(modes, lengths))
            theta = 2*math.asin(dt*math.sqrt(lam)/2)
            for step, field in enumerate(solve(v, n, lengths, dt, 20)):
                for i in range(n+1):
                    for j in range(n+1):
                        for k in range(n+1):
                            expected = initial(v, n, i, j, k)*math.cos(step*theta)
                            self.assertAlmostEqual(field[(i*(n+1)+j)*(n+1)+k], expected, places=12)

    def test_second_order(self):
        for v in MODES:
            results = []
            for n in (12, 24):
                dt, steps = .2/n, n
                field = solve(v, n, (1., 1., 1.), dt, steps)[-1]
                results.append(errors(field, v, n, (1., 1., 1.), .2))
            self.assertGreater(results[0]/results[1], 3.2)
            self.assertLess(results[0]/results[1], 4.8)


class SequentialSolverTests(unittest.TestCase):
    def check(self, n=7, tau=.01, steps=3, dims_pi=False):
        process, payload = run(arguments(n, tau, steps, dims_pi))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), '', 'WARNING mode emitted unexpected output')
        return validate(payload, n, tau, steps, dims_pi)

    def check_rejected(self, args, **kwargs):
        process, _ = run(args, **kwargs)
        self.assertNotEqual(process.returncode, 0, f'accepted invalid arguments: {args!r}')
        self.assertTrue(process.stderr.strip(),
                        f'missing error diagnostic in stderr: {args!r}; '
                        f'exit={process.returncode}, stdout={process.stdout!r}')

    def test_twenty_steps_both_geometries(self):
        for dims_pi in (False, True):
            with self.subTest(dims_pi=dims_pi):
                self.check(steps=20, dims_pi=dims_pi)

    def test_small_odd_even_and_first_layers(self):
        for dims_pi in (False, True):
            for n in (2, 3, 4, 7, 8, 9):
                for steps in (1, 2, 5):
                    with self.subTest(n=n, steps=steps, dims_pi=dims_pi):
                        self.check(n=n, steps=steps, dims_pi=dims_pi)

    def test_zero_steps_returns_only_initial_layer(self):
        # Do not accept an extra first layer or hide the known regression.
        for dims_pi in (False, True):
            with self.subTest(dims_pi=dims_pi):
                self.check(steps=0, dims_pi=dims_pi)

    def test_default_tau_and_steps(self):
        process, payload = run(['--n', '7', '--log-level', 'WARNING'])
        self.assertEqual(process.returncode, 0, process.stderr)
        validate(payload, n=7, tau=.001, steps=20)

    def test_cfl(self):
        for dims_pi in (False, True):
            length = math.pi if dims_pi else 1.
            limit = length / (8 * math.sqrt(3))
            # Keep clear of the boundary to avoid differing rounding of
            # algebraically equivalent CFL expressions in C++ and Python.
            for factor in (.99, 1 - 1e-12):
                with self.subTest(dims_pi=dims_pi, factor=factor):
                    self.check(n=8, tau=limit*factor, steps=20, dims_pi=dims_pi)
            with self.subTest(dims_pi=dims_pi, unstable=True):
                self.check_rejected(arguments(n=8, tau=limit*(1 + 1e-12), dims_pi=dims_pi))

    def test_small_tau(self):
        for dims_pi in (False, True):
            with self.subTest(dims_pi=dims_pi):
                self.check(tau=1e-10, dims_pi=dims_pi)

    def test_refinement(self):
        for dims_pi in (False, True):
            length = math.pi if dims_pi else 1.
            results = []
            for n in (12, 24):
                # Fixed physical final time within each geometry.
                data = self.check(n=n, tau=.2*length/n, steps=n, dims_pi=dims_pi)
                results.append(data[-1]['max_error'])
            with self.subTest(dims_pi=dims_pi):
                self.assertGreater(results[0]/results[1], 3.2)
                self.assertLess(results[0]/results[1], 4.8)

    def test_invalid_grid_size(self):
        for value in ('0', '1', '-1', '2.5', 'abc', '999999999999999999999999999'):
            with self.subTest(n=value):
                args = arguments()
                args[args.index('--n') + 1] = value
                self.check_rejected(args)

    def test_invalid_arguments(self):
        cases = [('--steps', value) for value in ('-1', '1.5', 'abc', '999999999999999999999999999')]
        cases += [('--tau', value) for value in ('0', '-1', 'nan', 'inf', '-inf', 'abc', '0.01junk', '1e309', '1')]
        cases += [('--log-level', 'INVALID'), ('--unknown', '1'), ('--variant', '4'), ('--dt', '.01')]
        for key, value in cases:
            args = arguments()
            if key in args:
                args[args.index(key) + 1] = value
            else:
                args += [key, value]
            with self.subTest(key=key, value=value):
                self.check_rejected(args)

    def test_missing_values(self):
        for key in ('--n', '--steps', '--tau', '--log-level', '--json-outputfile'):
            with self.subTest(key=key):
                self.check_rejected(arguments() + [key])

    def test_missing_outputfile(self):
        self.check_rejected(arguments(), outputfile=None)

    def test_unwritable_outputfile(self):
        for path in ('missing/metrics.json', '.'):
            with self.subTest(path=path):
                self.check_rejected(arguments(), outputfile=path)

    def test_log_levels(self):
        for level in ('DEBUG', 'INFO', 'WARNING'):
            with self.subTest(level=level):
                args = arguments()
                args[args.index('--log-level') + 1] = level
                process, payload = run(args)
                self.assertEqual(process.returncode, 0, process.stderr)
                validate(payload)
                self.assertEqual(bool(process.stdout.strip()), level != 'WARNING')

    def test_help(self):
        process, payload = run(['--help'], outputfile=None)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn('Options:', process.stdout)
        self.assertIsNone(payload)


if __name__ == '__main__':
    unittest.main()
