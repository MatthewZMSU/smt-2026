"""Run sequential.cpp and validate its JSON metrics using an independent oracle."""
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import tempfile

from reference import metrics, solve


# std::ostream prints six significant digits by default. Absolute tolerance covers
# roundoff around zero, including sin(m*pi) and the temporal phase.
METRIC_REL_TOL = 6e-6
METRIC_ABS_TOL = 2e-13


def command():
    value = json.loads(os.environ.get('SMT_COMMAND', '["./sequential"]'))
    if not isinstance(value, list) or not value or any(not isinstance(x, str) for x in value):
        raise ValueError('SMT_COMMAND must be a nonempty JSON string array')
    return value


def _disable_core_dumps():
    # Invalid input currently raises uncaught C++ exceptions. Avoid leaving core
    # files from those expected failing invocations in the working directory.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(args, *, outputfile='metrics.json'):
    """Return (CompletedProcess, JSON text or None); each run gets a fresh file.

    outputfile=None omits --json-outputfile, for help and missing-argument tests.
    Relative outputfile paths are resolved inside a temporary directory.
    """
    with tempfile.TemporaryDirectory(prefix='smt sequential ') as directory:
        path = Path(directory) / outputfile if outputfile is not None else None
        argv = command()
        if path is not None:
            argv += ['--json-outputfile', str(path)]
        # Supplied arguments go last so a trailing option really has no value.
        argv += [str(a) for a in args]
        process = subprocess.run(
            argv, capture_output=True, text=True,
            timeout=float(os.environ.get('SMT_TIMEOUT', '30')),
            env=dict(os.environ, OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE'),
            preexec_fn=_disable_core_dumps,
        )
        payload = path.read_text(encoding='utf-8') if path is not None and path.is_file() else None
        return process, payload


def arguments(n=7, tau=.01, steps=3, dims_pi=False):
    args = ['--n', n, '--tau', tau, '--steps', steps, '--log-level', 'WARNING']
    if dims_pi:
        args.append('--dims_pi')
    return args


def validate(payload, n=7, tau=.01, steps=3, dims_pi=False):
    def require(ok, message):
        if not ok:
            raise AssertionError(message)

    def reject_constant(value):
        raise ValueError('non-finite JSON constant: ' + value)

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            result[key] = value
        return result

    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    require(payload is not None, 'solver did not create the JSON output file')
    data = json.loads(payload, parse_constant=reject_constant, object_pairs_hook=unique_pairs)
    require(type(data) is list, 'result must be an array of step metrics')
    require(len(data) == steps + 1, f'layer count: expected {steps + 1}, got {len(data)}')
    lengths = (math.pi if dims_pi else 1.,) * 3
    reference = solve(4, n, lengths, tau, steps)
    for step, (layer, field) in enumerate(zip(data, reference)):
        require(type(layer) is dict, f'layer {step}: expected an object')
        require({'step', 'time', 'max_error', 'mae', 'rmse'} <= layer.keys(),
                f'layer {step}: missing metric fields')
        require(type(layer['step']) is int and layer['step'] == step,
                f'layer {step}: invalid step index')
        # This is computation duration, not physical time step*tau.
        require(number(layer['time']) and layer['time'] >= 0,
                f'layer {step}: invalid elapsed time')
        expected = metrics(field, 4, n, lengths, step * tau)
        for key, value in expected.items():
            actual = layer[key]
            require(number(actual) and actual >= 0, f'layer {step}: invalid {key}: {actual!r}')
            require(math.isclose(actual, value, rel_tol=METRIC_REL_TOL, abs_tol=METRIC_ABS_TOL),
                    f'layer {step}: {key}: expected {value:.12g}, got {actual:.12g}')
    return data
