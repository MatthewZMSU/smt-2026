import copy
import json
import math
import unittest

from harness import validate
from reference import metrics, solve


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.data = [dict(step=step, time=.001*(step+1),
                          **metrics(field, 4, 7, (1.,)*3, step*.01))
                     for step, field in enumerate(solve(4, 7, (1.,)*3, .01, 2))]

    def check(self, data):
        return validate(json.dumps(data), n=7, tau=.01, steps=2)

    def test_valid(self):
        self.check(self.data)

    def test_six_significant_digits(self):
        rounded = copy.deepcopy(self.data)
        for layer in rounded:
            for key in ('time', 'max_error', 'mae', 'rmse'):
                layer[key] = float(format(layer[key], '.6g'))
        self.check(rounded)

    def test_time_is_computation_duration(self):
        for layer in self.data:
            layer['time'] = 123. + layer['step']
        self.check(self.data)

    def test_corruption(self):
        mutations = [lambda d: d.pop(),
                     lambda d: d.__setitem__(0, []),
                     lambda d: d[0].pop('mae'),
                     lambda d: d[0].update(step=1),
                     lambda d: d[0].update(step=True),
                     lambda d: d[1].update(time=-1),
                     lambda d: d[1].update(time=True),
                     lambda d: d[1].update(time='0.1'),
                     lambda d: d[1].update(max_error=1),
                     lambda d: d[1].update(mae=1),
                     lambda d: d[1].update(rmse=1),
                     lambda d: d[1].update(mae=-1),
                     lambda d: d[1].update(rmse=True),
                     lambda d: d[1].update(max_error='NaN'),
                     lambda d: d[1].update(mae=math.nan),
                     lambda d: d[1].update(rmse=math.inf)]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                data = copy.deepcopy(self.data)
                mutate(data)
                with self.assertRaises((AssertionError, ValueError)):
                    self.check(data)

    def test_invalid_json(self):
        valid = json.dumps(self.data)
        for value in (None, 'log\n'+valid, valid+valid, '[{"step":0,"step":1}]', 'NaN', '{}', '[]'):
            with self.subTest(value=str(value)[:30]):
                with self.assertRaises((AssertionError, ValueError)):
                    validate(value, n=7, tau=.01, steps=2)
