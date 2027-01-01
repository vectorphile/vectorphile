"""The type of what a function returns, against NumPy itself.

NumPy decides the result type of every operation from the types that go in:
int8 with int16 gives int16, sqrt of int8 gives float16, and a plain Python
number never widens the array beside it.  Here every function below is called on
every pair of types, in vectorphile.numpy and in NumPy, and the two result types
are compared.

Where both raise an error they agree.  A whole-array result that NumPy returns
as one of its scalars comes back from vectorphile as a plain Python number, by
design, so those are compared by kind.  tests/numpy_result_type_gaps.json lists
the pairs that still differ; no function may differ anywhere else.
"""
import json
import os
import warnings

import numpy as onp
import pytest

import vectorphile.numpy as vnp

TYPES = ['bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64', 'float16', 'float32', 'float64', 'complex64', 'complex128']
ONE = ['sqrt', 'exp', 'log', 'sin', 'cos', 'tan', 'arcsin', 'arctan', 'sinh', 'tanh', 'log1p', 'expm1', 'log2', 'log10', 'cbrt', 'exp2', 'floor', 'ceil', 'trunc', 'rint',
       'abs', 'negative', 'sign', 'square', 'reciprocal', 'isnan', 'isfinite', 'isinf', 'signbit', 'deg2rad', 'radians', 'sum', 'prod', 'mean', 'std', 'var', 'cumsum',
       'cumprod', 'max', 'min', 'argmax', 'sort', 'diff', 'round', 'conj', 'real', 'imag', 'angle', 'positive', 'fabs', 'spacing', 'logical_not', 'invert', 'median',
       'ptp', 'nansum', 'any', 'all', 'count_nonzero', 'average', 'trapezoid', 'gradient', 'ediff1d', 'unique', 'flip', 'ravel', 'squeeze', 'i0', 'sinc',
       'nan_to_num', 'fix', 'modf', 'frexp', 'arccosh', 'arcsinh']
TWO = ['add', 'subtract', 'multiply', 'divide', 'true_divide', 'floor_divide', 'power', 'float_power', 'mod', 'remainder', 'fmod', 'divmod', 'maximum', 'minimum',
       'fmax', 'fmin', 'hypot', 'arctan2', 'copysign', 'nextafter', 'logaddexp', 'logaddexp2', 'heaviside', 'ldexp', 'greater', 'equal', 'bitwise_and', 'bitwise_or',
       'bitwise_xor', 'left_shift', 'right_shift', 'gcd', 'lcm', 'logical_and', 'dot', 'matmul', 'outer', 'inner', 'kron', 'convolve', 'correlate', 'cross',
       'tensordot', 'vdot', 'where', 'concatenate', 'stack', 'hstack', 'vstack', 'column_stack', 'append', 'result_type', 'promote_types', 'polyval', 'polyadd',
       'polymul', 'interp', 'isclose', 'union1d', 'intersect1d', 'setdiff1d', 'searchsorted', 'digitize', 'isin', 'operator_add']
PLAIN = {'float': 2.0, 'int': 2, 'bool': True, 'complex': 1j}
PLAIN_TWO = ['add', 'subtract', 'multiply', 'divide', 'floor_divide', 'power', 'mod', 'fmod', 'maximum', 'minimum', 'fmax', 'fmin', 'hypot', 'arctan2', 'copysign',
             'nextafter', 'logaddexp', 'heaviside', 'greater', 'equal', 'divmod', 'isclose', 'where', 'clip', 'full_like', 'append',
             'a + s', 's + a', 'a * s', 'a / s', 's / a', 'a ** s', 's ** a', 'a // s', 'a % s', 'a - s', 's - a', 'a > s']
KIND = {'b': 'bool', 'i': 'int', 'u': 'int', 'f': 'float', 'c': 'complex'}
GAPS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'numpy_result_type_gaps.json')


def _type(r):
    if isinstance(r, (tuple, list)): return '(' + ', '.join(_type(x) for x in r) + ')'
    if isinstance(r, onp.generic): return 'one ' + KIND.get(r.dtype.kind, r.dtype.kind)
    if type(r) in (bool, int, float, complex): return 'one ' + type(r).__name__
    if isinstance(r, str): return r
    d = getattr(r, 'dtype', None)
    if d is None: return type(r).__name__
    return str(d)


def _make(np, t):
    return np.asarray([True, False, True] if t == 'bool' else [1, 2, 3], dtype=t)


def _call(np, name, a, b):
    if name == 'where': return np.where(a > 1, a, b)
    if name in ('concatenate', 'stack', 'hstack', 'vstack', 'column_stack'): return getattr(np, name)([a, b])
    if name in ('result_type', 'promote_types'): return str(getattr(np, name)(a.dtype, b.dtype))
    if name == 'interp': return np.interp(a, b, b)
    if name == 'operator_add': return a + b
    return getattr(np, name)(a, b)


def _plain_call(np, name, a, s):
    if name == 'where': return np.where(a > 1, a, s)
    if name == 'clip': return np.clip(a, s, s)
    if name == 'full_like': return np.full_like(a, s)
    if ' ' in name: return eval(name, {'a': a, 's': s})
    return getattr(np, name)(a, s)


def _try(fn):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with onp.errstate(all='ignore'):
                return _type(fn())
    except Exception:       # noqa: BLE001  (an error is one of the possible answers)
        return 'error'


def probes(name):
    """{probe: (NumPy's answer, vectorphile's answer)} for one function"""
    out = {}
    if name.startswith('1 '):
        f = name[2:]
        for t in TYPES:
            out[t] = (_try(lambda: getattr(onp, f)(_make(onp, t))), _try(lambda: getattr(vnp, f)(_make(vnp, t))))
    elif name.startswith('2 '):
        f = name[2:]
        for t1 in TYPES:
            for t2 in TYPES:
                out[t1 + ' ' + t2] = (_try(lambda: _call(onp, f, _make(onp, t1), _make(onp, t2))), _try(lambda: _call(vnp, f, _make(vnp, t1), _make(vnp, t2))))
    else:
        f = name[2:]
        for t in TYPES:
            for label, s in PLAIN.items():
                out['%s %s' % (t, label)] = (_try(lambda: _plain_call(onp, f, _make(onp, t), s)), _try(lambda: _plain_call(vnp, f, _make(vnp, t), s)))
                if ' ' not in f and f not in ('where', 'clip', 'full_like', 'append'):
                    out['%s %s' % (label, t)] = (_try(lambda: getattr(onp, f)(s, _make(onp, t))), _try(lambda: getattr(vnp, f)(s, _make(vnp, t))))
    return out


NAMES = ['1 ' + f for f in ONE] + ['2 ' + f for f in TWO] + ['p ' + f for f in PLAIN_TWO]
with open(GAPS_FILE) as _f:
    GAPS = json.load(_f)


@pytest.mark.parametrize('name', NAMES)
def test_result_types(name):
    got = probes(name)
    differ = sorted(k for k, (want, mine) in got.items() if want != mine)
    new = [k for k in differ if k not in GAPS.get(name, [])]
    assert not new, '%s: %d new differences, e.g. %s: NumPy %s, vectorphile %s' % (name, len(new), new[0], *got[new[0]])


def test_how_much_agrees():
    total = agree = 0
    for name in NAMES:
        for want, mine in probes(name).values():
            total += 1; agree += want == mine
    assert total > 17000 and total - agree <= sum(len(v) for v in GAPS.values())
