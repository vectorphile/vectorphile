"""vectorphile.onnx against ONNX Runtime itself.

tests/onnx_reference.json.gz holds small models, one operator each, with their
inputs and what ONNX Runtime returned for them (scripts/make_onnx_reference.py
writes it).  Here the same models run in vectorphile.
"""
import base64
import gzip
import json
import os

import pytest

import vectorphile.numpy as np
import vectorphile.onnx as vonnx

with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'onnx_reference.json.gz'), 'rt', encoding='ascii') as _f:
    REFERENCE = json.load(_f)
CASES = REFERENCE['cases']


def unpack(d):
    if isinstance(d, list): return [unpack(x) for x in d]
    return np.frombuffer(base64.b64decode(d['bytes']), dtype=d['dtype']).reshape(tuple(d['shape']))


def _same(got, want, tol, name):
    if isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), name
        for g, w in zip(got, want): _same(g, w, tol, name)
        return
    assert str(got.dtype) == str(want.dtype), '%s: type %s, ONNX Runtime gives %s' % (name, got.dtype, want.dtype)
    assert tuple(got.shape) == tuple(want.shape), '%s: shape %s, ONNX Runtime gives %s' % (name, tuple(got.shape), tuple(want.shape))
    if not want.size: return
    if want.dtype.kind in 'biu' and tol < 1: assert np.array_equal(got, want), name; return
    g, w = got.astype('float64'), want.astype('float64')
    both_nan = np.isnan(g) & np.isnan(w)
    err = np.where(both_nan | (g == w), 0.0, np.abs(g - w) / np.maximum(1.0, np.abs(w))) if tol < 1 else np.abs(g - w)
    assert float(np.max(err)) <= tol, '%s: off by %g' % (name, float(np.max(err)))


@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_same_as_onnxruntime(case):
    session = vonnx.InferenceSession(base64.b64decode(case['model']))
    got = session.run(None, {n: unpack(v) for n, v in case['inputs'].items()})
    want = [unpack(v) for v in case['outputs']]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        if case['check'] in ('shape', 'type'):
            assert str(g.dtype) == str(w.dtype) and tuple(g.shape) == tuple(w.shape)
            if case['check'] == 'type': assert 0.25 < float(np.mean(g)) < 0.35; continue       # ones with the asked probability of 0.3
            if w.dtype.kind == 'f':                 # a different stream of random numbers with the same distribution
                assert abs(float(np.mean(g)) - float(np.mean(w))) < 0.05 and abs(float(np.std(g)) - float(np.std(w))) < 0.05
            else: assert abs(float(np.mean(g.astype('float64'))) - float(np.mean(w.astype('float64')))) < 0.1
        else: _same(g, w, case['tol'], case['name'])


def test_how_many_operators():
    from vectorphile.onnx import runtime
    assert len(CASES) >= 260 and len({c['op'] for c in CASES}) >= 180
    assert len(runtime._OPS) >= 195
