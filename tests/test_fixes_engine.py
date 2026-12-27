"""Faults that the trainer's engine check found."""
import datetime

import pytest

import vectorphile as vp
import vectorphile.pandas as pd


@pytest.mark.parametrize('name', [n for n in ('SGD', 'Adam', 'AdamW', 'Lion', 'LAMB', 'Muon', 'Adagrad', 'RMSprop', 'Adadelta', 'NAdam', 'RAdam', 'Adamax') if hasattr(vp.optim, n)])
def test_every_optimizer_starts_moves_and_resumes(name):
    def start():
        vp.manual_seed(0); m = vp.nn.Linear(4, 3); return m, getattr(vp.optim, name)(m.parameters(), lr=0.01)

    def step(m, o, x):
        o.zero_grad(); loss = (m(x) ** 2).mean(); loss.backward(); o.step(); return loss.item()
    x = vp.randn(8, 4); m, o = start(); first = step(m, o, x)
    for _ in range(5): last = step(m, o, x)
    assert last < first
    m2, o2 = start(); m2.load_state_dict(m.state_dict()); o2.load_state_dict(o.state_dict())
    step(m, o, x); step(m2, o2, x)
    assert float((m.weight - m2.weight).abs().max()) < 1e-6    # goes on as if it had not stopped


def test_excel_round_trip(tmp_path):
    p = tmp_path / 't.xlsx'
    df = pd.DataFrame({'n': [1, 2, 3], 'f': [0.5, None, -2.25], 's': ['a & <b>', 'ünï', ' two  spaces '], 'b': [True, False, True], 'd': pd.to_datetime(['2024-01-31', '1999-12-31', '2026-06-01'])})
    df.to_excel(p, index=False); r = pd.read_excel(p)
    assert list(r.columns) == list(df.columns) and r['n'].tolist() == [1, 2, 3] and r['s'].tolist() == df['s'].tolist() and [bool(v) for v in r['b'].tolist()] == [True, False, True]
    f = r['f'].tolist(); assert f[0] == 0.5 and f[1] != f[1] and f[2] == -2.25
    assert [str(v)[:10] for v in pd.to_datetime(r['d']).tolist()] == ['2024-01-31', '1999-12-31', '2026-06-01']


def test_excel_index_columns_and_long_numbers(tmp_path):
    p = tmp_path / 't.xlsx'; big = 12345678901234567
    df = pd.DataFrame({'id': [big, 5], 'x': [1.5, 2.5]}, index=['r1', 'r2']); df.to_excel(p, columns=['id'])
    r = pd.read_excel(p); assert r.shape == (2, 2) and r.iloc[:, 0].tolist() == ['r1', 'r2'] and int(r['id'].tolist()[0]) == big


def test_the_kind_of_a_dtype_is_a_letter_as_in_numpy():
    import vectorphile.numpy as np
    want = {'bool': 'b', 'int8': 'i', 'int64': 'i', 'uint8': 'u', 'uint64': 'u', 'float16': 'f', 'float32': 'f', 'float64': 'f'}
    assert {d: np.zeros(1, dtype=d).dtype.kind for d in want} == want and {d: np.dtype(d).kind for d in want} == want
    assert np.array([1j]).dtype.kind == 'c'
    a = vp.ones(2, dtype='int64')
    with pytest.raises((TypeError, RuntimeError)): a += 0.5                    # a whole number cannot hold a fraction


@pytest.mark.parametrize('d', ['float16', 'bfloat16', 'float32', 'float64', 'int8', 'uint16', 'int64', 'bool'])
def test_bytes_and_back(d):
    import vectorphile.numpy as np
    a = np.array([[1, 0, 3], [0, 5, 6]]).astype(d); b = np.frombuffer(a.tobytes(), dtype=d)
    assert b.dtype == d and b.tolist() == a.reshape(-1).tolist()


def test_half_precision_models_run():
    from vectorphile.onnx import InferenceSession, _proto as P
    import vectorphile.numpy as np
    k = np.array([1.5, -2.0]).astype('float16')
    g = P.graph('g', [P.node('Mul', ['x', 'k'], ['y'])], [P.value_info('x', 'float16', [2])], [P.value_info('y', 'float16', [2])], [P.tensor('k', (2,), 'float16', k.tobytes())])
    y, = InferenceSession(P.model(g)).run(None, {'x': np.array([2.0, 2.0]).astype('float16')})
    assert y.dtype == 'float16' and y.tolist() == [3.0, -4.0]
