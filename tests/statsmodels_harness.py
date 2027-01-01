"""Runs the cases of tests/statsmodels_cases.txt with statsmodels itself or with vectorphile.statsmodels.

Set VP_STATSMODELS_REFERENCE=1 to use statsmodels and NumPy (scripts/make_statsmodels_reference.py does); without
it the same expressions run on vectorphile.  The data is made by whole-number arithmetic only, so both sides
start from exactly the same numbers.
"""
import importlib
import math
import os
import warnings

REFERENCE = os.environ.get('VP_STATSMODELS_REFERENCE') == '1'
if REFERENCE:
    import numpy as np
    import pandas as pd
    ROOT = 'statsmodels'
else:
    import vectorphile.numpy as np
    import vectorphile.pandas as pd
    ROOT = 'vectorphile.statsmodels'


def M(path):
    """A module of statsmodels by its path after 'statsmodels.', for instance M('stats.multitest')"""
    return importlib.import_module(ROOT + '.' + path)


sm = M('api')


class _Stream:
    """Numbers that look random and are the same everywhere: a 48-bit linear congruential generator"""
    def __init__(self, seed): self.state = (seed * 2862933555777941757 + 3037000493) % (1 << 48)
    def uniform(self):
        self.state = (self.state * 25214903917 + 11) % (1 << 48)
        return (self.state >> 16) / float(1 << 32)
    def normal(self): return sum(self.uniform() for _ in range(12)) - 6.0


def U(n, seed=0, lo=0.0, hi=1.0):
    s = _Stream(seed); return np.asarray([lo + (hi - lo) * s.uniform() for _ in range(n)], dtype='float64')


def N(n, seed=0, k=None):
    """n pseudo-normal numbers, or an n by k table of them"""
    s = _Stream(seed); v = [s.normal() for _ in range(n * (k or 1))]
    a = np.asarray(v, dtype='float64'); return a.reshape(n, k) if k else a


def X(n=60, k=3, seed=1): return sm.add_constant(N(n, seed, k))
def Y(n=60, k=3, seed=1, noise=0.5):
    """A response that depends linearly on X(n, k, seed)"""
    x = N(n, seed, k); beta = np.asarray([1.5, -2.0, 0.75, 0.3, -0.6][:k]); return 0.8 + x @ beta + noise * N(n, seed + 100)
def YB(n=80, k=2, seed=3):
    """Zeros and ones whose odds depend on X(n, k, seed)"""
    x = N(n, seed, k); z = 0.3 + x @ np.asarray([1.2, -0.8, 0.5][:k]); u = U(n, seed + 50)
    return (u < 1.0 / (1.0 + np.exp(-z))).astype('float64')
def YC(n=80, k=2, seed=4):
    """Counts whose mean depends on X(n, k, seed)"""
    x = N(n, seed, k); mu = np.exp(0.4 + x @ np.asarray([0.5, -0.3, 0.2][:k])); u = U(n, seed + 60)
    return np.floor(mu * (0.3 + 1.4 * u) + 0.3)
def YP(n=80, k=2, seed=5):
    """Positive values whose mean depends on X(n, k, seed)"""
    x = N(n, seed, k); return np.exp(0.5 + x @ np.asarray([0.4, -0.25, 0.1][:k]) + 0.3 * N(n, seed + 70))
def AR(n=150, seed=7, phi=0.6, drift=0.0, unit=False):
    """A time series: autoregressive, or a random walk for unit=True"""
    e = N(n, seed).tolist(); out, last = [], 0.0
    for v in e:
        last = (last if unit else phi * last) + drift + v; out.append(last)
    return np.asarray(out, dtype='float64')
def SEAS(n=96, seed=8, period=12):
    """A series with a trend and a season, always positive"""
    e = N(n, seed).tolist()
    return np.asarray([20.0 + 0.15 * t + 4.0 * ((t % period) - period / 2.0) / period * (1 if (t % period) % 2 else -1) + 3.0 * (((t % period) * 5) % 7) / 7.0 + 0.6 * e[t] for t in range(n)], dtype='float64')
def W(n=60, seed=9): return U(n, seed, 0.5, 2.5)
def G(n=60, groups=6): return np.asarray([(i * 7 + i // 5) % groups for i in range(n)], dtype='int64')
def DF(n=60, k=3, seed=1):
    """A table with the columns y, x1..xk and a group column g"""
    x = N(n, seed, k); data = {'y': Y(n, k, seed).tolist()}
    for j in range(k): data['x%d' % (j + 1)] = x[:, j].tolist()
    data['g'] = ['abc'[i % 3] for i in range(n)]
    return pd.DataFrame(data)


def plain(v):
    """Any result as nested lists of numbers"""
    if v is None: return None
    if isinstance(v, (bool, str)): return v
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, dict): return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [plain(x) for x in v]
    if hasattr(v, 'to_numpy'): v = v.to_numpy()
    if hasattr(v, 'tolist'):
        out = v.tolist()
        return plain(out) if isinstance(out, (list, tuple)) else (out if isinstance(out, (bool, str)) else float(out))
    if hasattr(v, 'statistic') and hasattr(v, 'pvalue'): return [plain(v.statistic), plain(v.pvalue)]
    try: return float(v)
    except (TypeError, ValueError): return repr(type(v).__name__)


NAMES = dict(np=np, pd=pd, sm=sm, M=M, U=U, N=N, X=X, Y=Y, YB=YB, YC=YC, YP=YP, AR=AR, SEAS=SEAS, W=W, G=G, DF=DF, math=math)


def read_cases(path):
    """[(section, tolerance, name, expression)] from the cases file: '# tol=1e-8' starts a section, 'name | expression' is a case"""
    out, tol, section = [], 1e-8, 'default'
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('# tol='):
                parts = line[2:].split(); tol = float(parts[0][4:]); section = ' '.join(parts[1:]) or section; continue
            if not line or line.startswith('#'): continue
            name, expression = line.split('|', 1); out.append((section, tol, name.strip(), expression.strip()))
    return out


def evaluate(expression):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return plain(eval(expression, dict(NAMES)))       # noqa: S307  (the expressions are this repository's own test cases)


def difference(got, want, path=''):
    """The largest difference between two nested results, relative for numbers above 1; a text when their shapes differ"""
    if isinstance(want, dict):
        if not isinstance(got, dict) or sorted(got) != sorted(want): return 'keys differ at %s' % (path or 'top')
        worst = 0.0
        for k in want:
            d = difference(got[k], want[k], path + '.' + k)
            if isinstance(d, str): return d
            worst = max(worst, d)
        return worst
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want): return 'lengths differ at %s: %s against %s' % (path or 'top', len(got) if isinstance(got, list) else type(got).__name__, len(want))
        worst = 0.0
        for i, (g, w) in enumerate(zip(got, want)):
            d = difference(g, w, '%s[%d]' % (path, i))
            if isinstance(d, str): return d
            worst = max(worst, d)
        return worst
    if isinstance(want, (bool, str)) or want is None: return 0.0 if got == want else 'values differ at %s: %r against %r' % (path or 'top', got, want)
    if not isinstance(got, float): return 'a number is expected at %s, not %r' % (path or 'top', got)
    if math.isnan(want) or math.isnan(got): return 0.0 if math.isnan(want) and math.isnan(got) else 'nan differs at %s: %r against %r' % (path or 'top', got, want)
    if math.isinf(want) or math.isinf(got): return 0.0 if got == want else 'infinity differs at %s' % (path or 'top')
    return abs(got - want) / max(1.0, abs(want))
