"""vectorphile's scorecard: how close it is to replacing each of 17 libraries, by fixed rules that anyone can run again.

    python scripts/scorecard/scorecard.py            the table
    python scripts/scorecard/scorecard.py --missing pandas      what is still missing there, by name
    python scripts/scorecard/scorecard.py --json out.json       the numbers

RUBRIC 2. Every library gets up to 100 points:
  60  coverage: the share of its public functions, classes and methods that vectorphile has under the same name. The lists are the libraries' own
      documentation indexes, stored in names.json.gz. A name counts at the same place under vectorphile's version of the library, or, for functions and
      classes, directly in one of the HOMES below.
  20  correctness: the share of the expressions in cases.py that give the original's result (relative tolerance 1e-6). For Optax, statsmodels and
      ONNX Runtime, which are not installed next to vectorphile, it is the share of the comparisons under tests/ that agree with what the original
      itself returned (RECORDED below; the originals' results are stored there)
  20  speed: the mean over the benchmarks in cases.py of original time / vectorphile time, at most 1 each; within 10% counts as equal
What cannot be measured (no index, or no cases yet, or the original is not installed) gets 0 points and is marked, so the score is never too high for that
reason. The total is the plain mean over the 17 libraries. A name that exists can still behave differently: coverage alone does not prove a replacement.
Coverage and correctness are the same on every computer with the same versions installed; speed varies by a point or so.

RUBRIC 2 differs from RUBRIC 1 in two ways: the names of Optax, statsmodels and ONNX Runtime are looked up in vectorphile.optax, vectorphile.statsmodels
and vectorphile.onnxruntime, which follow those libraries' own module paths, and their correctness is measured from the recorded comparisons. The
comparison cases were written by vectorphile's authors for what vectorphile has, so a full correctness score says that what exists agrees with the
original, not that everything exists: that is what the coverage column says."""
import argparse
import gzip
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
import cases  # noqa: E402

RUBRIC = 2
LABELS = dict(numpy='NumPy', pytorch='PyTorch', jax='JAX', scipy='SciPy', tensorflow='TensorFlow/Keras', flax_equinox='Flax/Equinox', optax='Optax', scikit_learn='scikit-learn', statsmodels='Statsmodels', pandas='Pandas',
              polars='Polars', onnxruntime='ONNX Runtime', rapids='RAPIDS (cuDF/cuML)', opencv='OpenCV', scikit_image='scikit-image', faiss='FAISS', axolotl='axolotl')
# library root -> vectorphile's version of it; then where else its functions and classes may live
ROOTS = dict(numpy='vectorphile.numpy', torch='vectorphile', jax='vectorphile.jax', scipy='vectorphile.scipy', tensorflow='vectorphile', flax='vectorphile', equinox='vectorphile', optax='vectorphile.optax', sklearn='vectorphile',
             statsmodels='vectorphile.statsmodels', pandas='vectorphile.pandas', polars='vectorphile.data', onnxruntime='vectorphile.onnxruntime', cudf='vectorphile.pandas', cuml='vectorphile', skimage='vectorphile.image')
HOMES = dict(jax=['vectorphile.jax', 'vectorphile.numpy', 'vectorphile.scipy.special', 'vectorphile.scipy.linalg', 'vectorphile.scipy.stats', 'vectorphile.nn.functional'], tensorflow=['vectorphile.keras', 'vectorphile'], flax=['vectorphile.nn'], equinox=['vectorphile.nn'],
             optax=['vectorphile.optax'], sklearn=['vectorphile.ml'], statsmodels=['vectorphile.statsmodels.api', 'vectorphile.statsmodels.tsa.api', 'vectorphile.statsmodels.stats.api'], cuml=['vectorphile.ml'], skimage=['vectorphile.image', 'vectorphile.cv', 'vectorphile.scipy.ndimage'],
             onnxruntime=['vectorphile.onnxruntime'])
# library -> the test that compares vectorphile with results the original returned (stored under tests/)
RECORDED = dict(optax='tests/test_optax.py::test_same_as_optax', scikit_learn='tests/test_sklearn_api.py::test_same_as_scikit_learn', statsmodels='tests/test_statsmodels.py::test_same_as_statsmodels', onnxruntime='tests/test_onnxruntime_api.py::test_same_as_onnxruntime')


def module(name):
    try: return importlib.import_module(name)
    except Exception: return None                                    # noqa: BLE001  (a module that cannot be imported covers nothing)


def walk(obj, path, prefix=''):
    """The object at a dotted path, importing modules on the way; None when it is not there"""
    for i, part in enumerate(path):
        try: nxt = getattr(obj, part)
        except Exception: nxt = module(prefix + '.' + '.'.join(path[:i + 1])) if prefix else None
        if nxt is None: return None
        obj = nxt
    return obj


def real(obj, name):
    """Guards against modules that answer to any name"""
    try: getattr(obj, 'zz_surely_not_a_name')
    except Exception: return True
    return False


def coverage(lib, names):
    have, missing, homes, cache = 0, [], {}, {}
    for entry in names:
        kind, name = entry.split(' ', 1); root, *path = name.split('.')
        if root not in homes: homes[root] = (module(ROOTS[root]), [m for m in map(module, HOMES.get(root, [])) if m is not None and real(m, name)])
        base, others = homes[root]; ok = False; owner = tuple(path[:-1])
        if (root, owner) not in cache:
            found = [walk(base, owner, ROOTS[root]) if base is not None else None]
            if kind == 'm': found += [walk(o, owner[-1:]) for o in others]
            cache[root, owner] = [f for f in found if f is not None and real(f, name)]
        for f in cache[root, owner]: ok = ok or walk(f, path[-1:], ROOTS[root] + ''.join('.' + p for p in owner)) is not None
        if not ok and kind == 'f': ok = any(getattr(o, path[-1], None) is not None for o in others)
        have += ok
        if not ok: missing.append(name)
    return have, missing


def plain(v):
    """A result as nested lists of numbers and text"""
    if isinstance(v, dict): return {k: plain(x) for k, x in v.items()}
    if hasattr(v, 'toarray'): v = v.toarray()
    if hasattr(v, 'tolist'): v = v.tolist()
    if isinstance(v, (list, tuple)): return [plain(x) for x in v]
    return v if isinstance(v, (int, float, complex, str, bytes, type(None))) else str(v)


def same(a, b):
    if isinstance(b, list): return isinstance(a, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(b, dict): return isinstance(a, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in b)
    if isinstance(b, (int, float, complex)) and isinstance(a, (int, float, complex)):
        if a != a or b != b: return a != a and b != b
        return a == b or abs(a - b) <= 1e-6 * max(abs(a), abs(b)) + 1e-9
    return a == b


def sides(lib):
    """(original, vectorphile) as names for the expressions, or None without the original"""
    try: import numpy; import scipy
    except ImportError: return None
    import vectorphile.numpy as vnp
    import vectorphile.scipy as vsp
    for m in 'special linalg stats optimize integrate interpolate signal fft ndimage spatial sparse cluster constants'.split(): module('scipy.' + m)
    for m in ('spatial.distance', 'sparse.linalg', 'sparse.csgraph', 'cluster.hierarchy'): module('scipy.' + m); module('vectorphile.scipy.' + m)
    return dict(np=numpy, sp=scipy), dict(np=vnp, sp=vsp)


def recorded(lib):
    """(agreeing, all, []) of the recorded comparisons of a library, by running its test"""
    root = os.path.dirname(os.path.dirname(HERE))
    out = subprocess.run([sys.executable, '-m', 'pytest', RECORDED[lib], '-q', '-p', 'no:cacheprovider', '--no-header', '--tb=no'], cwd=root, capture_output=True, text=True).stdout
    count = lambda word: int((re.findall(r'(\d+) ' + word, out.strip().splitlines()[-1] if out.strip() else '') or [0])[0])      # noqa: E731
    good, bad = count('passed'), count('failed') + count('error')
    return (good, good + bad, []) if good + bad else None


def correctness(lib):
    if lib in RECORDED: return recorded(lib)
    pair = sides(lib); text = cases.CORRECT.get(lib)
    if not pair or not text: return None
    wrong = []; exprs = [' '.join(e.split()) for e in text.split('|')]
    for e in exprs:
        out = []
        for ns in pair:
            names = dict(ns, **{k: ns['np'].array(v) for k, v in cases.INPUTS.items()})
            try: out.append(plain(eval(e, names)))                    # noqa: S307  (our own expressions)
            except Exception as err: out.append(err)
        if isinstance(out[0], Exception): raise RuntimeError(f'the original fails on {e}: {out[0]!r}')
        if isinstance(out[1], Exception) or not same(out[1], out[0]): wrong.append(e)
    return len(exprs) - len(wrong), len(exprs), wrong


def timed(code, names):
    """The best time of a call, over at least 5 calls and 0.3 s"""
    run = compile(code, 'case', 'eval'); eval(run, names); best, n, end = math.inf, 0, time.perf_counter() + 0.3      # noqa: S307
    while n < 5 or time.perf_counter() < end:
        t = time.perf_counter(); eval(run, names); best = min(best, time.perf_counter() - t); n += 1                 # noqa: S307
    return best


def speed(lib):
    pair = sides(lib); rows = []
    if not pair or lib not in cases.SPEED: return None
    for name, (setup, code) in cases.SPEED[lib].items():
        t = []
        for ns in pair:
            seed = pair[0]['np'].random.default_rng(0)
            names = dict(ns, arr=lambda shape, ns=ns, seed=seed: ns['np'].array(seed.normal(size=shape).tolist()))
            try: exec(setup, names); t.append(timed(code, names))     # noqa: S102
            except Exception as err: t.append(err)
        if isinstance(t[0], Exception): raise RuntimeError(f'the original fails on {name}: {t[0]!r}')
        ratio = 0.0 if isinstance(t[1], Exception) else t[0] / t[1]
        rows.append((name, t[0] * 1e3, None if isinstance(t[1], Exception) else t[1] * 1e3, 1.0 if ratio >= 0.9 else ratio))
    return rows


def main():
    ap = argparse.ArgumentParser(description='Scores vectorphile against 17 libraries'); ap.add_argument('--missing', metavar='LIBRARY'); ap.add_argument('--json'); ap.add_argument('--no-speed', action='store_true', help='leaves the timings out (their points become 0)')
    ap.add_argument('--details', action='store_true', help='failed cases and all timings'); args = ap.parse_args(); warnings.simplefilter('ignore')
    with gzip.open(os.path.join(HERE, 'names.json.gz')) as f: index = json.load(f)
    if args.missing:
        lib = args.missing if args.missing in LABELS else next((k for k, v in LABELS.items() if v.lower() == args.missing.lower()), None)
        if lib not in index: ap.error(f'{args.missing}: one of {", ".join(index)}')
        print('\n'.join(coverage(lib, index[lib]['names'])[1])); return
    result, total = {}, 0.0
    print('| Library | Names covered | Correct | Speed | Score |\n|---|---|---|---|---|')
    for lib, label in LABELS.items():
        row = dict(coverage=None, correct=None, speed=None); score = 0.0; c = s = v = 'not measured'
        if lib in index:
            names = index[lib]['names']; have, _ = coverage(lib, names); row['coverage'] = [have, len(names)]; score += 60 * have / len(names); c = f'{have:,} of {len(names):,} ({100 * have / len(names):.0f}%)'
        r = correctness(lib)
        if r: row['correct'] = r; score += 20 * r[0] / r[1]; s = f'{r[0]} of {r[1]}'
        r = None if args.no_speed else speed(lib)
        if r: row['speed'] = r; m = sum(x[3] for x in r) / len(r); score += 20 * m; v = f'{100 * m:.0f}%'
        row['score'] = round(score, 1); result[lib] = row; total += score; print(f'| {label} | {c} | {s} | {v} | **{score:.0f}** |', flush=True)
    print(f'| **All 17** | | | | **{total / len(LABELS):.1f}** |')
    if args.details:
        for lib, row in result.items():
            for e in (row['correct'] or [0, 0, []])[2]: print(f'{lib}: differs: {e}')
            for n, a, b, q in row['speed'] or []: print(f'{lib}: {n}: {a:.3f} ms, vectorphile ' + (f'{b:.3f} ms' if b else 'fails') + f' ({100 * q:.0f}%)')
    if args.json:
        with open(args.json, 'w', encoding='utf8') as f: json.dump(dict(rubric=RUBRIC, total=round(total / len(LABELS), 1), libraries=result), f, indent=1)


if __name__ == '__main__': main()
