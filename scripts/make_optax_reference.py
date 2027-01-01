"""Write tests/optax_reference.json: what real Optax returns for every expression in tests/optax_cases.txt.

Run it with a Python that has Optax installed (pip install optax); the test
suite itself never needs Optax or JAX.

    python scripts/make_optax_reference.py
"""
import json
import os
import sys

os.environ['VP_OPTAX_REFERENCE'] = '1'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import optax_harness as H       # noqa: E402

cases = H.read_cases(os.path.join(ROOT, 'tests', 'optax_cases.txt'))
out = {expr: H.evaluate(expr) for expr, _, _ in cases}
with open(os.path.join(ROOT, 'tests', 'optax_reference.json'), 'w') as f:
    json.dump(out, f, separators=(',', ':'))
print('%d cases written (%d raise an error in Optax itself), Optax %s' % (len(out), sum('err' in v for v in out.values()), H.optax.__version__))
