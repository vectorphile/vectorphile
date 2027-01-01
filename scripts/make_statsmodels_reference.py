"""Write tests/statsmodels_reference.json: what statsmodels itself returns for every case of tests/statsmodels_cases.txt.

Run it with a Python that has numpy, pandas and statsmodels installed; the test suite needs none of them.

    python scripts/make_statsmodels_reference.py
"""
import json
import os
import sys

os.environ['VP_STATSMODELS_REFERENCE'] = '1'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import statsmodels       # noqa: E402
import statsmodels_harness as H       # noqa: E402

cases = H.read_cases(os.path.join(ROOT, 'tests', 'statsmodels_cases.txt')); out, failed = {}, 0
for section, tol, name, expression in cases:
    if name in out: raise SystemExit('the case name %r is used twice' % name)
    try: out[name] = H.evaluate(expression)
    except Exception as e:      # noqa: BLE001
        failed += 1; print('FAILED in statsmodels: %s: %s: %s' % (name, type(e).__name__, e))
with open(os.path.join(ROOT, 'tests', 'statsmodels_reference.json'), 'w', encoding='ascii', newline='\n') as f:
    json.dump({'statsmodels': statsmodels.__version__, 'values': out}, f, sort_keys=True, separators=(',', ':'))
print('%d cases from statsmodels %s, %d failed' % (len(out), statsmodels.__version__, failed))
