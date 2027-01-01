"""Write tests/numpy_result_type_gaps.json: the result types that still differ from NumPy's.

    python scripts/make_numpy_result_type_gaps.py

The test in tests/test_numpy_result_types.py fails on any difference that is not
in this file, so run this only after looking at what changed.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'tests'))
GAPS = os.path.join(ROOT, 'tests', 'numpy_result_type_gaps.json')
if not os.path.exists(GAPS):
    with open(GAPS, 'w') as f: f.write('{}')
import test_numpy_result_types as T       # noqa: E402

gaps, total, differ = {}, 0, 0
for name in T.NAMES:
    got = T.probes(name)
    bad = sorted(k for k, (want, mine) in got.items() if want != mine)
    total += len(got); differ += len(bad)
    if bad: gaps[name] = bad
with open(GAPS, 'w') as f:
    json.dump(gaps, f, separators=(',', ':'), sort_keys=True)
print('%d probes, %d agree with NumPy, %d differ (in %d of %d functions)' % (total, total - differ, differ, len(gaps), len(T.NAMES)))
worst = sorted(gaps.items(), key=lambda kv: -len(kv[1]))[:25]
print(', '.join('%s %d' % (k[2:], len(v)) for k, v in worst))
