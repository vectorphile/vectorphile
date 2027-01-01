"""Every Python example in README.md runs as it is printed there."""
import re
from pathlib import Path

import pytest

TEXT = (Path(__file__).parent.parent / 'README.md').read_text(encoding='utf-8')
BLOCKS = []
for m in re.finditer(r'^#+ ([^\n]*)$|^```python\n(.*?)^```', TEXT, re.S | re.M):
    if m[2] is None:
        title = m[1]
    else:
        BLOCKS.append(pytest.param(m[2], id=title))


@pytest.mark.parametrize('code', BLOCKS)
def test_example(code, tmp_path, monkeypatch, recwarn):
    monkeypatch.chdir(tmp_path)
    rows = '\n'.join(f'{100 + i * 7 % 31},{50 + i % 9},{"north" if i % 2 else "south"}' for i in range(40))
    Path('sales.csv').write_text('revenue,cost,region\n' + rows)
    exec(compile(code, 'README.md', 'exec'), {})
    assert not [w for w in recwarn if 'fit failed' in str(w.message)]
