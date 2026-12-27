"""Reading and writing tables for vectorphile.pandas: CSV, JSON / JSON lines, Parquet and Excel (.xlsx)."""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import math
import re
import zipfile

from vectorphile.pandas._core import Index, RangeIndex, Series, _NAN, _isna_scalar, _fmt_float
from vectorphile.pandas._frame import DataFrame

NA_VALUES = {'', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN',
             'None', 'n/a', 'nan', 'null'}
_INT = re.compile(r'^\s*[+-]?\d+\s*$')
_TRUE, _FALSE = {'True', 'true', 'TRUE'}, {'False', 'false', 'FALSE'}


def _open_text(src, encoding):
    if hasattr(src, 'read'):
        data = src.read()
        return data.decode(encoding or 'utf-8', 'replace') if isinstance(data, bytes) else data
    with open(str(src), 'rb') as f:
        raw = f.read()
    for enc in ([encoding] if encoding else []) + ['utf-8-sig', 'utf-8', 'cp1252', 'latin-1']:
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode('utf-8', 'replace')


def _parse_column(raw, na, dtype=None):
    """A CSV column (strings) as pandas would type it: int64, float64 (gaps are NaN), bool, or text."""
    vals = [None if v is None or v in na else v for v in raw]
    if dtype is not None:
        return Series([v for v in vals], dtype=dtype)
    present = [v for v in vals if v is not None]
    if not present:
        return Series([_NAN] * len(vals))
    if all(_INT.match(v) for v in present):
        if len(present) == len(vals):
            ints = [int(v) for v in vals]
            if all(-(1 << 63) <= x < (1 << 63) for x in ints):
                return Series(ints)
        return Series([_NAN if v is None else float(v) for v in vals])
    if all(v in _TRUE or v in _FALSE for v in present):
        if len(present) == len(vals):
            return Series([v in _TRUE for v in vals])
        return Series([None if v is None else v in _TRUE for v in vals], dtype='object')
    try:
        if not any('_' in v for v in present):
            return Series([_NAN if v is None else float(v) for v in vals])
    except ValueError:
        pass
    return Series(vals, dtype='object')


def _mangle(names):
    seen, out = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1
            new = f'{n}.{seen[n]}'
            while new in seen:
                seen[n] += 1
                new = f'{n}.{seen[n]}'
            out.append(new)
            seen[new] = 0
        else:
            seen[n] = 0
            out.append(n)
    return out


def read_csv(filepath_or_buffer, sep=',', delimiter=None, header='infer', names=None, index_col=None, usecols=None, dtype=None,
             engine=None, nrows=None, skiprows=None, na_values=None, keep_default_na=True, encoding=None, quotechar='"',
             skipinitialspace=False, comment=None, low_memory=None, on_bad_lines=None, parse_dates=None, **kw):
    text = _open_text(filepath_or_buffer, encoding)
    sep = delimiter if delimiter is not None else sep
    if sep is None:
        try:
            sep = csv.Sniffer().sniff(text[:20000], delimiters=',;\t|').delimiter
        except csv.Error:
            sep = ','
    if sep == r'\s+':
        rows = [ln.split() for ln in text.splitlines() if ln.strip()]
    else:
        reader = csv.reader(io.StringIO(text), delimiter=sep, quotechar=quotechar, skipinitialspace=skipinitialspace)
        rows = [r for r in reader if r and not (len(r) == 1 and r[0] == '')]
    if comment:
        rows = [r for r in rows if not (r and r[0].lstrip().startswith(comment))]
    if skiprows:
        skip = set(range(skiprows)) if isinstance(skiprows, int) else set(skiprows)
        rows = [r for i, r in enumerate(rows) if i not in skip]
    if names is not None:
        cols = list(names)
        if header == 0:
            rows = rows[1:]
    elif header is None:
        cols = list(range(max((len(r) for r in rows), default=0)))
    else:
        h = 0 if header == 'infer' else int(header)
        cols = _mangle([c if c != '' else f'Unnamed: {i}' for i, c in enumerate(rows[h])]) if rows else []
        rows = rows[h + 1:]
    if nrows is not None:
        rows = rows[:int(nrows)]
    width = len(cols)
    rows = [r[:width] + [None] * (width - len(r)) if len(r) != width else r for r in rows]
    na = set(NA_VALUES if keep_default_na else ())
    if na_values is not None:
        na |= set([na_values] if isinstance(na_values, str) else na_values)
    data = {}
    want = None if usecols is None else [cols[u] if isinstance(u, int) else u for u in (usecols if not callable(usecols) else [c for c in cols if usecols(c)])]
    for j, c in enumerate(cols):
        if want is not None and c not in want:
            continue
        dt = dtype.get(c) if isinstance(dtype, dict) else dtype
        data[c] = _parse_column([r[j] for r in rows], na, dt)
    df = DataFrame(data) if data else DataFrame({c: [] for c in cols})
    if parse_dates:
        for c in (parse_dates if isinstance(parse_dates, (list, tuple)) else []):
            df[c] = to_datetime(df[c])
    if index_col is not None:
        key = cols[index_col] if isinstance(index_col, int) else index_col
        df = df.set_index(key)
    return df


def _json_rows(obj, orient):
    if isinstance(obj, list):
        return DataFrame(obj) if obj and isinstance(obj[0], dict) else DataFrame({0: obj})
    if isinstance(obj, dict):
        if orient == 'index':
            keys = list(obj)
            return DataFrame([obj[k] for k in keys], index=keys)
        if orient == 'split':
            return DataFrame(obj['data'], index=obj.get('index'), columns=obj['columns'])
        if obj and all(isinstance(v, dict) for v in obj.values()):
            idx = list(dict.fromkeys(i for v in obj.values() for i in v))
            df = DataFrame({k: [v.get(i, None) for i in idx] for k, v in obj.items()}, index=_maybe_int_labels(idx))
            return _numeric_na(df)
        if obj and all(isinstance(v, list) for v in obj.values()):
            return DataFrame(obj)
        return DataFrame([obj])
    raise ValueError('JSON does not describe a table')


def _maybe_int_labels(idx):
    try:
        return [int(i) for i in idx] if all(isinstance(i, str) and _INT.match(i) for i in idx) else idx
    except ValueError:
        return idx


def _numeric_na(df):
    for k in list(df._cols):
        s = df._cols[k]
        if s._kind == 'O' and all(v is None or isinstance(v, (int, float)) and not isinstance(v, bool) for v in s.tolist()):
            df._cols[k] = Series([_NAN if v is None else v for v in s.tolist()], index=df.index, name=k)
    return df


def read_json(path_or_buf, orient=None, lines=False, nrows=None, encoding=None, dtype=None, convert_dates=True, **kw):
    if isinstance(path_or_buf, str) and path_or_buf.lstrip()[:1] in ('{', '['):
        text = path_or_buf
    else:
        text = _open_text(path_or_buf, encoding)
    if lines:
        recs = []
        for ln in text.splitlines():
            if not ln.strip():
                continue
            recs.append(json.loads(ln))
            if nrows is not None and len(recs) >= nrows:
                break
        return _numeric_na(DataFrame(recs)) if recs else DataFrame()
    obj = json.loads(text)
    return _numeric_na(_json_rows(obj, orient))


def read_parquet(path, engine='auto', columns=None, **kw):
    from vectorphile.io.parquet import read_parquet_columns
    cols, meta = read_parquet_columns(path, columns)
    df = DataFrame({k: Series(v) for k, v in cols.items()}) if cols else DataFrame()
    pandas_meta = meta['key_value_metadata'].get('pandas')
    if pandas_meta:   # pyarrow stores pandas' index as a column named __index_level_0__ (or the index name)
        try:
            info = json.loads(pandas_meta)
            idx_cols = [c for c in info.get('index_columns', []) if isinstance(c, str) and c in df._cols]
            if idx_cols:
                key = idx_cols[0]
                df = df.set_index(key)
                if key.startswith('__index_level_'):
                    df.index.name = None
        except (ValueError, KeyError, TypeError):
            pass
    return df


# ---------------------------------------------------------------- Excel (.xlsx)

_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
       'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
       'rel': 'http://schemas.openxmlformats.org/package/2006/relationships'}
_DATE_FMT_IDS = set(range(14, 23)) | {45, 46, 47}


def _col_index(ref):
    letters = ''.join(ch for ch in ref if ch.isalpha())
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch.upper()) - 64
    return n - 1


def _excel_date(v, base1904=False):
    base = _dt.datetime(1904, 1, 1) if base1904 else _dt.datetime(1899, 12, 30)
    return base + _dt.timedelta(days=float(v))


def read_excel(io_, sheet_name=0, header=0, names=None, usecols=None, nrows=None, skiprows=None, dtype=None, engine=None, **kw):
    import xml.etree.ElementTree as ET
    src = io_ if hasattr(io_, 'read') else str(io_)
    if isinstance(src, str) and src.lower().endswith('.xls'):
        raise ValueError('old .xls files are not supported; save the workbook as .xlsx')
    with zipfile.ZipFile(src) as z:
        names_in = set(z.namelist())
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        base1904 = any(el.get('date1904') in ('1', 'true') for el in wb.iter(f"{{{_NS['m']}}}workbookPr"))
        sheets = [(s.get('name'), s.get(f"{{{_NS['r']}}}id")) for s in wb.iter(f"{{{_NS['m']}}}sheet")]
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        target = {r.get('Id'): r.get('Target') for r in rels}
        shared = []
        if 'xl/sharedStrings.xml' in names_in:
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(f"{{{_NS['m']}}}si"):
                shared.append(''.join(t.text or '' for t in si.iter(f"{{{_NS['m']}}}t")))
        date_styles = set()
        if 'xl/styles.xml' in names_in:
            st = ET.fromstring(z.read('xl/styles.xml'))
            custom = {}
            for nf in st.iter(f"{{{_NS['m']}}}numFmt"):
                code = (nf.get('formatCode') or '').lower()
                code = re.sub(r'"[^"]*"|\[[^\]]*\]', '', code)
                custom[int(nf.get('numFmtId'))] = any(c in code for c in ('d', 'm', 'y', 'h', 's')) and 'general' not in code
            xfs = st.find(f"{{{_NS['m']}}}cellXfs")
            if xfs is not None:
                for i, xf in enumerate(xfs):
                    fid = int(xf.get('numFmtId', 0))
                    if fid in _DATE_FMT_IDS or custom.get(fid):
                        date_styles.add(i)

        def load(which):
            if isinstance(which, int):
                name, rid = sheets[which]
            else:
                match = [s for s in sheets if s[0] == which]
                if not match:
                    raise ValueError(f'Worksheet named {which!r} not found')
                name, rid = match[0]
            path = target[rid]
            path = path.lstrip('/') if path.startswith('/') else 'xl/' + path
            root = ET.fromstring(z.read(path))
            grid = []
            for row in root.iter(f"{{{_NS['m']}}}row"):
                cells = {}
                for c in row.iter(f"{{{_NS['m']}}}c"):
                    t, s = c.get('t'), int(c.get('s', 0) or 0)
                    v = c.find(f"{{{_NS['m']}}}v")
                    if t == 'inlineStr':
                        val = ''.join(x.text or '' for x in c.iter(f"{{{_NS['m']}}}t"))
                    elif v is None or v.text is None:
                        continue
                    elif t == 's':
                        val = shared[int(v.text)]
                    elif t == 'b':
                        val = v.text == '1'
                    elif t in ('str', 'e'):
                        val = v.text
                    else:
                        txt = v.text
                        num = int(txt) if _INT.match(txt) else float(txt)
                        val = _excel_date(num, base1904) if s in date_styles else num
                    cells[_col_index(c.get('r'))] = val
                r_idx = int(row.get('r', len(grid) + 1)) - 1
                while len(grid) < r_idx:
                    grid.append({})
                grid.append(cells)
            return grid

        if sheet_name is None:
            return {name: _grid_frame(load(name), header, names, usecols, nrows, skiprows, dtype) for name, _ in sheets}
        if isinstance(sheet_name, list):
            return {s: _grid_frame(load(s), header, names, usecols, nrows, skiprows, dtype) for s in sheet_name}
        return _grid_frame(load(sheet_name), header, names, usecols, nrows, skiprows, dtype)


def _grid_frame(grid, header, names, usecols, nrows, skiprows, dtype):
    if skiprows:
        grid = grid[skiprows:] if isinstance(skiprows, int) else [r for i, r in enumerate(grid) if i not in set(skiprows)]
    while grid and not grid[0]:
        grid = grid[1:]
    width = max((max(r) + 1 for r in grid if r), default=0)
    rows = [[r.get(j) for j in range(width)] for r in grid]
    head = 0 if header is None or names is not None else header + 1  # text such as '' or 'NA' below the header is a missing value
    rows[head:] = [[None if isinstance(v, str) and v in NA_VALUES else v for v in r] for r in rows[head:]]
    if names is not None:
        cols = list(names)
    elif header is None:
        cols = list(range(width))
    else:
        h = rows[header] if rows else []
        cols = _mangle([str(c) if c is not None else f'Unnamed: {i}' for i, c in enumerate(h)])
        rows = rows[header + 1:]
    while rows and all(v is None for v in rows[-1]):
        rows.pop()
    if nrows is not None:
        rows = rows[:nrows]
    data = {}
    for j, c in enumerate(cols):
        vals = [r[j] if j < len(r) else None for r in rows]
        if all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in vals):
            vals = [_NAN if v is None else v for v in vals] if any(v is None for v in vals) else vals
        dt = dtype.get(c) if isinstance(dtype, dict) else dtype
        data[c] = Series(vals, dtype=dt)
    df = DataFrame(data)
    if usecols is not None:
        keep = [cols[u] if isinstance(u, int) else u for u in usecols]
        df = df[keep]
    return df


# ---------------------------------------------------------------- writing

def _csv_value(v, na_rep, float_format):
    if _isna_scalar(v):
        return na_rep
    if isinstance(v, float):
        return float_format % v if float_format else _fmt_float(v)
    if isinstance(v, bool):
        return 'True' if v else 'False'
    return str(v)


def to_csv(df, path_or_buf=None, sep=',', index=True, header=True, na_rep='', encoding='utf-8', float_format=None, columns=None,
           lineterminator='\n'):
    import os
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=sep, lineterminator=lineterminator or os.linesep, quoting=csv.QUOTE_MINIMAL)
    names = list(columns) if columns is not None else list(df._cols)
    if header:
        w.writerow(([df.index.name or ''] if index else []) + [str(c) for c in names])
    cols = [df._cols[c].tolist() for c in names]
    idx = df.index.tolist()
    for i in range(len(df)):
        w.writerow(([idx[i]] if index else []) + [_csv_value(c[i], na_rep, float_format) for c in cols])
    text = buf.getvalue()
    if path_or_buf is None:
        return text
    if hasattr(path_or_buf, 'write'):
        path_or_buf.write(text)
    else:
        with open(str(path_or_buf), 'w', encoding=encoding, newline='') as f:
            f.write(text)


def _json_value(v):
    if isinstance(v, float) and (v != v or v in (math.inf, -math.inf)):
        return None
    if isinstance(v, (_dt.datetime, _dt.date)):
        return v.isoformat()
    return v


def to_json(df, path_or_buf=None, orient=None, lines=False, indent=None, force_ascii=True):
    orient = orient or ('records' if lines else 'columns')
    if orient == 'records':
        recs = [{k: _json_value(v) for k, v in r.items()} for r in df.to_dict('records')]
        text = '\n'.join(json.dumps(r, ensure_ascii=force_ascii) for r in recs) if lines else json.dumps(recs, indent=indent, ensure_ascii=force_ascii)
    elif orient == 'split':
        text = json.dumps({'columns': list(df._cols), 'index': df.index.tolist(),
                           'data': [[_json_value(v) for v in r.values()] for r in df.to_dict('records')]}, indent=indent, ensure_ascii=force_ascii)
    elif orient == 'index':
        text = json.dumps({str(i): {k: _json_value(v) for k, v in r.items()} for i, r in zip(df.index.tolist(), df.to_dict('records'))},
                          indent=indent, ensure_ascii=force_ascii)
    else:
        text = json.dumps({str(k): {str(i): _json_value(v) for i, v in zip(df.index.tolist(), s.tolist())} for k, s in df._cols.items()},
                          indent=indent, ensure_ascii=force_ascii)
    if path_or_buf is None:
        return text
    if hasattr(path_or_buf, 'write'):
        path_or_buf.write(text)
    else:
        with open(str(path_or_buf), 'w', encoding='utf-8') as f:
            f.write(text)


def to_parquet(df, path, compression='zstd', index=None):
    from vectorphile.io.parquet import write_parquet_columns
    cols = {}
    if index or (index is None and not isinstance(df.index, RangeIndex)):
        cols['__index_level_0__' if df.index.name is None else df.index.name] = df.index.tolist()
    for k, s in df._cols.items():
        cols[str(k)] = s._v if s._kind in 'fib' else s.tolist()
    meta = None
    if len(cols) > len(df._cols):
        name = next(iter(cols))
        meta = {'pandas': json.dumps({'index_columns': [name], 'columns': [{'name': name}]})}
    write_parquet_columns(path, cols, compression=compression if compression != 'snappy' else 'zstd', key_value_metadata=meta)


def to_datetime(arg, errors='raise', format=None, unit=None, utc=False, **kw):
    from vectorphile.pandas._core import _to_datetime_scalar

    def one(v):
        if _isna_scalar(v):
            return None
        try:
            if unit is not None and isinstance(v, (int, float)):
                scale = {'s': 1, 'ms': 1e3, 'us': 1e6, 'ns': 1e9, 'D': 1 / 86400}[unit]
                return _dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=v / scale)
            return _dt.datetime.strptime(str(v), format) if format else _to_datetime_scalar(v)
        except (ValueError, TypeError):
            if errors == 'coerce':
                return None
            if errors == 'ignore':
                return v
            raise
    if isinstance(arg, Series):
        return arg._like([one(v) for v in arg.tolist()], 'M')
    if isinstance(arg, (list, tuple, Index)) or hasattr(arg, 'tolist'):
        return Series([one(v) for v in list(arg)], dtype='datetime64[ns]')
    return one(arg)
