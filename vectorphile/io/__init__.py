"""File I/O — MAT files, Parquet, HDF5, WAV, Arrow formats."""
from __future__ import annotations
import struct
import json
import pickle
from pathlib import Path

# ── MAT files (MATLAB 5, as scipy.io) ─────────────────────────────────────────
from vectorphile.io.matlab import loadmat, savemat  # noqa: E402

# ── WAV and Matrix Market files (as scipy.io) ────────────────────────────────
from vectorphile.io.wav import read as wavfile_read, write as wavfile_write  # noqa: E402
from vectorphile.io.mmio import mminfo, mmread, mmwrite  # noqa: E402


# ── Parquet / Arrow ──────────────────────────────────────────────────────────
def read_parquet(source, columns=None, use_threads=True):
    """{column: list of values}"""
    from vectorphile.io.parquet import read_parquet_columns
    return {k: v.tolist() if hasattr(v, 'tolist') else list(v) for k, v in read_parquet_columns(source, columns)[0].items()}


def write_parquet(table_dict, where, compression='zstd', **kwargs):
    from vectorphile.io.parquet import write_parquet_columns
    write_parquet_columns(where, table_dict, compression=compression, **kwargs)


def _feather():
    try:
        import pyarrow.feather as f
    except ImportError:
        raise ImportError('Feather files need pyarrow; vectorphile reads and writes Parquet without it') from None
    return f


def read_feather(source, columns=None, use_threads=True, **kwargs):
    return _feather().read_table(source, columns=columns, use_threads=use_threads, **kwargs).to_pydict()


def write_feather(table_dict, dest, compression='lz4', **kwargs):
    f = _feather()
    import pyarrow as pa
    f.write_feather(pa.table({k: pa.array(v) for k, v in table_dict.items()}), dest, compression=compression, **kwargs)


def read_csv_arrow(input_file, **kwargs):
    from pyarrow import csv
    return csv.read_csv(input_file, **kwargs).to_pydict()


# ── HDF5 ─────────────────────────────────────────────────────────────────────
try:
    import h5py as _h5py

    def read_hdf(filename, key=None, **kwargs):
        with _h5py.File(filename, 'r') as f:
            if key:
                return list(f[key])
            return {k: list(f[k]) for k in f.keys()}

    def write_hdf(filename, data, key='data', mode='a', **kwargs):
        with _h5py.File(filename, mode) as f:
            if isinstance(data, dict):
                for k, v in data.items():
                    if k in f: del f[k]
                    f.create_dataset(k, data=v, **kwargs)
            else:
                if key in f: del f[key]
                f.create_dataset(key, data=data, **kwargs)

except ImportError:
    def read_hdf(*a, **k): raise ImportError("h5py required for HDF5 I/O. pip install h5py")
    def write_hdf(*a, **k): raise ImportError("h5py required for HDF5 I/O. pip install h5py")

# ── NetCDF4 ───────────────────────────────────────────────────────────────────
try:
    import netCDF4 as _nc4

    def read_netcdf(filename, variables=None, **kwargs):
        ds = _nc4.Dataset(filename, 'r', **kwargs)
        if variables:
            result = {v: list(ds.variables[v][:]) for v in variables}
        else:
            result = {k: list(ds.variables[k][:]) for k in ds.variables.keys()}
        ds.close()
        return result

    def write_netcdf(filename, data, dimensions=None, **kwargs):
        ds = _nc4.Dataset(filename, 'w', **kwargs)
        if dimensions:
            for name, size in dimensions.items():
                ds.createDimension(name, size)
        for name, arr in data.items():
            if hasattr(arr, 'shape'):
                shape = arr.shape
                dims = tuple(f'dim{i}' for i in range(len(shape)))
            else:
                flat = list(arr) if not isinstance(arr, list) else arr
                shape = (len(flat),)
                dims = ('dim0',)
            for d, s in zip(dims, shape):
                if d not in ds.dimensions:
                    ds.createDimension(d, s)
            var = ds.createVariable(name, 'f4', dims)
            var[:] = arr
        ds.close()

except ImportError:
    def read_netcdf(*a, **k): raise ImportError("netCDF4 required. pip install netCDF4")
    def write_netcdf(*a, **k): raise ImportError("netCDF4 required. pip install netCDF4")

# ── Pure-Python array serialization (replaces numpy save/load) ────────────────

def _to_flat(arr) -> tuple:
    """Return (flat_list, shape) for any array-like."""
    if hasattr(arr, '_data') and hasattr(arr._data, 'to_flat_list'):
        return arr._data.to_flat_list(), arr._data.shape
    if hasattr(arr, 'to_flat_list'):
        return arr.to_flat_list(), getattr(arr, 'shape', (len(arr.to_flat_list()),))
    if isinstance(arr, list):
        flat = []
        def _r(v):
            if isinstance(v, list):
                for i in v: _r(i)
            else: flat.append(float(v))
        _r(arr); return flat, (len(arr),)
    return [float(arr)], (1,)


def save(file, arr, **kwargs):
    """Save a single array to a .vpa file (vectorphile format, JSON-based)."""
    flat, shape = _to_flat(arr)
    with open(str(file), 'w') as f:
        json.dump({'shape': list(shape), 'data': flat}, f)


def load(file, **kwargs) -> list:
    """Load from a .vpa file. Returns flat list."""
    path = str(file)
    if path.endswith('.json') or path.endswith('.vpa'):
        with open(path) as f:
            obj = json.load(f)
        return obj.get('data', obj)
    with open(path, 'rb') as f:
        return pickle.load(f)


def savez(file, *args, **kwds):
    """Save multiple arrays to a JSON archive (.vpz)."""
    arrays = {}
    for i, a in enumerate(args):
        flat, shape = _to_flat(a)
        arrays[f'arr_{i}'] = {'shape': list(shape), 'data': flat}
    for k, v in kwds.items():
        flat, shape = _to_flat(v)
        arrays[k] = {'shape': list(shape), 'data': flat}
    with open(str(file), 'w') as f:
        json.dump(arrays, f)


savez_compressed = savez  # same format


def savetxt(fname, X, fmt='%.18e', delimiter=' ', newline='\n', header='',
            footer='', comments='# ', encoding=None):
    """Save array to text file."""
    flat, shape = _to_flat(X)
    rows = shape[0] if len(shape) > 1 else 1
    cols = shape[1] if len(shape) > 1 else len(flat)
    lines = []
    if header:
        lines.append(comments + header)
    for r in range(rows):
        row_data = flat[r*cols:(r+1)*cols]
        lines.append(delimiter.join(fmt % v for v in row_data))
    if footer:
        lines.append(comments + footer)
    text = newline.join(lines) + newline
    mode = 'w' if encoding is None else 'w'
    with open(fname, mode, encoding=encoding or 'utf-8') as f:
        f.write(text)


def loadtxt(fname, dtype=float, comments='#', delimiter=None, converters=None,
            skiprows=0, usecols=None, unpack=False, ndmin=0, encoding='bytes', max_rows=None):
    """Load array from text file."""
    rows = []
    with open(fname, 'r', encoding='utf-8' if encoding == 'bytes' else encoding) as f:
        for i, line in enumerate(f):
            if i < skiprows: continue
            line = line.strip()
            if not line: continue
            if comments and line.startswith(comments): continue
            if max_rows is not None and len(rows) >= max_rows: break
            vals = line.split(delimiter) if delimiter else line.split()
            if usecols is not None:
                vals = [vals[c] for c in usecols]
            if converters:
                row = [converters.get(j, dtype)(v) for j, v in enumerate(vals)]
            else:
                row = [dtype(v) for v in vals]
            rows.append(row)
    if not rows: return []
    if len(rows[0]) == 1:
        return [r[0] for r in rows]
    return rows


def genfromtxt(fname, dtype=float, comments='#', delimiter=None, skip_header=0,
               skip_footer=0, converters=None, missing_values=None, filling_values=None,
               usecols=None, names=None, **kwargs):
    """Load data from text file, handling missing values."""
    fill = filling_values if filling_values is not None else 0.0
    rows = []
    with open(fname, 'r') as f:
        lines = f.readlines()
    lines = lines[skip_header:len(lines)-skip_footer if skip_footer else None]
    for line in lines:
        line = line.strip()
        if not line: continue
        if comments and line.startswith(comments): continue
        vals = line.split(delimiter) if delimiter else line.split()
        if usecols is not None:
            vals = [vals[c] for c in usecols]
        row = []
        for j, v in enumerate(vals):
            v = v.strip()
            if missing_values and v in (missing_values if isinstance(missing_values,(list,tuple)) else [missing_values]):
                row.append(fill)
            else:
                try:
                    row.append(dtype(v))
                except (ValueError, TypeError):
                    row.append(fill)
        rows.append(row)
    return rows
