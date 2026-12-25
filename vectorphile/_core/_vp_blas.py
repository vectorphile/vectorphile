"""
BLAS ctypes bridge — vectorphile's top-tier CPU matmul dispatch.

Attempts to load a system BLAS (OpenBLAS, MKL, Accelerate, BLIS) and
expose cblas_sgemm / cblas_dgemm as Python-callable functions.
No numpy, no torch — raw ctypes to the C library.
"""
from __future__ import annotations
import ctypes
import ctypes.util
import os
import sys

_blas_lib = None
_sgemm = None
_dgemm = None
_BLAS_AVAILABLE = False

# CBLAS row-major constants
_CblasRowMajor = 101
_CblasNoTrans  = 111
_CblasTrans    = 112

_CBLAS_SGEMM_CANDIDATES = [
    'cblas_sgemm',           # standard OpenBLAS / MKL / Accelerate
    'scipy_cblas_sgemm',     # scipy_openblas (Python wheels)
    'openblas_cblas_sgemm',  # some OpenBLAS builds
]
_CBLAS_DGEMM_CANDIDATES = [
    'cblas_dgemm',
    'scipy_cblas_dgemm',
    'openblas_cblas_dgemm',
]
_CBLAS_SGEMV_CANDIDATES = [
    'cblas_sgemv',
    'scipy_cblas_sgemv',
    'openblas_cblas_sgemv',
]

_sgemv = None

def _try_load(names):
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            # Accept if any known cblas symbol exists
            if any(hasattr(lib, s) for s in _CBLAS_SGEMM_CANDIDATES):
                return lib
        except OSError:
            pass
    return None

def _find_blas():
    global _blas_lib, _sgemm, _dgemm, _BLAS_AVAILABLE

    candidates = []

    if sys.platform == 'win32':
        mkl_candidates = []
        openblas_candidates = []

        # Highest priority: MKL from PyTorch's lib directory (Intel MKL, fastest)
        try:
            import site as _site
            import glob as _glob
            for sp in _site.getsitepackages():
                for torch_lib in _glob.glob(os.path.join(sp, 'torch', 'lib', 'mkl_rt*.dll')):
                    mkl_candidates.insert(0, torch_lib)
                # Also look for MKL in .libs dirs
                for d in _glob.glob(os.path.join(sp, '*.libs', '*.dll')):
                    bn = os.path.basename(d).lower()
                    if 'mkl' in bn:
                        mkl_candidates.append(d)
                    elif any(x in bn for x in ('openblas', 'blas', 'lapack')):
                        openblas_candidates.append(d)
        except Exception:
            pass

        # MKL from conda or Intel oneAPI
        for env_var in ('CONDA_PREFIX', 'CONDA_DEFAULT_ENV'):
            prefix = os.environ.get(env_var, '')
            if prefix:
                mkl_candidates += [
                    os.path.join(prefix, 'Library', 'bin', 'mkl_rt.dll'),
                    os.path.join(prefix, 'Library', 'bin', 'mkl_rt.1.dll'),
                ]
                openblas_candidates.append(
                    os.path.join(prefix, 'Library', 'bin', 'libopenblas.dll'))

        # MKL via system PATH (last MKL option)
        mkl_candidates += ['mkl_rt.dll', 'mkl_rt.1.dll', 'mkl_rt.2.dll']
        # OpenBLAS as fallback
        openblas_candidates += ['libopenblas.dll', 'openblas.dll']

        # MKL first, then OpenBLAS
        candidates += mkl_candidates + openblas_candidates

    elif sys.platform == 'darwin':
        candidates += [
            # Apple Accelerate (always available on macOS 10.3+)
            '/System/Library/Frameworks/Accelerate.framework/Accelerate',
            '/usr/lib/libcblas.dylib',
            # OpenBLAS via homebrew
            '/opt/homebrew/opt/openblas/lib/libopenblas.dylib',
            '/usr/local/opt/openblas/lib/libopenblas.dylib',
            'libopenblas.dylib',
        ]
    else:
        # Linux
        candidates += [
            # OpenBLAS — most common
            'libopenblas.so', 'libopenblas.so.0',
            '/usr/lib/libopenblas.so', '/usr/lib/libopenblas.so.0',
            '/usr/lib/x86_64-linux-gnu/libopenblas.so.0',
            '/usr/lib/aarch64-linux-gnu/libopenblas.so.0',
            # MKL
            'libmkl_rt.so', 'libmkl_rt.so.2',
            '/opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so',
            # BLIS
            'libblis.so', 'libblis.so.3',
            # LAPACK/BLAS generic
            'libblas.so', 'libblas.so.3',
            '/usr/lib/x86_64-linux-gnu/blas/libblas.so.3',
        ]
        # Also try ctypes.util
        for name in ('openblas', 'blas', 'mkl_rt'):
            found = ctypes.util.find_library(name)
            if found:
                candidates.insert(0, found)

    lib = _try_load(candidates)
    if lib is None:
        return

    # Set up sgemm: C = alpha*A*B + beta*C
    # cblas_sgemm(Order, TransA, TransB, M, N, K,
    #             alpha, A, lda, B, ldb, beta, C, ldc)
    # Find the first available sgemm symbol (handle prefixed builds)
    sg = None
    for sym in _CBLAS_SGEMM_CANDIDATES:
        try:
            sg = getattr(lib, sym)
            break
        except AttributeError:
            pass
    if sg is None:
        return
    sg.restype = None
    sg.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # Order, TransA, TransB
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_float,                              # alpha
        ctypes.c_void_p, ctypes.c_int,              # A, lda
        ctypes.c_void_p, ctypes.c_int,              # B, ldb
        ctypes.c_float,                              # beta
        ctypes.c_void_p, ctypes.c_int,              # C, ldc
    ]
    _sgemm = sg

    dg = None
    for sym in _CBLAS_DGEMM_CANDIDATES:
        try:
            dg = getattr(lib, sym)
            break
        except AttributeError:
            pass
    if dg is not None:
        dg.restype = None
        dg.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_double,
            ctypes.c_void_p, ctypes.c_int,
        ]
        _dgemm = dg

    # Limit thread count to 4 — avoids thread-spawn overhead for small GEMMs
    for _tset_sym in ('MKL_Set_Num_Threads', 'mkl_set_num_threads',
                      'openblas_set_num_threads', 'goto_set_num_threads'):
        try:
            _tset_fn = getattr(lib, _tset_sym)
            _tset_fn.restype = None
            _tset_fn.argtypes = [ctypes.c_int]
            _tset_fn(4)
            break
        except (AttributeError, Exception):
            pass

    # sgemv — matrix-vector product (faster than sgemm for single-column output)
    sv = None
    for sym in _CBLAS_SGEMV_CANDIDATES:
        try:
            sv = getattr(lib, sym)
            break
        except AttributeError:
            pass
    if sv is not None:
        sv.restype = None
        sv.argtypes = [
            ctypes.c_int, ctypes.c_int,         # Order, Trans
            ctypes.c_int, ctypes.c_int,         # M, N
            ctypes.c_float,                      # alpha
            ctypes.c_void_p, ctypes.c_int,      # A, lda
            ctypes.c_void_p, ctypes.c_int,      # x, incx
            ctypes.c_float,                      # beta
            ctypes.c_void_p, ctypes.c_int,      # y, incy
        ]
        _sgemv = sv

    _blas_lib = lib
    _BLAS_AVAILABLE = True


# Lazy-initialise on first use
_blas_probed = False

def _ensure_probed():
    global _blas_probed
    if not _blas_probed:
        _blas_probed = True
        try:
            _find_blas()
        except Exception:
            pass
        # Pre-warm BLAS thread pool with a tiny matmul to avoid first-call latency
        if _BLAS_AVAILABLE and _sgemm is not None:
            try:
                import array as _wa
                _w = _wa.array('f', [1.0] * 16)
                _o = _wa.array('f', bytes(4 * 16))
                _ap = ctypes.cast(_w.buffer_info()[0], ctypes.c_void_p)
                _bp = ctypes.cast(_w.buffer_info()[0], ctypes.c_void_p)
                _cp = ctypes.cast(_o.buffer_info()[0], ctypes.c_void_p)
                _sgemm(_CblasRowMajor, _CblasNoTrans, _CblasNoTrans,
                       4, 4, 4, 1.0, _ap, 4, _bp, 4, 0.0, _cp, 4)
            except Exception:
                pass


def sgemm(a_buf, b_buf, out_buf, M: int, K: int, N: int) -> bool:
    """
    Compute out = A @ B in float32 via system BLAS.
    a_buf, b_buf, out_buf are array.array('f', ...) objects.
    Returns True on success, False if BLAS unavailable.
    """
    _ensure_probed()
    if not _BLAS_AVAILABLE or _sgemm is None:
        return False
    a_ptr = ctypes.cast(a_buf.buffer_info()[0], ctypes.c_void_p)
    b_ptr = ctypes.cast(b_buf.buffer_info()[0], ctypes.c_void_p)
    c_ptr = ctypes.cast(out_buf.buffer_info()[0], ctypes.c_void_p)
    _sgemm(
        _CblasRowMajor, _CblasNoTrans, _CblasNoTrans,
        M, N, K,
        1.0,
        a_ptr, K,
        b_ptr, N,
        0.0,
        c_ptr, N,
    )
    return True


def sgemm_transB(a_buf, b_buf, out_buf, M: int, K: int, N: int) -> bool:
    """
    Compute out = A @ B^T in float32 via system BLAS (B is stored row-major as N×K).
    a_buf: M×K row-major, b_buf: N×K row-major (the original un-transposed matrix).
    Returns True on success.
    """
    _ensure_probed()
    if not _BLAS_AVAILABLE or _sgemm is None:
        return False
    a_ptr = ctypes.cast(a_buf.buffer_info()[0], ctypes.c_void_p)
    b_ptr = ctypes.cast(b_buf.buffer_info()[0], ctypes.c_void_p)
    c_ptr = ctypes.cast(out_buf.buffer_info()[0], ctypes.c_void_p)
    # A is M×K (lda=K), B stored as N×K (ldb=K), transB=Trans → computes A @ B^T → M×N
    _sgemm(
        _CblasRowMajor, _CblasNoTrans, _CblasTrans,
        M, N, K,
        1.0,
        a_ptr, K,
        b_ptr, K,
        0.0,
        c_ptr, N,
    )
    return True


def sgemv(a_buf, x_buf, out_buf, M: int, K: int) -> bool:
    """
    Compute out = A @ x in float32 via BLAS sgemv (A is M×K, x is K×1, out is M×1).
    Faster than sgemm for single-column output.
    """
    _ensure_probed()
    if not _BLAS_AVAILABLE or _sgemv is None:
        return False
    a_ptr = ctypes.cast(a_buf.buffer_info()[0], ctypes.c_void_p)
    x_ptr = ctypes.cast(x_buf.buffer_info()[0], ctypes.c_void_p)
    y_ptr = ctypes.cast(out_buf.buffer_info()[0], ctypes.c_void_p)
    _sgemv(
        _CblasRowMajor, _CblasNoTrans,
        M, K,
        1.0,
        a_ptr, K,
        x_ptr, 1,
        0.0,
        y_ptr, 1,
    )
    return True


def dgemm(a_buf, b_buf, out_buf, M: int, K: int, N: int) -> bool:
    """Float64 variant."""
    _ensure_probed()
    if not _BLAS_AVAILABLE or _dgemm is None:
        return False
    a_ptr = ctypes.cast(a_buf.buffer_info()[0], ctypes.c_void_p)
    b_ptr = ctypes.cast(b_buf.buffer_info()[0], ctypes.c_void_p)
    c_ptr = ctypes.cast(out_buf.buffer_info()[0], ctypes.c_void_p)
    _dgemm(
        _CblasRowMajor, _CblasNoTrans, _CblasNoTrans,
        M, N, K,
        1.0, a_ptr, K, b_ptr, N, 0.0, c_ptr, N,
    )
    return True


def available() -> bool:
    _ensure_probed()
    return _BLAS_AVAILABLE


def name() -> str:
    _ensure_probed()
    if _blas_lib is None:
        return 'none'
    return getattr(_blas_lib, '_name', str(_blas_lib))
