"""vectorphile._core: the arrays everything else is built on, and the functions on them. The work is done by the compiled core."""
from vectorphile._core.ndarray import NDArray, array, zeros, ones, full, empty, eye, arange, linspace


def _detect_cpu_features() -> dict:
    """Which SIMD instruction sets this CPU supports."""
    import sys
    try:
        if sys.platform == 'win32':
            import ctypes
            has = ctypes.windll.kernel32.IsProcessorFeaturePresent
            avx2 = bool(has(40))                               # PF_AVX2_INSTRUCTIONS_AVAILABLE
            return {'avx2': avx2, 'avx512f': bool(has(41)), 'fma': avx2}     # Windows has no flag for FMA; every x86-64 CPU with AVX2 has it
        with open('/proc/cpuinfo') as f: flags = set(f.read().lower().split())
        return {k: k in flags for k in ('avx2', 'avx512f', 'fma')}
    except Exception:
        return {'avx2': False, 'avx512f': False, 'fma': False}


CPU_FEATURES = _detect_cpu_features()
from vectorphile._core.ops import (  # noqa: E402
    add, subtract, multiply, divide, matmul, dot, maximum, minimum, where, abs as vp_abs, sqrt, exp, log, sin, cos, tan, sinh, cosh, tanh,
    sum as vp_sum, mean as vp_mean, max as vp_max, min as vp_min, clip, reshape, transpose, concatenate, stack)

__all__ = [
    'NDArray', 'array', 'zeros', 'ones', 'full', 'empty', 'eye', 'arange', 'linspace', 'add', 'subtract', 'multiply', 'divide', 'matmul', 'dot', 'maximum', 'minimum', 'where', 'vp_abs',
    'sqrt', 'exp', 'log', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'vp_sum', 'vp_mean', 'vp_max', 'vp_min', 'clip', 'reshape', 'transpose', 'concatenate', 'stack']
