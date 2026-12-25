"""The compiled core. Every array operation runs in it, so the library cannot work without it."""
try:
    from vectorphile._core import _vp_core as C
except ImportError as e:
    raise ImportError(
        "vectorphile's compiled core (_vp_core) is missing or was built for another Python version. Build it with "
        "scripts/build_vp_core_win.bat (Windows) or scripts/build_vp_core_linux.sh.") from e
if not hasattr(C, 'ArrayBase'):
    raise ImportError("vectorphile's compiled core is older than its Python files. Run scripts/build_vp_core_win.bat or scripts/build_vp_core_linux.sh.")
