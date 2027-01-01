@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set PYDIR=C:\Python314
set REPOROOT=%~dp0..
set SRCDIR=%REPOROOT%\vectorphile\_core\csrc
set ISPCDIR=%REPOROOT%\vectorphile\_core\ispc
set OUTDIR=%REPOROOT%\vectorphile\_core
set ISPC_EXE=C:\ispc\ispc-v1.25.3-windows\bin\ispc.exe

set ISPC_OBJ=
set ISPC_FLAGS=

if exist "%ISPC_EXE%" (
    echo Compiling ISPC kernels...
    "%ISPC_EXE%" "%ISPCDIR%\vp_kernels.ispc" --target=avx2-i32x8 --arch=x86-64 -o "%ISPCDIR%\vp_kernels.obj" -h "%ISPCDIR%\vp_kernels_ispc.h"
    if %ERRORLEVEL% neq 0 (
        echo ISPC svml failed, retrying with default math...
        "%ISPC_EXE%" "%ISPCDIR%\vp_kernels.ispc" --target=avx2-i32x8 --arch=x86-64 -o "%ISPCDIR%\vp_kernels.obj" -h "%ISPCDIR%\vp_kernels_ispc.h"
    )
    if %ERRORLEVEL% equ 0 (
        set ISPC_OBJ="%ISPCDIR%\vp_kernels.obj"
        set ISPC_FLAGS=/DVP_HAVE_ISPC /I"%ISPCDIR%"
        echo ISPC kernels OK.
    ) else (
        echo WARNING: ISPC failed, building AVX2-only.
    )
) else (
    echo ISPC not found, building AVX2-only.
)

rem Build with AVX2 (safe default for all modern x86-64 CPUs including 12th/13th Gen Intel
rem which disable AVX-512 in microcode). Use /arch:AVX512 only on Skylake-X/Ice Lake/Zen 4+.
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /GL /W3 /I"%PYDIR%\include" %ISPC_FLAGS% /LD /MD "%SRCDIR%\vp_core.c" %ISPC_OBJ% /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_core.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_core.lib" /LTCG

echo Build exit code: %ERRORLEVEL%

rem Native decision trees (vectorphile.ml.tree)
cl.exe /nologo /O2 /arch:AVX2 /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_tree.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_tree.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_tree.lib"
echo vp_tree exit code: %ERRORLEVEL%

rem Native solvers: logistic regression (L-BFGS), SVM (SMO)
cl.exe /nologo /O2 /arch:AVX2 /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_ml.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_ml.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_ml.lib"
echo vp_ml exit code: %ERRORLEVEL%

echo Building native boosting engine (_vp_hgb)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_hgb.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_hgb.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_hgb.lib"
echo vp_hgb exit code: %ERRORLEVEL%

echo Building native neighbours / kernels / SPD linear algebra (_vp_kern)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_kern.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_kern.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_kern.lib"
echo vp_kern exit code: %ERRORLEVEL%
echo Building native linear-model solvers (_vp_lin)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_lin.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_lin.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_lin.lib"
echo vp_lin exit code: %ERRORLEVEL%
echo Building native clustering kernels (_vp_clu)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_clu.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_clu.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_clu.lib"
echo vp_clu exit code: %ERRORLEVEL%
echo Building native neural-network kernels (_vp_nn)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_nn.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_nn.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_nn.lib"
echo vp_nn exit code: %ERRORLEVEL%
echo Building native preprocessing kernels (_vp_prep)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_prep.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_prep.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_prep.lib"
echo vp_prep exit code: %ERRORLEVEL%
echo Building native image codecs and resampling (_vp_img)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_img.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_img.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_img.lib"
echo vp_img exit code: %ERRORLEVEL%
echo Building native spatial algorithms (_vp_spa)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_spa.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_spa.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_spa.lib"
echo vp_spa exit code: %ERRORLEVEL%
echo Building native sparse matrices and graphs (_vp_spm)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_spm.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_spm.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_spm.lib"
echo vp_spm exit code: %ERRORLEVEL%
echo Building native scientific core (_vp_sci)...
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRCDIR%\vp_sci.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_sci.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_sci.lib"
echo vp_sci exit code: %ERRORLEVEL%
echo Building native random numbers (_vp_rng)...
cl.exe /nologo /O2 /fp:precise /DNDEBUG /W3 /I"%PYDIR%\include" /I"%SRCDIR%\nprandom" /LD /MD "%SRCDIR%\vp_rng.c" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUTDIR%\_vp_rng.cp314-win_amd64.pyd" /IMPLIB:"%OUTDIR%\_vp_rng.lib"
echo vp_rng exit code: %ERRORLEVEL%
