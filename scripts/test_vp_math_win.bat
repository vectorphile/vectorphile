@echo off
rem Builds and runs the exhaustive accuracy test for vp_math.h with the extension's compiler flags.
rem Usage: test_vp_math_win.bat <outdir> [stride] [function names...]
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set OUT=%~1
if not exist "%OUT%" mkdir "%OUT%"
cl.exe /nologo /O2 /arch:AVX2 /openmp /fp:fast /W3 /Fo"%OUT%\\" /Fe"%OUT%\vp_math_exhaustive.exe" "%~dp0..\tests\native\vp_math_exhaustive.c"
