@echo off
REM Builds the GPU backend: _vp_gpu (needs only a C compiler) and vp_gpu.ptx (needs nvcc from the CUDA toolkit, 11.0 or later; machines
REM that only use vectorphile need neither). nvcc 12.0 accepts the Visual Studio 2022 compiler, so that one is used here.
REM Usage: scripts\build_vp_gpu_win.bat [output directory]
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PYDIR=C:\Python314
set SRC=%~dp0..\vectorphile\_core\csrc
set OUT=%~1
if "%OUT%"=="" set OUT=%~dp0..\vectorphile\_core
set "PATH=%PATH%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin"
nvcc -ptx -arch=compute_75 -O3 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -o "%OUT%\vp_gpu.ptx" "%SRC%\vp_gpu_kernels.cu"
if errorlevel 1 exit /b 1
cl.exe /nologo /std:c11 /O2 /DNDEBUG /W3 /I"%PYDIR%\include" /LD /MD "%SRC%\vp_gpu.c" /Fo"%TEMP%\vp_gpu.obj" /link /LIBPATH:"%PYDIR%\libs" python314.lib /OUT:"%OUT%\_vp_gpu.cp314-win_amd64.pyd" /IMPLIB:"%TEMP%\_vp_gpu.lib"
exit /b %ERRORLEVEL%
