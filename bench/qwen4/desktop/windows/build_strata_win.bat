@echo off
if not defined QWEN4_LAB_ROOT exit /b 2
rem Native Windows build of Strata PR #7774 (saatvik-viniak/Strata@ac85058) for the RTX 5070 Ti (sm_120).
rem No-admin toolchain: portable MSVC 14.44 + Windows SDK 10.0.26100 (portable-msvc.py, VS 2022) and CUDA 13.3.1 redist.
call %QWEN4_LAB_ROOT%\wintools\msvc\setup_x64.bat
set CUDA_PATH=%QWEN4_LAB_ROOT%\wintools\cuda13.3
set PATH=%CUDA_PATH%\bin;%QWEN4_LAB_ROOT%\venv\Scripts;%PATH%
cd /d %QWEN4_LAB_ROOT%\strata-pr7774
cmake -S engine -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite -DCUDAToolkit_ROOT=%CUDA_PATH% -DCMAKE_CUDA_COMPILER=%CUDA_PATH%\bin\nvcc.exe ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl > %QWEN4_LAB_ROOT%\wintools\build-win.cmake.log 2>&1
if errorlevel 1 (echo CMAKE_FAILED & exit /b 1)
cmake --build build-win --target strata -j 14 > %QWEN4_LAB_ROOT%\wintools\build-win.log 2>&1
if errorlevel 1 (echo BUILD_FAILED & exit /b 1)
echo BUILD_OK
