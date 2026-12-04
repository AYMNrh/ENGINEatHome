@echo off
rem Native Windows build of Strata PR #7774 (saatvik-viniak/Strata@ac85058) for the RTX 5070 Ti (sm_120).
rem No-admin toolchain: portable MSVC 14.44 + Windows SDK 10.0.26100 (portable-msvc.py, VS 2022) and CUDA 13.3.1 redist.
call F:\q4lab\wintools\msvc\setup_x64.bat
set CUDA_PATH=F:\q4lab\wintools\cuda13.3
set PATH=%CUDA_PATH%\bin;F:\q4lab\venv\Scripts;%PATH%
cd /d F:\q4lab\strata-pr7774
cmake -S engine -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite -DCUDAToolkit_ROOT=%CUDA_PATH% -DCMAKE_CUDA_COMPILER=%CUDA_PATH%\bin\nvcc.exe ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl > F:\q4lab\wintools\build-win.cmake.log 2>&1
if errorlevel 1 (echo CMAKE_FAILED & exit /b 1)
cmake --build build-win --target strata -j 14 > F:\q4lab\wintools\build-win.log 2>&1
if errorlevel 1 (echo BUILD_FAILED & exit /b 1)
echo BUILD_OK
