#!/bin/bash
set -e
mkdir -p ~/q4lab && cd ~/q4lab
[ -d venv ] || python3 -m venv venv
./venv/bin/pip -q install cmake ninja numpy
export PATH=$HOME/q4lab/venv/bin:/usr/local/cuda-13.3/bin:$PATH
[ -d strata ] || git clone -q https://github.com/Niko1221/Strata.git strata
cd strata
git remote add saatvik https://github.com/saatvik-viniak/Strata.git 2>/dev/null || true
git remote add phosphor https://github.com/phosphorhouse/Strata.git 2>/dev/null || true
git fetch -q saatvik qwen4-35b-a3b; git fetch -q phosphor main
[ -d ../strata-pr7774 ] || git worktree add -q ../strata-pr7774 saatvik/qwen4-35b-a3b
cd ../strata-pr7774
git log -1 --format="building %h %s"
cmake -S engine -B build-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc > ../build-sm120.cmake.log 2>&1
cmake --build build-sm120 --target strata -j 14 > ../build-sm120.log 2>&1
echo BUILD_OK
