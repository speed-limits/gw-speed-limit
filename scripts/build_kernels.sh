#!/bin/bash
# Builds the compiled kernels of gwsl.kernels: the library of the CPU and, if nvcc is found, that of the GPU, with the
# flags of CMakeLists.txt (which pip install . uses), for development without reinstalling the package.
#
#   scripts/build_kernels.sh [out_dir]
#
# The libraries go next to src/gwsl/kernels/__init__.py, where gwsl.kernels looks for them, or into out_dir (then set
# GWSL_KERNEL_DIR to it). PYTHON is the Python of the environment whose jaxlib the kernels are built against; CXX and
# NVCC are the compilers, and CUDA_ARCH the architecture of the GPU. nvcc should be that of the CUDA runtime that JAX
# uses (12.9 here). The kernels of SEOBNRv5PHM have their own flags (no -use_fast_math).
set -euo pipefail
kernels=$(cd "$(dirname "$0")/../src/gwsl/kernels" && pwd)
out=${1:-$kernels}
mkdir -p "$out"
python=${PYTHON:-python}
jaxlib=$("$python" -c "import jaxlib, os; print(os.path.join(os.path.dirname(jaxlib.__file__), 'include'))")
cxx=${CXX:-g++}
nvcc=${NVCC:-nvcc}
arch=${CUDA_ARCH:-sm_89}

"$cxx" -O3 -march=native -fopenmp -fno-math-errno -fno-trapping-math -w -shared -fPIC -I"$jaxlib" -I"$kernels" \
    "$kernels/cpu.cc" -o "$out/libgwsl_cpu.so" &
if command -v "$nvcc" > /dev/null; then
    (
        "$nvcc" -O3 -arch="$arch" -use_fast_math -std=c++17 -diag-suppress 940,2473 -shared -Xcompiler -fPIC,-w,-fopenmp \
            -lgomp -I"$jaxlib" -I"$kernels" "$kernels"/gpu/{aligned,precessing,samplers}.cu -o "$out/libgwsl_cuda.so"
        # The two CUDA stages use the same sampler definitions in separate libraries.
        flags=(-O3 -arch="$arch" -std=c++17 -diag-suppress 940,2473 -Xcompiler=-fPIC,-w -I"$kernels")
        "$cxx" -O3 -std=c++17 -I"$kernels" -fPIC -fopenmp -c "$kernels/aligned_host.cc" -o "$out/aligned_host.o"
        "$nvcc" "${flags[@]}" -use_fast_math -Xcompiler=-fopenmp -shared "$kernels/gpu/cuda_aligned.cu" \
            "$out/aligned_host.o" -lgomp -o "$out/libgwsl_cuda_aligned.so"
        "$nvcc" "${flags[@]}" -use_fast_math -c "$kernels/gpu/cuda_stage.cu" -o "$out/cuda_stage.o"
        for detectors in 1 2 3; do
            suffix="_$detectors"
            if [[ $detectors == 2 ]]; then suffix=""; fi
            "$nvcc" "${flags[@]}" --expt-relaxed-constexpr -DGWSL_EOB_DETECTORS="$detectors" -shared \
                "$kernels/gpu/seobnr.cu" "$out/cuda_stage.o" -o "$out/libgwsl_cuda_eob$suffix.so"
        done
    ) &
else
    echo "nvcc not found: the GPU library is not built" >&2
fi
wait
