# syntax=docker/dockerfile:1
#
# gwsl runtime image, for running parameter estimation on clusters (e.g. the OSPool, from CVMFS).
#
# gwsl is installed in editable mode from its git checkout in /opt/gw-speed-limit, as in docs/collaborators.md, so
# that every run records the commit and uv.lock it was made with. Everything goes into the system Python, whose
# python and gwsl are on the default PATH: an image run from CVMFS does not get the ENV of this file.
FROM ghcr.io/astral-sh/uv:0.11.17 AS uv

FROM python:3.11-slim-bookworm

# GPUs from Volta (7.0) to Hopper (9.0), and the PTX of 9.0 for newer ones
ARG CUDAARCHS="70-real;75-real;80-real;86-real;89-real;90"

ENV PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    UV_NO_CACHE=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_COMPILE_BYTECODE=1

# git gives each run its commit, whoever owns the checkout (the image runs as whoever starts it); libgomp is the
# OpenMP of the kernels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

WORKDIR /opt/gw-speed-limit

# The dependencies pinned by uv.lock, with JAX's CUDA 12 runtime, in a layer that changes only with the lock.
COPY pyproject.toml uv.lock ./
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    uv export --quiet --frozen --no-dev --no-emit-project --extra cuda --extra cards -o /tmp/requirements.txt \
    && uv pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY . .

# The kernels, for any x86-64 CPU (GWSL_NATIVE=OFF: the build machine is not the one that runs them) and for the GPUs
# of CUDAARCHS, with the nvcc of the CUDA 12.9 runtime that JAX uses. The compilers are removed in the same layer.
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    apt-get update \
    && apt-get install -y --no-install-recommends curl g++ \
    && curl -fsSLo /tmp/cuda-keyring.deb \
        https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends cuda-nvcc-12-9 cuda-cudart-dev-12-9 \
    && CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDAARCHS="$CUDAARCHS" GWSL_NATIVE=OFF GWSL_CUDA=ON \
        uv pip install --no-deps -e . \
    && apt-get purge -y --auto-remove curl g++ cuda-keyring cuda-nvcc-12-9 cuda-cudart-dev-12-9 \
    && rm -rf /var/lib/apt/lists/* /tmp/cuda-keyring.deb

# Fail the build unless both kernels load, the CPU kernel matches the JAX likelihood, and runs find their commit.
RUN pip install -q --no-cache-dir --target /tmp/pytest pytest \
    && PYTHONPATH=/tmp/pytest PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
        "tests/test_kernels.py::test_the_kernel_is_as_close_to_the_double_precision_likelihood_as_the_single_precision_one" \
    && rm -rf /tmp/pytest \
    && python - <<'EOF'
import jax
from gwsl import kernels
from gwsl.run import environment

assert kernels.available("cpu") and kernels.available("CUDA"), "a kernel was not built"
kernels.register()
code = environment()
assert code["commit"] and code["uv_lock_sha256"], code
print("gwsl", code["version"], "at", code["commit"], "on", jax.devices())
EOF

CMD ["gwsl", "--help"]
