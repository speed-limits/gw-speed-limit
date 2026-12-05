#!/bin/bash
# a script of this folder on the GPU (through gpu-run), with gwsl from the pop-dev worktree
export PYTHONPATH=/data/jbga2/projects/gw-speed-limit-pop/src XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
unset JAX_PLATFORMS
cd /data/jbga2/gw-speed-limit-pop
taskset -c 12-15 /data/jbga2/projects/gw-speed-limit/.venv/bin/python "$@" 2>&1 | grep -v -i "warn"
