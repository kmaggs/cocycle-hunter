# From the repository root, use the pinned OpenBLAS wheels alongside the original environment.
source benchmarks/env.sh
export PYTHONPATH="$PWD/benchmarks/.run/openblas"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$PYTHONPATH:$PWD/benchmarks/.run/pilot150/geometry-tools"
