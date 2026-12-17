# Source from the repository root. Limit hidden BLAS thread pools during concurrent fits.
export PATH="$PWD/benchmarks/.venv/bin:$PATH"
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export PYTHONHASHSEED=0 MPLBACKEND=Agg
# The Torch scPrisma API selects CUDA automatically when available.
export CUDA_VISIBLE_DEVICES=""
