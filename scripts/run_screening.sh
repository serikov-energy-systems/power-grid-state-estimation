#!/usr/bin/env bash
# C++ contingency screening: scaling with OpenMP threads and with MPI ranks.
# Linux or WSL with g++ and OpenMPI; the input file is made by scripts/screening_study.py prepare.
#   bash scripts/run_screening.sh <input.bin> [repetitions]
set -euo pipefail
cd "$(dirname "$0")/.."
input="$1"
reps="${2:-3}"
mkdir -p build results/screening
g++ -O3 -march=native -fopenmp cpp/screen.cpp -o build/screen
mpicxx -O3 -march=native -fopenmp -DUSE_MPI cpp/screen.cpp -o build/screen_mpi
: > results/screening/timings.jsonl
for r in $(seq "$reps"); do
    for t in 1 2 4 8; do
        OMP_NUM_THREADS=$t ./build/screen "$input" results/screening/openmp.csv >> results/screening/timings.jsonl
    done
    for np in 1 2 4; do
        OMP_NUM_THREADS=1 mpirun --oversubscribe -np "$np" ./build/screen_mpi "$input" "results/screening/mpi_$np.csv" \
            >> results/screening/timings.jsonl
    done
done
for np in 1 2 4; do cmp results/screening/openmp.csv "results/screening/mpi_$np.csv"; done
echo "OpenMP and MPI results are identical"
