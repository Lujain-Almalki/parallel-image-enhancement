# Parallel Image Enhancement for Noise Reduction and Contrast Improvement

ARTI 503 Parallel Architecture and Programming, Group 2 (Section 9FS2), Imam Abdulrahman Bin Faisal University.

A 3x3 median filter followed by global histogram equalization on 8-bit grayscale images, implemented sequentially (Stage 1) and in parallel with OpenMP (Stage 3).

## Files

| File | Content |
|---|---|
| `benchmark.cpp` | Sequential pipeline and five-run timing (Stage 1 baseline) |
| `median_filter.cpp` | Sequential 3x3 median filter (small demonstration) |
| `histogram_equalization.cpp` | Sequential histogram equalization (small demonstration) |
| `correctness_test.cpp` | Four deterministic correctness tests |
| `task2_race_condition.cpp` | Assignment 2, case 1: unsynchronised parallel histogram |
| `task2_race_timing.cpp` | Assignment 2, case 2: unsynchronised timing totals |
| `task2_race_checksum.cpp` | Assignment 2, case 3: unsynchronised checksum verification |
| `parallel_benchmark.cpp` | Stage 3: sequential baseline and OpenMP pipeline, timing, statistics, correctness check |
| `analyze_results.py` | Stage 3: tables and figures from the CSV result files |

## Build

```
# g++ / MinGW (Windows, Linux)
g++ -std=c++17 -O2 -fopenmp parallel_benchmark.cpp -o bench
# MSVC
cl /std:c++17 /O2 /openmp parallel_benchmark.cpp
# macOS (Apple silicon, Homebrew libomp)
clang++ -std=c++17 -O2 -Xpreprocessor -fopenmp parallel_benchmark.cpp -lomp -o bench
```

## Run

```
./bench machine=M4 cpu="Apple M4" cores=10 flags="-O2" sizes=1024,4096,8192 threads=1,2,4,8 sched=static runs=5 > M4_static.csv
./bench machine=M4 cpu="Apple M4" cores=10 flags="-O2" sizes=8192 threads=1,2,4,8 sched=dynamic chunk=16 runs=5 > M4_dynamic.csv
python analyze_results.py results/
```

Options: `sched=static|dynamic|guided`, `chunk=<rows>`, `noise=salt` (default) or `noise=saltpepper`.

## Notes

- Every parallel output is compared byte-by-byte with the sequential output (`correct` column).
- Reference checksums (x86-64 builds): 134896192 (1024), 2158411413 (4096), 8632398125 (8192). Apple builds (libc++) generate a different pseudo-random image, so their checksums differ.
- The parallel code partitions the image by rows; the median filter and pixel mapping need no synchronisation, and histogram counting uses a thread-private 256-bin array merged once per thread.
