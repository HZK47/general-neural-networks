#!/usr/bin/env bash
# Builds and runs every test, the demo and (with --bench) the benchmarks.
#
# Usage (from any directory):
#   tests/run_tests.sh            correctness tests + demo
#   tests/run_tests.sh --bench    also run benchmarks and write tests/data/bench_*.txt
#   CXX=clang++ tests/run_tests.sh
#
# Flags: -std=c++17 -O2 with warnings; no -march or fast-math (SIMD is chosen at run time).
# On MinGW, -static avoids loading a mismatched libstdc++ DLL from another toolchain on PATH.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
mkdir -p build
CXX="${CXX:-g++}"
FLAGS=(-std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow)
case "$("$CXX" -dumpmachine 2>/dev/null)" in *mingw*) FLAGS+=(-static) ;; esac

build() { # name sources...
    local name=$1
    shift
    echo "-- building $name"
    "$CXX" "${FLAGS[@]}" "$@" -o "build/$name" -pthread
}

failures=0
run() { # name
    echo "== $1"
    if ! "build/$1"; then
        failures=$((failures + 1))
        echo "!! $1 FAILED"
    fi
}

build test_legacy test_legacy.cpp
build test_compat test_compat.cpp
build test_kernels test_kernels.cpp
build test_tensor test_tensor.cpp
build test_network test_network.cpp
build test_models test_models.cpp
build test_multi_tu test_multi_tu_a.cpp test_multi_tu_b.cpp
build demo ../main.cpp

for t in test_legacy test_compat test_kernels test_tensor test_network test_models test_multi_tu demo; do
    run "$t"
done

if [[ "${1:-}" == "--bench" ]]; then
    "$CXX" -std=c++17 -O2 -DNN_BASELINE bench_legacy.cpp -o build/bench_baseline -pthread ${FLAGS[@]:6}
    "$CXX" -std=c++17 -O2 bench_legacy.cpp -o build/bench_current -pthread ${FLAGS[@]:6}
    "$CXX" -std=c++17 -O2 bench_models.cpp -o build/bench_models -pthread ${FLAGS[@]:6}
    build/bench_baseline | tee data/bench_baseline.txt
    build/bench_current | tee data/bench_current.txt
    build/bench_models | tee data/bench_models.txt
fi

if ((failures)); then
    echo "$failures program(s) failed"
    exit 1
fi
echo "all programs passed"
