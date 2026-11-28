#!/usr/bin/env bash
# Builds and runs every test, the demo and (with --bench) the benchmarks.
#
# Usage (from any directory):
#   tests/run_tests.sh            correctness tests + demo
#   tests/run_tests.sh --bench    also run CPU benchmarks and write tests/data/bench_*.txt
#   tests/run_tests.sh --cuda     require a usable NVIDIA GPU for CUDA tests
#   tests/run_tests.sh --bench-cuda
#   tests/run_tests.sh --only test_tensor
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

bench=0
bench_cuda=0
build_cuda=0
only=""
while (($#)); do
    case "$1" in
        --bench) bench=1 ;;
        --cuda) build_cuda=1; export NN_CUDA_REQUIRED=1 ;;
        --bench-cuda) build_cuda=1; bench_cuda=1; export NN_CUDA_REQUIRED=1 ;;
        --only)
            if (($# < 2)); then echo "--only needs a program name" >&2; exit 2; fi
            only=$2
            shift
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

build() { # name sources...
    local name=$1
    shift
    echo "-- building $name"
    local libraries=(-pthread)
    if [[ "$(uname -s)" == Linux && ( "$name" == *cuda* || "$name" == cuda_embed ) ]]; then
        libraries+=(-ldl)
    fi
    "$CXX" "${FLAGS[@]}" "$@" -o "build/$name" "${libraries[@]}"
}

failures=0
run() { # name
    echo "== $1"
    if ! "build/$1"; then
        failures=$((failures + 1))
        echo "!! $1 FAILED"
    fi
}

matched=0
program() {
    local name=$1
    shift
    if [[ -z $only || $only == "$name" ]]; then
        matched=1
        build "$name" "$@"
        run "$name"
    fi
}

for t in test_legacy test_compat test_kernels test_tensor test_network test_models; do
    program "$t" "$t.cpp"
done
program test_multi_tu test_multi_tu_a.cpp test_multi_tu_b.cpp
program demo ../main.cpp
program test_cuda_embed test_cuda_embed.cpp

# An explicit CUDA test name allows checking skip behavior without --cuda.
if ((build_cuda)) || [[ $only == test_cuda_* || $only == demo_cuda ]]; then
    for t in test_cuda_runtime test_cuda_exit test_cuda_kernels test_cuda_network test_cuda_tensor test_cuda_models test_cuda_control; do
        program "$t" "$t.cpp"
    done
    program test_cuda_multi_tu test_cuda_multi_tu_a.cpp test_cuda_multi_tu_b.cpp
    program demo_cuda ../main_cuda.cpp
fi

if ((bench_cuda)) && [[ -z $only || $only == bench_cuda ]]; then
    matched=1
    build bench_cuda bench_cuda.cpp
    build/bench_cuda | tee data/bench_cuda.txt
fi

if ((!matched)); then
    echo "Unknown program: $only" >&2
    exit 2
fi

if ((bench)); then
    if [[ -f bench_legacy.cpp ]]; then
        "$CXX" -std=c++17 -O2 bench_legacy.cpp -o build/bench_current -pthread "${FLAGS[@]:6}"
        build/bench_current | tee data/bench_current.txt
    fi
    "$CXX" -std=c++17 -O2 bench_models.cpp -o build/bench_models -pthread "${FLAGS[@]:6}"
    build/bench_models | tee data/bench_models.txt
fi

if ((failures)); then
    echo "$failures program(s) failed"
    exit 1
fi
echo "all programs passed"
