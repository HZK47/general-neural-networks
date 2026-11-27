// Shared benchmark helpers: wall-clock timing and heap-allocation counting.
// Include from exactly one translation unit per executable (it replaces operator new).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>

namespace bench
{
    inline std::atomic<long long> allocations{0};

    struct Result
    {
        double ns_per_op;
        double allocs_per_op;
    };

    // Runs fn() `iterations` times after one warm-up call and reports the median of 5 repeats.
    template <typename Fn>
    Result measure(long long iterations, Fn fn)
    {
        fn();
        double samples[5];
        long long allocs = 0;
        for (double &sample : samples)
        {
            const long long before = allocations.load();
            const auto start = std::chrono::steady_clock::now();
            for (long long i = 0; i < iterations; ++i)
                fn();
            const auto stop = std::chrono::steady_clock::now();
            allocs = allocations.load() - before;
            sample = std::chrono::duration<double, std::nano>(stop - start).count() / static_cast<double>(iterations);
        }
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                if (samples[j] < samples[i])
                    std::swap(samples[i], samples[j]);
        return {samples[2], static_cast<double>(allocs) / static_cast<double>(iterations)};
    }

    inline void report(const std::string &name, Result r, double work_per_op = 0.0, const char *unit = "")
    {
        std::printf("%-44s %12.1f ns/op %9.2f allocs/op", name.c_str(), r.ns_per_op, r.allocs_per_op);
        if (work_per_op > 0.0)
            std::printf("  %8.2f %s", work_per_op / r.ns_per_op, unit);
        std::printf("\n");
        std::fflush(stdout);
    }

    // Stops the compiler from removing a computation whose result is otherwise unused.
    template <typename T>
    inline void keep(const T &value)
    {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : : "g"(&value) : "memory");
#else
        static const void *volatile sink;
        sink = &value;
#endif
    }
}

// Replacing the global allocation functions lets the benchmarks count heap allocations.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete" // malloc/free pairing is intended here
#endif
void *operator new(std::size_t size)
{
    bench::allocations.fetch_add(1, std::memory_order_relaxed);
    if (void *p = std::malloc(size ? size : 1))
        return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
