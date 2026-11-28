// nn.hpp - a header-only CPU neural network library (C++17, no dependencies).
//
// The library has four levels that share one computational core:
//   Level 1  nn::NeuralNetwork      dense networks for games, evolution and quick experiments.
//   Level 2  nn::layers, nn::models  modules for MLPs, CNNs, RNNs, transformers and LLMs.
//   Level 3  nn::ops, nn::autograd   custom operations, trainable operation parameters, losses.
//   Level 4  nn::runtime, nn::backend::cpu  kernels, threads, workspaces and execution plans.
//
// Every level calls the same kernels in nn::backend::cpu (dot products, matrix products,
// activation loops). SIMD versions (AVX2+FMA, AVX-512) are chosen at run time from the
// CPU's reported features, so one binary runs on any x86-64 machine. All other targets
// use portable scalar code that the compiler may vectorize.
#pragma once

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <istream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define NN_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#endif

// GCC and Clang compile a function for a specific instruction set with this attribute.
// MSVC accepts the intrinsics in any function, so the attribute expands to nothing there.
#if defined(NN_X86) && (defined(__GNUC__) || defined(__clang__))
#define NN_TARGET(isa) __attribute__((target(isa)))
#else
#define NN_TARGET(isa)
#endif

#define NN_VERSION_MAJOR 2
#define NN_VERSION_MINOR 0

// Per-thread objects. MinGW-w64 runtimes (observed with GCC 15.2 / UCRT64) corrupt the heap
// when destructors of thread_local objects run at thread exit, so on MinGW each per-thread
// object is allocated once per thread and kept until the process ends. Elsewhere this is
// an ordinary thread_local variable.
#if defined(__MINGW32__)
#define NN_THREAD_LOCAL_INIT(type, name, init)                     thread_local type *name##_storage = nullptr;                   if (!name##_storage)                                               name##_storage = new type(init);                           type &name = *name##_storage
#define NN_THREAD_LOCAL(type, name)                                thread_local type *name##_storage = nullptr;                   if (!name##_storage)                                               name##_storage = new type();                               type &name = *name##_storage
#else
#define NN_THREAD_LOCAL_INIT(type, name, init) thread_local type name(init)
#define NN_THREAD_LOCAL(type, name) thread_local type name
#endif

namespace nn
{
    struct Device
    {
        enum class Type : std::uint8_t { cpu, cuda };
        Type type = Type::cpu;
        int index = 0;

        static constexpr Device cpu() { return {}; }
        static constexpr Device cuda(int i = 0) { return {Type::cuda, i}; }
        constexpr bool is_cpu() const { return type == Type::cpu; }
        std::string str() const { return is_cpu() ? "cpu" : "cuda:" + std::to_string(index); }

        friend constexpr bool operator==(Device a, Device b) { return a.type == b.type && a.index == b.index; }
        friend constexpr bool operator!=(Device a, Device b) { return !(a == b); }
    };
    // =====================================================================================
    // Small span type (C++17 has no std::span)
    // =====================================================================================

    // A non-owning view of contiguous elements. The caller keeps the data alive.
    template <typename T>
    struct Span
    {
        T *ptr = nullptr;
        std::size_t count = 0;

        Span() = default;
        Span(T *data, std::size_t size) : ptr(data), count(size) {}
        template <typename U, typename = std::enable_if_t<std::is_convertible_v<U *, T *>>>
        Span(std::vector<U> &v) : ptr(v.data()), count(v.size()) {}
        template <typename U, typename = std::enable_if_t<std::is_convertible_v<const U *, T *>>>
        Span(const std::vector<U> &v) : ptr(v.data()), count(v.size()) {}

        T *data() const { return ptr; }
        std::size_t size() const { return count; }
        bool empty() const { return count == 0; }
        T &operator[](std::size_t i) const { return ptr[i]; }
        T *begin() const { return ptr; }
        T *end() const { return ptr + count; }
    };

    // =====================================================================================
    // CPU feature detection
    // =====================================================================================
    namespace backend::cpu
    {
        // Instruction sets with dedicated kernels, ordered from least to most capable.
        enum class Isa
        {
            scalar,
            avx2,
            avx512
        };

        namespace detail
        {
            inline Isa detect_isa()
            {
#if defined(NN_X86)
#if defined(_MSC_VER) && !defined(__clang__)
                int info[4];
                __cpuid(info, 0);
                if (info[0] < 7)
                    return Isa::scalar;
                __cpuid(info, 1);
                const bool fma = (info[2] >> 12) & 1, osxsave = (info[2] >> 27) & 1;
                if (!osxsave)
                    return Isa::scalar;
                const unsigned long long xcr0 = _xgetbv(0);
                __cpuidex(info, 7, 0);
                const bool avx2 = (info[1] >> 5) & 1, avx512f = (info[1] >> 16) & 1, avx512bw = (info[1] >> 30) & 1;
                // The operating system must save the wider registers on context switches.
                if (avx512f && avx512bw && fma && (xcr0 & 0xe6) == 0xe6)
                    return Isa::avx512;
                if (avx2 && fma && (xcr0 & 0x6) == 0x6)
                    return Isa::avx2;
#else
                __builtin_cpu_init();
                if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("fma"))
                    return Isa::avx512;
                if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
                    return Isa::avx2;
#endif
#endif
                return Isa::scalar;
            }

            inline std::atomic<int> &isa_override()
            {
                static std::atomic<int> value{-1};
                return value;
            }
        }

        // The best instruction set this CPU supports.
        inline Isa supported_isa()
        {
            static const Isa isa = detail::detect_isa();
            return isa;
        }

        // The instruction set the kernels currently use. Defaults to supported_isa().
        inline Isa active_isa()
        {
            const int forced = detail::isa_override().load(std::memory_order_relaxed);
            return forced < 0 ? supported_isa() : static_cast<Isa>(forced);
        }

        // Restricts kernels to a less capable instruction set, for testing and benchmarking.
        // Requests above what the CPU supports are lowered to the supported level.
        inline void set_isa(Isa isa)
        {
            detail::isa_override().store(static_cast<int>(std::min(isa, supported_isa())));
        }

        inline void reset_isa() { detail::isa_override().store(-1); }

        inline const char *isa_name(Isa isa)
        {
            return isa == Isa::avx512 ? "avx512" : isa == Isa::avx2 ? "avx2" : "scalar";
        }
    }

    // =====================================================================================
    // Runtime: thread pool and parallel loops
    // =====================================================================================
    namespace runtime
    {
        namespace detail
        {
            // CPU hint for spin-wait loops.
            inline void spin_pause()
            {
#if defined(NN_X86)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
            }
        }

        // A pool of persistent worker threads. parallel_for() splits a range into chunks,
        // runs them on the workers and the calling thread, and returns when all are done.
        //
        // Waking a sleeping thread costs tens of microseconds on common systems (measured:
        // about 80 us on Windows), more than many matrix products take. So after each job a
        // worker spins for a short while (spin_time(), default 100 us) before it sleeps;
        // loops issued back to back - the usual pattern in inference and training - then
        // start without a kernel call. The caller signals sleeping workers only if any exist.
        //
        // Nested calls (a parallel_for inside a parallel_for) run serially on the current
        // thread, and a call made while another thread is using the pool also runs serially.
        // Both rules prevent oversubscription and deadlock.
        class ThreadPool
        {
        public:
            explicit ThreadPool(unsigned threads = 0)
            {
                if (threads == 0)
                    threads = std::max(1u, std::thread::hardware_concurrency());
                m_limit = threads;
                for (unsigned i = 1; i < threads; ++i)
                    m_workers.emplace_back([this] { worker_loop(); });
            }

            ~ThreadPool()
            {
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_stop = true;
                    m_stop_flag = true;
                }
                m_wake.notify_all();
                for (auto &worker : m_workers)
                    worker.join();
            }

            ThreadPool(const ThreadPool &) = delete;
            ThreadPool &operator=(const ThreadPool &) = delete;

            // Total threads that may work on one loop, including the caller.
            unsigned size() const { return static_cast<unsigned>(m_workers.size()) + 1; }

            // Lowers (or restores) the number of threads used per loop, up to size().
            void set_limit(unsigned threads) { m_limit = std::clamp(threads, 1u, size()); }
            unsigned limit() const { return m_limit; }

            // How long idle workers spin before sleeping. 0 makes them sleep at once
            // (lowest CPU use, highest start-up latency).
            void set_spin_time(std::chrono::microseconds t) { m_spin_us = static_cast<long long>(t.count()); }
            std::chrono::microseconds spin_time() const { return std::chrono::microseconds(m_spin_us.load()); }

            // True while the current thread is running a chunk of some parallel loop.
            static bool inside_parallel_region() { return in_region(); }

            // Calls fn(begin, end) over [0, n) in chunks of at least `grain` items, using at
            // most `max_threads` threads (0: the pool limit).
            template <typename Fn>
            void parallel_for(std::size_t n, std::size_t grain, Fn &&fn, unsigned max_threads = 0)
            {
                if (n == 0)
                    return;
                grain = std::max<std::size_t>(grain, 1);
                const std::size_t max_chunks = (n + grain - 1) / grain;
                const unsigned cap = max_threads ? std::min(max_threads, m_limit.load()) : m_limit.load();
                const unsigned threads = static_cast<unsigned>(std::min<std::size_t>(cap, max_chunks));
                std::unique_lock<std::mutex> busy(m_busy, std::try_to_lock);
                if (threads <= 1 || in_region() || !busy.owns_lock())
                {
                    fn(std::size_t{0}, n);
                    return;
                }

                // A few chunks per thread balance uneven work without much scheduling cost.
                const std::size_t chunks = std::min<std::size_t>(max_chunks, std::size_t{threads} * 4);
                const std::size_t chunk = (n + chunks - 1) / chunks;
                std::exception_ptr error;
                std::mutex error_mutex;
                auto task = [&](std::size_t index) {
                    const std::size_t begin = index * chunk, end = std::min(n, begin + chunk);
                    if (begin >= end)
                        return;
                    try
                    {
                        fn(begin, end);
                    }
                    catch (...)
                    {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!error)
                            error = std::current_exception();
                    }
                };
                Job job{&task, [](void *t, std::size_t i) { (*static_cast<decltype(task) *>(t))(i); }, chunks};

                // Publish the job, then the helper slots, then the generation workers watch.
                m_job.store(&job);
                m_helpers.store(int(threads) - 1);
                m_generation.fetch_add(1);
                if (m_sleeping.load() > 0)
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_wake.notify_all();
                }
                run_chunks(job);

                // `job` lives on this stack frame: close the helper slots, then wait until every
                // chunk is done and no worker still holds the job.
                m_helpers.store(0);
                const auto done = [&] { return job.finished.load() == job.count && m_active.load() == 0; };
                for (unsigned spins = 0; !done() && spins < 200000; ++spins)
                    detail::spin_pause();
                if (!done())
                {
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_waiting.store(true);
                    m_done.wait(lock, done);
                    m_waiting.store(false);
                }
                if (error)
                    std::rethrow_exception(error);
            }

        private:
            struct Job
            {
                void *task;
                void (*invoke)(void *, std::size_t);
                std::size_t count;
                std::atomic<std::size_t> next{0};
                std::atomic<std::size_t> finished{0};
                Job(void *t, void (*f)(void *, std::size_t), std::size_t c) : task(t), invoke(f), count(c) {}
            };

            static bool &in_region()
            {
                thread_local bool value = false;
                return value;
            }

            void run_chunks(Job &job)
            {
                in_region() = true;
                for (std::size_t i; (i = job.next.fetch_add(1)) < job.count;)
                {
                    job.invoke(job.task, i);
                    job.finished.fetch_add(1);
                }
                in_region() = false;
            }

            void worker_loop()
            {
                std::uint64_t seen = m_generation.load();
                for (;;)
                {
                    // Spin briefly for the next job, then sleep.
                    const auto start = std::chrono::steady_clock::now();
                    const auto limit = std::chrono::microseconds(m_spin_us.load());
                    for (unsigned i = 0; m_generation.load() == seen && !m_stop_flag.load(); ++i)
                    {
                        detail::spin_pause();
                        if ((i & 255u) == 0 && std::chrono::steady_clock::now() - start > limit)
                            break;
                    }
                    if (m_generation.load() == seen && !m_stop_flag.load())
                    {
                        std::unique_lock<std::mutex> lock(m_mutex);
                        m_sleeping.fetch_add(1);
                        m_wake.wait(lock, [&] { return m_stop || m_generation.load() != seen; });
                        m_sleeping.fetch_sub(1);
                    }
                    if (m_stop_flag.load())
                        return;
                    seen = m_generation.load();
                    // Register before claiming, so the caller cannot return while this thread
                    // might still touch its job.
                    m_active.fetch_add(1);
                    int slots = m_helpers.load();
                    while (slots > 0 && !m_helpers.compare_exchange_weak(slots, slots - 1))
                    {
                    }
                    if (slots > 0)
                        run_chunks(*m_job.load());
                    m_active.fetch_sub(1);
                    if (m_waiting.load())
                    {
                        std::lock_guard<std::mutex> lock(m_mutex);
                        m_done.notify_all();
                    }
                }
            }

            std::vector<std::thread> m_workers;
            std::mutex m_mutex, m_busy;
            std::condition_variable m_wake, m_done;
            std::atomic<Job *> m_job{nullptr};
            std::atomic<std::uint64_t> m_generation{0};
            std::atomic<int> m_helpers{0}, m_active{0}, m_sleeping{0};
            std::atomic<bool> m_waiting{false}, m_stop_flag{false};
            std::atomic<unsigned> m_limit{1};
            std::atomic<long long> m_spin_us{100};
            bool m_stop = false; // guarded by m_mutex; m_stop_flag mirrors it for spinning workers
        };

        // The shared pool used by the library. Created on first use with one thread per core.
        inline ThreadPool &default_pool()
        {
            static ThreadPool pool;
            return pool;
        }

        // Caps the threads every library loop may use. 1 disables multithreading.
        inline void set_max_threads(unsigned threads) { default_pool().set_limit(threads); }
        inline unsigned max_threads() { return default_pool().limit(); }

        // Runs fn(begin, end) over [0, n) on the default pool. `grain` is the smallest chunk
        // worth sending to another thread; loops with n <= grain stay on the calling thread.
        // `threads` (optional) caps the threads for this loop.
        template <typename Fn>
        void parallel_for(std::size_t n, std::size_t grain, Fn &&fn, unsigned threads = 0)
        {
            if (n <= grain || max_threads() <= 1 || threads == 1 || ThreadPool::inside_parallel_region())
                fn(std::size_t{0}, n);
            else
                default_pool().parallel_for(n, grain, std::forward<Fn>(fn), threads);
        }
    }

    // =====================================================================================
    // CPU kernels
    // =====================================================================================
    //
    // Each kernel has a portable scalar version plus optional AVX2 and AVX-512 versions.
    // The public function checks active_isa() once per call and picks a version, so the
    // cost of dispatch is one predictable branch per vector operation, not per element.
    namespace backend::cpu
    {
        namespace detail
        {
            // ---- Scalar reference kernels ------------------------------------------------
            // Several independent accumulators let the compiler keep the loop in registers
            // and vectorize it without changing results between optimization levels.
            inline float dot_scalar(const float *a, const float *b, std::size_t n)
            {
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                std::size_t i = 0;
                for (; i + 4 <= n; i += 4)
                {
                    s0 += a[i] * b[i];
                    s1 += a[i + 1] * b[i + 1];
                    s2 += a[i + 2] * b[i + 2];
                    s3 += a[i + 3] * b[i + 3];
                }
                for (; i < n; ++i)
                    s0 += a[i] * b[i];
                return (s0 + s1) + (s2 + s3);
            }

            inline std::int32_t dot_i8_scalar(const std::int8_t *a, const std::int8_t *b, std::size_t n)
            {
                std::int32_t s = 0;
                for (std::size_t i = 0; i < n; ++i)
                    s += std::int32_t{a[i]} * b[i];
                return s;
            }

#if defined(NN_X86)
            // ---- AVX2 + FMA kernels --------------------------------------------------------
            NN_TARGET("avx2,fma") inline float hsum256(__m256 v)
            {
                __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                x = _mm_add_ps(x, _mm_movehl_ps(x, x));
                x = _mm_add_ss(x, _mm_movehdup_ps(x));
                return _mm_cvtss_f32(x);
            }

            NN_TARGET("avx2,fma") inline float dot_avx2(const float *a, const float *b, std::size_t n)
            {
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
                std::size_t i = 0;
                for (; i + 32 <= n; i += 32)
                {
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
                    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
                    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
                }
                for (; i + 8 <= n; i += 8)
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
                float s = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
                for (; i < n; ++i)
                    s += a[i] * b[i];
                return s;
            }

            // Four dot products that share the vector x: y[r] = rows[r] . x.
            NN_TARGET("avx2,fma") inline void dot4_avx2(const float *r0, const float *r1, const float *r2, const float *r3,
                                                         const float *x, std::size_t n, float *y)
            {
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
                std::size_t i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    const __m256 v = _mm256_loadu_ps(x + i);
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), v, s0);
                    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), v, s1);
                    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), v, s2);
                    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), v, s3);
                }
                float t0 = hsum256(s0), t1 = hsum256(s1), t2 = hsum256(s2), t3 = hsum256(s3);
                for (; i < n; ++i)
                {
                    t0 += r0[i] * x[i];
                    t1 += r1[i] * x[i];
                    t2 += r2[i] * x[i];
                    t3 += r3[i] * x[i];
                }
                y[0] = t0, y[1] = t1, y[2] = t2, y[3] = t3;
            }

            NN_TARGET("avx2,fma") inline void axpy_avx2(float alpha, const float *x, float *y, std::size_t n)
            {
                const __m256 a = _mm256_set1_ps(alpha);
                std::size_t i = 0;
                for (; i + 8 <= n; i += 8)
                    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(a, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
                for (; i < n; ++i)
                    y[i] += alpha * x[i];
            }

            NN_TARGET("avx2,fma") inline std::int32_t dot_i8_avx2(const std::int8_t *a, const std::int8_t *b, std::size_t n)
            {
                __m256i acc = _mm256_setzero_si256();
                std::size_t i = 0;
                for (; i + 16 <= n; i += 16)
                {
                    const __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
                    const __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
                }
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
                std::int32_t total = _mm_cvtsi128_si32(s);
                for (; i < n; ++i)
                    total += std::int32_t{a[i]} * b[i];
                return total;
            }

            // ---- AVX-512 kernels -----------------------------------------------------------
            NN_TARGET("avx512f,avx512bw,fma") inline float dot_avx512(const float *a, const float *b, std::size_t n)
            {
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                std::size_t i = 0;
                for (; i + 64 <= n; i += 64)
                {
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
                    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
                    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
                }
                for (; i + 16 <= n; i += 16)
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
                if (i < n) // Masked load handles the tail without reading past the end.
                {
                    const __mmask16 m = static_cast<__mmask16>((1u << (n - i)) - 1u);
                    s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), s1);
                }
                return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
            }

            NN_TARGET("avx512f,avx512bw,fma") inline void dot4_avx512(const float *r0, const float *r1, const float *r2, const float *r3,
                                                                       const float *x, std::size_t n, float *y)
            {
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                std::size_t i = 0;
                for (; i < n; i += 16)
                {
                    const __mmask16 m = n - i >= 16 ? __mmask16(0xffff) : static_cast<__mmask16>((1u << (n - i)) - 1u);
                    const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
                    s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r0 + i), v, s0);
                    s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r1 + i), v, s1);
                    s2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r2 + i), v, s2);
                    s3 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r3 + i), v, s3);
                }
                y[0] = _mm512_reduce_add_ps(s0), y[1] = _mm512_reduce_add_ps(s1);
                y[2] = _mm512_reduce_add_ps(s2), y[3] = _mm512_reduce_add_ps(s3);
            }

            NN_TARGET("avx512f,avx512bw,fma") inline void axpy_avx512(float alpha, const float *x, float *y, std::size_t n)
            {
                const __m512 a = _mm512_set1_ps(alpha);
                std::size_t i = 0;
                for (; i + 16 <= n; i += 16)
                    _mm512_storeu_ps(y + i, _mm512_fmadd_ps(a, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
                if (i < n)
                {
                    const __mmask16 m = static_cast<__mmask16>((1u << (n - i)) - 1u);
                    _mm512_mask_storeu_ps(y + i, m, _mm512_fmadd_ps(a, _mm512_maskz_loadu_ps(m, x + i), _mm512_maskz_loadu_ps(m, y + i)));
                }
            }

            NN_TARGET("avx512f,avx512bw,fma") inline std::int32_t dot_i8_avx512(const std::int8_t *a, const std::int8_t *b, std::size_t n)
            {
                __m512i acc = _mm512_setzero_si512();
                std::size_t i = 0;
                for (; i + 32 <= n; i += 32)
                {
                    const __m512i va = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i)));
                    const __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i)));
                    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(va, vb));
                }
                std::int32_t total = _mm512_reduce_add_epi32(acc);
                for (; i < n; ++i)
                    total += std::int32_t{a[i]} * b[i];
                return total;
            }
#endif
        }

        // Dot product of two float arrays.
        inline float dot(const float *a, const float *b, std::size_t n)
        {
#if defined(NN_X86)
            switch (active_isa())
            {
            case Isa::avx512:
                return detail::dot_avx512(a, b, n);
            case Isa::avx2:
                return detail::dot_avx2(a, b, n);
            default:
                break;
            }
#endif
            return detail::dot_scalar(a, b, n);
        }

        // Dot product in double precision (used by FP64 code and reference checks).
        inline double dot(const double *a, const double *b, std::size_t n)
        {
            double s0 = 0, s1 = 0;
            std::size_t i = 0;
            for (; i + 2 <= n; i += 2)
                s0 += a[i] * b[i], s1 += a[i + 1] * b[i + 1];
            if (i < n)
                s0 += a[i] * b[i];
            return s0 + s1;
        }

        // Integer dot product of signed 8-bit arrays, accumulated in 32 bits.
        // Exact for n up to 2^17 elements (127 * 127 * 2^17 < 2^31).
        inline std::int32_t dot_i8(const std::int8_t *a, const std::int8_t *b, std::size_t n)
        {
#if defined(NN_X86)
            switch (active_isa())
            {
            case Isa::avx512:
                return detail::dot_i8_avx512(a, b, n);
            case Isa::avx2:
                return detail::dot_i8_avx2(a, b, n);
            default:
                break;
            }
#endif
            return detail::dot_i8_scalar(a, b, n);
        }

        // y += alpha * x
        inline void axpy(float alpha, const float *x, float *y, std::size_t n)
        {
#if defined(NN_X86)
            switch (active_isa())
            {
            case Isa::avx512:
                return detail::axpy_avx512(alpha, x, y, n);
            case Isa::avx2:
                return detail::axpy_avx2(alpha, x, y, n);
            default:
                break;
            }
#endif
            for (std::size_t i = 0; i < n; ++i)
                y[i] += alpha * x[i];
        }

        // Matrix-vector product y[r] = dot(W + r * ldw, x, cols) (+ bias[r] * bias_stride offset).
        // `ldw` is the distance between rows, so rows may carry extra trailing values
        // (the Level-1 engine stores each neuron's bias right after its weights).
        // A non-null `bias` adds bias[r * bias_stride].
        inline void gemv(std::size_t rows, std::size_t cols, const float *w, std::size_t ldw, const float *x, float *y,
                         const float *bias = nullptr, std::size_t bias_stride = 1)
        {
            std::size_t r = 0;
#if defined(NN_X86)
            const Isa isa = active_isa();
            if (isa != Isa::scalar)
            {
                for (; r + 4 <= rows; r += 4)
                {
                    const float *p = w + r * ldw;
                    // Masked AVX-512 loads cost more than they save on short rows (measured).
                    if (isa == Isa::avx512 && cols >= 64)
                        detail::dot4_avx512(p, p + ldw, p + 2 * ldw, p + 3 * ldw, x, cols, y + r);
                    else
                        detail::dot4_avx2(p, p + ldw, p + 2 * ldw, p + 3 * ldw, x, cols, y + r);
                }
            }
#endif
            for (; r < rows; ++r)
                y[r] = dot(w + r * ldw, x, cols);
            if (bias)
                for (r = 0; r < rows; ++r)
                    y[r] += bias[r * bias_stride];
        }

        // ---- General matrix multiplication ---------------------------------------------------
        //
        // C[i][j] = beta * C[i][j] + sum_k A[i][k] * B[k][j] for row-major C with row stride ldc.
        // A and B are described by element strides (row, column), so transposed operands
        // need no copy: pass A^T as (A, 1, lda) instead of (A, lda, 1).
        //
        // The algorithm follows the standard blocked design: B is packed into column panels,
        // A into row panels, and a register-blocked micro-kernel multiplies one panel pair.
        // Large products are split across threads by rows of C.
        struct MatrixView
        {
            const float *data;
            std::ptrdiff_t row_stride;
            std::ptrdiff_t col_stride;
            float operator()(std::size_t r, std::size_t c) const
            {
                return data[static_cast<std::ptrdiff_t>(r) * row_stride + static_cast<std::ptrdiff_t>(c) * col_stride];
            }
        };

        namespace detail
        {
            // Block sizes: KC values of A and B stay in L1/L2 while a micro-kernel runs,
            // and an MC x KC block of A stays in L2 while all column panels of B pass by.
            constexpr std::size_t gemm_kc = 256, gemm_mc = 96, gemm_nc = 2048;

            struct GemmShape
            {
                std::size_t mr, nr;
            };

            inline GemmShape gemm_shape(Isa isa)
            {
                return isa == Isa::avx512 ? GemmShape{12, 32} : isa == Isa::avx2 ? GemmShape{6, 16} : GemmShape{4, 8};
            }

            // Copies a kc x nc block of B into panels of nr columns, padding with zeros.
            inline void pack_b(const MatrixView &b, std::size_t k0, std::size_t kc, std::size_t j0, std::size_t nc,
                               std::size_t nr, float *out)
            {
                for (std::size_t jp = 0; jp < nc; jp += nr)
                {
                    const std::size_t w = std::min(nr, nc - jp);
                    for (std::size_t k = 0; k < kc; ++k)
                    {
                        const float *row = b.data + static_cast<std::ptrdiff_t>(k0 + k) * b.row_stride;
                        std::size_t j = 0;
                        if (b.col_stride == 1)
                            for (; j < w; ++j)
                                out[j] = row[j0 + jp + j];
                        else
                            for (; j < w; ++j)
                                out[j] = row[static_cast<std::ptrdiff_t>(j0 + jp + j) * b.col_stride];
                        for (; j < nr; ++j)
                            out[j] = 0.0f;
                        out += nr;
                    }
                }
            }

            // Copies an mc x kc block of A into panels of mr rows, padding with zeros.
            inline void pack_a(const MatrixView &a, std::size_t i0, std::size_t mc, std::size_t k0, std::size_t kc,
                               std::size_t mr, float *out)
            {
                for (std::size_t ip = 0; ip < mc; ip += mr)
                {
                    const std::size_t h = std::min(mr, mc - ip);
                    for (std::size_t k = 0; k < kc; ++k)
                    {
                        std::size_t i = 0;
                        for (; i < h; ++i)
                            out[i] = a(i0 + ip + i, k0 + k);
                        for (; i < mr; ++i)
                            out[i] = 0.0f;
                        out += mr;
                    }
                }
            }

            // Scalar micro-kernel: acc[4][8] += A panel * B panel.
            inline void micro_scalar(std::size_t kc, const float *a, const float *b, float *acc)
            {
                for (std::size_t k = 0; k < kc; ++k, a += 4, b += 8)
                    for (std::size_t i = 0; i < 4; ++i)
                        for (std::size_t j = 0; j < 8; ++j)
                            acc[i * 8 + j] += a[i] * b[j];
            }

#if defined(NN_X86)
            NN_TARGET("avx2,fma") inline void micro_avx2(std::size_t kc, const float *a, const float *b, float *acc)
            {
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps(), c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
                for (std::size_t k = 0; k < kc; ++k, a += 6, b += 16)
                {
                    const __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);
                    __m256 v = _mm256_broadcast_ss(a);
                    c00 = _mm256_fmadd_ps(v, b0, c00), c01 = _mm256_fmadd_ps(v, b1, c01);
                    v = _mm256_broadcast_ss(a + 1);
                    c10 = _mm256_fmadd_ps(v, b0, c10), c11 = _mm256_fmadd_ps(v, b1, c11);
                    v = _mm256_broadcast_ss(a + 2);
                    c20 = _mm256_fmadd_ps(v, b0, c20), c21 = _mm256_fmadd_ps(v, b1, c21);
                    v = _mm256_broadcast_ss(a + 3);
                    c30 = _mm256_fmadd_ps(v, b0, c30), c31 = _mm256_fmadd_ps(v, b1, c31);
                    v = _mm256_broadcast_ss(a + 4);
                    c40 = _mm256_fmadd_ps(v, b0, c40), c41 = _mm256_fmadd_ps(v, b1, c41);
                    v = _mm256_broadcast_ss(a + 5);
                    c50 = _mm256_fmadd_ps(v, b0, c50), c51 = _mm256_fmadd_ps(v, b1, c51);
                }
                _mm256_storeu_ps(acc, c00), _mm256_storeu_ps(acc + 8, c01);
                _mm256_storeu_ps(acc + 16, c10), _mm256_storeu_ps(acc + 24, c11);
                _mm256_storeu_ps(acc + 32, c20), _mm256_storeu_ps(acc + 40, c21);
                _mm256_storeu_ps(acc + 48, c30), _mm256_storeu_ps(acc + 56, c31);
                _mm256_storeu_ps(acc + 64, c40), _mm256_storeu_ps(acc + 72, c41);
                _mm256_storeu_ps(acc + 80, c50), _mm256_storeu_ps(acc + 88, c51);
            }

            // 12 x 32 tile: 24 accumulators + 2 B vectors + 1 broadcast fit in the 32 zmm registers.
            NN_TARGET("avx512f,avx512bw,fma") inline void micro_avx512(std::size_t kc, const float *a, const float *b, float *acc)
            {
#define NN_ROW(i) __m512 c##i##0 = _mm512_setzero_ps(), c##i##1 = _mm512_setzero_ps();
                NN_ROW(0) NN_ROW(1) NN_ROW(2) NN_ROW(3) NN_ROW(4) NN_ROW(5)
                NN_ROW(6) NN_ROW(7) NN_ROW(8) NN_ROW(9) NN_ROW(10) NN_ROW(11)
#undef NN_ROW
                for (std::size_t k = 0; k < kc; ++k, a += 12, b += 32)
                {
                    const __m512 b0 = _mm512_loadu_ps(b), b1 = _mm512_loadu_ps(b + 16);
#define NN_ROW(i)                                        {                                                        const __m512 v = _mm512_set1_ps(a[i]);               c##i##0 = _mm512_fmadd_ps(v, b0, c##i##0);           c##i##1 = _mm512_fmadd_ps(v, b1, c##i##1);       }
                    NN_ROW(0) NN_ROW(1) NN_ROW(2) NN_ROW(3) NN_ROW(4) NN_ROW(5)
                    NN_ROW(6) NN_ROW(7) NN_ROW(8) NN_ROW(9) NN_ROW(10) NN_ROW(11)
#undef NN_ROW
                }
#define NN_ROW(i) _mm512_storeu_ps(acc + 32 * i, c##i##0), _mm512_storeu_ps(acc + 32 * i + 16, c##i##1);
                NN_ROW(0) NN_ROW(1) NN_ROW(2) NN_ROW(3) NN_ROW(4) NN_ROW(5)
                NN_ROW(6) NN_ROW(7) NN_ROW(8) NN_ROW(9) NN_ROW(10) NN_ROW(11)
#undef NN_ROW
            }
#endif

            inline void micro(Isa isa, std::size_t kc, const float *a, const float *b, float *acc)
            {
#if defined(NN_X86)
                if (isa == Isa::avx512)
                    return micro_avx512(kc, a, b, acc);
                if (isa == Isa::avx2)
                    return micro_avx2(kc, a, b, acc);
#endif
                (void)isa;
                micro_scalar(kc, a, b, acc);
            }

            // Per-thread packing buffers, kept between calls so steady-state calls do not allocate.
            inline std::vector<float> &thread_buffer(int which)
            {
                NN_THREAD_LOCAL_INIT(std::vector<std::vector<float>>, buffers, 2);
                return buffers[std::size_t(which)];
            }

            inline void gemm_rows(Isa isa, std::size_t i_begin, std::size_t i_end, std::size_t n, std::size_t k,
                                  const MatrixView &a, const float *packed_b, std::size_t k0, std::size_t kc,
                                  std::size_t j0, std::size_t nc, float *c, std::size_t ldc, bool accumulate)
            {
                const auto [mr, nr] = gemm_shape(isa);
                (void)n, (void)k;
                auto &packed_a = thread_buffer(1);
                packed_a.resize(gemm_mc * gemm_kc);
                float acc[12 * 32];
                for (std::size_t i0 = i_begin; i0 < i_end; i0 += gemm_mc)
                {
                    const std::size_t mc = std::min(gemm_mc, i_end - i0);
                    pack_a(a, i0, mc, k0, kc, mr, packed_a.data());
                    for (std::size_t jp = 0; jp < nc; jp += nr)
                    {
                        const std::size_t w = std::min(nr, nc - jp);
                        const float *pb = packed_b + (jp / nr) * nr * kc;
                        for (std::size_t ip = 0; ip < mc; ip += mr)
                        {
                            const std::size_t h = std::min(mr, mc - ip);
                            std::fill(acc, acc + mr * nr, 0.0f);
                            micro(isa, kc, packed_a.data() + (ip / mr) * mr * kc, pb, acc);
                            for (std::size_t i = 0; i < h; ++i)
                            {
                                float *crow = c + (i0 + ip + i) * ldc + j0 + jp;
                                const float *arow = acc + i * nr;
                                if (accumulate)
                                    for (std::size_t j = 0; j < w; ++j)
                                        crow[j] += arow[j];
                                else
                                    for (std::size_t j = 0; j < w; ++j)
                                        crow[j] = arow[j];
                            }
                        }
                    }
                }
            }
        }

        // C (m x n, row stride ldc) = beta * C + A (m x k) * B (k x n). beta must be 0 or 1.
        inline void gemm(std::size_t m, std::size_t n, std::size_t k, MatrixView a, MatrixView b, float *c, std::size_t ldc,
                         float beta = 0.0f)
        {
            if (m == 0 || n == 0)
                return;
            if (k == 0)
            {
                if (beta == 0.0f)
                    for (std::size_t i = 0; i < m; ++i)
                        std::fill(c + i * ldc, c + i * ldc + n, 0.0f);
                return;
            }
            const Isa isa = active_isa();
            // A single output row is a matrix-vector product; skip packing entirely.
            if (m == 1 && b.row_stride == 1 && a.col_stride == 1)
            {
                NN_THREAD_LOCAL(std::vector<float>, row);
                row.resize(n);
                gemv(n, k, b.data, static_cast<std::size_t>(b.col_stride), a.data, row.data());
                for (std::size_t j = 0; j < n; ++j)
                    c[j] = beta == 0.0f ? row[j] : c[j] + row[j];
                return;
            }
            const detail::GemmShape shape = detail::gemm_shape(isa);
            const std::size_t mr = shape.mr, nr = shape.nr; // plain variables: lambdas capture them (C++17)
            const double flops = 2.0 * double(m) * double(n) * double(k);
            for (std::size_t j0 = 0; j0 < n; j0 += detail::gemm_nc)
            {
                const std::size_t nc = std::min(detail::gemm_nc, n - j0);
                for (std::size_t k0 = 0; k0 < k; k0 += detail::gemm_kc)
                {
                    const std::size_t kc = std::min(detail::gemm_kc, k - k0);
                    auto &packed_b = detail::thread_buffer(0);
                    packed_b.resize(((nc + nr - 1) / nr) * nr * kc);
                    detail::pack_b(b, k0, kc, j0, nc, nr, packed_b.data());
                    const bool accumulate = beta != 0.0f || k0 > 0;
                    const float *pb = packed_b.data();
                    const std::size_t panels = (nc + nr - 1) / nr;
                    const unsigned threads = runtime::max_threads();
                    // Parallelize only when the product is large enough to beat the cost of
                    // waking threads (measured threshold: about 2 MFLOP). Work is split into
                    // tiles of rows x column panels so that every thread gets a share even
                    // when one dimension is small.
                    if (flops >= 2.0e6 && threads > 1 && !runtime::ThreadPool::inside_parallel_region())
                    {
                        // About 4 MFLOP per thread: more threads cost more to start than they save.
                        const unsigned use = std::clamp(unsigned(flops / 4.0e6), 2u, threads);
                        const std::size_t target = std::size_t(use) * 2;
                        std::size_t row_block = ((m + target - 1) / target + mr - 1) / mr * mr;
                        row_block = std::clamp(row_block, mr, detail::gemm_mc);
                        const std::size_t row_tasks = (m + row_block - 1) / row_block;
                        const std::size_t col_tasks = std::min(panels, std::max<std::size_t>(1, (target + row_tasks - 1) / row_tasks));
                        const std::size_t panels_per_task = (panels + col_tasks - 1) / col_tasks;
                        runtime::parallel_for(row_tasks * col_tasks, 1, [&](std::size_t t0, std::size_t t1) {
                            for (std::size_t t = t0; t < t1; ++t)
                            {
                                const std::size_t i0 = (t / col_tasks) * row_block, p0 = (t % col_tasks) * panels_per_task;
                                if (p0 >= panels)
                                    continue;
                                const std::size_t jstart = p0 * nr, jwidth = std::min(nc, (p0 + panels_per_task) * nr) - jstart;
                                detail::gemm_rows(isa, i0, std::min(m, i0 + row_block), n, k, a, pb + p0 * nr * kc, k0, kc, j0 + jstart, jwidth, c, ldc, accumulate);
                            }
                        }, use);
                    }
                    else
                        detail::gemm_rows(isa, 0, m, n, k, a, pb, k0, kc, j0, nc, c, ldc, accumulate);
                }
            }
        }

        // Plain row-major convenience form: C = A (m x k) * B (k x n), optional transposes.
        inline void matmul(const float *a, const float *b, float *c, std::size_t m, std::size_t n, std::size_t k,
                           bool transpose_a = false, bool transpose_b = false, float beta = 0.0f)
        {
            const MatrixView va{a, transpose_a ? 1 : static_cast<std::ptrdiff_t>(k), transpose_a ? static_cast<std::ptrdiff_t>(m) : 1};
            const MatrixView vb{b, transpose_b ? 1 : static_cast<std::ptrdiff_t>(n), transpose_b ? static_cast<std::ptrdiff_t>(k) : 1};
            gemm(m, n, k, va, vb, c, n, beta);
        }

        // ---- Exponential ---------------------------------------------------------------------
        //
        // exp(x) by range reduction x = n ln2 + r (|r| <= ln2/2), a degree-6 polynomial for
        // exp(r) and scaling by 2^n through the exponent bits (the Cephes expf method).
        // Measured maximum relative error against double-precision exp: 8.2e-8 (below one
        // float ulp). Inputs above 88.72 give +infinity and inputs below -87.33 give 0, as
        // the true values overflow or underflow float.
        namespace detail
        {
            constexpr float exp_hi = 88.0f, exp_overflow = 88.7228394f, exp_underflow = -87.3365479f;
            constexpr float log2e = 1.44269504088896341f, ln2_hi = 0.693359375f, ln2_lo = -2.12194440e-4f;
            constexpr float exp_p0 = 1.9875691500E-4f, exp_p1 = 1.3981999507E-3f, exp_p2 = 8.3334519073E-3f;
            constexpr float exp_p3 = 4.1665795894E-2f, exp_p4 = 1.6666665459E-1f, exp_p5 = 5.0000001201E-1f;

            inline float exp_scalar(float x)
            {
                if (!(x < exp_overflow))
                    return x != x ? x : std::numeric_limits<float>::infinity();
                if (x < exp_underflow)
                    return 0.0f;
                const float c = std::min(x, exp_hi);
                const float n = std::nearbyint(c * log2e);
                float r = c - n * ln2_hi;
                r -= n * ln2_lo;
                float p = exp_p0;
                p = p * r + exp_p1, p = p * r + exp_p2, p = p * r + exp_p3, p = p * r + exp_p4, p = p * r + exp_p5;
                p = p * r * r + r + 1.0f;
                const std::uint32_t bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(n) + 127) << 23;
                float scale;
                std::memcpy(&scale, &bits, sizeof(scale));
                return x > exp_hi ? std::exp(x) : p * scale;
            }

#if defined(NN_X86)
            NN_TARGET("avx2,fma") inline __m256 exp256(__m256 x)
            {
                const __m256 c = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(exp_underflow)), _mm256_set1_ps(exp_hi));
                const __m256 n = _mm256_round_ps(_mm256_mul_ps(c, _mm256_set1_ps(log2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(ln2_hi), c);
                r = _mm256_fnmadd_ps(n, _mm256_set1_ps(ln2_lo), r);
                __m256 p = _mm256_set1_ps(exp_p0);
                p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(exp_p1));
                p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(exp_p2));
                p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(exp_p3));
                p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(exp_p4));
                p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(exp_p5));
                p = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
                const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
                __m256 y = _mm256_mul_ps(p, _mm256_castsi256_ps(e));
                // Exact edge values: overflow -> inf, underflow -> 0, NaN stays NaN.
                y = _mm256_blendv_ps(y, _mm256_set1_ps(std::numeric_limits<float>::infinity()), _mm256_cmp_ps(x, _mm256_set1_ps(exp_overflow), _CMP_GE_OQ));
                y = _mm256_blendv_ps(y, _mm256_setzero_ps(), _mm256_cmp_ps(x, _mm256_set1_ps(exp_underflow), _CMP_LT_OQ));
                return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
            }

            NN_TARGET("avx2,fma") inline void exp_avx2(const float *x, float *y, std::size_t n)
            {
                std::size_t i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    const __m256 v = _mm256_loadu_ps(x + i);
                    // Values in (88, 88.72] need the slow path for full accuracy; they are rare.
                    if (_mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(v, _mm256_set1_ps(exp_hi), _CMP_GT_OQ),
                                                         _mm256_cmp_ps(v, _mm256_set1_ps(exp_overflow), _CMP_LT_OQ))))
                        for (std::size_t j = 0; j < 8; ++j)
                            y[i + j] = exp_scalar(x[i + j]);
                    else
                        _mm256_storeu_ps(y + i, exp256(v));
                }
                for (; i < n; ++i)
                    y[i] = exp_scalar(x[i]);
            }

            NN_TARGET("avx512f,avx512bw,fma") inline __m512 exp512(__m512 x)
            {
                const __m512 c = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(exp_underflow)), _mm512_set1_ps(exp_hi));
                const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(c, _mm512_set1_ps(log2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(ln2_hi), c);
                r = _mm512_fnmadd_ps(n, _mm512_set1_ps(ln2_lo), r);
                __m512 p = _mm512_set1_ps(exp_p0);
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(exp_p1));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(exp_p2));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(exp_p3));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(exp_p4));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(exp_p5));
                p = _mm512_add_ps(_mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.0f));
                const __m512i e = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
                __m512 y = _mm512_mul_ps(p, _mm512_castsi512_ps(e));
                y = _mm512_mask_mov_ps(y, _mm512_cmp_ps_mask(x, _mm512_set1_ps(exp_overflow), _CMP_GE_OQ), _mm512_set1_ps(std::numeric_limits<float>::infinity()));
                y = _mm512_mask_mov_ps(y, _mm512_cmp_ps_mask(x, _mm512_set1_ps(exp_underflow), _CMP_LT_OQ), _mm512_setzero_ps());
                return _mm512_mask_mov_ps(y, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), x);
            }

            NN_TARGET("avx512f,avx512bw,fma") inline void exp_avx512(const float *x, float *y, std::size_t n)
            {
                std::size_t i = 0;
                for (; i + 16 <= n; i += 16)
                {
                    const __m512 v = _mm512_loadu_ps(x + i);
                    if (_mm512_cmp_ps_mask(v, _mm512_set1_ps(exp_hi), _CMP_GT_OQ) & _mm512_cmp_ps_mask(v, _mm512_set1_ps(exp_overflow), _CMP_LT_OQ))
                        for (std::size_t j = 0; j < 16; ++j)
                            y[i + j] = exp_scalar(x[i + j]);
                    else
                        _mm512_storeu_ps(y + i, exp512(v));
                }
                for (; i < n; ++i)
                    y[i] = exp_scalar(x[i]);
            }
#endif
        }

        // y = exp(x) for n values (x and y may be the same array).
        inline void exp(const float *x, float *y, std::size_t n)
        {
#if defined(NN_X86)
            switch (active_isa())
            {
            case Isa::avx512:
                return detail::exp_avx512(x, y, n);
            case Isa::avx2:
                return detail::exp_avx2(x, y, n);
            default:
                break;
            }
#endif
            for (std::size_t i = 0; i < n; ++i)
                y[i] = detail::exp_scalar(x[i]);
        }

        // Applies `body(begin, count, tmp)` to [0, n) in chunks small enough for a stack
        // buffer `tmp` of 256 floats (used by kernels that need one temporary array).
        template <typename Body>
        inline void for_chunks(std::size_t n, Body &&body)
        {
            float tmp[256];
            for (std::size_t i = 0; i < n; i += 256)
                body(i, std::min<std::size_t>(256, n - i), tmp);
        }

        // Unoptimized triple loop in double precision. Used as a reference in tests.
        inline void matmul_reference(const float *a, const float *b, float *c, std::size_t m, std::size_t n, std::size_t k)
        {
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < n; ++j)
                {
                    double s = 0;
                    for (std::size_t p = 0; p < k; ++p)
                        s += double(a[i * k + p]) * b[p * n + j];
                    c[i * n + j] = static_cast<float>(s);
                }
        }
    }

    // =====================================================================================
    // Shared numerical helpers
    // =====================================================================================
    namespace detail
    {
        // Logistic function computed without overflow for any finite input.
        inline double sigmoid_probability(double scaled)
        {
            const double exponential = std::exp(-std::abs(scaled));
            return (scaled < 0.0 ? exponential : 1.0) / (1.0 + exponential);
        }

        inline float stable_sigmoid(float x)
        {
            const float e = std::exp(-std::abs(x));
            return (x < 0.0f ? e : 1.0f) / (1.0f + e);
        }

        // log(1 + exp(x)) without overflow.
        inline float stable_softplus(float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x))); }

        inline float sign_of(float x) { return float((x > 0.0f) - (x < 0.0f)); }

        inline float checked_float_result(double value)
        {
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                throw std::overflow_error("Result exceeds the finite float range");
            return static_cast<float>(value);
        }

        template <typename T>
        bool all_finite(const std::vector<T> &values)
        {
            return std::all_of(values.begin(), values.end(), [](T value) { return std::isfinite(value); });
        }

        constexpr double inverse_sqrt_two_pi = 0.39894228040143268;
        constexpr double sqrt_two_over_pi = 0.79788456080286536;
    }

    // =====================================================================================
    // Activation catalog
    // =====================================================================================
    //
    // Every activation has a numeric ID. IDs 0-10 are the original set and are stored in
    // NNMODEL files, so new activations are only ever appended.
    //
    // "Scalar" activations map each value independently. "Layer" activations (softmax and
    // relatives) map a whole vector at once. Parameters are a short list of floats; the
    // catalog entry gives the allowed count and the defaults used when the list is empty.
    namespace activation_id
    {
        inline constexpr unsigned int linear = 0;      // x
        inline constexpr unsigned int relu = 1;        // max(0, x)
        inline constexpr unsigned int sigmoid = 2;     // 1 / (1 + exp(-slope * (x - midpoint)))   params: slope, midpoint
        inline constexpr unsigned int softmax = 3;     // layer: exp(x_i) / sum exp(x_j)
        inline constexpr unsigned int leaky_relu = 4;  // x >= 0 ? x : a x                          params: a in [0, 1] (0.01)
        inline constexpr unsigned int tanh = 5;        // tanh(x)
        inline constexpr unsigned int elu = 6;         // x >= 0 ? x : a (exp(x) - 1)               params: a > 0 (1)
        inline constexpr unsigned int gelu = 7;        // x * Phi(x), exact (erf form)
        inline constexpr unsigned int swish = 8;       // x * sigmoid(beta x); beta = 1 is SiLU     params: beta (1)
        inline constexpr unsigned int softplus = 9;    // log(1 + exp(beta x)) / beta               params: beta > 0 (1)
        inline constexpr unsigned int log_softmax = 10; // layer: x_i - log sum exp(x_j)
        // ---- Appended in version 2 ----
        inline constexpr unsigned int prelu = 11;           // x >= 0 ? x : a x, any a, trainable     params: a (0.25)
        inline constexpr unsigned int rrelu = 12;           // evaluation form: slope (lower + upper) / 2  params: lower, upper (1/8, 1/3)
        inline constexpr unsigned int relu6 = 13;           // min(max(0, x), 6)
        inline constexpr unsigned int clipped_relu = 14;    // min(max(0, x), ceiling)               params: ceiling > 0 (1)
        inline constexpr unsigned int selu = 15;            // scale * (x >= 0 ? x : alpha (exp(x) - 1)) with fixed constants
        inline constexpr unsigned int celu = 16;            // x >= 0 ? x : a (exp(x / a) - 1)        params: a > 0 (1)
        inline constexpr unsigned int gelu_tanh = 17;       // tanh approximation of GELU
        inline constexpr unsigned int hard_sigmoid = 18;    // relu6(x + 3) / 6
        inline constexpr unsigned int log_sigmoid = 19;     // log(sigmoid(x)) = -softplus(-x)
        inline constexpr unsigned int hard_tanh = 20;       // clamp(x, lower, upper)                params: lower, upper (-1, 1)
        inline constexpr unsigned int tanh_shrink = 21;     // x - tanh(x)
        inline constexpr unsigned int hard_swish = 22;      // x * relu6(x + 3) / 6
        inline constexpr unsigned int mish = 23;            // x * tanh(softplus(x))
        inline constexpr unsigned int hard_mish = 24;       // x * clamp(x + 2, 0, 2) / 2
        inline constexpr unsigned int softsign = 25;        // x / (1 + |x|)
        inline constexpr unsigned int softshrink = 26;      // sign(x) max(|x| - lambda, 0)           params: lambda >= 0 (0.5)
        inline constexpr unsigned int hardshrink = 27;      // |x| > lambda ? x : 0                   params: lambda >= 0 (0.5)
        inline constexpr unsigned int threshold = 28;       // x > t ? x : value                      params: t, value (0, 0)
        inline constexpr unsigned int sparsemax = 29;       // layer: Euclidean projection onto the probability simplex
        inline constexpr unsigned int entmax15 = 30;        // layer: 1.5-entmax (sparse softmax between softmax and sparsemax)
        inline constexpr unsigned int gaussian = 31;        // exp(-x^2)
        inline constexpr unsigned int rbf = 32;             // exp(-gamma (x - center)^2)             params: gamma > 0, center (1, 0)
        inline constexpr unsigned int sine = 33;            // sin(x)
        inline constexpr unsigned int cosine = 34;          // cos(x)
        inline constexpr unsigned int exponential = 35;     // exp(x)
        inline constexpr unsigned int symlog = 36;          // sign(x) log(1 + |x|), a logarithm defined for every x
        inline constexpr unsigned int power = 37;           // sign(x) |x|^p                          params: p > 0 (2)
        inline constexpr unsigned int absolute = 38;        // |x|
        inline constexpr unsigned int square = 39;          // x^2
        inline constexpr unsigned int signed_sqrt = 40;     // sign(x) sqrt(|x|)
        inline constexpr unsigned int step = 41;            // x > t ? 1 : 0 (binary threshold)       params: t (0)
        inline constexpr unsigned int sign = 42;            // -1, 0 or 1
        inline constexpr unsigned int snake = 43;           // x + sin^2(a x) / a (periodic)           params: a != 0 (1)
        inline constexpr unsigned int polynomial = 44;      // c0 + c1 x + c2 x^2 + ...               params: coefficients (0, 1)
        inline constexpr unsigned int piecewise_linear = 45; // linear through (x0,y0),(x1,y1),...; extends the end segments
                                                             //                                       params: x0, y0, x1, y1, ... (x ascending)
        inline constexpr unsigned int count = 46;

        inline constexpr unsigned int silu = swish; // SiLU is swish with beta = 1.
    }

    namespace activations
    {
        struct Info
        {
            const char *name;
            bool layer;            // true: maps a whole vector (softmax family)
            unsigned min_params;   // allowed parameter count range
            unsigned max_params;
            float defaults[2];     // used when no parameters are given
            bool differentiable;   // false: the derivative is zero almost everywhere (step, sign)
            unsigned trainable;    // number of leading parameters with an exact gradient
        };

        constexpr unsigned unlimited = 64;

        // Indexed by activation ID.
        inline const Info &info(unsigned id)
        {
            static constexpr Info table[activation_id::count] = {
                {"linear", false, 0, 0, {0, 0}, true, 0},
                {"relu", false, 0, 0, {0, 0}, true, 0},
                {"sigmoid", false, 0, 2, {1, 0}, true, 2},
                {"softmax", true, 0, 0, {0, 0}, true, 0},
                {"leaky_relu", false, 0, 1, {0.01f, 0}, true, 1},
                {"tanh", false, 0, 0, {0, 0}, true, 0},
                {"elu", false, 0, 1, {1, 0}, true, 1},
                {"gelu", false, 0, 0, {0, 0}, true, 0},
                {"swish", false, 0, 1, {1, 0}, true, 1},
                {"softplus", false, 0, 1, {1, 0}, true, 1},
                {"log_softmax", true, 0, 0, {0, 0}, true, 0},
                {"prelu", false, 0, 1, {0.25f, 0}, true, 1},
                {"rrelu", false, 0, 2, {0.125f, 1.0f / 3.0f}, true, 0},
                {"relu6", false, 0, 0, {0, 0}, true, 0},
                {"clipped_relu", false, 0, 1, {1, 0}, true, 1},
                {"selu", false, 0, 0, {0, 0}, true, 0},
                {"celu", false, 0, 1, {1, 0}, true, 1},
                {"gelu_tanh", false, 0, 0, {0, 0}, true, 0},
                {"hard_sigmoid", false, 0, 0, {0, 0}, true, 0},
                {"log_sigmoid", false, 0, 0, {0, 0}, true, 0},
                {"hard_tanh", false, 0, 2, {-1, 1}, true, 2},
                {"tanh_shrink", false, 0, 0, {0, 0}, true, 0},
                {"hard_swish", false, 0, 0, {0, 0}, true, 0},
                {"mish", false, 0, 0, {0, 0}, true, 0},
                {"hard_mish", false, 0, 0, {0, 0}, true, 0},
                {"softsign", false, 0, 0, {0, 0}, true, 0},
                {"softshrink", false, 0, 1, {0.5f, 0}, true, 1},
                {"hardshrink", false, 0, 1, {0.5f, 0}, true, 0},
                {"threshold", false, 0, 2, {0, 0}, true, 1},
                {"sparsemax", true, 0, 0, {0, 0}, true, 0},
                {"entmax15", true, 0, 0, {0, 0}, true, 0},
                {"gaussian", false, 0, 0, {0, 0}, true, 0},
                {"rbf", false, 0, 2, {1, 0}, true, 2},
                {"sine", false, 0, 0, {0, 0}, true, 0},
                {"cosine", false, 0, 0, {0, 0}, true, 0},
                {"exponential", false, 0, 0, {0, 0}, true, 0},
                {"symlog", false, 0, 0, {0, 0}, true, 0},
                {"power", false, 0, 1, {2, 0}, true, 1},
                {"absolute", false, 0, 0, {0, 0}, true, 0},
                {"square", false, 0, 0, {0, 0}, true, 0},
                {"signed_sqrt", false, 0, 0, {0, 0}, true, 0},
                {"step", false, 0, 1, {0, 0}, false, 0},
                {"sign", false, 0, 0, {0, 0}, false, 0},
                {"snake", false, 0, 1, {1, 0}, true, 1},
                {"polynomial", false, 0, unlimited, {0, 1}, true, unlimited},
                {"piecewise_linear", false, 0, unlimited, {0, 0}, true, 0},
            };
            if (id >= activation_id::count)
                throw std::invalid_argument("Unknown activation ID " + std::to_string(id));
            return table[id];
        }

        // Activation ID for a name such as "gelu"; throws for unknown names.
        inline unsigned find(std::string_view name)
        {
            for (unsigned id = 0; id < activation_id::count; ++id)
                if (name == info(id).name)
                    return id;
            throw std::invalid_argument("Unknown activation name: " + std::string(name));
        }

        // Parameters after defaults are filled in. Built once during preparation so the
        // hot loops never look at defaults or counts again.
        struct Resolved
        {
            unsigned id = activation_id::linear;
            std::vector<float> params;
        };

        // Checks the parameter count and numeric domain; throws std::invalid_argument.
        inline void validate(unsigned id, const float *p, std::size_t np)
        {
            const Info &a = info(id);
            if (np < a.min_params || np > a.max_params)
            {
                if (id == activation_id::sigmoid)
                    throw std::invalid_argument("Sigmoid requires a slope and a midpoint");
                if (a.max_params == 0)
                    throw std::invalid_argument("This activation takes no parameters");
                if (a.max_params == 1)
                    throw std::invalid_argument("Activation accepts at most one scalar parameter");
                throw std::invalid_argument(std::string("Wrong parameter count for activation ") + a.name);
            }
            for (std::size_t i = 0; i < np; ++i)
                if (!std::isfinite(p[i]))
                    throw std::invalid_argument("Activation parameters must be finite");
            const float v = np ? p[0] : a.defaults[0];
            bool ok = true;
            switch (id)
            {
            case activation_id::leaky_relu:
                ok = v >= 0.0f && v <= 1.0f;
                break;
            case activation_id::elu:
            case activation_id::softplus:
            case activation_id::clipped_relu:
            case activation_id::celu:
            case activation_id::power:
                ok = v > 0.0f;
                break;
            case activation_id::rbf:
                ok = v > 0.0f;
                break;
            case activation_id::softshrink:
            case activation_id::hardshrink:
                ok = v >= 0.0f;
                break;
            case activation_id::snake:
                ok = v != 0.0f;
                break;
            case activation_id::rrelu:
            case activation_id::hard_tanh:
                ok = np < 2 || p[0] <= p[1];
                break;
            case activation_id::piecewise_linear:
                ok = np == 0 || (np >= 4 && np % 2 == 0);
                for (std::size_t i = 2; ok && i < np; i += 2)
                    ok = p[i] > p[i - 2];
                break;
            default:
                break;
            }
            if (!ok)
                throw std::invalid_argument("Activation parameter is outside its supported range");
        }

        inline Resolved resolve(unsigned id, const std::vector<float> &params)
        {
            validate(id, params.data(), params.size());
            const Info &a = info(id);
            Resolved r{id, params};
            if (r.params.empty())
            {
                if (id == activation_id::polynomial)
                    r.params = {0.0f, 1.0f};
                else if (id == activation_id::piecewise_linear)
                    r.params = {0.0f, 0.0f, 1.0f, 1.0f};
                else
                    r.params.assign(a.defaults, a.defaults + std::min(2u, a.max_params));
            }
            else if (r.params.size() < std::min(2u, a.max_params) && id != activation_id::polynomial)
                r.params.push_back(a.defaults[1]);
            return r;
        }

        namespace detail
        {
            // Constants of SELU (Klambauer et al., 2017).
            constexpr float selu_alpha = 1.6732632423543772f, selu_scale = 1.0507009873554805f;

            inline float piecewise(const float *p, std::size_t np, float x, float *slope)
            {
                const std::size_t knots = np / 2;
                std::size_t s = 0; // segment index between knot s and s + 1
                while (s + 2 < knots && x > p[2 * (s + 1)])
                    ++s;
                const float x0 = p[2 * s], y0 = p[2 * s + 1], x1 = p[2 * s + 2], y1 = p[2 * s + 3];
                const float m = (y1 - y0) / (x1 - x0);
                if (slope)
                    *slope = m;
                return y0 + m * (x - x0);
            }

            // Standard normal CDF Phi(x) for n <= 256 values, via erf with the Abramowitz and
            // Stegun 7.1.26 approximation (measured maximum absolute error of erf in float:
            // 4.7e-7). Optionally writes the density phi(x) too.
            inline void gaussian_cdf(const float *x, float *cdf, std::size_t n, float *density = nullptr)
            {
                float e[256];
                for (std::size_t k = 0; k < n; ++k)
                    e[k] = -0.5f * x[k] * x[k];
                backend::cpu::exp(e, e, n); // exp(-z^2) with z = x / sqrt(2)
                for (std::size_t k = 0; k < n; ++k)
                {
                    const float z = std::abs(x[k]) * 0.70710678118654752f, t = 1.0f / (1.0f + 0.3275911f * z);
                    float poly = 1.061405429f;
                    poly = poly * t - 1.453152027f, poly = poly * t + 1.421413741f, poly = poly * t - 0.284496736f, poly = poly * t + 0.254829592f;
                    const float erf = 1.0f - poly * t * e[k];
                    cdf[k] = 0.5f * (1.0f + std::copysign(erf, x[k]));
                    if (density)
                        density[k] = e[k] * float(nn::detail::inverse_sqrt_two_pi);
                }
            }

            template <typename F>
            inline void map(const float *x, float *y, std::size_t n, F f)
            {
                for (std::size_t i = 0; i < n; ++i)
                    y[i] = f(x[i]);
            }

            // gx[i] = gy[i] * f'(x[i], y[i]).
            template <typename F>
            inline void map_backward(const float *x, const float *y, const float *gy, float *gx, std::size_t n, F df)
            {
                for (std::size_t i = 0; i < n; ++i)
                    gx[i] = gy[i] * df(x[i], y[i]);
            }
        }

        // ---- Vector kernels ------------------------------------------------------------------
        // `p` must hold resolved parameters (see resolve()). x and y may be the same array.

        // y = f(x) for a scalar activation applied to n values.
        inline void forward(unsigned id, const float *x, float *y, std::size_t n, const float *p, std::size_t np)
        {
            using namespace nn::detail;
            using detail::map;
            switch (id)
            {
            case activation_id::linear:
                if (x != y)
                    std::copy(x, x + n, y);
                return;
            case activation_id::relu:
                return map(x, y, n, [](float v) { return v > 0.0f ? v : 0.0f; });
            case activation_id::sigmoid:
            {
                const float slope = p[0], mid = p[1];
                return backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    for (std::size_t k = 0; k < c; ++k)
                        t[k] = -slope * (x[i + k] - mid);
                    backend::cpu::exp(t, t, c);
                    for (std::size_t k = 0; k < c; ++k)
                        y[i + k] = 1.0f / (1.0f + t[k]);
                });
            }
            case activation_id::leaky_relu:
            case activation_id::prelu:
            {
                const float a = p[0];
                return map(x, y, n, [=](float v) { return v < 0.0f ? a * v : v; });
            }
            case activation_id::rrelu:
            {
                const float a = 0.5f * (p[0] + p[1]);
                return map(x, y, n, [=](float v) { return v < 0.0f ? a * v : v; });
            }
            case activation_id::tanh:
                // tanh|x| = (1 - e) / (1 + e) with e = exp(-2|x|); a series near 0 keeps the
                // relative error small where 1 - e would cancel.
                return backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    for (std::size_t k = 0; k < c; ++k)
                        t[k] = -2.0f * std::abs(x[i + k]);
                    backend::cpu::exp(t, t, c);
                    for (std::size_t k = 0; k < c; ++k)
                    {
                        const float a = std::abs(x[i + k]), a2 = a * a;
                        const float v = a < 0.03125f ? a * (1.0f - a2 * (1.0f / 3.0f - a2 * (2.0f / 15.0f))) : (1.0f - t[k]) / (1.0f + t[k]);
                        y[i + k] = std::copysign(v, x[i + k]);
                    }
                });
            case activation_id::elu:
            {
                const float a = p[0];
                return backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    for (std::size_t k = 0; k < c; ++k)
                        t[k] = std::min(x[i + k], 0.0f);
                    backend::cpu::exp(t, t, c);
                    for (std::size_t k = 0; k < c; ++k)
                        y[i + k] = x[i + k] < 0.0f ? a * (t[k] - 1.0f) : x[i + k];
                });
            }
            case activation_id::gelu:
                return backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    detail::gaussian_cdf(x + i, t, c);
                    for (std::size_t k = 0; k < c; ++k)
                        y[i + k] = x[i + k] * t[k];
                });
            case activation_id::swish:
            {
                const float b = p[0];
                return backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    for (std::size_t k = 0; k < c; ++k)
                        t[k] = -b * x[i + k];
                    backend::cpu::exp(t, t, c);
                    for (std::size_t k = 0; k < c; ++k)
                        y[i + k] = x[i + k] / (1.0f + t[k]);
                });
            }
            case activation_id::softplus:
            {
                const double b = p[0];
                return map(x, y, n, [=](float v) {
                    const double s = double(v) * b;
                    return static_cast<float>(std::max(double(v), 0.0) + std::log1p(std::exp(-std::abs(s))) / b);
                });
            }
            case activation_id::relu6:
                return map(x, y, n, [](float v) { return std::min(std::max(v, 0.0f), 6.0f); });
            case activation_id::clipped_relu:
            {
                const float c = p[0];
                return map(x, y, n, [=](float v) { return std::min(std::max(v, 0.0f), c); });
            }
            case activation_id::selu:
                return map(x, y, n, [](float v) { return detail::selu_scale * (v < 0.0f ? detail::selu_alpha * std::expm1(v) : v); });
            case activation_id::celu:
            {
                const float a = p[0];
                return map(x, y, n, [=](float v) { return v < 0.0f ? a * std::expm1(v / a) : v; });
            }
            case activation_id::gelu_tanh:
                return map(x, y, n, [](float v) {
                    const float u = float(sqrt_two_over_pi) * (v + 0.044715f * v * v * v);
                    return 0.5f * v * (1.0f + std::tanh(u));
                });
            case activation_id::hard_sigmoid:
                return map(x, y, n, [](float v) { return std::min(std::max(v + 3.0f, 0.0f), 6.0f) / 6.0f; });
            case activation_id::log_sigmoid:
                return map(x, y, n, [](float v) { return -stable_softplus(-v); });
            case activation_id::hard_tanh:
            {
                const float lo = p[0], hi = p[1];
                return map(x, y, n, [=](float v) { return std::min(std::max(v, lo), hi); });
            }
            case activation_id::tanh_shrink:
                return map(x, y, n, [](float v) { return v - std::tanh(v); });
            case activation_id::hard_swish:
                return map(x, y, n, [](float v) { return v * std::min(std::max(v + 3.0f, 0.0f), 6.0f) / 6.0f; });
            case activation_id::mish:
                return map(x, y, n, [](float v) { return v * std::tanh(stable_softplus(v)); });
            case activation_id::hard_mish:
                return map(x, y, n, [](float v) { return 0.5f * v * std::min(std::max(v + 2.0f, 0.0f), 2.0f); });
            case activation_id::softsign:
                return map(x, y, n, [](float v) { return v / (1.0f + std::abs(v)); });
            case activation_id::softshrink:
            {
                const float l = p[0];
                return map(x, y, n, [=](float v) { return v > l ? v - l : v < -l ? v + l : 0.0f; });
            }
            case activation_id::hardshrink:
            {
                const float l = p[0];
                return map(x, y, n, [=](float v) { return std::abs(v) > l ? v : 0.0f; });
            }
            case activation_id::threshold:
            {
                const float t = p[0], value = p[1];
                return map(x, y, n, [=](float v) { return v > t ? v : value; });
            }
            case activation_id::gaussian:
                return map(x, y, n, [](float v) { return std::exp(-v * v); });
            case activation_id::rbf:
            {
                const float g = p[0], c = p[1];
                return map(x, y, n, [=](float v) { return std::exp(-g * (v - c) * (v - c)); });
            }
            case activation_id::sine:
                return map(x, y, n, [](float v) { return std::sin(v); });
            case activation_id::cosine:
                return map(x, y, n, [](float v) { return std::cos(v); });
            case activation_id::exponential:
                return backend::cpu::exp(x, y, n);
            case activation_id::symlog:
                return map(x, y, n, [](float v) { return sign_of(v) * std::log1p(std::abs(v)); });
            case activation_id::power:
            {
                const float e = p[0];
                return map(x, y, n, [=](float v) { return sign_of(v) * std::pow(std::abs(v), e); });
            }
            case activation_id::absolute:
                return map(x, y, n, [](float v) { return std::abs(v); });
            case activation_id::square:
                return map(x, y, n, [](float v) { return v * v; });
            case activation_id::signed_sqrt:
                return map(x, y, n, [](float v) { return sign_of(v) * std::sqrt(std::abs(v)); });
            case activation_id::step:
            {
                const float t = p[0];
                return map(x, y, n, [=](float v) { return v > t ? 1.0f : 0.0f; });
            }
            case activation_id::sign:
                return map(x, y, n, [](float v) { return sign_of(v); });
            case activation_id::snake:
            {
                const float a = p[0];
                return map(x, y, n, [=](float v) {
                    const float s = std::sin(a * v);
                    return v + s * s / a;
                });
            }
            case activation_id::polynomial:
                return map(x, y, n, [=](float v) {
                    float r = 0.0f; // Horner's rule
                    for (std::size_t k = np; k-- > 0;)
                        r = r * v + p[k];
                    return r;
                });
            case activation_id::piecewise_linear:
                return map(x, y, n, [=](float v) { return detail::piecewise(p, np, v, nullptr); });
            default:
                throw std::invalid_argument("Activation is not a scalar activation");
            }
        }

        // gx = gy * f'(x). x is the activation input and y its output. gx may alias gy.
        // Step and sign return zero: their derivative is zero wherever it exists.
        // ReLU-like kinks use the derivative of the right-hand side only for x > 0.
        inline void backward(unsigned id, const float *x, const float *y, const float *gy, float *gx, std::size_t n,
                             const float *p, std::size_t np)
        {
            using namespace nn::detail;
            using detail::map_backward;
            switch (id)
            {
            case activation_id::linear:
                if (gx != gy)
                    std::copy(gy, gy + n, gx);
                return;
            case activation_id::relu:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return v > 0.0f ? 1.0f : 0.0f; });
            case activation_id::sigmoid:
            {
                const float slope = p[0];
                return map_backward(x, y, gy, gx, n, [=](float, float o) { return slope * o * (1.0f - o); });
            }
            case activation_id::leaky_relu:
            case activation_id::prelu:
            {
                const float a = p[0];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return v < 0.0f ? a : 1.0f; });
            }
            case activation_id::rrelu:
            {
                const float a = 0.5f * (p[0] + p[1]);
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return v < 0.0f ? a : 1.0f; });
            }
            case activation_id::tanh:
                return map_backward(x, y, gy, gx, n, [](float, float o) { return 1.0f - o * o; });
            case activation_id::elu:
            {
                const float a = p[0];
                // For x < 0, a exp(x) = y + a.
                return map_backward(x, y, gy, gx, n, [=](float v, float o) { return v < 0.0f ? o + a : 1.0f; });
            }
            case activation_id::gelu:
                // d/dx x Phi(x) = Phi(x) + x phi(x)
                return backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    float density[256];
                    detail::gaussian_cdf(x + i, t, c, density);
                    for (std::size_t k = 0; k < c; ++k)
                        gx[i + k] = gy[i + k] * (t[k] + x[i + k] * density[k]);
                });
            case activation_id::swish:
            {
                const float b = p[0];
                return backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    for (std::size_t k = 0; k < c; ++k)
                        t[k] = -b * x[i + k];
                    backend::cpu::exp(t, t, c);
                    for (std::size_t k = 0; k < c; ++k)
                    {
                        const float s = 1.0f / (1.0f + t[k]);
                        gx[i + k] = gy[i + k] * (s + b * x[i + k] * s * (1.0f - s));
                    }
                });
            }
            case activation_id::softplus:
            {
                const double b = p[0];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return static_cast<float>(sigmoid_probability(double(v) * b)); });
            }
            case activation_id::relu6:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return v > 0.0f && v < 6.0f ? 1.0f : 0.0f; });
            case activation_id::clipped_relu:
            {
                const float c = p[0];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return v > 0.0f && v < c ? 1.0f : 0.0f; });
            }
            case activation_id::selu:
                return map_backward(x, y, gy, gx, n, [](float v, float) {
                    return detail::selu_scale * (v < 0.0f ? detail::selu_alpha * std::exp(v) : 1.0f);
                });
            case activation_id::celu:
            {
                const float a = p[0];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return v < 0.0f ? std::exp(v / a) : 1.0f; });
            }
            case activation_id::gelu_tanh:
                return map_backward(x, y, gy, gx, n, [](float v, float) {
                    const float k = float(sqrt_two_over_pi), u = k * (v + 0.044715f * v * v * v), t = std::tanh(u);
                    return 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * k * (1.0f + 3.0f * 0.044715f * v * v);
                });
            case activation_id::hard_sigmoid:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return v > -3.0f && v < 3.0f ? 1.0f / 6.0f : 0.0f; });
            case activation_id::log_sigmoid:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return stable_sigmoid(-v); });
            case activation_id::hard_tanh:
            {
                const float lo = p[0], hi = p[1];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return v > lo && v < hi ? 1.0f : 0.0f; });
            }
            case activation_id::tanh_shrink:
                return map_backward(x, y, gy, gx, n, [](float v, float) {
                    const float t = std::tanh(v);
                    return t * t;
                });
            case activation_id::hard_swish:
                return map_backward(x, y, gy, gx, n, [](float v, float) {
                    return v <= -3.0f ? 0.0f : v >= 3.0f ? 1.0f : (2.0f * v + 3.0f) / 6.0f;
                });
            case activation_id::mish:
                return map_backward(x, y, gy, gx, n, [](float v, float) {
                    const float t = std::tanh(stable_softplus(v));
                    return t + v * (1.0f - t * t) * stable_sigmoid(v);
                });
            case activation_id::hard_mish:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return v <= -2.0f ? 0.0f : v >= 0.0f ? 1.0f : v + 1.0f; });
            case activation_id::softsign:
                return map_backward(x, y, gy, gx, n, [](float v, float) {
                    const float d = 1.0f + std::abs(v);
                    return 1.0f / (d * d);
                });
            case activation_id::softshrink:
            case activation_id::hardshrink:
            {
                const float l = p[0];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return std::abs(v) > l ? 1.0f : 0.0f; });
            }
            case activation_id::threshold:
            {
                const float t = p[0];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return v > t ? 1.0f : 0.0f; });
            }
            case activation_id::gaussian:
                return map_backward(x, y, gy, gx, n, [](float v, float o) { return -2.0f * v * o; });
            case activation_id::rbf:
            {
                const float g = p[0], c = p[1];
                return map_backward(x, y, gy, gx, n, [=](float v, float o) { return -2.0f * g * (v - c) * o; });
            }
            case activation_id::sine:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return std::cos(v); });
            case activation_id::cosine:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return -std::sin(v); });
            case activation_id::exponential:
                return map_backward(x, y, gy, gx, n, [](float, float o) { return o; });
            case activation_id::symlog:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return 1.0f / (1.0f + std::abs(v)); });
            case activation_id::power:
            {
                const float e = p[0];
                // d/dx sign(x)|x|^e = e |x|^(e-1); at x = 0 this is 0 for e > 1 and taken as 0 otherwise.
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return v == 0.0f ? (e == 1.0f ? 1.0f : 0.0f) : e * std::pow(std::abs(v), e - 1.0f); });
            }
            case activation_id::absolute:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return sign_of(v); });
            case activation_id::square:
                return map_backward(x, y, gy, gx, n, [](float v, float) { return 2.0f * v; });
            case activation_id::signed_sqrt:
                // The derivative is unbounded at 0; 0 is returned there.
                return map_backward(x, y, gy, gx, n, [](float v, float) { return v == 0.0f ? 0.0f : 0.5f / std::sqrt(std::abs(v)); });
            case activation_id::step:
            case activation_id::sign:
                return map_backward(x, y, gy, gx, n, [](float, float) { return 0.0f; });
            case activation_id::snake:
            {
                const float a = p[0];
                return map_backward(x, y, gy, gx, n, [=](float v, float) { return 1.0f + std::sin(2.0f * a * v); });
            }
            case activation_id::polynomial:
                return map_backward(x, y, gy, gx, n, [=](float v, float) {
                    float r = 0.0f;
                    for (std::size_t k = np; k-- > 1;)
                        r = r * v + float(k) * p[k];
                    return r;
                });
            case activation_id::piecewise_linear:
                return map_backward(x, y, gy, gx, n, [=](float v, float) {
                    float m;
                    detail::piecewise(p, np, v, &m);
                    return m;
                });
            default:
                throw std::invalid_argument("Activation is not a scalar activation");
            }
        }

        // Accumulates the gradient of the loss with respect to the activation's parameters:
        // gp[k] += sum_i gy[i] * d f(x[i]) / d p[k] for the first info(id).trainable parameters.
        inline void parameter_backward(unsigned id, const float *x, const float *y, const float *gy, std::size_t n,
                                       const float *p, std::size_t np, double *gp)
        {
            using namespace nn::detail;
            for (std::size_t i = 0; i < n; ++i)
            {
                const double v = x[i], o = y[i], g = gy[i];
                switch (id)
                {
                case activation_id::sigmoid:
                {
                    const double d = o * (1.0 - o);
                    gp[0] += g * d * (v - p[1]);
                    gp[1] += g * d * -p[0];
                    break;
                }
                case activation_id::leaky_relu:
                case activation_id::prelu:
                    gp[0] += v < 0.0 ? g * v : 0.0;
                    break;
                case activation_id::elu:
                    gp[0] += v < 0.0 ? g * std::expm1(v) : 0.0;
                    break;
                case activation_id::swish:
                {
                    const double sig = sigmoid_probability(v * p[0]);
                    gp[0] += g * v * v * sig * (1.0 - sig);
                    break;
                }
                case activation_id::softplus:
                {
                    // f = softplus(b v) / b, df/db = (v sigmoid(b v) - f) / b.
                    gp[0] += g * (v * sigmoid_probability(v * p[0]) - o) / p[0];
                    break;
                }
                case activation_id::clipped_relu:
                    gp[0] += v >= p[0] ? g : 0.0;
                    break;
                case activation_id::celu:
                    // f = a (exp(v/a) - 1) for v < 0; df/da = exp(v/a) - 1 - (v/a) exp(v/a).
                    if (v < 0.0)
                    {
                        const double e = std::exp(v / p[0]);
                        gp[0] += g * (e - 1.0 - (v / p[0]) * e);
                    }
                    break;
                case activation_id::hard_tanh:
                    gp[0] += v <= p[0] ? g : 0.0;
                    gp[1] += v >= p[1] ? g : 0.0;
                    break;
                case activation_id::softshrink:
                    gp[0] += v > p[0] ? -g : v < -p[0] ? g : 0.0;
                    break;
                case activation_id::threshold:
                    // Only the replacement value has a gradient; the threshold location does not.
                    if (np > 1)
                        gp[1] += v > p[0] ? 0.0 : g;
                    break;
                case activation_id::rbf:
                {
                    const double d = v - p[1];
                    gp[0] += g * o * -(d * d);
                    gp[1] += g * o * 2.0 * p[0] * d;
                    break;
                }
                case activation_id::power:
                    gp[0] += v == 0.0 ? 0.0 : g * o * std::log(std::abs(v));
                    break;
                case activation_id::snake:
                {
                    const double a = p[0], s = std::sin(a * v);
                    gp[0] += g * (2.0 * s * std::cos(a * v) * v / a - s * s / (a * a));
                    break;
                }
                case activation_id::polynomial:
                {
                    double power_of_x = 1.0;
                    for (std::size_t k = 0; k < np; ++k, power_of_x *= v)
                        gp[k] += g * power_of_x;
                    break;
                }
                default:
                    return; // No trainable parameters.
                }
            }
        }

        // ---- Layer activations (whole-vector maps) ------------------------------------------

        namespace detail
        {
            inline void sparsemax(const float *x, float *y, std::size_t n)
            {
                NN_THREAD_LOCAL(std::vector<float>, sorted);
                sorted.assign(x, x + n);
                std::sort(sorted.begin(), sorted.end(), std::greater<float>());
                double cumulative = 0.0, tau = 0.0;
                for (std::size_t k = 0; k < n; ++k)
                {
                    cumulative += sorted[k];
                    const double t = (cumulative - 1.0) / double(k + 1);
                    if (sorted[k] > t)
                        tau = t;
                }
                for (std::size_t i = 0; i < n; ++i)
                    y[i] = static_cast<float>(std::max(0.0, double(x[i]) - tau));
            }

            // Exact 1.5-entmax by sorting (Peters, Niculae and Martins, 2019).
            inline void entmax15(const float *x, float *y, std::size_t n)
            {
                NN_THREAD_LOCAL(std::vector<double>, z);
                z.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                    z[i] = 0.5 * x[i];
                const double top = *std::max_element(z.begin(), z.end());
                for (auto &v : z)
                    v -= top;
                NN_THREAD_LOCAL(std::vector<double>, s);
                s = z;
                std::sort(s.begin(), s.end(), std::greater<double>());
                double sum = 0.0, sum_sq = 0.0, tau = 0.0;
                for (std::size_t k = 0; k < n; ++k)
                {
                    sum += s[k];
                    sum_sq += s[k] * s[k];
                    const double kk = double(k + 1), mean = sum / kk, var = sum_sq / kk - mean * mean;
                    const double delta = (1.0 - kk * var) / kk;
                    const double t = mean - std::sqrt(std::max(delta, 0.0));
                    if (t <= s[k])
                        tau = t;
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double d = std::max(z[i] - tau, 0.0);
                    y[i] = static_cast<float>(d * d);
                }
            }
        }

        // y = f(x) for a layer activation over one vector of n values. x may equal y.
        inline void layer_forward(unsigned id, const float *x, float *y, std::size_t n)
        {
            if (n == 0)
                return;
            switch (id)
            {
            case activation_id::softmax:
            case activation_id::log_softmax:
            {
                // Subtract the maximum so every exponent is <= 0 (no overflow).
                const float top = *std::max_element(x, x + n);
                double total = 0.0;
                if (id == activation_id::softmax)
                {
                    for (std::size_t i = 0; i < n; ++i)
                        y[i] = x[i] - top;
                    backend::cpu::exp(y, y, n);
                    for (std::size_t i = 0; i < n; ++i)
                        total += y[i];
                    const float inv = static_cast<float>(1.0 / total);
                    for (std::size_t i = 0; i < n; ++i)
                        y[i] *= inv;
                    return;
                }
                backend::cpu::for_chunks(n, [&](std::size_t i, std::size_t c, float *t) {
                    for (std::size_t k = 0; k < c; ++k)
                        t[k] = x[i + k] - top;
                    backend::cpu::exp(t, t, c);
                    for (std::size_t k = 0; k < c; ++k)
                        total += t[k];
                });
                const double log_total = std::log(total);
                for (std::size_t i = 0; i < n; ++i)
                    y[i] = static_cast<float>((double(x[i]) - top) - log_total);
                return;
            }
            case activation_id::sparsemax:
                return detail::sparsemax(x, y, n);
            case activation_id::entmax15:
                return detail::entmax15(x, y, n);
            default:
                throw std::invalid_argument("Activation is not a layer activation");
            }
        }

        // Vector-Jacobian product: g <- J^T g, given the layer activation's output y.
        inline void layer_backward(unsigned id, const float *y, float *g, std::size_t n)
        {
            switch (id)
            {
            case activation_id::softmax:
            {
                double dot = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    dot += double(g[i]) * y[i];
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<float>(y[i] * (g[i] - dot));
                return;
            }
            case activation_id::log_softmax:
            {
                double sum = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += g[i];
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<float>(g[i] - std::exp(double(y[i])) * sum);
                return;
            }
            case activation_id::sparsemax:
            {
                double sum = 0.0;
                std::size_t support = 0;
                for (std::size_t i = 0; i < n; ++i)
                    if (y[i] > 0.0f)
                        sum += g[i], ++support;
                const double mean = support ? sum / double(support) : 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = y[i] > 0.0f ? static_cast<float>(g[i] - mean) : 0.0f;
                return;
            }
            case activation_id::entmax15:
            {
                double weighted = 0.0, weights = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double w = std::sqrt(double(y[i]));
                    weighted += g[i] * w;
                    weights += w;
                }
                const double q = weights > 0.0 ? weighted / weights : 0.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double w = std::sqrt(double(y[i]));
                    g[i] = static_cast<float>(w * (g[i] - q));
                }
                return;
            }
            default:
                throw std::invalid_argument("Activation is not a layer activation");
            }
        }

        // Applies any activation (scalar or layer) to one value or vector, for convenience.
        inline std::vector<float> apply(unsigned id, std::vector<float> values, const std::vector<float> &params = {})
        {
            const Resolved r = resolve(id, params);
            if (info(id).layer)
                layer_forward(id, values.data(), values.data(), values.size());
            else
                forward(id, values.data(), values.data(), values.size(), r.params.data(), r.params.size());
            return values;
        }

        inline float apply(unsigned id, float value, const std::vector<float> &params = {})
        {
            if (info(id).layer)
                throw std::invalid_argument("A layer activation needs a vector");
            const Resolved r = resolve(id, params);
            forward(id, &value, &value, 1, r.params.data(), r.params.size());
            return value;
        }
    }

    // =====================================================================================
    // Level-1 activation API (function pointers and callbacks)
    // =====================================================================================

    // Scalar activations map one neuron's sum to one output. Layer activations receive all
    // of a layer's outputs and return a vector of the same size. Both take an optional list
    // of parameters.
    using ActivationFunction = float (*)(float, std::vector<float>);
    using ExternalActivationFunction = std::function<float(float, std::vector<float>)>;
    using LayerActivationFunction = std::vector<float> (*)(std::vector<float>, std::vector<float>);
    using ExternalLayerActivationFunction = std::function<std::vector<float>(std::vector<float>, std::vector<float>)>;
    using NativeActivation = std::variant<ActivationFunction, LayerActivationFunction>;
    using ExternalActivation = std::variant<ExternalActivationFunction, ExternalLayerActivationFunction>;
    // Derivatives of custom activations: return or update the gradient with respect to the input.
    using ScalarActivationBackward = std::function<double(float input, float output, double upstream, const std::vector<float> &parameters)>;
    using LayerActivationBackward = std::function<void(const std::vector<float> &input, const std::vector<float> &output, std::vector<double> &upstream, const std::vector<float> &parameters)>;
    using ActivationBackward = std::variant<ScalarActivationBackward, LayerActivationBackward>;

    // A custom activation stored under a name so saved models can be loaded again.
    struct RegisteredActivation
    {
        ExternalActivation forward;
        std::optional<ActivationBackward> backward;
    };

    using ActivationRegistry = std::unordered_map<std::string, RegisteredActivation>;

    inline float linear(float x, std::vector<float> = {}) { return x; }
    inline float ReLu(float x, std::vector<float> = {}) { return std::max(0.0f, x); }

    inline float sigmoid(float x, std::vector<float> args = {1.0f, 0.0f})
    {
        if (args.size() != 2)
            throw std::invalid_argument("Sigmoid requires a slope and a midpoint");
        return activations::apply(activation_id::sigmoid, x, args);
    }

    inline float leaky_relu(float x, std::vector<float> args = {}) { return activations::apply(activation_id::leaky_relu, x, args); }
    inline float tanh_activation(float x, std::vector<float> = {}) { return std::tanh(x); }
    inline float elu(float x, std::vector<float> args = {}) { return activations::apply(activation_id::elu, x, args); }
    inline float gelu(float x, std::vector<float> = {}) { return activations::apply(activation_id::gelu, x); }
    inline float swish(float x, std::vector<float> args = {}) { return activations::apply(activation_id::swish, x, args); }
    inline float softplus(float x, std::vector<float> args = {}) { return activations::apply(activation_id::softplus, x, args); }

    namespace detail
    {
        inline void require_finite(const std::vector<float> &values)
        {
            if (!all_finite(values))
                throw std::invalid_argument("Layer activation requires finite inputs");
        }

        // Function-pointer adapters so every catalog entry has a slot in nn::activate.
        template <unsigned Id>
        float catalog_scalar(float x, std::vector<float> params) { return activations::apply(Id, x, params); }

        template <unsigned Id>
        std::vector<float> catalog_layer(std::vector<float> values, std::vector<float>)
        {
            require_finite(values);
            activations::layer_forward(Id, values.data(), values.data(), values.size());
            return values;
        }
    }

    inline std::vector<float> softmax(std::vector<float> values, std::vector<float> = {})
    {
        return detail::catalog_layer<activation_id::softmax>(std::move(values), {});
    }

    inline std::vector<float> log_softmax(std::vector<float> values, std::vector<float> = {})
    {
        return detail::catalog_layer<activation_id::log_softmax>(std::move(values), {});
    }

    // Function table indexed by activation ID. The first 11 entries are the original
    // functions; later entries call the activation catalog.
    inline constexpr std::array<NativeActivation, activation_id::count> activate{
        linear, ReLu, sigmoid, softmax, leaky_relu, tanh_activation, elu, gelu, swish, softplus, log_softmax,
        detail::catalog_scalar<11>, detail::catalog_scalar<12>, detail::catalog_scalar<13>, detail::catalog_scalar<14>,
        detail::catalog_scalar<15>, detail::catalog_scalar<16>, detail::catalog_scalar<17>, detail::catalog_scalar<18>,
        detail::catalog_scalar<19>, detail::catalog_scalar<20>, detail::catalog_scalar<21>, detail::catalog_scalar<22>,
        detail::catalog_scalar<23>, detail::catalog_scalar<24>, detail::catalog_scalar<25>, detail::catalog_scalar<26>,
        detail::catalog_scalar<27>, detail::catalog_scalar<28>, detail::catalog_layer<29>, detail::catalog_layer<30>,
        detail::catalog_scalar<31>, detail::catalog_scalar<32>, detail::catalog_scalar<33>, detail::catalog_scalar<34>,
        detail::catalog_scalar<35>, detail::catalog_scalar<36>, detail::catalog_scalar<37>, detail::catalog_scalar<38>,
        detail::catalog_scalar<39>, detail::catalog_scalar<40>, detail::catalog_scalar<41>, detail::catalog_scalar<42>,
        detail::catalog_scalar<43>, detail::catalog_scalar<44>, detail::catalog_scalar<45>,
    };

    // =====================================================================================
    // Normalization functions (vector preprocessing)
    // =====================================================================================
    //
    // These rescale a whole vector, for example the network's inputs or outputs
    // (NetworkConfig::inputs_normalization / outputs_normalization). Normalization layers
    // with learned scale and shift (batch, layer, RMS, group, instance) are tensor modules
    // in nn::layers; reparameterizations of weights are in nn::ops (weight_norm, spectral_norm).
    namespace normalization_id
    {
        inline constexpr unsigned int none = 0;
        inline constexpr unsigned int minmax = 1;     // (x - min) / (max - min); a constant vector becomes zeros
        // ---- Appended in version 2 ----
        inline constexpr unsigned int zscore = 2;     // (x - mean) / sqrt(variance + eps)       params: eps (1e-8)
        inline constexpr unsigned int center = 3;     // x - mean
        inline constexpr unsigned int maxabs = 4;     // x / max|x|; a zero vector stays zero
        inline constexpr unsigned int l1 = 5;         // x / (sum|x| + eps)                      params: eps (1e-12)
        inline constexpr unsigned int l2 = 6;         // x / sqrt(sum x^2 + eps^2) (unit vector) params: eps (1e-12)
        inline constexpr unsigned int lp = 7;         // x / (sum|x|^p)^(1/p)                    params: p >= 1 (2), eps
        inline constexpr unsigned int robust = 8;     // (x - median) / IQR (IQR of 0 is treated as 1)
        inline constexpr unsigned int decimal = 9;    // x / 10^j, the smallest j making every |x| < 1
        inline constexpr unsigned int log_scale = 10; // sign(x) log(1 + |x|)
        inline constexpr unsigned int softmax = 11;   // exp(x_i) / sum exp(x_j)
        inline constexpr unsigned int count = 12;
    }

    namespace normalizations
    {
        namespace detail
        {
            inline double mean(const float *x, std::size_t n)
            {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    s += x[i];
                return n ? s / double(n) : 0.0;
            }

            inline double variance(const float *x, std::size_t n, double mean)
            {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    s += (x[i] - mean) * (x[i] - mean);
                return n ? s / double(n) : 0.0;
            }

            // Sorted-copy quantile with linear interpolation.
            inline double quantile(const float *x, std::size_t n, double q)
            {
                NN_THREAD_LOCAL(std::vector<float>, sorted);
                sorted.assign(x, x + n);
                std::sort(sorted.begin(), sorted.end());
                const double pos = q * double(n - 1);
                const std::size_t lo = static_cast<std::size_t>(pos), hi = std::min(lo + 1, n - 1);
                return sorted[lo] + (pos - double(lo)) * (double(sorted[hi]) - sorted[lo]);
            }

            inline double param(const float *p, std::size_t np, std::size_t i, double fallback)
            {
                return i < np ? p[i] : fallback;
            }

            inline double lp_norm(const float *x, std::size_t n, double p)
            {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    s += std::pow(std::abs(double(x[i])), p);
                return std::pow(s, 1.0 / p);
            }

            // Affine normalizations y = (x - shift) * scale with statistics treated as constants.
            struct Affine
            {
                double shift = 0.0, scale = 1.0;
            };

            inline Affine affine(unsigned kind, const float *x, std::size_t n)
            {
                if (kind == normalization_id::robust)
                {
                    const double iqr = quantile(x, n, 0.75) - quantile(x, n, 0.25);
                    return {quantile(x, n, 0.5), iqr > 0.0 ? 1.0 / iqr : 1.0};
                }
                double top = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    top = std::max(top, std::abs(double(x[i])));
                double scale = 1.0;
                if (!std::isfinite(top))
                    return {0.0, 1.0};
                while (top * scale >= 1.0)
                    scale *= 0.1;
                return {0.0, scale};
            }
        }

        // Checks parameters of a normalization; throws std::invalid_argument.
        inline void validate(unsigned kind, const float *p, std::size_t np)
        {
            if (kind >= normalization_id::count)
                throw std::invalid_argument("Unknown normalization index");
            for (std::size_t i = 0; i < np; ++i)
                if (!std::isfinite(p[i]))
                    throw std::invalid_argument("Normalization parameters must be finite");
            if (kind == normalization_id::lp && np > 0 && p[0] < 1.0f)
                throw std::invalid_argument("Lp normalization requires p >= 1");
            if ((kind == normalization_id::zscore || kind == normalization_id::l1 || kind == normalization_id::l2) && np > 0 && p[0] <= 0.0f)
                throw std::invalid_argument("Normalization epsilon must be positive");
        }

        // Normalizes x (n values) in place.
        inline void forward(unsigned kind, float *x, std::size_t n, const float *p = nullptr, std::size_t np = 0)
        {
            using namespace detail;
            if (n == 0)
                return;
            switch (kind)
            {
            case normalization_id::none:
                return;
            case normalization_id::minmax:
            {
                const auto [lo_it, hi_it] = std::minmax_element(x, x + n);
                const double lo = *lo_it, range = double(*hi_it) - lo;
                for (std::size_t i = 0; i < n; ++i)
                    x[i] = range == 0.0 ? 0.0f : static_cast<float>((x[i] - lo) / range);
                return;
            }
            case normalization_id::zscore:
            {
                const double m = mean(x, n), inv = 1.0 / std::sqrt(variance(x, n, m) + param(p, np, 0, 1e-8));
                for (std::size_t i = 0; i < n; ++i)
                    x[i] = static_cast<float>((x[i] - m) * inv);
                return;
            }
            case normalization_id::center:
            {
                const double m = mean(x, n);
                for (std::size_t i = 0; i < n; ++i)
                    x[i] = static_cast<float>(x[i] - m);
                return;
            }
            case normalization_id::maxabs:
            {
                double top = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    top = std::max(top, std::abs(double(x[i])));
                if (top > 0.0)
                    for (std::size_t i = 0; i < n; ++i)
                        x[i] = static_cast<float>(x[i] / top);
                return;
            }
            case normalization_id::l1:
            case normalization_id::l2:
            case normalization_id::lp:
            {
                const double eps = param(p, np, kind == normalization_id::lp ? 1 : 0, 1e-12);
                const double norm = kind == normalization_id::l1 ? lp_norm(x, n, 1.0) + eps
                                    : kind == normalization_id::l2 ? std::sqrt(lp_norm(x, n, 2.0) * lp_norm(x, n, 2.0) + eps * eps)
                                                                   : lp_norm(x, n, param(p, np, 0, 2.0)) + eps;
                for (std::size_t i = 0; i < n; ++i)
                    x[i] = static_cast<float>(x[i] / norm);
                return;
            }
            case normalization_id::robust:
            case normalization_id::decimal:
            {
                const Affine a = affine(kind, x, n);
                for (std::size_t i = 0; i < n; ++i)
                    x[i] = static_cast<float>((x[i] - a.shift) * a.scale);
                return;
            }
            case normalization_id::log_scale:
                return activations::forward(activation_id::symlog, x, x, n, nullptr, 0);
            case normalization_id::softmax:
                return activations::layer_forward(activation_id::softmax, x, x, n);
            default:
                throw std::invalid_argument("Unknown normalization index");
            }
        }

        // Vector-Jacobian product for a normalization: g <- J^T g.
        // `input` is the vector before normalization and `output` the result.
        // Robust and decimal scaling treat their statistics (median, IQR, power of ten) as
        // constants, so their gradient is the constant scale factor.
        inline void backward(unsigned kind, const float *input, const float *output, float *g, std::size_t n,
                             const float *p = nullptr, std::size_t np = 0)
        {
            using namespace detail;
            if (n == 0)
                return;
            switch (kind)
            {
            case normalization_id::none:
                return;
            case normalization_id::minmax:
            {
                // Ties use the same extremes as forward(); a constant vector maps to zeros.
                const auto [lo_it, hi_it] = std::minmax_element(input, input + n);
                const double range = double(*hi_it) - *lo_it;
                if (range == 0.0)
                {
                    std::fill(g, g + n, 0.0f);
                    return;
                }
                double to_min = 0.0, to_max = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double gi = g[i] / range;
                    to_min -= gi * (1.0 - output[i]);
                    to_max -= gi * output[i];
                    g[i] = static_cast<float>(gi);
                }
                g[lo_it - input] += static_cast<float>(to_min);
                g[hi_it - input] += static_cast<float>(to_max);
                return;
            }
            case normalization_id::zscore:
            {
                const double m = mean(input, n), inv = 1.0 / std::sqrt(variance(input, n, m) + param(p, np, 0, 1e-8));
                double sum = 0.0, dot = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += g[i], dot += double(g[i]) * output[i];
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<float>(inv * (g[i] - sum / double(n) - output[i] * dot / double(n)));
                return;
            }
            case normalization_id::center:
            {
                double sum = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += g[i];
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<float>(g[i] - sum / double(n));
                return;
            }
            case normalization_id::maxabs:
            {
                const float *top = std::max_element(input, input + n, [](float a, float b) { return std::abs(a) < std::abs(b); });
                const double t = std::abs(double(*top));
                if (t == 0.0)
                    return;
                double dot = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    dot += double(g[i]) * output[i];
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<float>(g[i] / t);
                g[top - input] -= static_cast<float>(dot / t * nn::detail::sign_of(*top));
                return;
            }
            case normalization_id::l1:
            case normalization_id::l2:
            case normalization_id::lp:
            {
                // y = x / N(x)  =>  dx = (g - (g . y) dN/dx) / N with dN/dx_i = |x_i|^(p-1) sign(x_i) / N^(p-1).
                const double pp = kind == normalization_id::l1 ? 1.0 : kind == normalization_id::l2 ? 2.0 : param(p, np, 0, 2.0);
                const double eps = param(p, np, kind == normalization_id::lp ? 1 : 0, 1e-12);
                const double raw = lp_norm(input, n, pp);
                const double norm = kind == normalization_id::l2 ? std::sqrt(raw * raw + eps * eps) : raw + eps;
                double dot = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    dot += double(g[i]) * output[i];
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double xi = input[i];
                    const double dnorm = kind == normalization_id::l2 ? xi / norm
                                         : raw == 0.0          ? 0.0
                                                               : std::pow(std::abs(xi), pp - 1.0) * nn::detail::sign_of(float(xi)) / std::pow(raw, pp - 1.0);
                    g[i] = static_cast<float>((g[i] - dot * dnorm) / norm);
                }
                return;
            }
            case normalization_id::robust:
            case normalization_id::decimal:
            {
                const Affine a = affine(kind, input, n);
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<float>(g[i] * a.scale);
                return;
            }
            case normalization_id::log_scale:
                return activations::backward(activation_id::symlog, input, output, g, g, n, nullptr, 0);
            case normalization_id::softmax:
                return activations::layer_backward(activation_id::softmax, output, g, n);
            default:
                throw std::invalid_argument("Unknown normalization index");
            }
        }
    }

    // Original normalization API: function pointers over a vector, indexed by normalization ID.
    using NormalizationParam = std::variant<int, double, float, char, bool>;
    using NormalizationFunction = void (*)(std::vector<float> *, std::vector<NormalizationParam>);

    namespace detail
    {
        inline std::vector<float> numeric_parameters(const std::vector<NormalizationParam> &params)
        {
            std::vector<float> out;
            for (const auto &p : params)
                out.push_back(std::visit([](auto v) { return static_cast<float>(v); }, p));
            return out;
        }

        template <unsigned Kind>
        void catalog_normalization(std::vector<float> *values, std::vector<NormalizationParam> params)
        {
            if (values == nullptr)
                return;
            const auto p = numeric_parameters(params);
            normalizations::forward(Kind, values->data(), values->size(), p.data(), p.size());
        }
    }

    inline void no_norm(std::vector<float> *, std::vector<NormalizationParam>) {}
    inline void minmax(std::vector<float> *inputs, std::vector<NormalizationParam> params)
    {
        detail::catalog_normalization<normalization_id::minmax>(inputs, std::move(params));
    }

    inline constexpr std::array<NormalizationFunction, normalization_id::count> normalize = {
        no_norm,
        minmax,
        detail::catalog_normalization<2>,
        detail::catalog_normalization<3>,
        detail::catalog_normalization<4>,
        detail::catalog_normalization<5>,
        detail::catalog_normalization<6>,
        detail::catalog_normalization<7>,
        detail::catalog_normalization<8>,
        detail::catalog_normalization<9>,
        detail::catalog_normalization<10>,
        detail::catalog_normalization<11>,
    };

    // =====================================================================================
    // Special attributes
    // =====================================================================================
    //
    // A special attribute is a small operation attached to a neuron or a layer. Its phase
    // decides when it runs:
    //   before_sum       before aggregation: on the neuron's private copy of its inputs,
    //                    on the neuron's accumulator (which starts as the bias), or, for a
    //                    layer attribute, on the layer's whole input vector;
    //   after_sum        on the neuron's accumulator after aggregation (= before activation);
    //   after_activation on the neuron's output, or on the layer's output vector.
    //
    // The attribute's ID selects the operation and its scope (inputs, accumulator or layer).
    // IDs 0-9 are the original set; new operations are appended.
    using SpecialAttributeParameters = std::vector<std::variant<int, double, float, std::string, char, bool>>;
    using SpecialNeuronAttributeFunction = std::vector<float> (*)(float *, std::vector<float>, const std::vector<float> &, const SpecialAttributeParameters &);
    using SpecialLayerAttributeFunction = void (*)(std::vector<float> *, const SpecialAttributeParameters &);
    using SpecialAttributeFunction = std::variant<SpecialNeuronAttributeFunction, SpecialLayerAttributeFunction>;

    namespace attribute_id
    {
        // Neuron inputs (before_sum only)
        inline constexpr unsigned int ignore_inputs = 0;      // zero the listed inputs                 params: indices...
        // Neuron accumulator
        inline constexpr unsigned int offset_neuron = 1;      // s + offset                             params: offset
        // Layer vector
        inline constexpr unsigned int scale_layer = 2;        // v * factor                             params: factor
        inline constexpr unsigned int scale_neuron = 3;       // s * factor                             params: factor
        inline constexpr unsigned int clamp_neuron = 4;       // clamp(s, lower, upper)                 params: lower, upper
        inline constexpr unsigned int scale_input = 5;        // x[index] * factor                      params: index, factor
        inline constexpr unsigned int offset_layer = 6;       // v + offset                             params: offset
        inline constexpr unsigned int clamp_layer = 7;        // clamp(v, lower, upper)                 params: lower, upper
        inline constexpr unsigned int center_layer = 8;       // v - mean(v)
        inline constexpr unsigned int normalize_layer_l2 = 9; // v / sqrt(|v|^2 + eps^2)                params: [eps = 1e-6]
        // ---- Appended in version 2 ----
        // Neuron inputs (before_sum only; each neuron works on its own copy)
        inline constexpr unsigned int offset_input = 10;      // x[index] + offset                      params: index, offset
        inline constexpr unsigned int clip_inputs = 11;       // clamp every input                      params: lower, upper
        inline constexpr unsigned int permute_inputs = 12;    // x'[i] = x[perm[i]]                     params: one index per input
        inline constexpr unsigned int keep_inputs = 13;       // zero every input not listed            params: indices...
        inline constexpr unsigned int quantize_inputs = 14;   // round(x / step) * step                 params: step > 0
        inline constexpr unsigned int power_inputs = 15;      // sign(x) |x|^p                          params: p > 0
        inline constexpr unsigned int noise_inputs = 16;      // x + N(0, sd^2), training only          params: sd >= 0
        inline constexpr unsigned int dropout_inputs = 17;    // inverted dropout, training only        params: probability in [0, 1)
        inline constexpr unsigned int gate_inputs = 18;       // x[i] * gate[i]                         params: one gate per input
        inline constexpr unsigned int normalize_inputs = 19;  // x / sqrt(|x|^2 + eps^2)                params: [eps = 1e-6]
        inline constexpr unsigned int uniform_noise_inputs = 20; // x + U(-a, a), training only         params: a >= 0
        inline constexpr unsigned int aggregation_parameter = 21; // no operation: supplies p for power_mean / lp_norm,
                                                                  // or the temperature for logsumexp     params: value
        // Neuron accumulator (any phase)
        inline constexpr unsigned int abs_neuron = 22;        // |s|
        inline constexpr unsigned int sign_neuron = 23;       // sign(s); zero gradient
        inline constexpr unsigned int power_neuron = 24;      // sign(s) |s|^p (p = 0.5 is a signed root) params: p > 0
        inline constexpr unsigned int threshold_neuron = 25;  // s > t ? s : value                      params: t, value
        inline constexpr unsigned int gate_neuron = 26;       // s * sigmoid(k (s - t))                 params: k, t
        inline constexpr unsigned int saturate_neuron = 27;   // limit * tanh(s / limit)                params: limit > 0
        inline constexpr unsigned int noise_neuron = 28;      // s + N(0, sd^2), training only          params: sd >= 0
        inline constexpr unsigned int dropout_neuron = 29;    // inverted dropout, training only        params: probability
        inline constexpr unsigned int quantize_neuron = 30;   // round(s / step) * step; zero gradient  params: step > 0
        inline constexpr unsigned int math_neuron = 31;       // any scalar activation                  params: activation ID, its parameters...
        inline constexpr unsigned int conditional_scale_neuron = 32; // s > t ? a s : b s               params: t, a, b
        // Layer vector (before_sum on the inputs, after_activation on the outputs)
        inline constexpr unsigned int math_layer = 33;        // any scalar activation, elementwise     params: activation ID, its parameters...
        inline constexpr unsigned int mask_layer = 34;        // zero the listed positions              params: indices...
        inline constexpr unsigned int dropout_layer = 35;     // inverted dropout, training only        params: probability
        inline constexpr unsigned int noise_layer = 36;       // v + N(0, sd^2), training only          params: sd >= 0
        inline constexpr unsigned int gate_layer = 37;        // v[i] * gate[i]                         params: one gate per value
        inline constexpr unsigned int permute_layer = 38;     // v'[i] = v[perm[i]]                     params: one index per value
        inline constexpr unsigned int standardize_layer = 39; // (v - mean) / sqrt(var + eps)           params: [eps = 1e-5]
        inline constexpr unsigned int normalize_layer_l1 = 40; // v / (sum|v| + eps)                    params: [eps = 1e-6]
        inline constexpr unsigned int sparsify_layer = 41;    // keep the k largest |v|, zero the rest  params: k
        inline constexpr unsigned int residual_layer = 42;    // v + layer input (after_activation, equal widths)
        inline constexpr unsigned int quantize_layer = 43;    // round(v / step) * step; zero gradient  params: step > 0
        inline constexpr unsigned int minmax_layer = 44;      // (v - min) / (max - min)
        inline constexpr unsigned int count = 45;
    }

    enum class AttributePhase
    {
        before_sum,
        after_sum,
        after_activation
    };

    // How a neuron combines its inputs x_i (and weights w_i) into one value before the bias
    // is added. "Terms" are t_i = w_i x_i when the neuron has weights, otherwise t_i = x_i.
    enum class NeuronSum
    {
        inherit,        // use the layer and neuron defaults (weighted if both have weights)
        weighted,       // sum w_i x_i
        unweighted,     // sum x_i (weights are ignored and not trained)
        skip,           // no inputs: the result is the bias alone
        // ---- Appended in version 2 (each works on the terms t_i) ----
        mean,           // sum t_i / n
        weighted_mean,  // sum w_i x_i / max(sum |w_i|, 1e-12) (requires weights)
        product,        // prod t_i
        minimum,        // min t_i (gradient goes to the first minimum)
        maximum,        // max t_i (gradient goes to the first maximum)
        median,         // middle value, or the mean of the two middle values
        geometric_mean, // exp(mean log |t_i|); 0 if any term is 0
        harmonic_mean,  // n / sum (1 / t_i); 0 if any term is 0
        power_mean,     // (mean |t_i|^p)^(1/p), p from an aggregation_parameter attribute (default 2)
        logsumexp,      // T log sum exp(t_i / T), temperature T from aggregation_parameter (default 1)
        lp_norm,        // (sum |t_i|^p)^(1/p), p from aggregation_parameter (default 2)
        attention,      // sum a_i x_i with a = softmax(w_i x_i): the neuron attends over its inputs
    };

    // Original attribute functions, kept for code that calls them directly.
    namespace detail
    {
        inline std::size_t input_index(const SpecialAttributeParameters::value_type &parameter, std::size_t width)
        {
            const auto *index = std::get_if<int>(&parameter);
            if (!index || *index < 0 || static_cast<std::size_t>(*index) >= width)
                throw std::invalid_argument("Attribute input index must be an integer within the input vector");
            return static_cast<std::size_t>(*index);
        }

        inline float attribute_number(const SpecialAttributeParameters::value_type &parameter)
        {
            if (const auto *value = std::get_if<int>(&parameter))
                return static_cast<float>(*value);
            if (const auto *value = std::get_if<float>(&parameter); value && std::isfinite(*value))
                return *value;
            if (const auto *value = std::get_if<double>(&parameter); value && std::abs(*value) <= std::numeric_limits<float>::max())
                return static_cast<float>(*value);
            throw std::invalid_argument("Attribute requires a finite number representable as a float");
        }

        inline std::pair<float, float> clamp_bounds(const SpecialAttributeParameters &args)
        {
            if (args.size() != 2)
                throw std::invalid_argument("Clamp requires lower and upper bounds");
            const float lower = attribute_number(args[0]), upper = attribute_number(args[1]);
            if (lower > upper)
                throw std::invalid_argument("Clamp lower bound must be at most its upper bound");
            return {lower, upper};
        }

        inline std::pair<std::size_t, float> input_scale(const SpecialAttributeParameters &args, std::size_t width)
        {
            if (args.size() != 2)
                throw std::invalid_argument("Input scaling requires an input index and a factor");
            return {input_index(args[0], width), attribute_number(args[1])};
        }

        inline float optional_epsilon(const SpecialAttributeParameters &args, float fallback)
        {
            if (args.empty())
                return fallback;
            if (args.size() != 1)
                throw std::invalid_argument("Normalization accepts at most one epsilon");
            const float value = attribute_number(args.front());
            if (value <= 0.0f)
                throw std::invalid_argument("Normalization requires positive epsilon");
            return value;
        }

        inline float l2_epsilon(const SpecialAttributeParameters &args) { return optional_epsilon(args, 1e-6f); }

        inline double l2_denominator(const std::vector<float> &values, double epsilon)
        {
            double squared_norm = epsilon * epsilon;
            for (double value : values)
                squared_norm += value * value;
            return std::sqrt(squared_norm);
        }
    }

    inline float special_attribute_number(const SpecialAttributeParameters &parameters)
    {
        if (parameters.size() != 1)
            throw std::invalid_argument("Attribute requires one numeric parameter");
        return detail::attribute_number(parameters.front());
    }

    inline std::vector<float> ignore_neuron_inputs(float *, std::vector<float> inputs, const std::vector<float> &, const SpecialAttributeParameters &parameters)
    {
        for (const auto &parameter : parameters)
            inputs[detail::input_index(parameter, inputs.size())] = 0.0f;
        return inputs;
    }

    inline std::vector<float> offset_neuron_sum(float *sum, std::vector<float> inputs, const std::vector<float> &, const SpecialAttributeParameters &parameters)
    {
        *sum += special_attribute_number(parameters);
        return inputs;
    }

    inline void scale_layer_inputs(std::vector<float> *inputs, const SpecialAttributeParameters &parameters)
    {
        const float factor = special_attribute_number(parameters);
        for (float &value : *inputs)
            value *= factor;
    }

    inline std::vector<float> scale_neuron_sum(float *sum, std::vector<float> inputs, const std::vector<float> &, const SpecialAttributeParameters &parameters)
    {
        *sum *= special_attribute_number(parameters);
        return inputs;
    }

    inline std::vector<float> clamp_neuron_sum(float *sum, std::vector<float> inputs, const std::vector<float> &, const SpecialAttributeParameters &parameters)
    {
        const auto [lower, upper] = detail::clamp_bounds(parameters);
        *sum = std::clamp(*sum, lower, upper);
        return inputs;
    }

    inline std::vector<float> scale_neuron_input(float *, std::vector<float> inputs, const std::vector<float> &, const SpecialAttributeParameters &parameters)
    {
        const auto [index, factor] = detail::input_scale(parameters, inputs.size());
        inputs[index] *= factor;
        return inputs;
    }

    inline void offset_layer_values(std::vector<float> *values, const SpecialAttributeParameters &parameters)
    {
        const float offset = special_attribute_number(parameters);
        for (auto &value : *values)
            value += offset;
    }

    inline void clamp_layer_values(std::vector<float> *values, const SpecialAttributeParameters &parameters)
    {
        const auto [lower, upper] = detail::clamp_bounds(parameters);
        for (auto &value : *values)
            value = std::clamp(value, lower, upper);
    }

    inline void center_layer_values(std::vector<float> *values, const SpecialAttributeParameters &parameters)
    {
        if (!parameters.empty())
            throw std::invalid_argument("Mean centering takes no parameters");
        normalizations::forward(normalization_id::center, values->data(), values->size());
    }

    inline void normalize_layer_values_l2(std::vector<float> *values, const SpecialAttributeParameters &parameters)
    {
        const double denominator = detail::l2_denominator(*values, detail::l2_epsilon(parameters));
        for (auto &value : *values)
            value = detail::checked_float_result(value / denominator);
    }

    // Function pointers for the original ten attributes. The network engine does not call
    // these; it uses the compiled operations below. They remain for direct use.
    inline constexpr std::array<SpecialAttributeFunction, 10> transform{
        ignore_neuron_inputs, offset_neuron_sum, scale_layer_inputs, scale_neuron_sum, clamp_neuron_sum,
        scale_neuron_input, offset_layer_values, clamp_layer_values, center_layer_values, normalize_layer_values_l2,
    };

    namespace attributes
    {
        // Where an attribute's operation applies.
        enum class Scope
        {
            inputs,      // a neuron's private copy of its input vector
            accumulator, // a neuron's scalar accumulator or output
            layer        // a layer's whole input or output vector
        };

        // The elementwise or vector operation an attribute performs, shared by every scope.
        enum class Op
        {
            none, mask, keep, scale_at, offset_at, scale, offset, clamp, center, normalize_l2, normalize_l1,
            standardize, minmax, permute, quantize, power, gaussian_noise, uniform_noise, dropout, gate_vector,
            gate_sigmoid, saturate, threshold, absolute, sign, activation, conditional_scale, sparsify, residual
        };

        struct Info
        {
            const char *name;
            Scope scope;
            Op op;
        };

        inline const Info &info(unsigned id)
        {
            using S = Scope;
            static constexpr Info table[attribute_id::count] = {
                {"ignore_inputs", S::inputs, Op::mask},
                {"offset_neuron", S::accumulator, Op::offset},
                {"scale_layer", S::layer, Op::scale},
                {"scale_neuron", S::accumulator, Op::scale},
                {"clamp_neuron", S::accumulator, Op::clamp},
                {"scale_input", S::inputs, Op::scale_at},
                {"offset_layer", S::layer, Op::offset},
                {"clamp_layer", S::layer, Op::clamp},
                {"center_layer", S::layer, Op::center},
                {"normalize_layer_l2", S::layer, Op::normalize_l2},
                {"offset_input", S::inputs, Op::offset_at},
                {"clip_inputs", S::inputs, Op::clamp},
                {"permute_inputs", S::inputs, Op::permute},
                {"keep_inputs", S::inputs, Op::keep},
                {"quantize_inputs", S::inputs, Op::quantize},
                {"power_inputs", S::inputs, Op::power},
                {"noise_inputs", S::inputs, Op::gaussian_noise},
                {"dropout_inputs", S::inputs, Op::dropout},
                {"gate_inputs", S::inputs, Op::gate_vector},
                {"normalize_inputs", S::inputs, Op::normalize_l2},
                {"uniform_noise_inputs", S::inputs, Op::uniform_noise},
                {"aggregation_parameter", S::accumulator, Op::none},
                {"abs_neuron", S::accumulator, Op::absolute},
                {"sign_neuron", S::accumulator, Op::sign},
                {"power_neuron", S::accumulator, Op::power},
                {"threshold_neuron", S::accumulator, Op::threshold},
                {"gate_neuron", S::accumulator, Op::gate_sigmoid},
                {"saturate_neuron", S::accumulator, Op::saturate},
                {"noise_neuron", S::accumulator, Op::gaussian_noise},
                {"dropout_neuron", S::accumulator, Op::dropout},
                {"quantize_neuron", S::accumulator, Op::quantize},
                {"math_neuron", S::accumulator, Op::activation},
                {"conditional_scale_neuron", S::accumulator, Op::conditional_scale},
                {"math_layer", S::layer, Op::activation},
                {"mask_layer", S::layer, Op::mask},
                {"dropout_layer", S::layer, Op::dropout},
                {"noise_layer", S::layer, Op::gaussian_noise},
                {"gate_layer", S::layer, Op::gate_vector},
                {"permute_layer", S::layer, Op::permute},
                {"standardize_layer", S::layer, Op::standardize},
                {"normalize_layer_l1", S::layer, Op::normalize_l1},
                {"sparsify_layer", S::layer, Op::sparsify},
                {"residual_layer", S::layer, Op::residual},
                {"quantize_layer", S::layer, Op::quantize},
                {"minmax_layer", S::layer, Op::minmax},
            };
            if (id >= attribute_id::count)
                throw std::invalid_argument("Unknown built-in attribute");
            return table[id];
        }

        // An attribute after validation: numbers converted once, indices checked once.
        struct Compiled
        {
            Op op = Op::none;
            AttributePhase phase = AttributePhase::before_sum;
            float a = 0, b = 0, c = 0;           // scalar parameters, meaning depends on the op
            std::vector<std::uint32_t> indices; // mask, keep, permute, *_at
            std::vector<float> values;          // gates, or resolved activation parameters
            unsigned activation = 0;            // activation ID for Op::activation
            std::size_t slot = 0;               // offset of this op's saved values (set by the network engine)
            // True when backward() needs the values that entered forward().
            bool saves_input() const
            {
                switch (op)
                {
                case Op::clamp: case Op::normalize_l2: case Op::normalize_l1: case Op::standardize: case Op::minmax:
                case Op::power: case Op::gate_sigmoid: case Op::saturate: case Op::threshold: case Op::absolute:
                case Op::activation: case Op::conditional_scale: case Op::sparsify: case Op::dropout:
                    return true;
                default:
                    return false;
                }
            }
            // True when backward() also needs the values forward() produced.
            bool saves_output() const
            {
                return op == Op::normalize_l1 || op == Op::standardize || op == Op::minmax || op == Op::activation || op == Op::sparsify;
            }
            // Floats saved per application on a vector of n values.
            std::size_t saved_size(std::size_t n) const { return (saves_input() ? n : 0) + (saves_output() ? n : 0); }
            bool stochastic() const { return op == Op::gaussian_noise || op == Op::uniform_noise || op == Op::dropout; }
        };

        // Converts and validates a SpecialAttribute's parameters for a vector of `width` values.
        inline Compiled compile(unsigned id, const SpecialAttributeParameters &args, AttributePhase phase, std::size_t width)
        {
            using namespace nn::detail;
            const Info &meta = info(id);
            Compiled c;
            c.op = meta.op;
            c.phase = phase;
            const auto number = [&](std::size_t i) { return attribute_number(args.at(i)); };
            const auto count = [&](std::size_t n) {
                if (args.size() != n)
                    throw std::invalid_argument(std::string("Attribute ") + meta.name + " requires " + std::to_string(n) + " parameter(s)");
            };
            const auto index_list = [&](bool exact) {
                for (const auto &p : args)
                    c.indices.push_back(static_cast<std::uint32_t>(input_index(p, width)));
                if (exact && c.indices.size() != width)
                    throw std::invalid_argument("Permutation requires one index per value");
                if (exact)
                {
                    std::vector<bool> seen(width, false);
                    for (auto i : c.indices)
                        if (seen[i])
                            throw std::invalid_argument("Permutation indices must be distinct");
                        else
                            seen[i] = true;
                }
            };
            switch (meta.op)
            {
            case Op::none:
                if (args.size() > 1)
                    throw std::invalid_argument("aggregation_parameter takes one value");
                c.a = args.empty() ? 0.0f : number(0);
                break;
            case Op::mask:
            case Op::keep:
                index_list(false);
                break;
            case Op::permute:
                index_list(true);
                break;
            case Op::scale_at:
            {
                const auto [index, factor] = input_scale(args, width);
                c.indices = {static_cast<std::uint32_t>(index)};
                c.a = factor;
                break;
            }
            case Op::offset_at:
                count(2);
                c.indices = {static_cast<std::uint32_t>(input_index(args[0], width))};
                c.a = number(1);
                break;
            case Op::scale:
            case Op::offset:
                c.a = special_attribute_number(args);
                break;
            case Op::clamp:
                std::tie(c.a, c.b) = clamp_bounds(args);
                break;
            case Op::center:
                if (!args.empty())
                    throw std::invalid_argument("Mean centering takes no parameters");
                break;
            case Op::normalize_l2:
                c.a = l2_epsilon(args);
                break;
            case Op::normalize_l1:
                c.a = optional_epsilon(args, 1e-6f);
                break;
            case Op::standardize:
                c.a = optional_epsilon(args, 1e-5f);
                break;
            case Op::minmax:
            case Op::absolute:
            case Op::sign:
            case Op::residual:
                if (!args.empty())
                    throw std::invalid_argument(std::string("Attribute ") + meta.name + " takes no parameters");
                break;
            case Op::quantize:
            case Op::saturate:
                c.a = special_attribute_number(args);
                if (c.a <= 0.0f)
                    throw std::invalid_argument("Quantization step and saturation limit must be positive");
                break;
            case Op::power:
                c.a = special_attribute_number(args);
                if (c.a <= 0.0f)
                    throw std::invalid_argument("Power attributes require a positive exponent");
                break;
            case Op::gaussian_noise:
            case Op::uniform_noise:
                c.a = special_attribute_number(args);
                if (c.a < 0.0f)
                    throw std::invalid_argument("Noise magnitude must be nonnegative");
                break;
            case Op::dropout:
                c.a = special_attribute_number(args);
                if (!(c.a >= 0.0f && c.a < 1.0f))
                    throw std::invalid_argument("Dropout probability must be in [0, 1)");
                break;
            case Op::gate_vector:
                count(width);
                for (std::size_t i = 0; i < width; ++i)
                    c.values.push_back(number(i));
                break;
            case Op::gate_sigmoid:
                count(2);
                c.a = number(0), c.b = number(1);
                break;
            case Op::threshold:
                count(2);
                c.a = number(0), c.b = number(1);
                break;
            case Op::conditional_scale:
                count(3);
                c.a = number(0), c.b = number(1), c.c = number(2);
                break;
            case Op::activation:
            {
                if (args.empty())
                    throw std::invalid_argument("Math attributes require an activation ID");
                const auto *id_value = std::get_if<int>(&args[0]);
                if (!id_value || *id_value < 0 || activations::info(static_cast<unsigned>(*id_value)).layer)
                    throw std::invalid_argument("Math attributes require the ID of a scalar activation");
                c.activation = static_cast<unsigned>(*id_value);
                std::vector<float> params;
                for (std::size_t i = 1; i < args.size(); ++i)
                    params.push_back(number(i));
                c.values = activations::resolve(c.activation, params).params;
                break;
            }
            case Op::sparsify:
            {
                count(1);
                const auto *k = std::get_if<int>(&args[0]);
                if (!k || *k < 0)
                    throw std::invalid_argument("Sparsify requires a nonnegative integer k");
                c.a = static_cast<float>(*k);
                break;
            }
            }
            return c;
        }

        // Random numbers for stochastic attributes. Used only while training.
        struct Random
        {
            std::mt19937 *engine = nullptr; // null: stochastic operations are disabled (inference)
        };

        // Applies a compiled operation to n values in place. For dropout, `mask` (if not null)
        // receives the multiplier applied to each value. `residual` is the layer input, used
        // only by Op::residual.
        inline void forward(const Compiled &c, float *v, std::size_t n, Random random, float *mask = nullptr, const float *residual = nullptr)
        {
            float *saved = mask;
            switch (c.op)
            {
            case Op::none:
                return;
            case Op::mask:
                for (auto i : c.indices)
                    v[i] = 0.0f;
                return;
            case Op::keep:
            {
                NN_THREAD_LOCAL(std::vector<float>, kept);
                kept.assign(v, v + n);
                std::fill(v, v + n, 0.0f);
                for (auto i : c.indices)
                    v[i] = kept[i];
                return;
            }
            case Op::permute:
            {
                NN_THREAD_LOCAL(std::vector<float>, original);
                original.assign(v, v + n);
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = original[c.indices[i]];
                return;
            }
            case Op::scale_at:
                v[c.indices[0]] *= c.a;
                return;
            case Op::offset_at:
                v[c.indices[0]] += c.a;
                return;
            case Op::scale:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] *= c.a;
                return;
            case Op::offset:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] += c.a;
                return;
            case Op::clamp:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = std::min(std::max(v[i], c.a), c.b);
                return;
            case Op::center:
                return normalizations::forward(normalization_id::center, v, n);
            case Op::normalize_l2:
            {
                double squared = double(c.a) * c.a;
                for (std::size_t i = 0; i < n; ++i)
                    squared += double(v[i]) * v[i];
                const double inv = 1.0 / std::sqrt(squared);
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = static_cast<float>(v[i] * inv);
                return;
            }
            case Op::normalize_l1:
                return normalizations::forward(normalization_id::l1, v, n, &c.a, 1);
            case Op::standardize:
                return normalizations::forward(normalization_id::zscore, v, n, &c.a, 1);
            case Op::minmax:
                return normalizations::forward(normalization_id::minmax, v, n);
            case Op::quantize:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = std::round(v[i] / c.a) * c.a;
                return;
            case Op::power:
                return activations::forward(activation_id::power, v, v, n, &c.a, 1);
            case Op::gaussian_noise:
                if (random.engine && c.a > 0.0f)
                {
                    std::normal_distribution<float> noise(0.0f, c.a);
                    for (std::size_t i = 0; i < n; ++i)
                        v[i] += noise(*random.engine);
                }
                return;
            case Op::uniform_noise:
                if (random.engine && c.a > 0.0f)
                {
                    std::uniform_real_distribution<float> noise(-c.a, c.a);
                    for (std::size_t i = 0; i < n; ++i)
                        v[i] += noise(*random.engine);
                }
                return;
            case Op::dropout:
            {
                // Inverted dropout keeps the expected value, so inference needs no rescaling.
                const float keep_scale = 1.0f / (1.0f - c.a);
                std::bernoulli_distribution drop(c.a);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const float m = random.engine ? (drop(*random.engine) ? 0.0f : keep_scale) : 1.0f;
                    v[i] *= m;
                    if (saved)
                        saved[i] = m;
                }
                return;
            }
            case Op::gate_vector:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] *= c.values[i];
                return;
            case Op::gate_sigmoid:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] *= nn::detail::stable_sigmoid(c.a * (v[i] - c.b));
                return;
            case Op::saturate:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = c.a * std::tanh(v[i] / c.a);
                return;
            case Op::threshold:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = v[i] > c.a ? v[i] : c.b;
                return;
            case Op::absolute:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = std::abs(v[i]);
                return;
            case Op::sign:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] = nn::detail::sign_of(v[i]);
                return;
            case Op::activation:
                return activations::forward(c.activation, v, v, n, c.values.data(), c.values.size());
            case Op::conditional_scale:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] *= v[i] > c.a ? c.b : c.c;
                return;
            case Op::sparsify:
            {
                const std::size_t k = static_cast<std::size_t>(c.a);
                if (k >= n)
                    return;
                NN_THREAD_LOCAL(std::vector<float>, magnitudes);
                magnitudes.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                    magnitudes[i] = std::abs(v[i]);
                std::nth_element(magnitudes.begin(), magnitudes.begin() + std::ptrdiff_t(n - k), magnitudes.end());
                const float cutoff = k ? magnitudes[n - k] : std::numeric_limits<float>::infinity();
                std::size_t kept = 0; // Ties at the cutoff are kept in index order until k values remain.
                for (std::size_t i = 0; i < n; ++i)
                    if (std::abs(v[i]) > cutoff)
                        ++kept;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const float m = std::abs(v[i]);
                    if (m > cutoff)
                        continue;
                    if (m == cutoff && kept < k)
                        ++kept;
                    else
                        v[i] = 0.0f;
                }
                return;
            }
            case Op::residual:
                for (std::size_t i = 0; i < n; ++i)
                    v[i] += residual[i];
                return;
            }
        }

        // g <- J^T g for a compiled operation. `saved` holds the values that entered forward()
        // (the multipliers, for dropout) and `output` the values forward() produced. Quantize and sign have zero gradient.
        // Noise is additive, so its gradient is the identity. Residual's extra gradient to
        // the layer input is added by the caller.
        inline void backward(const Compiled &c, float *g, std::size_t n, const float *saved, const float *output)
        {
            switch (c.op)
            {
            case Op::none:
            case Op::offset:
            case Op::offset_at:
            case Op::gaussian_noise:
            case Op::uniform_noise:
            case Op::residual:
                return;
            case Op::mask:
                for (auto i : c.indices)
                    g[i] = 0.0f;
                return;
            case Op::keep:
            {
                NN_THREAD_LOCAL(std::vector<float>, kept);
                kept.assign(g, g + n);
                std::fill(g, g + n, 0.0f);
                for (auto i : c.indices)
                    g[i] = kept[i];
                return;
            }
            case Op::permute:
            {
                NN_THREAD_LOCAL(std::vector<float>, upstream);
                upstream.assign(g, g + n);
                std::fill(g, g + n, 0.0f);
                for (std::size_t i = 0; i < n; ++i)
                    g[c.indices[i]] += upstream[i];
                return;
            }
            case Op::scale_at:
                g[c.indices[0]] *= c.a;
                return;
            case Op::scale:
                for (std::size_t i = 0; i < n; ++i)
                    g[i] *= c.a;
                return;
            case Op::clamp:
                for (std::size_t i = 0; i < n; ++i)
                    if (!(saved[i] > c.a && saved[i] < c.b))
                        g[i] = 0.0f;
                return;
            case Op::center:
                return normalizations::backward(normalization_id::center, nullptr, nullptr, g, n);
            case Op::normalize_l2:
            {
                double squared = double(c.a) * c.a;
                for (std::size_t i = 0; i < n; ++i)
                    squared += double(saved[i]) * saved[i];
                const double norm = std::sqrt(squared);
                double dot = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    dot += double(g[i]) * (saved[i] / norm);
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<float>((g[i] - (saved[i] / norm) * dot) / norm);
                return;
            }
            case Op::normalize_l1:
                return normalizations::backward(normalization_id::l1, saved, output, g, n, &c.a, 1);
            case Op::standardize:
                return normalizations::backward(normalization_id::zscore, saved, output, g, n, &c.a, 1);
            case Op::minmax:
                return normalizations::backward(normalization_id::minmax, saved, output, g, n);
            case Op::quantize:
            case Op::sign:
                std::fill(g, g + n, 0.0f);
                return;
            case Op::power:
                return activations::backward(activation_id::power, saved, output, g, g, n, &c.a, 1);
            case Op::dropout:
                for (std::size_t i = 0; i < n; ++i)
                    g[i] *= saved[i];
                return;
            case Op::gate_vector:
                for (std::size_t i = 0; i < n; ++i)
                    g[i] *= c.values[i];
                return;
            case Op::gate_sigmoid:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const float s = nn::detail::stable_sigmoid(c.a * (saved[i] - c.b));
                    g[i] *= s + saved[i] * c.a * s * (1.0f - s);
                }
                return;
            case Op::saturate:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const float t = std::tanh(saved[i] / c.a);
                    g[i] *= 1.0f - t * t;
                }
                return;
            case Op::threshold:
                for (std::size_t i = 0; i < n; ++i)
                    if (!(saved[i] > c.a))
                        g[i] = 0.0f;
                return;
            case Op::absolute:
                for (std::size_t i = 0; i < n; ++i)
                    g[i] *= nn::detail::sign_of(saved[i]);
                return;
            case Op::activation:
                return activations::backward(c.activation, saved, output, g, g, n, c.values.data(), c.values.size());
            case Op::conditional_scale:
                for (std::size_t i = 0; i < n; ++i)
                    g[i] *= saved[i] > c.a ? c.b : c.c;
                return;
            case Op::sparsify:
                for (std::size_t i = 0; i < n; ++i)
                    if (output[i] == 0.0f && saved[i] != 0.0f)
                        g[i] = 0.0f;
                return;
            }
        }
    }

    // =====================================================================================
    // Aggregation functions (generalized neuron sums)
    // =====================================================================================
    namespace aggregations
    {
        // Combines n terms into one value (see NeuronSum). `p` is the aggregation parameter
        // (power for power_mean and lp_norm, temperature for logsumexp). For `attention`
        // and `weighted_mean`, x and w are the raw inputs and weights; otherwise only the
        // terms t are used. An empty input gives 0 for every mode.
        inline float forward(NeuronSum mode, const float *t, const float *x, const float *w, std::size_t n, float p)
        {
            if (n == 0)
                return 0.0f;
            double r = 0.0;
            switch (mode)
            {
            case NeuronSum::weighted:
            case NeuronSum::unweighted:
                for (std::size_t i = 0; i < n; ++i)
                    r += t[i];
                return static_cast<float>(r);
            case NeuronSum::mean:
                for (std::size_t i = 0; i < n; ++i)
                    r += t[i];
                return static_cast<float>(r / double(n));
            case NeuronSum::weighted_mean:
            {
                double total = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    r += double(w[i]) * x[i], total += std::abs(double(w[i]));
                return static_cast<float>(r / std::max(total, 1e-12));
            }
            case NeuronSum::product:
                r = 1.0;
                for (std::size_t i = 0; i < n; ++i)
                    r *= t[i];
                return static_cast<float>(r);
            case NeuronSum::minimum:
                return *std::min_element(t, t + n);
            case NeuronSum::maximum:
                return *std::max_element(t, t + n);
            case NeuronSum::median:
                return static_cast<float>(normalizations::detail::quantile(t, n, 0.5));
            case NeuronSum::geometric_mean:
                for (std::size_t i = 0; i < n; ++i)
                {
                    if (t[i] == 0.0f)
                        return 0.0f;
                    r += std::log(std::abs(double(t[i])));
                }
                return static_cast<float>(std::exp(r / double(n)));
            case NeuronSum::harmonic_mean:
                for (std::size_t i = 0; i < n; ++i)
                {
                    if (t[i] == 0.0f)
                        return 0.0f;
                    r += 1.0 / t[i];
                }
                return static_cast<float>(double(n) / r);
            case NeuronSum::power_mean:
            case NeuronSum::lp_norm:
            {
                const double e = p == 0.0f ? 2.0 : p;
                for (std::size_t i = 0; i < n; ++i)
                    r += std::pow(std::abs(double(t[i])), e);
                if (mode == NeuronSum::power_mean)
                    r /= double(n);
                return static_cast<float>(std::pow(r, 1.0 / e));
            }
            case NeuronSum::logsumexp:
            {
                const double temp = p == 0.0f ? 1.0 : p;
                const double top = *std::max_element(t, t + n);
                for (std::size_t i = 0; i < n; ++i)
                    r += std::exp((t[i] - top) / temp);
                return static_cast<float>(top + temp * std::log(r));
            }
            case NeuronSum::attention:
            {
                const double top = *std::max_element(t, t + n);
                double z = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double e = std::exp(t[i] - top);
                    z += e, r += e * x[i];
                }
                return static_cast<float>(r / z);
            }
            default:
                return 0.0f;
            }
        }

        // Given the upstream gradient g of the aggregate y, writes d y / d t_i * g to gt
        // and, for weighted_mean and attention, the direct gradients to gx and gw.
        // Other modes leave gx and gw untouched; the caller applies t_i = w_i x_i.
        inline void backward(NeuronSum mode, const float *t, const float *x, const float *w, std::size_t n, float p,
                             float y, float g, float *gt, float *gx, float *gw)
        {
            if (n == 0)
                return;
            switch (mode)
            {
            case NeuronSum::weighted:
            case NeuronSum::unweighted:
                std::fill(gt, gt + n, g);
                return;
            case NeuronSum::mean:
                std::fill(gt, gt + n, g / float(n));
                return;
            case NeuronSum::weighted_mean:
            {
                double total = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    total += std::abs(double(w[i]));
                std::fill(gt, gt + n, 0.0f);
                if (total < 1e-12)
                {
                    for (std::size_t i = 0; i < n; ++i)
                        gx[i] += static_cast<float>(g * w[i] / 1e-12), gw[i] += static_cast<float>(g * x[i] / 1e-12);
                    return;
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    gx[i] += static_cast<float>(g * w[i] / total);
                    gw[i] += static_cast<float>(g * (x[i] - y * nn::detail::sign_of(w[i])) / total);
                }
                return;
            }
            case NeuronSum::product:
            {
                // Prefix and suffix products give prod_{j != i} t_j without dividing by zero.
                double prefix = 1.0;
                for (std::size_t i = 0; i < n; ++i)
                    gt[i] = static_cast<float>(prefix), prefix *= t[i];
                double suffix = 1.0;
                for (std::size_t i = n; i-- > 0;)
                    gt[i] = static_cast<float>(gt[i] * suffix * g), suffix *= t[i];
                return;
            }
            case NeuronSum::minimum:
            case NeuronSum::maximum:
            {
                std::fill(gt, gt + n, 0.0f);
                const float *pick = mode == NeuronSum::minimum ? std::min_element(t, t + n) : std::max_element(t, t + n);
                gt[pick - t] = g;
                return;
            }
            case NeuronSum::median:
            {
                NN_THREAD_LOCAL(std::vector<std::size_t>, order);
                order.resize(n);
                std::iota(order.begin(), order.end(), std::size_t{0});
                std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return t[a] < t[b]; });
                std::fill(gt, gt + n, 0.0f);
                if (n % 2)
                    gt[order[n / 2]] = g;
                else
                    gt[order[n / 2 - 1]] += 0.5f * g, gt[order[n / 2]] += 0.5f * g;
                return;
            }
            case NeuronSum::geometric_mean:
                for (std::size_t i = 0; i < n; ++i)
                    gt[i] = y == 0.0f ? 0.0f : g * y / (float(n) * t[i]);
                return;
            case NeuronSum::harmonic_mean:
                for (std::size_t i = 0; i < n; ++i)
                    gt[i] = y == 0.0f ? 0.0f : g * y * y / (float(n) * t[i] * t[i]);
                return;
            case NeuronSum::power_mean:
            case NeuronSum::lp_norm:
            {
                const double e = p == 0.0f ? 2.0 : p;
                const double scale = mode == NeuronSum::power_mean ? 1.0 / double(n) : 1.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double a = std::abs(double(t[i]));
                    gt[i] = y == 0.0f || a == 0.0 ? 0.0f
                                                  : static_cast<float>(g * scale * std::pow(a, e - 1.0) * nn::detail::sign_of(t[i]) / std::pow(double(y), e - 1.0));
                }
                return;
            }
            case NeuronSum::logsumexp:
            {
                const double temp = p == 0.0f ? 1.0 : p;
                for (std::size_t i = 0; i < n; ++i)
                    gt[i] = static_cast<float>(g * std::exp((t[i] - y) / temp));
                return;
            }
            case NeuronSum::attention:
            {
                // y = sum a_i x_i, a = softmax(t), t_i = w_i x_i.
                const double top = *std::max_element(t, t + n);
                double z = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    z += std::exp(t[i] - top);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double a = std::exp(t[i] - top) / z;
                    gt[i] = static_cast<float>(g * a * (x[i] - y));
                    gx[i] += static_cast<float>(g * a);
                }
                return;
            }
            default:
                std::fill(gt, gt + n, 0.0f);
                return;
            }
        }
    }

    // =====================================================================================
    // Initializers
    // =====================================================================================
    //
    // An initializer fills a rows x cols weight matrix (rows = fan-out, cols = fan-in).
    // The same functions initialize Level-1 networks (through InitializationOptions) and
    // tensor modules.
    namespace initializers
    {
        // Fills `w` (rows * cols values, row-major) using `rng`.
        using Matrix = std::function<void(std::mt19937 &rng, float *w, std::size_t rows, std::size_t cols)>;

        inline Matrix uniform(float lower, float upper)
        {
            if (!(lower <= upper) || !std::isfinite(lower) || !std::isfinite(upper))
                throw std::invalid_argument("Uniform initializer requires finite lower <= upper");
            return [=](std::mt19937 &rng, float *w, std::size_t rows, std::size_t cols) {
                std::uniform_real_distribution<double> d(lower, upper);
                for (std::size_t i = 0; i < rows * cols; ++i)
                    w[i] = static_cast<float>(d(rng));
            };
        }

        inline Matrix normal(float mean, float stddev)
        {
            return [=](std::mt19937 &rng, float *w, std::size_t rows, std::size_t cols) {
                std::normal_distribution<float> d(mean, stddev);
                for (std::size_t i = 0; i < rows * cols; ++i)
                    w[i] = d(rng);
            };
        }

        // Normal distribution resampled until within `cut` standard deviations of the mean.
        inline Matrix truncated_normal(float mean, float stddev, float cut = 2.0f)
        {
            return [=](std::mt19937 &rng, float *w, std::size_t rows, std::size_t cols) {
                std::normal_distribution<float> d(0.0f, 1.0f);
                for (std::size_t i = 0; i < rows * cols; ++i)
                {
                    float z;
                    do
                        z = d(rng);
                    while (std::abs(z) > cut);
                    w[i] = mean + stddev * z;
                }
            };
        }

        inline Matrix constant(float value)
        {
            return [=](std::mt19937 &, float *w, std::size_t rows, std::size_t cols) { std::fill(w, w + rows * cols, value); };
        }

        inline Matrix zeros() { return constant(0.0f); }

        namespace detail
        {
            // Scale-by-fan rules: limit = gain * sqrt(scale / fan).
            inline Matrix fan_scaled(bool use_normal, double scale, int fan_mode)
            {
                return [=](std::mt19937 &rng, float *w, std::size_t rows, std::size_t cols) {
                    const double fan_in = double(std::max<std::size_t>(cols, 1)), fan_out = double(std::max<std::size_t>(rows, 1));
                    const double fan = fan_mode == 0 ? fan_in : fan_mode == 1 ? fan_out : 0.5 * (fan_in + fan_out);
                    const double stddev = std::sqrt(scale / fan);
                    if (use_normal)
                        normal(0.0f, static_cast<float>(stddev))(rng, w, rows, cols);
                    else
                    {
                        const float limit = static_cast<float>(stddev * std::sqrt(3.0));
                        uniform(-limit, limit)(rng, w, rows, cols);
                    }
                };
            }
        }

        // Glorot and Bengio (2010): variance 2 / (fan_in + fan_out).
        inline Matrix xavier_uniform() { return detail::fan_scaled(false, 1.0, 2); }
        inline Matrix xavier_normal() { return detail::fan_scaled(true, 1.0, 2); }
        // He et al. (2015), for ReLU networks: variance 2 / fan_in.
        inline Matrix he_uniform() { return detail::fan_scaled(false, 2.0, 0); }
        inline Matrix he_normal() { return detail::fan_scaled(true, 2.0, 0); }
        // LeCun: variance 1 / fan_in (recommended with SELU).
        inline Matrix lecun_uniform() { return detail::fan_scaled(false, 1.0, 0); }
        inline Matrix lecun_normal() { return detail::fan_scaled(true, 1.0, 0); }

        // Rows (or columns, whichever are fewer) form an orthonormal set, times `gain`.
        // Built with modified Gram-Schmidt on a Gaussian matrix.
        inline Matrix orthogonal(float gain = 1.0f)
        {
            return [=](std::mt19937 &rng, float *w, std::size_t rows, std::size_t cols) {
                const bool by_rows = rows <= cols;
                const std::size_t count = by_rows ? rows : cols, length = by_rows ? cols : rows;
                std::vector<double> q(count * length);
                std::normal_distribution<double> d(0.0, 1.0);
                for (auto &v : q)
                    v = d(rng);
                for (std::size_t i = 0; i < count; ++i)
                {
                    double *qi = q.data() + i * length;
                    for (std::size_t j = 0; j < i; ++j)
                    {
                        const double *qj = q.data() + j * length;
                        double proj = 0.0;
                        for (std::size_t k = 0; k < length; ++k)
                            proj += qi[k] * qj[k];
                        for (std::size_t k = 0; k < length; ++k)
                            qi[k] -= proj * qj[k];
                    }
                    double norm = 0.0;
                    for (std::size_t k = 0; k < length; ++k)
                        norm += qi[k] * qi[k];
                    norm = std::sqrt(norm);
                    for (std::size_t k = 0; k < length; ++k)
                        qi[k] /= norm;
                }
                for (std::size_t r = 0; r < rows; ++r)
                    for (std::size_t c = 0; c < cols; ++c)
                        w[r * cols + c] = static_cast<float>(gain * (by_rows ? q[r * cols + c] : q[c * rows + r]));
            };
        }

        // Each weight is nonzero with probability `density`, drawn from N(0, stddev^2).
        inline Matrix sparse(float density, float stddev = 0.01f)
        {
            if (!(density >= 0.0f && density <= 1.0f))
                throw std::invalid_argument("Sparse initializer density must be in [0, 1]");
            return [=](std::mt19937 &rng, float *w, std::size_t rows, std::size_t cols) {
                std::bernoulli_distribution keep(density);
                std::normal_distribution<float> d(0.0f, stddev);
                for (std::size_t i = 0; i < rows * cols; ++i)
                    w[i] = keep(rng) ? d(rng) : 0.0f;
            };
        }
    }

    // =====================================================================================
    // Losses
    // =====================================================================================
    //
    // Each loss is one function over a prediction vector y and a target vector t of n
    // values. It returns the loss and, if `grad` is not null, writes d loss / d y.
    //
    // Reductions: elementwise losses (mse, mae, huber, smooth_l1, bce, bce_logits, hinge,
    // focal) average over the n values. Distribution losses (cross-entropy, nll, kl_div)
    // sum over the n classes of one sample. Batches average over samples.
    namespace losses
    {
        enum class Kind
        {
            mse,                  // mean (y - t)^2
            mae,                  // mean |y - t|
            huber,                // quadratic within `param` (delta, default 1), linear outside
            smooth_l1,            // 0.5 d^2 / beta within beta (`param`, default 1), |d| - beta/2 outside
            bce,                  // binary cross-entropy on probabilities y in (0, 1)
            bce_logits,           // binary cross-entropy on logits (stable)
            cross_entropy,        // -sum t log y, for probabilities y and a target distribution t
            cross_entropy_logits, // softmax cross-entropy on logits; `param` = label smoothing in [0, 1)
            nll,                  // negative log-likelihood: -sum t y for log-probabilities y
            kl_div,               // sum t (log t - y) for log-probabilities y and probabilities t
            hinge,                // mean max(0, 1 - t y) for targets t in {-1, +1}
            focal,                // binary focal loss on logits; `param` = gamma (default 2)
            cosine                // 1 - cos(y, t)
        };

        inline double compute(Kind kind, const float *y, const float *t, std::size_t n, float *grad, float param = 0.0f)
        {
            if (n == 0)
                throw std::invalid_argument("Loss requires a nonempty prediction");
            constexpr double eps = 1e-7;
            const double inv_n = 1.0 / double(n);
            double loss = 0.0;
            const auto set = [&](std::size_t i, double g) {
                if (grad)
                    grad[i] = static_cast<float>(g);
            };
            switch (kind)
            {
            case Kind::mse:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double d = double(y[i]) - t[i];
                    loss += d * d * inv_n;
                    set(i, 2.0 * d * inv_n);
                }
                return loss;
            case Kind::mae:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double d = double(y[i]) - t[i];
                    loss += std::abs(d) * inv_n;
                    set(i, nn::detail::sign_of(float(d)) * inv_n);
                }
                return loss;
            case Kind::huber:
            case Kind::smooth_l1:
            {
                const double k = param > 0.0f ? param : 1.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double d = double(y[i]) - t[i], a = std::abs(d);
                    const bool quadratic = a <= k;
                    if (kind == Kind::huber)
                    {
                        loss += (quadratic ? 0.5 * d * d : k * (a - 0.5 * k)) * inv_n;
                        set(i, (quadratic ? d : k * nn::detail::sign_of(float(d))) * inv_n);
                    }
                    else
                    {
                        loss += (quadratic ? 0.5 * d * d / k : a - 0.5 * k) * inv_n;
                        set(i, (quadratic ? d / k : nn::detail::sign_of(float(d))) * inv_n);
                    }
                }
                return loss;
            }
            case Kind::bce:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double p = std::clamp(double(y[i]), eps, 1.0 - eps);
                    loss -= (t[i] * std::log(p) + (1.0 - t[i]) * std::log(1.0 - p)) * inv_n;
                    set(i, (p - t[i]) / (p * (1.0 - p)) * inv_n);
                }
                return loss;
            case Kind::bce_logits:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double z = y[i];
                    loss += (std::max(z, 0.0) - z * t[i] + std::log1p(std::exp(-std::abs(z)))) * inv_n;
                    set(i, (nn::detail::sigmoid_probability(z) - t[i]) * inv_n);
                }
                return loss;
            case Kind::cross_entropy:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double p = std::max(double(y[i]), eps);
                    loss -= t[i] * std::log(p);
                    set(i, -t[i] / p);
                }
                return loss;
            case Kind::cross_entropy_logits:
            {
                const double smooth = param;
                const double top = *std::max_element(y, y + n);
                double z = 0.0, total_t = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    z += std::exp(y[i] - top), total_t += t[i];
                const double log_z = top + std::log(z);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double target = (1.0 - smooth) * t[i] + smooth * total_t * inv_n;
                    loss += target * (log_z - y[i]);
                    set(i, std::exp(y[i] - log_z) * total_t - target);
                }
                return loss;
            }
            case Kind::nll:
                for (std::size_t i = 0; i < n; ++i)
                {
                    loss -= double(t[i]) * y[i];
                    set(i, -t[i]);
                }
                return loss;
            case Kind::kl_div:
                for (std::size_t i = 0; i < n; ++i)
                {
                    if (t[i] > 0.0f)
                        loss += t[i] * (std::log(double(t[i])) - y[i]);
                    set(i, -t[i]);
                }
                return loss;
            case Kind::hinge:
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double margin = 1.0 - double(t[i]) * y[i];
                    loss += std::max(margin, 0.0) * inv_n;
                    set(i, margin > 0.0 ? -t[i] * inv_n : 0.0);
                }
                return loss;
            case Kind::focal:
            {
                const double gamma = param > 0.0f ? param : 2.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double p = nn::detail::sigmoid_probability(y[i]);
                    const double pt = std::clamp(t[i] * p + (1.0 - t[i]) * (1.0 - p), eps, 1.0);
                    const double w = std::pow(1.0 - pt, gamma), log_pt = std::log(pt);
                    loss -= w * log_pt * inv_n;
                    // dL/dpt = gamma (1-pt)^(gamma-1) log pt - (1-pt)^gamma / pt;  dpt/dz = (2t - 1) p (1 - p)
                    const double dpt = gamma * std::pow(1.0 - pt, gamma - 1.0) * log_pt - w / pt;
                    set(i, dpt * (2.0 * t[i] - 1.0) * p * (1.0 - p) * inv_n);
                }
                return loss;
            }
            case Kind::cosine:
            {
                double dot = 0.0, yy = 0.0, tt = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    dot += double(y[i]) * t[i], yy += double(y[i]) * y[i], tt += double(t[i]) * t[i];
                const double ny = std::sqrt(std::max(yy, 1e-24)), nt = std::sqrt(std::max(tt, 1e-24)), cos = dot / (ny * nt);
                for (std::size_t i = 0; i < n; ++i)
                    set(i, -(t[i] / (ny * nt) - cos * y[i] / (ny * ny)));
                return 1.0 - cos;
            }
            }
            throw std::invalid_argument("Unknown loss");
        }
    }

    // ---- Level-1 loss interface ----------------------------------------------------------
    struct LossResult
    {
        double loss;
        std::vector<double> output_gradient;
    };

    using LossFunction = std::function<LossResult(const std::vector<float> &, const std::vector<float> &)>;

    namespace losses
    {
        // A built-in loss wrapped as a LossFunction. The network engine recognizes this
        // type and calls the span kernel directly, without per-sample vectors.
        struct Builtin
        {
            Kind kind = Kind::mse;
            float param = 0.0f;
            LossResult operator()(const std::vector<float> &prediction, const std::vector<float> &target) const
            {
                if (prediction.empty() || prediction.size() != target.size())
                    throw std::invalid_argument("Loss requires nonempty predictions and matching targets");
                std::vector<float> g(prediction.size());
                LossResult r{compute(kind, prediction.data(), target.data(), prediction.size(), g.data(), param), {}};
                r.output_gradient.assign(g.begin(), g.end());
                return r;
            }
        };

        inline LossFunction make(Kind kind, float param = 0.0f) { return Builtin{kind, param}; }
    }

    inline LossResult mean_squared_error(const std::vector<float> &prediction, const std::vector<float> &target)
    {
        if (prediction.empty() || prediction.size() != target.size())
            throw std::invalid_argument("MSE requires nonempty predictions and matching targets");
        LossResult result{0.0, std::vector<double>(prediction.size())};
        const double count = static_cast<double>(prediction.size());
        for (std::size_t i = 0; i < prediction.size(); ++i)
        {
            const double error = static_cast<double>(prediction[i]) - target[i];
            result.loss += error * error / count;
            result.output_gradient[i] = 2.0 * error / count;
        }
        return result;
    }

    // =====================================================================================
    // Optimizers
    // =====================================================================================
    //
    // Update rules work on raw arrays so Level-1 networks (flat parameter vectors) and
    // tensor modules share them. Each optimizer keeps its own state (moments, step count)
    // per parameter array.
    namespace optimizers
    {
        enum class Kind
        {
            sgd,      // with optional momentum and Nesterov momentum
            adagrad,
            rmsprop,  // with optional momentum
            adadelta, // learning rate scales the Adadelta step (1.0 gives the original method)
            adam,     // with optional AMSGrad
            adamw,    // Adam with decoupled weight decay
            lion      // sign-based update (Chen et al., 2023)
        };

        struct Settings
        {
            Kind kind = Kind::sgd;
            double momentum = 0.0;     // sgd, rmsprop
            bool nesterov = false;     // sgd
            double beta1 = 0.9;        // adam, adamw, lion
            double beta2 = 0.999;      // adam, adamw; lion uses 0.99 when left at 0.999
            double rho = 0.9;          // adadelta; rmsprop smoothing (alpha) uses 0.99 when left at 0.9
            double epsilon = 1e-8;
            double weight_decay = 0.0; // L2 added to the gradient, except adamw and lion (decoupled)
            bool amsgrad = false;      // adam, adamw
        };

        // Moments for one parameter array.
        struct State
        {
            std::vector<float> m, v, extra;
            std::uint64_t step = 0;
        };

        // Applies one update to n parameters w with gradient g and learning rate lr.
        template <typename Grad>
        void update(const Settings &s, State &state, float *w, const Grad *g, std::size_t n, double lr)
        {
            const auto ensure = [n](std::vector<float> &buffer) {
                if (buffer.size() != n)
                    buffer.assign(n, 0.0f);
            };
            ++state.step;
            const double wd = s.weight_decay;
            const bool decoupled = s.kind == Kind::adamw || s.kind == Kind::lion;
            switch (s.kind)
            {
            case Kind::sgd:
            {
                if (s.momentum != 0.0)
                    ensure(state.m);
                for (std::size_t i = 0; i < n; ++i)
                {
                    double grad = double(g[i]) + wd * w[i];
                    if (s.momentum != 0.0)
                    {
                        const double buf = s.momentum * state.m[i] + grad;
                        state.m[i] = static_cast<float>(buf);
                        grad = s.nesterov ? grad + s.momentum * buf : buf;
                    }
                    w[i] = static_cast<float>(w[i] - lr * grad);
                }
                return;
            }
            case Kind::adagrad:
                ensure(state.v);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double grad = double(g[i]) + wd * w[i];
                    state.v[i] = static_cast<float>(state.v[i] + grad * grad);
                    w[i] = static_cast<float>(w[i] - lr * grad / (std::sqrt(double(state.v[i])) + s.epsilon));
                }
                return;
            case Kind::rmsprop:
            {
                ensure(state.v);
                if (s.momentum != 0.0)
                    ensure(state.m);
                const double alpha = s.rho == 0.9 ? 0.99 : s.rho;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double grad = double(g[i]) + wd * w[i];
                    state.v[i] = static_cast<float>(alpha * state.v[i] + (1.0 - alpha) * grad * grad);
                    double step = grad / (std::sqrt(double(state.v[i])) + s.epsilon);
                    if (s.momentum != 0.0)
                        state.m[i] = static_cast<float>(s.momentum * state.m[i] + step), step = state.m[i];
                    w[i] = static_cast<float>(w[i] - lr * step);
                }
                return;
            }
            case Kind::adadelta:
                ensure(state.v), ensure(state.m);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double grad = double(g[i]) + wd * w[i];
                    state.v[i] = static_cast<float>(s.rho * state.v[i] + (1.0 - s.rho) * grad * grad);
                    const double delta = std::sqrt(double(state.m[i]) + s.epsilon) / std::sqrt(double(state.v[i]) + s.epsilon) * grad;
                    state.m[i] = static_cast<float>(s.rho * state.m[i] + (1.0 - s.rho) * delta * delta);
                    w[i] = static_cast<float>(w[i] - lr * delta);
                }
                return;
            case Kind::adam:
            case Kind::adamw:
            {
                ensure(state.m), ensure(state.v);
                if (s.amsgrad)
                    ensure(state.extra);
                const double t = double(state.step);
                const double c1 = 1.0 - std::pow(s.beta1, t), c2 = 1.0 - std::pow(s.beta2, t);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double grad = double(g[i]) + (decoupled ? 0.0 : wd * w[i]);
                    state.m[i] = static_cast<float>(s.beta1 * state.m[i] + (1.0 - s.beta1) * grad);
                    state.v[i] = static_cast<float>(s.beta2 * state.v[i] + (1.0 - s.beta2) * grad * grad);
                    double v = state.v[i];
                    if (s.amsgrad)
                        state.extra[i] = std::max(state.extra[i], state.v[i]), v = state.extra[i];
                    double value = w[i];
                    if (decoupled)
                        value -= lr * wd * value;
                    value -= lr * (state.m[i] / c1) / (std::sqrt(v / c2) + s.epsilon);
                    w[i] = static_cast<float>(value);
                }
                return;
            }
            case Kind::lion:
            {
                ensure(state.m);
                const double b2 = s.beta2 == 0.999 ? 0.99 : s.beta2;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double grad = g[i];
                    const double c = s.beta1 * state.m[i] + (1.0 - s.beta1) * grad;
                    const double value = w[i] - lr * (nn::detail::sign_of(float(c)) + wd * w[i]);
                    state.m[i] = static_cast<float>(b2 * state.m[i] + (1.0 - b2) * grad);
                    w[i] = static_cast<float>(value);
                }
                return;
            }
            }
        }

        // ---- Learning-rate schedules: step number (from 0) -> learning-rate multiplier ----
        using Schedule = std::function<double(std::size_t step)>;

        inline Schedule constant_schedule() { return [](std::size_t) { return 1.0; }; }
        inline Schedule step_decay(std::size_t step_size, double gamma)
        {
            return [=](std::size_t step) { return std::pow(gamma, double(step / std::max<std::size_t>(step_size, 1))); };
        }
        inline Schedule exponential_decay(double gamma)
        {
            return [=](std::size_t step) { return std::pow(gamma, double(step)); };
        }
        // Linear warm-up for `warmup` steps, then cosine decay to `floor` at `total` steps.
        inline Schedule warmup_cosine(std::size_t warmup, std::size_t total, double floor = 0.0)
        {
            return [=](std::size_t step) {
                if (step < warmup)
                    return double(step + 1) / double(warmup);
                const double progress = std::min(1.0, double(step - warmup) / double(std::max<std::size_t>(total - warmup, 1)));
                return floor + (1.0 - floor) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
            };
        }
        inline Schedule cosine_decay(std::size_t total, double floor = 0.0) { return warmup_cosine(0, total, floor); }
    }

    // ---- Gradient clipping and parameter constraints ------------------------------------
    namespace regularization
    {
        // Scales the gradient so its L2 norm is at most max_norm. Returns the norm before clipping.
        template <typename T>
        double clip_norm(T *g, std::size_t n, double max_norm)
        {
            double squared = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                squared += double(g[i]) * g[i];
            const double norm = std::sqrt(squared);
            if (norm > max_norm && norm > 0.0)
                for (std::size_t i = 0; i < n; ++i)
                    g[i] = static_cast<T>(g[i] * (max_norm / norm));
            return norm;
        }

        template <typename T>
        void clip_value(T *g, std::size_t n, double limit)
        {
            for (std::size_t i = 0; i < n; ++i)
                g[i] = static_cast<T>(std::clamp(double(g[i]), -limit, limit));
        }

        // Adds the gradient of l1 * sum|w| + 0.5 * l2 * sum w^2 and returns the penalty.
        template <typename T>
        double add_penalty(const float *w, T *g, std::size_t n, double l1, double l2, const std::uint8_t *mask = nullptr)
        {
            double penalty = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                if (mask && !mask[i])
                    continue;
                penalty += l1 * std::abs(w[i]) + 0.5 * l2 * double(w[i]) * w[i];
                g[i] = static_cast<T>(g[i] + l1 * nn::detail::sign_of(w[i]) + l2 * w[i]);
            }
            return penalty;
        }
    }

    // Persistent constraints, applied to parameters after an update. Unlike attributes
    // (which transform values temporarily during computation), these change stored values.
    namespace constraints
    {
        inline void clip(Span<float> w, float lower, float upper)
        {
            for (auto &v : w)
                v = std::clamp(v, lower, upper);
        }

        inline void nonnegative(Span<float> w) { clip(w, 0.0f, std::numeric_limits<float>::max()); }

        // Zeroes every parameter whose mask entry is 0 (fixed sparse connectivity).
        inline void mask(Span<float> w, const std::vector<std::uint8_t> &keep)
        {
            if (keep.size() != w.size())
                throw std::invalid_argument("Mask size must match the parameter count");
            for (std::size_t i = 0; i < w.size(); ++i)
                if (!keep[i])
                    w[i] = 0.0f;
        }

        // Rescales so the L2 norm is at most max_norm.
        inline void max_norm(Span<float> w, float limit) { regularization::clip_norm(w.data(), w.size(), limit); }

        // Rescales to unit L2 norm (no change for a zero vector).
        inline void unit_norm(Span<float> w)
        {
            double squared = 0.0;
            for (float v : w)
                squared += double(v) * v;
            if (squared > 0.0)
                for (auto &v : w)
                    v = static_cast<float>(v / std::sqrt(squared));
        }

        // Keeps the `keep` largest magnitudes and zeroes the rest.
        inline void top_k(Span<float> w, std::size_t keep)
        {
            if (keep >= w.size())
                return;
            std::vector<float> magnitudes(w.size());
            for (std::size_t i = 0; i < w.size(); ++i)
                magnitudes[i] = std::abs(w[i]);
            std::nth_element(magnitudes.begin(), magnitudes.begin() + std::ptrdiff_t(w.size() - keep), magnitudes.end());
            const float cutoff = keep ? magnitudes[w.size() - keep] : std::numeric_limits<float>::infinity();
            std::size_t kept = 0;
            for (auto &v : w)
                if (std::abs(v) > cutoff)
                    ++kept;
            for (auto &v : w)
            {
                if (std::abs(v) > cutoff)
                    continue;
                if (std::abs(v) == cutoff && kept < keep)
                    ++kept;
                else
                    v = 0.0f;
            }
        }
    }

    // Level-1 optimizer interface: updates a parameter vector in place.
    using Optimizer = std::function<void(std::vector<float> &, const std::vector<double> &, double)>;

    inline void stochastic_gradient_descent(std::vector<float> &parameters, const std::vector<double> &gradient, double learning_rate)
    {
        if (parameters.size() != gradient.size() || !std::isfinite(learning_rate) || learning_rate <= 0.0)
            throw std::invalid_argument("SGD requires matching parameters and gradients and a positive finite learning rate");
        // Check every new value first so a rejected update leaves the parameters unchanged.
        for (std::size_t i = 0; i < parameters.size(); ++i)
        {
            const double value = parameters[i] - learning_rate * gradient[i];
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                throw std::overflow_error("SGD update exceeds the finite float range");
        }
        for (std::size_t i = 0; i < parameters.size(); ++i)
            parameters[i] = static_cast<float>(parameters[i] - learning_rate * gradient[i]);
    }

    namespace optimizers
    {
        // A stateful optimizer usable as TrainingOptions::optimizer. Copies of the returned
        // function share one state, so use one per network.
        struct Stateful
        {
            Settings settings;
            std::shared_ptr<State> state;

            void operator()(std::vector<float> &w, const std::vector<double> &g, double lr) const
            {
                if (w.size() != g.size() || !std::isfinite(lr) || lr <= 0.0)
                    throw std::invalid_argument("Optimizer requires matching parameters and gradients and a positive finite learning rate");
                update(settings, *state, w.data(), g.data(), w.size(), lr);
            }
        };

        inline Optimizer make(Settings settings)
        {
            return Stateful{settings, std::make_shared<State>()};
        }

        inline Optimizer sgd(double momentum = 0.0, bool nesterov = false, double weight_decay = 0.0)
        {
            Settings s;
            s.momentum = momentum, s.nesterov = nesterov, s.weight_decay = weight_decay;
            return make(s);
        }
        inline Optimizer adam(double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8, bool amsgrad = false)
        {
            Settings s;
            s.kind = Kind::adam, s.beta1 = beta1, s.beta2 = beta2, s.epsilon = epsilon, s.amsgrad = amsgrad;
            return make(s);
        }
        inline Optimizer adamw(double weight_decay = 0.01, double beta1 = 0.9, double beta2 = 0.999)
        {
            Settings s;
            s.kind = Kind::adamw, s.weight_decay = weight_decay, s.beta1 = beta1, s.beta2 = beta2;
            return make(s);
        }
        inline Optimizer of(Kind kind)
        {
            Settings s;
            s.kind = kind;
            return make(s);
        }
    }

    // =====================================================================================
    // Runtime: workspaces and execution settings
    // =====================================================================================
    namespace runtime
    {
        // Reusable scratch memory. Each numbered slot keeps its buffer between calls, so
        // after the first call with a given size, running again allocates nothing.
        // A workspace must not be used by two threads at the same time; give each thread
        // its own (thread_workspace() does this for library calls that take none).
        class Workspace
        {
        public:
            explicit Workspace(std::uint32_t seed = 0x9e3779b9u) : m_rng(seed) {}

            // A buffer of at least n floats for `slot`. Contents are unspecified.
            float *buffer(std::size_t slot, std::size_t n)
            {
                if (slot >= m_buffers.size())
                    m_buffers.resize(slot + 1);
                auto &b = m_buffers[slot];
                if (b.size() < n)
                    b.resize(n);
                return b.data();
            }

            // Random engine for stochastic operations (dropout, noise) while training.
            std::mt19937 &rng() { return m_rng; }
            void seed(std::uint32_t value) { m_rng.seed(value); }

            // Total floats reserved, for memory accounting.
            std::size_t reserved_floats() const
            {
                std::size_t total = 0;
                for (const auto &b : m_buffers)
                    total += b.capacity();
                return total;
            }

            void release() { m_buffers.clear(); }

        private:
            std::vector<std::vector<float>> m_buffers;
            std::mt19937 m_rng;
        };

        // The calling thread's own workspace.
        inline Workspace &thread_workspace()
        {
            NN_THREAD_LOCAL(Workspace, workspace);
            return workspace;
        }

        // Settings shared by batch execution entry points.
        struct ExecutionContext
        {
            unsigned max_threads = 0;            // 0: use the library-wide limit (runtime::max_threads())
            std::size_t min_items_per_thread = 0; // 0: let the call choose its own threshold
        };
    }

    using runtime::Workspace;

    // =====================================================================================
    // Level-1 network definition
    // =====================================================================================

    struct ActivationConfig
    {
        // The neuron or layer that owns this config decides whether it is a scalar or layer
        // activation. Native activations use `index` (an activation ID); external ones use
        // `external_function`, and need `external_name` to be saved.
        bool is_native = true;
        unsigned int index = 0;
        std::vector<float> extra_parameters;
        ExternalActivation external_function;
        std::optional<ActivationBackward> external_backward;
        std::string external_name;
    };

    struct SpecialAttribute
    {
        bool is_native = true;
        unsigned int id = 0;
        SpecialAttributeParameters parameters;
        AttributePhase phase = AttributePhase::before_sum;
        NeuronSum sum = NeuronSum::inherit; // overrides the neuron's aggregation when not `inherit`
    };

    struct Neuron
    {
        std::vector<float> weights;
        float bias = 0.0f;
        bool has_weights = true;
        bool has_bias = true;
        ActivationConfig activation;
        std::vector<SpecialAttribute> special_attributes;
    };

    struct LayerConfig
    {
        unsigned int neuron_count = 0;
        std::vector<Neuron> neurons = {};
        bool has_weights = true;
        bool has_bias = true;
        // A layer activation (softmax and similar). Empty: neuron outputs pass through.
        std::optional<ActivationConfig> activation;
        std::vector<SpecialAttribute> special_attributes;
    };

    struct NetworkConfig
    {
        std::vector<LayerConfig> layers; // layers[0] only gives the input width

        unsigned int inputs_normalization = 1; // a normalization ID
        std::vector<NormalizationParam> inputs_normalization_extra_parameters = {};

        unsigned int outputs_normalization = 1;
        std::vector<NormalizationParam> outputs_normalization_extra_parameters = {};

        unsigned int n_inputs = 0; // 0: taken from the topology
        unsigned int n_outputs = 0;
    };

    struct InitializationOptions
    {
        std::optional<std::uint32_t> seed; // empty: a random seed
        std::array<float, 2> weight_limits{-1.0f, 1.0f};
        float bias = 0.0f;
        // Called per weight with the engine, fan-in and fan-out. Empty: uniform in weight_limits.
        std::function<float(std::mt19937 &, unsigned int, unsigned int)> weight_initializer;
        // Fills each layer's whole weight matrix at once (for example initializers::orthogonal()).
        // Takes precedence over weight_initializer when set.
        initializers::Matrix matrix_initializer;
    };

    struct TrainingSample
    {
        std::vector<float> inputs;
        std::vector<float> targets;
    };

    struct TrainingOptions
    {
        double learning_rate = 0.01;
        LossFunction loss = mean_squared_error;
        Optimizer optimizer = stochastic_gradient_descent;
        // ---- Added in version 2; the defaults keep the original behaviour ----
        double l1 = 0.0;                 // penalty l1 * sum |w| (weights only unless regularize_biases)
        double l2 = 0.0;                 // penalty 0.5 * l2 * sum w^2
        bool regularize_biases = false;
        double weight_decay = 0.0;       // decoupled: w -= learning_rate * weight_decay * w after the update
        double clip_norm = 0.0;          // > 0: rescale the gradient to at most this L2 norm
        double clip_value = 0.0;         // > 0: clamp each gradient component to [-clip_value, clip_value]
        bool stochastic = true;          // run dropout and noise attributes during training
        std::optional<std::uint32_t> seed; // seed for dropout and noise
        std::function<void(Span<float>)> constraint; // applied to all parameters after each update
    };

    struct BatchGradient
    {
        double loss = 0.0;
        std::vector<double> parameters;
    };

    // ---- Compiled form of a network ------------------------------------------------------
    namespace detail
    {
        constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

        // The aggregation a neuron uses, after attribute overrides.
        inline NeuronSum effective_sum(const LayerConfig &layer, const Neuron &neuron)
        {
            for (const auto &attribute : neuron.special_attributes)
                if (attribute.sum != NeuronSum::inherit)
                    return attribute.sum;
            return layer.has_weights && neuron.has_weights ? NeuronSum::weighted : NeuronSum::unweighted;
        }

        // Whether a neuron's weights are parameters (read, trained and saved as parameters).
        inline bool uses_weights(const LayerConfig &layer, const Neuron &neuron)
        {
            const NeuronSum mode = effective_sum(layer, neuron);
            if (mode == NeuronSum::weighted)
                return true;
            if (mode == NeuronSum::unweighted || mode == NeuronSum::skip)
                return false;
            return layer.has_weights && neuron.has_weights;
        }

        struct CompiledActivation
        {
            bool native = true;
            activations::Resolved resolved;
            const ActivationConfig *external = nullptr; // points into Plan::topology
        };

        struct NeuronPlan
        {
            std::size_t weight_offset = npos, bias_offset = npos;
            NeuronSum mode = NeuronSum::weighted;
            float aggregation_parameter = 0.0f;
            bool weighted_terms = false; // t_i = w_i x_i
            CompiledActivation activation;
            // before_sum operations in their original order; `inputs` tells which work on
            // the private input copy and which on the accumulator.
            std::vector<attributes::Compiled> before;
            std::vector<bool> before_on_inputs;
            std::vector<attributes::Compiled> after_sum, after_activation;
            std::size_t saved_offset = 0;   // start of this neuron's saved values per sample
            std::size_t private_inputs = 0; // 1 if the neuron transforms its own input copy
        };

        struct LayerPlan
        {
            std::size_t in = 0, out = 0;
            bool fast = false; // dense weighted sums, one native activation, no neuron attributes
            // Fast layers: row r of weights starts at param_offset + r * stride; the bias
            // (if any) follows the row.
            std::size_t param_offset = 0, stride = 0;
            bool bias = false;
            CompiledActivation activation; // fast layers
            std::vector<NeuronPlan> neurons; // general layers
            std::optional<CompiledActivation> layer_activation;
            std::vector<attributes::Compiled> before, after; // layer attributes
            std::size_t saved_before = 0, saved_neurons = 0, saved_after = 0; // floats per sample
            bool neuron_after_ops = false; // some neuron has after_activation operations
            bool stochastic = false;
        };

        struct Plan
        {
            NetworkConfig topology; // weights of parameterized neurons are moved into params
            std::vector<LayerPlan> layers;
            unsigned input_norm = 0, output_norm = 0;
            std::vector<float> input_norm_params, output_norm_params;
            std::size_t parameter_count = 0, inputs = 0, outputs = 0, max_width = 0;
            std::vector<std::uint8_t> is_weight; // 1 for weights, 0 for biases
            bool version2 = false;               // uses IDs added in version 2
        };
    }

    // =====================================================================================
    // NeuralNetwork (Level 1)
    // =====================================================================================
    //
    // A feed-forward network described by NetworkConfig. On construction the config is
    // validated and compiled into an immutable plan that is shared by copies of the network;
    // each copy owns only its flat parameter vector. Copying a network is therefore cheap,
    // which suits evolutionary populations.
    //
    // Parameter order: for each layer after the input layer, for each neuron, the neuron's
    // weights (if they are parameters) and then its bias (if it has one).
    class NeuralNetwork
    {
    public:
        // Uses a full configuration. Unspecified counts are filled in from the topology.
        explicit NeuralNetwork(NetworkConfig config);

        // Generated networks: widths from input to output, random weights, zero biases,
        // no input or output normalization, one shared native activation.
        NeuralNetwork(const std::vector<unsigned int> &widths, unsigned int activation_index)
            : NeuralNetwork(make_network(widths, {native_activation(activation_index)})) {}

        NeuralNetwork(std::initializer_list<unsigned int> widths, unsigned int activation_index)
            : NeuralNetwork(std::vector<unsigned int>(widths), activation_index) {}

        // One shared activation config, or one per non-input layer.
        NeuralNetwork(const std::vector<unsigned int> &widths, std::vector<ActivationConfig> activations)
            : NeuralNetwork(make_network(widths, std::move(activations))) {}

        NeuralNetwork(const std::vector<unsigned int> &widths, unsigned int activation_index, const InitializationOptions &options)
            : NeuralNetwork(make_network(widths, {native_activation(activation_index)}, options)) {}

        NeuralNetwork(const std::vector<unsigned int> &widths, std::vector<ActivationConfig> activations,
                      const InitializationOptions &options)
            : NeuralNetwork(make_network(widths, std::move(activations), options)) {}

        // One activation for the hidden layers and another for the output layer, for example
        // NeuralNetwork({2, 32, 1}, activation_id::tanh, activation_id::linear) for regression.
        NeuralNetwork(const std::vector<unsigned int> &widths, unsigned int hidden_activation, unsigned int output_activation,
                      const InitializationOptions &options = {})
            : NeuralNetwork(make_network(widths, split_activations(widths, hidden_activation, output_activation), options)) {}

        // Repeats one hidden width; zero hidden layers gives input and output only.
        NeuralNetwork(unsigned int inputs, unsigned int hidden_layers, unsigned int hidden_width, unsigned int outputs,
                      unsigned int activation_index)
            : NeuralNetwork(repeated_widths(inputs, hidden_layers, hidden_width, outputs), activation_index) {}

        // Numbered construction methods with type-erased arguments:
        // 0 {NetworkConfig}, 1 {widths, activation}, 2 {widths, vector<ActivationConfig>},
        // 3 {inputs, hidden_layers, hidden_width, outputs, activation}.
        NeuralNetwork(std::vector<std::any> args, unsigned int construction_method = 0)
            : NeuralNetwork(make_network(std::move(args), construction_method)) {}

        // The full configuration, including current weights and biases.
        NetworkConfig get_network() const;

        std::size_t input_size() const { return m_plan->inputs; }
        std::size_t output_size() const { return m_plan->outputs; }

        // ---- Inference -------------------------------------------------------------------
        std::vector<float> forward(std::vector<float> inputs) const;
        std::vector<float> foward(std::vector<float> inputs) { return forward(std::move(inputs)); } // original spelling

        // Writes the outputs for one input vector. Allocates nothing once `workspace` has
        // been used with this network. Safe to call concurrently with separate workspaces.
        void forward(Span<const float> inputs, Span<float> outputs, Workspace &workspace) const;

        // Row-major batch: inputs is batch x input_size(), outputs batch x output_size().
        // Large batches are split across threads, each with its own workspace.
        void forward_batch(Span<const float> inputs, std::size_t batch, Span<float> outputs,
                           const runtime::ExecutionContext &context = {}) const;
        std::vector<std::vector<float>> forward_batch(const std::vector<std::vector<float>> &inputs) const;

        // ---- Parameters (flat view; see the class comment for the order) -----------------
        const std::shared_ptr<const detail::Plan> &compiled_plan() const { return m_plan; }
        std::size_t parameter_count() const { return m_params.size(); }
        Span<float> parameters() { return {m_params.data(), m_params.size()}; }
        Span<const float> parameters() const { return {m_params.data(), m_params.size()}; }
        void set_parameters(Span<const float> values);
        // 1 for each weight position and 0 for each bias position, in parameter order.
        const std::vector<std::uint8_t> &weight_mask() const { return m_plan->is_weight; }
        // True when both networks use the same compiled plan (same architecture object).
        bool shares_architecture(const NeuralNetwork &other) const { return m_plan == other.m_plan; }

        // ---- Training --------------------------------------------------------------------
        // Mean loss and mean parameter gradient over the batch (parameter order as above).
        BatchGradient differentiate(const std::vector<TrainingSample> &batch, const LossFunction &loss = mean_squared_error) const;
        // One optimizer step on the batch. Returns the mean loss before the update (plus
        // any l1/l2 penalty). A failed or rejected update leaves the network unchanged.
        double train_batch(const std::vector<TrainingSample> &batch, const TrainingOptions &options = {});
        // Mini-batch training for `epochs` passes over `data`, shuffled with `seed`.
        // Returns the mean loss of the last epoch.
        double fit(const std::vector<TrainingSample> &data, std::size_t epochs, std::size_t batch_size,
                   const TrainingOptions &options = {}, std::uint32_t seed = 0);

        // Low-level gradient: inputs batch x input_size(), targets batch x output_size(),
        // gradient receives parameter_count() floats (overwritten). Returns the mean loss.
        double gradient(const float *inputs, const float *targets, std::size_t batch, float *gradient,
                        const LossFunction &loss, Workspace &workspace, bool stochastic = false) const;

        // ---- Persistence -----------------------------------------------------------------
        void save(std::ostream &output) const;
        static NeuralNetwork load(std::istream &input, const ActivationRegistry &activations = {});

    private:
        // m_params is declared first because compiling the plan fills it.
        std::vector<float> m_params;
        std::shared_ptr<const detail::Plan> m_plan;

        static ActivationConfig native_activation(unsigned int index)
        {
            ActivationConfig config;
            config.index = index;
            return config;
        }

        static std::vector<ActivationConfig> split_activations(const std::vector<unsigned int> &widths, unsigned int hidden, unsigned int output)
        {
            if (widths.size() < 2)
                throw std::invalid_argument("Network widths must include positive input and output sizes");
            std::vector<ActivationConfig> list(widths.size() - 1, native_activation(hidden));
            list.back() = native_activation(output);
            return list;
        }

        static std::vector<unsigned int> repeated_widths(unsigned int inputs, unsigned int hidden_layers, unsigned int hidden_width,
                                                         unsigned int outputs)
        {
            std::vector<unsigned int> widths{inputs};
            widths.insert(widths.end(), hidden_layers, hidden_width);
            widths.push_back(outputs);
            return widths;
        }

        static NetworkConfig make_network(const std::vector<unsigned int> &widths, std::vector<ActivationConfig> activations,
                                          const InitializationOptions &options = {});
        static NetworkConfig make_network(std::vector<std::any> args, unsigned int method);
        static std::shared_ptr<detail::Plan> compile(NetworkConfig config, std::vector<float> &params);

        // Runs the network on `batch` rows. With `record`, keeps everything backward() needs
        // in the workspace. `random` enables dropout and noise.
        void run(const float *inputs, std::size_t batch, float *outputs, Workspace &ws, bool record,
                 attributes::Random random) const;
        // Adds the parameter gradient for upstream output gradients `g` (batch x outputs,
        // overwritten) to `grad`, using the workspace filled by run(record = true).
        void backward(float *g, std::size_t batch, float *grad, Workspace &ws) const;
    };

    // ---- Construction ---------------------------------------------------------------------

    inline NetworkConfig NeuralNetwork::make_network(const std::vector<unsigned int> &widths, std::vector<ActivationConfig> activations,
                                                     const InitializationOptions &options)
    {
        if (widths.size() < 2 || std::find(widths.begin(), widths.end(), 0u) != widths.end())
            throw std::invalid_argument("Network widths must include positive input and output sizes");
        if (activations.size() != 1 && activations.size() != widths.size() - 1)
            throw std::invalid_argument("Supply one shared activation or one per non-input layer");
        if (!std::isfinite(options.bias) ||
            (!options.weight_initializer && !options.matrix_initializer &&
             (!std::isfinite(options.weight_limits[0]) || !std::isfinite(options.weight_limits[1]) ||
              options.weight_limits[0] > options.weight_limits[1])))
            throw std::invalid_argument("Invalid weight limits or initial bias");

        NetworkConfig config;
        config.n_inputs = widths.front();
        config.n_outputs = widths.back();
        config.inputs_normalization = 0;
        config.outputs_normalization = 0;
        config.layers.resize(widths.size());
        auto &input = config.layers.front();
        input.neuron_count = widths.front();
        input.has_weights = false;
        input.has_bias = false;

        std::mt19937 engine{options.seed ? *options.seed : std::random_device{}()};
        // Sample in double precision so extreme finite float limits still have a finite range.
        std::uniform_real_distribution<double> random_weight;
        if (!options.weight_initializer)
            random_weight.param(decltype(random_weight)::param_type{options.weight_limits[0], options.weight_limits[1]});
        std::vector<float> matrix;
        for (std::size_t i = 1; i < widths.size(); ++i)
        {
            auto activation = activations[activations.size() == 1 ? 0 : i - 1];
            bool layer_activation;
            if (activation.is_native)
            {
                layer_activation = activations::info(activation.index).layer;
                if (activation.index == activation_id::sigmoid && activation.extra_parameters.empty())
                    activation.extra_parameters = {1.0f, 0.0f};
            }
            else
            {
                layer_activation = std::holds_alternative<ExternalLayerActivationFunction>(activation.external_function);
                if (!std::visit([](const auto &callback) { return static_cast<bool>(callback); }, activation.external_function))
                    throw std::invalid_argument("An external activation callback is required");
            }

            auto &layer = config.layers[i];
            layer.neuron_count = widths[i];
            layer.neurons.resize(widths[i]);
            if (layer_activation)
                layer.activation = activation;
            if (options.matrix_initializer)
            {
                matrix.resize(std::size_t(widths[i]) * widths[i - 1]);
                options.matrix_initializer(engine, matrix.data(), widths[i], widths[i - 1]);
            }
            for (std::size_t j = 0; j < layer.neurons.size(); ++j)
            {
                auto &neuron = layer.neurons[j];
                if (!layer_activation)
                    neuron.activation = activation;
                neuron.bias = options.bias;
                neuron.weights.resize(widths[i - 1]);
                for (std::size_t k = 0; k < neuron.weights.size(); ++k)
                    neuron.weights[k] = options.matrix_initializer   ? matrix[j * widths[i - 1] + k]
                                        : options.weight_initializer ? options.weight_initializer(engine, widths[i - 1], widths[i])
                                                                     : static_cast<float>(random_weight(engine));
            }
        }
        return config;
    }

    inline NetworkConfig NeuralNetwork::make_network(std::vector<std::any> args, unsigned int method)
    {
        const auto unsigned_argument = [](const std::any &arg) {
            if (const auto *value = std::any_cast<unsigned int>(&arg))
                return *value;
            if (const auto *value = std::any_cast<int>(&arg); value && *value >= 0)
                return static_cast<unsigned int>(*value);
            throw std::invalid_argument("Expected a nonnegative integer construction argument");
        };
        try
        {
            switch (method)
            {
            case 0:
                if (args.size() == 1)
                    return std::any_cast<NetworkConfig>(std::move(args[0]));
                break;
            case 1:
                if (args.size() == 2)
                    return make_network(std::any_cast<const std::vector<unsigned int> &>(args[0]), {native_activation(unsigned_argument(args[1]))});
                break;
            case 2:
                if (args.size() == 2)
                    return make_network(std::any_cast<const std::vector<unsigned int> &>(args[0]),
                                        std::any_cast<std::vector<ActivationConfig>>(std::move(args[1])));
                break;
            case 3:
                if (args.size() == 5)
                    return make_network(repeated_widths(unsigned_argument(args[0]), unsigned_argument(args[1]), unsigned_argument(args[2]),
                                                        unsigned_argument(args[3])),
                                        {native_activation(unsigned_argument(args[4]))});
                break;
            default:
                throw std::invalid_argument("Unknown network construction method");
            }
        }
        catch (const std::bad_any_cast &)
        {
            throw std::invalid_argument("Incorrect argument type for the network construction method");
        }
        throw std::invalid_argument("Incorrect argument count for the network construction method");
    }

    // ---- Validation and compilation -------------------------------------------------------
    namespace detail
    {
        // Validates an activation for a neuron (layer_slot = false) or layer slot and resolves it.
        inline CompiledActivation compile_activation(const ActivationConfig &activation, bool layer_slot, bool &version2)
        {
            CompiledActivation c;
            if (activation.is_native)
            {
                if (activation.index >= activation_id::count || activations::info(activation.index).layer != layer_slot)
                    throw std::invalid_argument("Activation index does not match the neuron or layer slot");
                version2 |= activation.index > activation_id::log_softmax;
                // Version 1 required both sigmoid parameters in a network config; keep that rule.
                if (activation.index == activation_id::sigmoid && activation.extra_parameters.size() != 2)
                    throw std::invalid_argument("Sigmoid requires a slope and a midpoint");
                // The original release ignored parameters given to linear, ReLU and softmax.
                const bool ignored = activation.index == activation_id::linear || activation.index == activation_id::relu ||
                                     activation.index == activation_id::softmax;
                for (float value : activation.extra_parameters)
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Activation parameters must be finite");
                c.resolved = activations::resolve(activation.index, ignored ? std::vector<float>{} : activation.extra_parameters);
                return c;
            }
            for (float value : activation.extra_parameters)
                if (!std::isfinite(value))
                    throw std::invalid_argument("Activation parameters must be finite");
            const bool forward_ok = layer_slot ? std::holds_alternative<ExternalLayerActivationFunction>(activation.external_function) &&
                                                     static_cast<bool>(std::get<ExternalLayerActivationFunction>(activation.external_function))
                                               : std::holds_alternative<ExternalActivationFunction>(activation.external_function) &&
                                                     static_cast<bool>(std::get<ExternalActivationFunction>(activation.external_function));
            if (!forward_ok)
                throw std::invalid_argument("A matching external activation callback is required");
            if (activation.external_backward)
            {
                const bool ok = layer_slot ? std::holds_alternative<LayerActivationBackward>(*activation.external_backward) &&
                                                 static_cast<bool>(std::get<LayerActivationBackward>(*activation.external_backward))
                                           : std::holds_alternative<ScalarActivationBackward>(*activation.external_backward) &&
                                                 static_cast<bool>(std::get<ScalarActivationBackward>(*activation.external_backward));
                if (!ok)
                    throw std::invalid_argument("External activation derivative must match its forward callback");
            }
            c.native = false;
            c.external = &activation;
            return c;
        }

        inline attributes::Compiled compile_attribute(const SpecialAttribute &attribute, bool layer_slot, std::size_t width,
                                                      bool &on_inputs, bool &version2)
        {
            if (attribute.phase != AttributePhase::before_sum && attribute.phase != AttributePhase::after_sum &&
                attribute.phase != AttributePhase::after_activation)
                throw std::invalid_argument("Unknown attribute phase");
            if (static_cast<unsigned>(attribute.sum) > static_cast<unsigned>(NeuronSum::attention))
                throw std::invalid_argument("Unknown neuron sum mode");
            if (!attribute.is_native || attribute.id >= attribute_id::count)
                throw std::invalid_argument("Unknown built-in attribute");
            version2 |= attribute.id >= 10 || static_cast<unsigned>(attribute.sum) > static_cast<unsigned>(NeuronSum::skip);
            const auto &meta = attributes::info(attribute.id);
            if ((meta.scope == attributes::Scope::layer) != layer_slot)
                throw std::invalid_argument("Attribute ID does not match the neuron or layer slot");
            if (layer_slot && (attribute.phase == AttributePhase::after_sum || attribute.sum != NeuronSum::inherit))
                throw std::invalid_argument("Layer attributes run before the sum or after activation");
            on_inputs = meta.scope == attributes::Scope::inputs;
            if (attribute.phase != AttributePhase::before_sum && (attribute.sum != NeuronSum::inherit || on_inputs))
                throw std::invalid_argument("Input masking and sum overrides must run before the sum");
            if (meta.op == attributes::Op::residual && attribute.phase != AttributePhase::after_activation)
                throw std::invalid_argument("Residual connections run after activation");
            return attributes::compile(attribute.id, attribute.parameters, attribute.phase, on_inputs || layer_slot ? width : 1);
        }

        inline unsigned compile_normalization(unsigned kind, const std::vector<NormalizationParam> &params, std::vector<float> &out)
        {
            if (kind >= normalization_id::count)
                throw std::invalid_argument("Unknown normalization index");
            out = numeric_parameters(params);
            if (kind > normalization_id::minmax)
                normalizations::validate(kind, out.data(), out.size());
            else
                out.clear(); // the original two ignore their parameters
            return kind;
        }

        // Assigns saved-value offsets to a list of operations applied to vectors of n values.
        inline std::size_t assign_slots(std::vector<attributes::Compiled> &ops, std::size_t n, std::size_t offset)
        {
            for (auto &op : ops)
                op.slot = offset, offset += op.saved_size(n);
            return offset;
        }
    }

    inline std::shared_ptr<detail::Plan> NeuralNetwork::compile(NetworkConfig config, std::vector<float> &params)
    {
        using namespace detail;
        if (config.layers.empty())
            throw std::invalid_argument("Network requires an input layer");
        auto plan = std::make_shared<Plan>();
        plan->input_norm = compile_normalization(config.inputs_normalization, config.inputs_normalization_extra_parameters, plan->input_norm_params);
        plan->output_norm = compile_normalization(config.outputs_normalization, config.outputs_normalization_extra_parameters, plan->output_norm_params);
        plan->version2 = config.inputs_normalization > 1 || config.outputs_normalization > 1;

        for (std::size_t i = 0; i < config.layers.size(); ++i)
        {
            auto &layer = config.layers[i];
            if (layer.neuron_count == 0 && layer.neurons.size() <= std::numeric_limits<unsigned int>::max())
                layer.neuron_count = static_cast<unsigned int>(layer.neurons.size());
            if (layer.neuron_count == 0 || ((i != 0 || !layer.neurons.empty()) && layer.neuron_count != layer.neurons.size()))
                throw std::invalid_argument("Layer width must be positive and match its neuron count");
        }
        const auto inputs = config.layers.front().neuron_count, outputs = config.layers.back().neuron_count;
        if ((config.n_inputs != 0 && config.n_inputs != inputs) || (config.n_outputs != 0 && config.n_outputs != outputs))
            throw std::invalid_argument("Network input and output counts must match the topology");
        config.n_inputs = inputs;
        config.n_outputs = outputs;
        plan->topology = std::move(config);
        auto &topology = plan->topology;
        plan->inputs = inputs;
        plan->outputs = outputs;
        plan->max_width = inputs;

        params.clear();
        for (std::size_t i = 1; i < topology.layers.size(); ++i)
        {
            auto &layer = topology.layers[i];
            const std::size_t in = topology.layers[i - 1].neuron_count, out = layer.neuron_count;
            plan->max_width = std::max(plan->max_width, out);
            LayerPlan lp;
            lp.in = in, lp.out = out;
            if (layer.activation)
                lp.layer_activation = compile_activation(*layer.activation, true, plan->version2);
            for (const auto &attribute : layer.special_attributes)
            {
                bool on_inputs = false;
                auto op = compile_attribute(attribute, true, attribute.phase == AttributePhase::before_sum ? in : out, on_inputs, plan->version2);
                if (op.op == attributes::Op::residual && in != out)
                    throw std::invalid_argument("A residual connection requires equal input and output widths");
                lp.stochastic |= op.stochastic();
                (attribute.phase == AttributePhase::before_sum ? lp.before : lp.after).push_back(std::move(op));
            }
            lp.saved_before = assign_slots(lp.before, in, 0);
            lp.saved_after = assign_slots(lp.after, out, 0);

            // A layer is "fast" when every neuron is a plain dense unit with the same activation.
            bool fast = true;
            const bool bias0 = layer.has_bias && layer.neurons[0].has_bias;
            for (const auto &neuron : layer.neurons)
            {
                fast &= neuron.special_attributes.empty() && effective_sum(layer, neuron) == NeuronSum::weighted &&
                        neuron.activation.is_native && (layer.has_bias && neuron.has_bias) == bias0 &&
                        neuron.activation.index == layer.neurons[0].activation.index &&
                        neuron.activation.extra_parameters == layer.neurons[0].activation.extra_parameters;
            }

            std::size_t saved = 0;
            for (std::size_t j = 0; j < layer.neurons.size(); ++j)
            {
                auto &neuron = layer.neurons[j];
                NeuronPlan np;
                np.activation = compile_activation(neuron.activation, false, plan->version2);
                np.mode = effective_sum(layer, neuron);
                NeuronSum override_mode = NeuronSum::inherit;
                for (const auto &attribute : neuron.special_attributes)
                {
                    bool on_inputs = false;
                    auto op = compile_attribute(attribute, false, in, on_inputs, plan->version2);
                    if (attribute.id == attribute_id::aggregation_parameter)
                        np.aggregation_parameter = op.a;
                    lp.stochastic |= op.stochastic();
                    if (attribute.sum != NeuronSum::inherit)
                    {
                        if (override_mode != NeuronSum::inherit && override_mode != attribute.sum)
                            throw std::invalid_argument("Neuron attributes specify conflicting sum modes");
                        override_mode = attribute.sum;
                    }
                    if (attribute.phase == AttributePhase::before_sum)
                        np.before.push_back(std::move(op)), np.before_on_inputs.push_back(on_inputs);
                    else
                        (attribute.phase == AttributePhase::after_sum ? np.after_sum : np.after_activation).push_back(std::move(op));
                }
                const bool weights_are_params = uses_weights(layer, neuron);
                if ((np.mode == NeuronSum::weighted_mean || np.mode == NeuronSum::attention) && !weights_are_params)
                    throw std::invalid_argument("Weighted mean and attention aggregation require weights");
                if (weights_are_params && neuron.weights.size() != in)
                    throw std::invalid_argument("Neuron weight count must match its input width");
                if (!std::isfinite(neuron.bias) || !all_finite(neuron.weights))
                    throw std::invalid_argument("Weights and biases must be finite");
                np.weighted_terms = weights_are_params;

                // Saved values per sample: before ops, the aggregation input (if the neuron
                // transforms its inputs), after_sum ops, after_activation ops.
                np.saved_offset = saved;
                std::size_t at = saved;
                for (std::size_t k = 0; k < np.before.size(); ++k)
                {
                    const std::size_t n = np.before_on_inputs[k] ? in : 1;
                    np.before[k].slot = at, at += np.before[k].saved_size(n);
                    np.private_inputs |= np.before_on_inputs[k] ? 1u : 0u;
                }
                if (np.private_inputs)
                    at += in; // transformed inputs consumed by the aggregation
                at = assign_slots(np.after_sum, 1, at);
                at = assign_slots(np.after_activation, 1, at);
                saved = at;
                lp.neuron_after_ops |= !np.after_activation.empty();

                if (weights_are_params)
                {
                    np.weight_offset = params.size();
                    params.insert(params.end(), neuron.weights.begin(), neuron.weights.end());
                    plan->is_weight.insert(plan->is_weight.end(), neuron.weights.size(), 1);
                    neuron.weights.clear(); // the flat vector now owns them
                }
                if (layer.has_bias && neuron.has_bias)
                {
                    np.bias_offset = params.size();
                    params.push_back(neuron.bias);
                    plan->is_weight.push_back(0);
                }
                lp.neurons.push_back(std::move(np));
            }
            lp.saved_neurons = saved;
            if (fast)
            {
                lp.fast = true;
                lp.bias = bias0;
                lp.param_offset = lp.neurons[0].weight_offset;
                lp.stride = in + (bias0 ? 1 : 0);
                lp.activation = lp.neurons[0].activation;
                lp.neurons.clear();
            }
            plan->layers.push_back(std::move(lp));
        }
        plan->parameter_count = params.size();
        return plan;
    }

    inline NeuralNetwork::NeuralNetwork(NetworkConfig config) : m_plan(compile(std::move(config), m_params)) {}

    inline NetworkConfig NeuralNetwork::get_network() const
    {
        NetworkConfig config = m_plan->topology;
        std::size_t p = 0;
        for (std::size_t i = 1; i < config.layers.size(); ++i)
        {
            auto &layer = config.layers[i];
            for (auto &neuron : layer.neurons)
            {
                if (detail::uses_weights(layer, neuron))
                {
                    const std::size_t width = config.layers[i - 1].neuron_count;
                    neuron.weights.assign(m_params.begin() + std::ptrdiff_t(p), m_params.begin() + std::ptrdiff_t(p + width));
                    p += neuron.weights.size();
                }
                if (layer.has_bias && neuron.has_bias)
                    neuron.bias = m_params[p++];
            }
        }
        return config;
    }

    inline void NeuralNetwork::set_parameters(Span<const float> values)
    {
        if (values.size() != m_params.size())
            throw std::invalid_argument("Parameter count does not match the network");
        std::copy(values.begin(), values.end(), m_params.begin());
    }

    // ---- Execution ---------------------------------------------------------------------------
    namespace detail
    {
        // Workspace slot numbers used by the network engine, then layer_slots per layer.
        enum NetworkSlot : std::size_t
        {
            slot_input = 0,     // normalized network input (batch x inputs)
            slot_output_pre,    // output before output normalization
            slot_scratch,       // per-sample temporary vectors
            slot_grad_a,        // backward ping-pong buffers
            slot_grad_b,
            slot_residual,      // gradient that bypasses a layer through a residual connection
            slot_prediction,    // training predictions
            slot_loss_grad,     // gradient of the loss with respect to the predictions
            slot_first_layer
        };
        enum LayerSlot : std::size_t
        {
            layer_in,     // layer input after layer before_sum attributes
            layer_z,      // neuron pre-activation
            layer_ao,     // neuron activation output (general layers with after_activation ops)
            layer_a,      // neuron outputs
            layer_la,     // layer activation output
            layer_out,    // layer output after layer after_activation attributes
            layer_saved,  // saved values for backward (before | neurons | after per sample)
            layer_slots
        };
        inline std::size_t slot(std::size_t layer, LayerSlot s) { return slot_first_layer + layer * layer_slots + s; }

        // Pointers to one layer's buffers for the current batch (after run()).
        struct LayerBuffers
        {
            float *in, *z, *ao, *a, *la, *out, *saved;
        };

        inline LayerBuffers layer_buffers(Workspace &ws, std::size_t l, const LayerPlan &lp, std::size_t batch, const float *previous)
        {
            LayerBuffers b{};
            b.in = lp.before.empty() ? const_cast<float *>(previous) : ws.buffer(slot(l, layer_in), batch * lp.in);
            b.z = ws.buffer(slot(l, layer_z), batch * lp.out);
            b.ao = lp.neuron_after_ops ? ws.buffer(slot(l, layer_ao), batch * lp.out) : nullptr;
            // Fast layers with a linear activation produce their output directly in z.
            const bool linear_fast = lp.fast && lp.activation.native && lp.activation.resolved.id == activation_id::linear;
            b.a = linear_fast ? b.z : ws.buffer(slot(l, layer_a), batch * lp.out);
            b.la = lp.layer_activation ? ws.buffer(slot(l, layer_la), batch * lp.out) : b.a;
            b.out = lp.after.empty() ? b.la : ws.buffer(slot(l, layer_out), batch * lp.out);
            const std::size_t saved = lp.saved_before + lp.saved_neurons + lp.saved_after;
            b.saved = saved ? ws.buffer(slot(l, layer_saved), batch * saved) : nullptr;
            return b;
        }

        inline void scalar_activation_forward(const CompiledActivation &a, const float *x, float *y, std::size_t n)
        {
            if (a.native)
                return activations::forward(a.resolved.id, x, y, n, a.resolved.params.data(), a.resolved.params.size());
            const auto &callback = std::get<ExternalActivationFunction>(a.external->external_function);
            for (std::size_t i = 0; i < n; ++i)
                y[i] = callback(x[i], a.external->extra_parameters);
        }

        inline void scalar_activation_backward(const CompiledActivation &a, const float *x, const float *y, float *g, std::size_t n)
        {
            if (a.native)
                return activations::backward(a.resolved.id, x, y, g, g, n, a.resolved.params.data(), a.resolved.params.size());
            if (!a.external->external_backward)
                throw std::invalid_argument("Training requires a backward callback for each custom activation");
            const auto &callback = std::get<ScalarActivationBackward>(*a.external->external_backward);
            for (std::size_t i = 0; i < n; ++i)
                g[i] = static_cast<float>(callback(x[i], y[i], g[i], a.external->extra_parameters));
        }

        inline void layer_activation_forward(const CompiledActivation &a, const float *x, float *y, std::size_t n)
        {
            if (a.native)
                return activations::layer_forward(a.resolved.id, x, y, n);
            auto result = std::get<ExternalLayerActivationFunction>(a.external->external_function)(std::vector<float>(x, x + n),
                                                                                                    a.external->extra_parameters);
            if (result.size() != n)
                throw std::invalid_argument("Layer activation must preserve the number of outputs");
            std::copy(result.begin(), result.end(), y);
        }

        inline void layer_activation_backward(const CompiledActivation &a, const float *x, const float *y, float *g, std::size_t n)
        {
            if (a.native)
                return activations::layer_backward(a.resolved.id, y, g, n);
            if (!a.external->external_backward)
                throw std::invalid_argument("Training requires a backward callback for each custom activation");
            std::vector<double> upstream(g, g + n);
            std::get<LayerActivationBackward>(*a.external->external_backward)(std::vector<float>(x, x + n), std::vector<float>(y, y + n),
                                                                              upstream, a.external->extra_parameters);
            if (upstream.size() != n)
                throw std::invalid_argument("A layer backward callback must preserve the gradient width");
            for (std::size_t i = 0; i < n; ++i)
                g[i] = static_cast<float>(upstream[i]);
        }

        // Applies a list of operations to one vector, saving what backward needs at `saved`.
        inline void apply_ops(const std::vector<attributes::Compiled> &ops, float *v, std::size_t n, attributes::Random random,
                              float *saved, const float *residual)
        {
            for (const auto &op : ops)
            {
                float *s = saved ? saved + op.slot : nullptr;
                if (s && op.saves_input() && op.op != attributes::Op::dropout)
                    std::copy(v, v + n, s);
                attributes::forward(op, v, n, random, s, residual);
                if (s && op.saves_output())
                    std::copy(v, v + n, s + n);
            }
        }

        // Reverse of apply_ops for the gradient g. Adds residual gradients to `residual_grad`.
        inline void backward_ops(const std::vector<attributes::Compiled> &ops, float *g, std::size_t n, const float *saved,
                                 float *residual_grad)
        {
            for (auto it = ops.rbegin(); it != ops.rend(); ++it)
            {
                if (it->op == attributes::Op::residual && residual_grad)
                    for (std::size_t i = 0; i < n; ++i)
                        residual_grad[i] += g[i];
                const float *s = saved + it->slot;
                attributes::backward(*it, g, n, s, it->saves_output() ? s + n : nullptr);
            }
        }
    }

    inline void NeuralNetwork::run(const float *inputs, std::size_t batch, float *outputs, Workspace &ws, bool record,
                                   attributes::Random random) const
    {
        using namespace detail;
        const Plan &plan = *m_plan;
        const float *params = m_params.data();
        float *x = ws.buffer(slot_input, batch * plan.inputs);
        std::copy(inputs, inputs + batch * plan.inputs, x);
        if (plan.input_norm)
            for (std::size_t b = 0; b < batch; ++b)
                normalizations::forward(plan.input_norm, x + b * plan.inputs, plan.inputs, plan.input_norm_params.data(), plan.input_norm_params.size());

        const float *previous = x;
        for (std::size_t l = 0; l < plan.layers.size(); ++l)
        {
            const LayerPlan &lp = plan.layers[l];
            const LayerBuffers buf = layer_buffers(ws, l, lp, batch, previous);
            const std::size_t saved_stride = lp.saved_before + lp.saved_neurons + lp.saved_after;
            const auto saved_at = [&](std::size_t b, std::size_t part) -> float * {
                return record && buf.saved ? buf.saved + b * saved_stride + part : nullptr;
            };

            // Layer attributes on the inputs.
            if (!lp.before.empty())
            {
                std::copy(previous, previous + batch * lp.in, buf.in);
                for (std::size_t b = 0; b < batch; ++b)
                    apply_ops(lp.before, buf.in + b * lp.in, lp.in, random, saved_at(b, 0), nullptr);
            }

            if (lp.fast)
            {
                // z = in * W^T + bias as one matrix product over the batch.
                const float *w = params + lp.param_offset;
                if (batch == 1)
                    backend::cpu::gemv(lp.out, lp.in, w, lp.stride, buf.in, buf.z, lp.bias ? w + lp.in : nullptr, lp.stride);
                else
                {
                    backend::cpu::gemm(batch, lp.out, lp.in, {buf.in, std::ptrdiff_t(lp.in), 1}, {w, 1, std::ptrdiff_t(lp.stride)}, buf.z, lp.out);
                    if (lp.bias)
                        for (std::size_t b = 0; b < batch; ++b)
                            for (std::size_t r = 0; r < lp.out; ++r)
                                buf.z[b * lp.out + r] += w[r * lp.stride + lp.in];
                }
                if (buf.a != buf.z)
                    scalar_activation_forward(lp.activation, buf.z, buf.a, batch * lp.out);
            }
            else
            {
                float *scratch = ws.buffer(slot_scratch, 3 * lp.in + 8);
                for (std::size_t b = 0; b < batch; ++b)
                {
                    const float *row = buf.in + b * lp.in;
                    float *neuron_saved = saved_at(b, lp.saved_before);
                    for (std::size_t j = 0; j < lp.neurons.size(); ++j)
                    {
                        const NeuronPlan &np = lp.neurons[j];
                        float s = np.bias_offset != npos ? params[np.bias_offset] : 0.0f;
                        const float *values = row;
                        float *priv = scratch;
                        if (np.private_inputs)
                            std::copy(row, row + lp.in, priv), values = priv;
                        // before_sum operations, in their original order.
                        for (std::size_t k = 0; k < np.before.size(); ++k)
                        {
                            const auto &op = np.before[k];
                            float *v = np.before_on_inputs[k] ? priv : &s;
                            const std::size_t n = np.before_on_inputs[k] ? lp.in : 1;
                            float *sv = neuron_saved ? neuron_saved + op.slot : nullptr;
                            if (sv && op.saves_input() && op.op != attributes::Op::dropout)
                                std::copy(v, v + n, sv);
                            attributes::forward(op, v, n, random, sv);
                            if (sv && op.saves_output())
                                std::copy(v, v + n, sv + n);
                        }
                        std::size_t at = np.saved_offset;
                        for (std::size_t k = 0; k < np.before.size(); ++k)
                            at += np.before[k].saved_size(np.before_on_inputs[k] ? lp.in : 1);
                        if (np.private_inputs && neuron_saved)
                            std::copy(values, values + lp.in, neuron_saved + at);

                        // Aggregation.
                        const float *w = np.weight_offset != npos ? params + np.weight_offset : nullptr;
                        if (np.mode == NeuronSum::weighted)
                            s += backend::cpu::dot(values, w, lp.in);
                        else if (np.mode == NeuronSum::unweighted)
                            s = std::accumulate(values, values + lp.in, s);
                        else if (np.mode != NeuronSum::skip)
                        {
                            float *terms = scratch + lp.in;
                            for (std::size_t k = 0; k < lp.in; ++k)
                                terms[k] = np.weighted_terms ? w[k] * values[k] : values[k];
                            s += aggregations::forward(np.mode, terms, values, w, lp.in, np.aggregation_parameter);
                        }

                        apply_ops(np.after_sum, &s, 1, random, neuron_saved, nullptr);
                        buf.z[b * lp.out + j] = s;
                        scalar_activation_forward(np.activation, &s, &s, 1);
                        if (buf.ao)
                            buf.ao[b * lp.out + j] = s;
                        apply_ops(np.after_activation, &s, 1, random, neuron_saved, nullptr);
                        buf.a[b * lp.out + j] = s;
                    }
                }
            }

            if (lp.layer_activation)
                for (std::size_t b = 0; b < batch; ++b)
                    layer_activation_forward(*lp.layer_activation, buf.a + b * lp.out, buf.la + b * lp.out, lp.out);
            if (!lp.after.empty())
            {
                std::copy(buf.la, buf.la + batch * lp.out, buf.out);
                for (std::size_t b = 0; b < batch; ++b)
                    apply_ops(lp.after, buf.out + b * lp.out, lp.out, random, saved_at(b, lp.saved_before + lp.saved_neurons),
                              previous + b * lp.in);
            }
            previous = buf.out;
        }

        const std::size_t n = plan.outputs;
        if (plan.output_norm && record)
            std::copy(previous, previous + batch * n, ws.buffer(slot_output_pre, batch * n));
        std::copy(previous, previous + batch * n, outputs);
        if (plan.output_norm)
            for (std::size_t b = 0; b < batch; ++b)
                normalizations::forward(plan.output_norm, outputs + b * n, n, plan.output_norm_params.data(), plan.output_norm_params.size());
    }

    inline void NeuralNetwork::backward(float *g, std::size_t batch, float *grad, Workspace &ws) const
    {
        using namespace detail;
        const Plan &plan = *m_plan;
        const float *params = m_params.data();
        if (plan.output_norm)
        {
            const float *pre = ws.buffer(slot_output_pre, batch * plan.outputs);
            NN_THREAD_LOCAL(std::vector<float>, normalized);
            normalized.resize(plan.outputs);
            for (std::size_t b = 0; b < batch; ++b)
            {
                std::copy(pre + b * plan.outputs, pre + (b + 1) * plan.outputs, normalized.begin());
                normalizations::forward(plan.output_norm, normalized.data(), plan.outputs, plan.output_norm_params.data(), plan.output_norm_params.size());
                normalizations::backward(plan.output_norm, pre + b * plan.outputs, normalized.data(), g + b * plan.outputs, plan.outputs,
                                         plan.output_norm_params.data(), plan.output_norm_params.size());
            }
        }

        // Rebuild buffer pointers layer by layer, as run() assigned them.
        NN_THREAD_LOCAL(std::vector<LayerBuffers>, buffers);
        buffers.resize(plan.layers.size());
        const float *previous = ws.buffer(slot_input, batch * plan.inputs);
        for (std::size_t l = 0; l < plan.layers.size(); ++l)
            previous = (buffers[l] = layer_buffers(ws, l, plan.layers[l], batch, previous)).out;

        float *g_out = g; // gradient with respect to the current layer's output
        for (std::size_t l = plan.layers.size(); l-- > 0;)
        {
            const LayerPlan &lp = plan.layers[l];
            const LayerBuffers &buf = buffers[l];
            const std::size_t saved_stride = lp.saved_before + lp.saved_neurons + lp.saved_after;
            const bool need_input_grad = l > 0;
            float *g_in = need_input_grad ? ws.buffer(l % 2 ? slot_grad_a : slot_grad_b, batch * lp.in) : nullptr;
            if (g_in)
                std::fill(g_in, g_in + batch * lp.in, 0.0f);
            const bool residual = std::any_of(lp.after.begin(), lp.after.end(), [](const attributes::Compiled &op) { return op.op == attributes::Op::residual; });
            float *g_res = g_in && residual ? ws.buffer(slot_residual, batch * lp.in) : nullptr;
            if (g_res)
                std::fill(g_res, g_res + batch * lp.in, 0.0f);

            // Layer after_activation attributes, then the layer activation.
            for (std::size_t b = 0; b < batch; ++b)
            {
                float *gr = g_out + b * lp.out;
                if (!lp.after.empty())
                    backward_ops(lp.after, gr, lp.out, buf.saved + b * saved_stride + lp.saved_before + lp.saved_neurons,
                                 g_res ? g_res + b * lp.in : nullptr);
                if (lp.layer_activation)
                    layer_activation_backward(*lp.layer_activation, buf.a + b * lp.out, buf.la + b * lp.out, gr, lp.out);
            }

            if (lp.fast)
            {
                // g_out becomes the gradient with respect to z.
                if (buf.a != buf.z)
                    scalar_activation_backward(lp.activation, buf.z, buf.a, g_out, batch * lp.out);
                for (std::size_t b = 0; b < batch; ++b)
                    if (!std::all_of(g_out + b * lp.out, g_out + (b + 1) * lp.out, [](float v) { return std::isfinite(v); }))
                        throw std::overflow_error("Activation backward pass produced a nonfinite gradient");
                float *gw = grad + lp.param_offset;
                // dW += dZ^T * X: written straight into the strided parameter layout.
                backend::cpu::gemm(lp.out, lp.in, batch, {g_out, 1, std::ptrdiff_t(lp.out)}, {buf.in, std::ptrdiff_t(lp.in), 1}, gw, lp.stride, 1.0f);
                if (lp.bias)
                    for (std::size_t b = 0; b < batch; ++b)
                        for (std::size_t r = 0; r < lp.out; ++r)
                            gw[r * lp.stride + lp.in] += g_out[b * lp.out + r];
                if (g_in)
                {
                    // dX = dZ * W
                    backend::cpu::gemm(batch, lp.in, lp.out, {g_out, std::ptrdiff_t(lp.out), 1}, {params + lp.param_offset, std::ptrdiff_t(lp.stride), 1},
                                       g_in, lp.in);
                }
            }
            else
            {
                float *scratch = ws.buffer(slot_scratch, 4 * lp.in + 8);
                for (std::size_t b = 0; b < batch; ++b)
                {
                    const float *row = buf.in + b * lp.in;
                    const float *neuron_saved = buf.saved ? buf.saved + b * saved_stride + lp.saved_before : nullptr;
                    const float *base = neuron_saved; // offsets in NeuronPlan are relative to this
                    for (std::size_t j = lp.neurons.size(); j-- > 0;)
                    {
                        const NeuronPlan &np = lp.neurons[j];
                        float delta = g_out[b * lp.out + j];
                        if (!np.after_activation.empty())
                            backward_ops(np.after_activation, &delta, 1, base, nullptr);
                        const float z = buf.z[b * lp.out + j];
                        const float y = buf.ao ? buf.ao[b * lp.out + j] : buf.a[b * lp.out + j];
                        scalar_activation_backward(np.activation, &z, &y, &delta, 1);
                        if (!np.after_sum.empty())
                            backward_ops(np.after_sum, &delta, 1, base, nullptr);
                        if (!std::isfinite(delta))
                            throw std::overflow_error("Activation backward pass produced a nonfinite gradient");

                        // Recover what the aggregation saw.
                        std::size_t at = np.saved_offset;
                        for (std::size_t k = 0; k < np.before.size(); ++k)
                            at += np.before[k].saved_size(np.before_on_inputs[k] ? lp.in : 1);
                        const float *values = np.private_inputs ? base + at : row;
                        const float *w = np.weight_offset != npos ? params + np.weight_offset : nullptr;
                        float *g_values = scratch;  // gradient with respect to `values`
                        float *g_terms = scratch + lp.in;
                        float *terms = scratch + 2 * lp.in;
                        float bias_grad = delta;
                        const bool has_inputs = np.mode != NeuronSum::skip;
                        if (has_inputs)
                        {
                            std::fill(g_values, g_values + lp.in, 0.0f);
                            float *gw = np.weight_offset != npos ? grad + np.weight_offset : nullptr;
                            if (np.mode == NeuronSum::weighted || np.mode == NeuronSum::unweighted)
                            {
                                for (std::size_t k = 0; k < lp.in; ++k)
                                {
                                    if (gw)
                                        gw[k] += delta * values[k];
                                    g_values[k] = w && np.mode == NeuronSum::weighted ? delta * w[k] : delta;
                                }
                            }
                            else
                            {
                                for (std::size_t k = 0; k < lp.in; ++k)
                                    terms[k] = np.weighted_terms ? w[k] * values[k] : values[k];
                                // y without bias and before after_sum ops: recompute (cheap, exact).
                                const float aggregate = aggregations::forward(np.mode, terms, values, w, lp.in, np.aggregation_parameter);
                                NN_THREAD_LOCAL(std::vector<float>, gw_direct);
                                gw_direct.assign(lp.in, 0.0f);
                                aggregations::backward(np.mode, terms, values, w, lp.in, np.aggregation_parameter, aggregate, delta, g_terms,
                                                       g_values, gw_direct.data());
                                for (std::size_t k = 0; k < lp.in; ++k)
                                {
                                    if (np.weighted_terms)
                                    {
                                        g_values[k] += g_terms[k] * w[k];
                                        gw[k] += g_terms[k] * values[k] + gw_direct[k];
                                    }
                                    else
                                        g_values[k] += g_terms[k];
                                }
                            }
                        }
                        // before_sum operations in reverse: accumulator ops act on the bias path,
                        // input ops on the input gradient.
                        for (std::size_t k = np.before.size(); k-- > 0;)
                        {
                            const auto &op = np.before[k];
                            const std::size_t n = np.before_on_inputs[k] ? lp.in : 1;
                            const float *s = base + op.slot;
                            if (np.before_on_inputs[k])
                            {
                                if (has_inputs)
                                    attributes::backward(op, g_values, n, s, op.saves_output() ? s + n : nullptr);
                            }
                            else
                                attributes::backward(op, &bias_grad, 1, s, op.saves_output() ? s + 1 : nullptr);
                        }
                        if (np.bias_offset != npos)
                            grad[np.bias_offset] += bias_grad;
                        if (g_in && has_inputs)
                            for (std::size_t k = 0; k < lp.in; ++k)
                                g_in[b * lp.in + k] += g_values[k];
                    }
                }
            }

            if (g_in)
            {
                if (!lp.before.empty())
                    for (std::size_t b = 0; b < batch; ++b)
                        backward_ops(lp.before, g_in + b * lp.in, lp.in, buf.saved + b * saved_stride, nullptr);
                // The residual path skips the layer, including its before_sum attributes.
                if (g_res)
                    for (std::size_t i = 0; i < batch * lp.in; ++i)
                        g_in[i] += g_res[i];
                g_out = g_in;
            }
        }
    }

    inline void NeuralNetwork::forward(Span<const float> inputs, Span<float> outputs, Workspace &workspace) const
    {
        if (inputs.size() != m_plan->inputs)
            throw std::invalid_argument("The network input must match the input layer width");
        if (outputs.size() != m_plan->outputs)
            throw std::invalid_argument("The output span must match the output layer width");
        run(inputs.data(), 1, outputs.data(), workspace, false, {});
    }

    inline std::vector<float> NeuralNetwork::forward(std::vector<float> inputs) const
    {
        if (inputs.size() != m_plan->inputs)
            throw std::invalid_argument("The network input must match the input layer width");
        std::vector<float> outputs(m_plan->outputs);
        run(inputs.data(), 1, outputs.data(), runtime::thread_workspace(), false, {});
        return outputs;
    }

    inline void NeuralNetwork::forward_batch(Span<const float> inputs, std::size_t batch, Span<float> outputs,
                                             const runtime::ExecutionContext &context) const
    {
        if (inputs.size() != batch * m_plan->inputs || outputs.size() != batch * m_plan->outputs)
            throw std::invalid_argument("Batch inputs and outputs must match the network widths");
        // Rows are independent, so they split across threads; each thread runs a sub-batch
        // through the matrix kernels with its own workspace.
        double macs = 0.0;
        for (const auto &l : m_plan->layers)
            macs += double(l.in) * double(l.out);
        const std::size_t grain = context.min_items_per_thread
                                      ? context.min_items_per_thread
                                      : std::max<std::size_t>(1, static_cast<std::size_t>(2.0e5 / std::max(macs, 1.0)));
        const auto body = [&](std::size_t begin, std::size_t end) {
            run(inputs.data() + begin * m_plan->inputs, end - begin, outputs.data() + begin * m_plan->outputs,
                runtime::thread_workspace(), false, {});
        };
        if (context.max_threads == 1)
            body(0, batch);
        else
            runtime::parallel_for(batch, grain, body);
    }

    inline std::vector<std::vector<float>> NeuralNetwork::forward_batch(const std::vector<std::vector<float>> &inputs) const
    {
        std::vector<float> flat;
        flat.reserve(inputs.size() * m_plan->inputs);
        for (const auto &row : inputs)
        {
            if (row.size() != m_plan->inputs)
                throw std::invalid_argument("The network input must match the input layer width");
            flat.insert(flat.end(), row.begin(), row.end());
        }
        std::vector<float> out(inputs.size() * m_plan->outputs);
        forward_batch(flat, inputs.size(), out);
        std::vector<std::vector<float>> result(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i)
            result[i].assign(out.begin() + std::ptrdiff_t(i * m_plan->outputs), out.begin() + std::ptrdiff_t((i + 1) * m_plan->outputs));
        return result;
    }

    // ---- Training --------------------------------------------------------------------------

    inline double NeuralNetwork::gradient(const float *inputs, const float *targets, std::size_t batch, float *grad,
                                          const LossFunction &loss, Workspace &ws, bool stochastic) const
    {
        if (batch == 0 || !loss)
            throw std::invalid_argument("Differentiation requires a nonempty batch and loss function");
        const std::size_t n = m_plan->outputs;
        std::fill(grad, grad + m_params.size(), 0.0f);
        float *prediction = ws.buffer(detail::slot_prediction, batch * n);
        float *g = ws.buffer(detail::slot_loss_grad, batch * n);
        run(inputs, batch, prediction, ws, true, {stochastic ? &ws.rng() : nullptr});
        if (!std::all_of(prediction, prediction + batch * n, [](float v) { return std::isfinite(v); }))
            throw std::overflow_error("Forward pass produced nonfinite training outputs");

        // Built-in losses run as span kernels; other callbacks receive vectors.
        const auto *builtin = loss.target<losses::Builtin>();
        const auto *function = loss.target<LossResult (*)(const std::vector<float> &, const std::vector<float> &)>();
        const bool is_mse = function && *function == &mean_squared_error;
        double total = 0.0;
        const double inv_batch = 1.0 / double(batch);
        for (std::size_t b = 0; b < batch; ++b)
        {
            const float *p = prediction + b * n, *t = targets + b * n;
            float *gb = g + b * n;
            double value;
            if (builtin || is_mse)
                value = losses::compute(builtin ? builtin->kind : losses::Kind::mse, p, t, n, gb, builtin ? builtin->param : 0.0f);
            else
            {
                auto r = loss(std::vector<float>(p, p + n), std::vector<float>(t, t + n));
                if (r.output_gradient.size() != n)
                    throw std::invalid_argument("Loss must return a finite value and finite gradient matching the output width");
                value = r.loss;
                for (std::size_t i = 0; i < n; ++i)
                    gb[i] = static_cast<float>(r.output_gradient[i]);
            }
            if (!std::isfinite(value) || !std::all_of(gb, gb + n, [](float v) { return std::isfinite(v); }))
                throw std::invalid_argument("Loss must return a finite value and finite gradient matching the output width");
            total += value;
            for (std::size_t i = 0; i < n; ++i)
                gb[i] = static_cast<float>(gb[i] * inv_batch); // average over the batch
        }
        backward(g, batch, grad, ws);
        const double mean = total * inv_batch;
        if (!std::isfinite(mean) || !std::all_of(grad, grad + m_params.size(), [](float v) { return std::isfinite(v); }))
            throw std::overflow_error("Nonfinite batch loss or parameter gradient");
        return mean;
    }

    namespace detail
    {
        inline void flatten_batch(const std::vector<TrainingSample> &batch, std::size_t inputs, std::size_t outputs,
                                  std::vector<float> &x, std::vector<float> &t)
        {
            x.resize(batch.size() * inputs);
            t.resize(batch.size() * outputs);
            for (std::size_t b = 0; b < batch.size(); ++b)
            {
                const auto &s = batch[b];
                if (s.inputs.size() != inputs || s.targets.size() != outputs || !all_finite(s.inputs) || !all_finite(s.targets))
                    throw std::invalid_argument("Training inputs and targets must be finite and match the topology");
                std::copy(s.inputs.begin(), s.inputs.end(), x.begin() + std::ptrdiff_t(b * inputs));
                std::copy(s.targets.begin(), s.targets.end(), t.begin() + std::ptrdiff_t(b * outputs));
            }
        }
    }

    inline BatchGradient NeuralNetwork::differentiate(const std::vector<TrainingSample> &batch, const LossFunction &loss) const
    {
        if (batch.empty() || !loss)
            throw std::invalid_argument("Differentiation requires a nonempty batch and loss function");
        NN_THREAD_LOCAL(std::vector<float>, x);
        NN_THREAD_LOCAL(std::vector<float>, t);
        NN_THREAD_LOCAL(std::vector<float>, g);
        detail::flatten_batch(batch, m_plan->inputs, m_plan->outputs, x, t);
        g.resize(m_params.size());
        BatchGradient result;
        result.loss = gradient(x.data(), t.data(), batch.size(), g.data(), loss, runtime::thread_workspace());
        result.parameters.assign(g.begin(), g.end());
        return result;
    }

    inline double NeuralNetwork::train_batch(const std::vector<TrainingSample> &batch, const TrainingOptions &options)
    {
        if (!options.optimizer || !std::isfinite(options.learning_rate) || options.learning_rate <= 0.0)
            throw std::invalid_argument("Training requires an optimizer and a positive finite learning rate");
        if (batch.empty() || !options.loss)
            throw std::invalid_argument("Differentiation requires a nonempty batch and loss function");
        auto &ws = runtime::thread_workspace();
        if (options.seed)
            ws.seed(*options.seed);
        NN_THREAD_LOCAL(std::vector<float>, x);
        NN_THREAD_LOCAL(std::vector<float>, t);
        NN_THREAD_LOCAL(std::vector<float>, g);
        detail::flatten_batch(batch, m_plan->inputs, m_plan->outputs, x, t);
        g.resize(m_params.size());
        double loss = gradient(x.data(), t.data(), batch.size(), g.data(), options.loss, ws, options.stochastic);

        std::vector<double> gradient_values(g.begin(), g.end());
        if (options.l1 > 0.0 || options.l2 > 0.0)
            loss += regularization::add_penalty(m_params.data(), gradient_values.data(), m_params.size(), options.l1, options.l2,
                                                options.regularize_biases ? nullptr : m_plan->is_weight.data());
        if (options.clip_value > 0.0)
            regularization::clip_value(gradient_values.data(), gradient_values.size(), options.clip_value);
        if (options.clip_norm > 0.0)
            regularization::clip_norm(gradient_values.data(), gradient_values.size(), options.clip_norm);

        // The optimizer works on a copy so a rejected or failed update leaves the network unchanged.
        std::vector<float> updated = m_params;
        options.optimizer(updated, gradient_values, options.learning_rate);
        if (updated.size() != m_params.size() || !detail::all_finite(updated))
            throw std::invalid_argument("Optimizer must preserve the parameter count and return finite values");
        if (options.weight_decay > 0.0)
            for (std::size_t i = 0; i < updated.size(); ++i)
                if (options.regularize_biases || m_plan->is_weight[i])
                    updated[i] = static_cast<float>(updated[i] - options.learning_rate * options.weight_decay * updated[i]);
        if (options.constraint)
            options.constraint(Span<float>(updated.data(), updated.size()));
        m_params.swap(updated);
        return loss;
    }

    inline double NeuralNetwork::fit(const std::vector<TrainingSample> &data, std::size_t epochs, std::size_t batch_size,
                                     const TrainingOptions &options, std::uint32_t seed)
    {
        if (data.empty() || batch_size == 0)
            throw std::invalid_argument("fit() requires data and a positive batch size");
        std::mt19937 rng(seed);
        std::vector<std::size_t> order(data.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::vector<TrainingSample> batch;
        double epoch_loss = 0.0;
        for (std::size_t epoch = 0; epoch < epochs; ++epoch)
        {
            std::shuffle(order.begin(), order.end(), rng);
            double total = 0.0;
            for (std::size_t start = 0; start < order.size(); start += batch_size)
            {
                batch.clear();
                for (std::size_t i = start; i < std::min(order.size(), start + batch_size); ++i)
                    batch.push_back(data[order[i]]);
                total += train_batch(batch, options) * double(batch.size());
            }
            epoch_loss = total / double(data.size());
        }
        return epoch_loss;
    }

    // =====================================================================================
    // Level-1 model files
    // =====================================================================================
    //
    // Format: an 8-byte header ("NNMODEL" + version byte) followed by the NetworkConfig
    // fields in a fixed order, little-endian, IEEE 754 floats.
    //   Version 1: the original format, written when only original IDs are used.
    //   Version 2: the same layout; written when the network uses activation, attribute,
    //              aggregation or normalization IDs added in version 2, so older readers
    //              reject the file instead of failing on an unknown ID.
    namespace detail
    {
        inline constexpr char model_magic[] = "NNMODEL";
        static_assert(std::numeric_limits<unsigned char>::digits == 8, "Model format requires 8-bit bytes");
        static_assert(sizeof(float) == 4 && sizeof(double) == 8 && std::numeric_limits<float>::is_iec559 &&
                          std::numeric_limits<double>::is_iec559,
                      "Model format requires IEEE 754 float and double");
        static_assert(std::numeric_limits<int>::digits == 31 && std::numeric_limits<unsigned int>::digits == 32,
                      "Model format requires 32-bit int and unsigned int");

        template <typename Archive, typename Record>
        void model_fields(Archive &archive, Record &record);

        class ModelWriter
        {
        public:
            static constexpr bool reading = false;
            explicit ModelWriter(std::ostream &output) : m_output(output) {}

            template <typename... Fields>
            void operator()(const Fields &...values) { (field(values), ...); }

            template <typename UInt>
            void integer(UInt value)
            {
                unsigned char bytes[sizeof(UInt)];
                for (auto &byte : bytes)
                {
                    byte = static_cast<unsigned char>(value & 0xffu);
                    value = static_cast<UInt>(static_cast<std::uint64_t>(value) >> 8u); // 64-bit shift: valid for 1-byte types too
                }
                m_output.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
                if (!m_output)
                    throw std::runtime_error("Could not write model");
            }

        private:
            std::ostream &m_output;

            void count(std::size_t size)
            {
                if (size > std::numeric_limits<std::uint32_t>::max())
                    throw std::length_error("Model field is too large");
                integer(static_cast<std::uint32_t>(size));
            }

            void field(const std::string &value)
            {
                count(value.size());
                m_output.write(value.data(), static_cast<std::streamsize>(value.size()));
                if (!m_output)
                    throw std::runtime_error("Could not write model string");
            }

            template <typename T>
            void field(const std::vector<T> &values)
            {
                count(values.size());
                for (const auto &value : values)
                    field(value);
            }

            template <typename T>
            void field(const std::optional<T> &value)
            {
                field(value.has_value());
                if (value)
                    field(*value);
            }

            template <typename... Types>
            void field(const std::variant<Types...> &value)
            {
                field(static_cast<unsigned int>(value.index()));
                std::visit([&](const auto &item) { field(item); }, value);
            }

            template <typename T>
            void field(const T &value)
            {
                if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, char>)
                    integer(static_cast<unsigned char>(value));
                else if constexpr (std::is_integral_v<T> || std::is_enum_v<T>)
                    integer(static_cast<std::uint32_t>(value));
                else if constexpr (std::is_floating_point_v<T>)
                {
                    std::conditional_t<std::is_same_v<T, float>, std::uint32_t, std::uint64_t> bits;
                    std::memcpy(&bits, &value, sizeof(bits));
                    integer(bits);
                }
                else
                    model_fields(*this, value);
            }
        };

        class ModelReader
        {
        public:
            static constexpr bool reading = true;
            const ActivationRegistry &activations;

            ModelReader(std::istream &input, const ActivationRegistry &registry) : activations(registry), m_input(input) {}

            template <typename... Fields>
            void operator()(Fields &...values) { (field(values), ...); }

            template <typename UInt>
            UInt integer()
            {
                unsigned char bytes[sizeof(UInt)];
                m_input.read(reinterpret_cast<char *>(bytes), sizeof(bytes));
                if (!m_input)
                    throw std::runtime_error("Truncated model");
                UInt result = 0;
                for (std::size_t i = sizeof(bytes); i-- > 0;)
                    result = static_cast<UInt>((static_cast<std::uint64_t>(result) << 8u) | bytes[i]);
                return result;
            }

        private:
            std::istream &m_input;

            void field(std::string &value)
            {
                auto remaining = integer<std::uint32_t>();
                char buffer[4096];
                while (remaining > 0)
                {
                    const auto count = std::min(remaining, static_cast<std::uint32_t>(sizeof(buffer)));
                    m_input.read(buffer, count);
                    if (!m_input)
                        throw std::runtime_error("Truncated model string");
                    value.append(buffer, count);
                    remaining -= count;
                }
            }

            template <typename T>
            void field(std::vector<T> &values)
            {
                const auto count = integer<std::uint32_t>();
                // Grow with the decoded data so a bogus count in a short file cannot force a huge allocation.
                for (std::uint32_t i = 0; i < count; ++i)
                {
                    T value{};
                    field(value);
                    values.push_back(std::move(value));
                }
            }

            template <typename T>
            void field(std::optional<T> &value)
            {
                bool present = false;
                field(present);
                if (present)
                    field(value.emplace());
            }

            template <std::size_t I = 0, typename... Types>
            void read_alternative(std::variant<Types...> &value, unsigned int index)
            {
                if constexpr (I == sizeof...(Types))
                    throw std::runtime_error("Unknown model parameter type");
                else if (index == I)
                    field(value.template emplace<I>());
                else
                    read_alternative<I + 1>(value, index);
            }

            template <typename... Types>
            void field(std::variant<Types...> &value) { read_alternative(value, integer<std::uint32_t>()); }

            template <typename T>
            void field(T &value)
            {
                if constexpr (std::is_same_v<T, bool>)
                {
                    const auto byte = integer<unsigned char>();
                    if (byte > 1)
                        throw std::runtime_error("Invalid Boolean in model");
                    value = byte != 0;
                }
                else if constexpr (std::is_same_v<T, char>)
                {
                    const auto byte = integer<unsigned char>();
                    std::memcpy(&value, &byte, sizeof(value));
                }
                else if constexpr (std::is_same_v<T, int>)
                {
                    const std::int64_t bits = integer<std::uint32_t>();
                    value = static_cast<int>(bits <= std::numeric_limits<int>::max() ? bits : bits - (std::int64_t{1} << 32));
                }
                else if constexpr (std::is_same_v<T, unsigned int> || std::is_enum_v<T>)
                {
                    const auto bits = integer<std::uint32_t>();
                    if constexpr (std::is_enum_v<T>)
                        if (bits > static_cast<unsigned int>(std::numeric_limits<std::underlying_type_t<T>>::max()))
                            throw std::runtime_error("Invalid enum in model");
                    value = static_cast<T>(bits);
                }
                else if constexpr (std::is_floating_point_v<T>)
                {
                    const auto bits = integer<std::conditional_t<std::is_same_v<T, float>, std::uint32_t, std::uint64_t>>();
                    std::memcpy(&value, &bits, sizeof(value));
                }
                else
                    model_fields(*this, value);
            }
        };

        template <typename Archive, typename Record>
        void model_fields(Archive &archive, Record &record)
        {
            using Type = std::remove_const_t<Record>;
            if constexpr (std::is_same_v<Type, NetworkConfig>)
                archive(record.inputs_normalization, record.inputs_normalization_extra_parameters, record.outputs_normalization,
                        record.outputs_normalization_extra_parameters, record.n_inputs, record.n_outputs, record.layers);
            else if constexpr (std::is_same_v<Type, LayerConfig>)
                archive(record.neuron_count, record.has_weights, record.has_bias, record.activation, record.special_attributes, record.neurons);
            else if constexpr (std::is_same_v<Type, Neuron>)
                archive(record.weights, record.bias, record.has_weights, record.has_bias, record.activation, record.special_attributes);
            else if constexpr (std::is_same_v<Type, SpecialAttribute>)
                archive(record.is_native, record.id, record.parameters, record.phase, record.sum);
            else if constexpr (std::is_same_v<Type, ActivationConfig>)
            {
                archive(record.is_native, record.index, record.extra_parameters, record.external_name);
                if constexpr (Archive::reading)
                {
                    if (!record.is_native)
                    {
                        const auto match = archive.activations.find(record.external_name);
                        if (record.external_name.empty() || match == archive.activations.end())
                            throw std::invalid_argument("Missing registered activation: " + record.external_name);
                        record.external_function = match->second.forward;
                        record.external_backward = match->second.backward;
                    }
                }
            }
        }

        inline void require_named_activation(const ActivationConfig &activation)
        {
            if (!activation.is_native && activation.external_name.empty())
                throw std::invalid_argument("Set external_name before saving a custom activation");
        }
    }

    inline void NeuralNetwork::save(std::ostream &output) const
    {
        const NetworkConfig config = get_network();
        for (const auto &layer : config.layers)
        {
            if (layer.activation)
                detail::require_named_activation(*layer.activation);
            for (const auto &neuron : layer.neurons)
                detail::require_named_activation(neuron.activation);
        }
        output.write(detail::model_magic, 7);
        output.put(m_plan->version2 ? '\x02' : '\x01');
        detail::ModelWriter writer(output);
        writer(config);
    }

    inline NeuralNetwork NeuralNetwork::load(std::istream &input, const ActivationRegistry &activations)
    {
        char header[8];
        if (!input.read(header, 8) || std::memcmp(header, detail::model_magic, 7) != 0 || (header[7] != 1 && header[7] != 2))
            throw std::runtime_error("Unrecognized model format or version");
        detail::ModelReader reader(input, activations);
        NetworkConfig config;
        reader(config);
        return NeuralNetwork(std::move(config));
    }

    // =====================================================================================
    // Tensor (Levels 2-4)
    // =====================================================================================
    //
    // A Tensor is a cheap handle (shared pointer) to an n-dimensional array of float32
    // values described by a shape, element strides and an offset into shared storage.
    //
    // Ownership: storage is either owned (allocated by the library and freed when the last
    // tensor using it goes away) or borrowed (Tensor::borrow wraps memory the caller keeps
    // alive). Views - reshape of contiguous data, transpose, permute, slice, expand - share
    // storage and copy nothing; clone() and contiguous() copy.
    //
    // Copying a Tensor copies the handle, so both refer to the same values. This is how
    // modules share parameters.
    using Shape = std::vector<std::size_t>;

    class Tensor;

    namespace autograd
    {
        // A recorded operation: its inputs and a function from the output gradient to the
        // input gradients (one per input; an undefined Tensor means "no gradient").
        struct Node
        {
            const char *name = "";
            std::vector<Tensor> inputs;
            std::function<std::vector<Tensor>(const Tensor &grad_output)> backward;
        };

        inline bool &grad_mode()
        {
            thread_local bool enabled = true;
            return enabled;
        }

        // True when operations record the graph needed for backward().
        inline bool is_grad_enabled() { return grad_mode(); }

        // Disables recording in the current thread until destroyed (for inference).
        class NoGradGuard
        {
        public:
            NoGradGuard() : m_previous(grad_mode()) { grad_mode() = false; }
            ~NoGradGuard() { grad_mode() = m_previous; }
            NoGradGuard(const NoGradGuard &) = delete;
            NoGradGuard &operator=(const NoGradGuard &) = delete;

        private:
            bool m_previous;
        };
    }

    namespace detail
    {
        // Caches freed float buffers per thread so repeated tensor operations of the same
        // sizes reuse memory instead of calling the allocator. Buffers are grouped by
        // capacity rounded up to a power of two.
        class BufferPool
        {
        public:
            static BufferPool &local()
            {
                NN_THREAD_LOCAL(BufferPool, pool);
                return pool;
            }

            // False before the calling thread's pool exists and after it is destroyed, so
            // storage released during thread exit does not touch a destroyed pool.
            static bool &alive()
            {
                thread_local bool value = false; // trivially destructible
                return value;
            }

            BufferPool() { alive() = true; }
            ~BufferPool() { alive() = false; }

            std::vector<float> take(std::size_t n)
            {
                const std::size_t bucket = bucket_of(n);
                auto &list = m_free[bucket];
                if (!list.empty())
                {
                    std::vector<float> v = std::move(list.back());
                    list.pop_back();
                    m_cached -= v.capacity();
                    v.resize(n);
                    return v;
                }
                std::vector<float> v;
                v.reserve(std::size_t{1} << bucket);
                v.resize(n);
                return v;
            }

            void give(std::vector<float> &&v)
            {
                if (v.capacity() == 0 || m_cached + v.capacity() > limit())
                    return;
                const std::size_t bucket = bucket_of(v.capacity());
                if ((std::size_t{1} << bucket) != v.capacity())
                    return; // not one of ours
                m_cached += v.capacity();
                m_free[bucket].push_back(std::move(v));
            }

            // Largest number of floats kept per thread (64 MiB).
            static std::size_t limit() { return std::size_t{16} << 20; }

        private:
            static std::size_t bucket_of(std::size_t n)
            {
                std::size_t b = 0;
                while ((std::size_t{1} << b) < n)
                    ++b;
                return b;
            }
            std::vector<std::vector<std::vector<float>>> m_free = std::vector<std::vector<std::vector<float>>>(64); // per bucket
            std::size_t m_cached = 0;
        };

        struct Storage
        {
            std::vector<float> owned; // empty when borrowed
            float *data = nullptr;
            std::size_t size = 0;
            Device device{};
            void (*release)(float *, std::size_t, Device, void *) = nullptr;
            void *context = nullptr;

            explicit Storage(std::size_t n) : owned(BufferPool::local().take(n)), data(owned.data()), size(n) {}
            Storage(float *borrowed, std::size_t n) : data(borrowed), size(n) {}
            ~Storage()
            {
                if (release)
                    release(data, size, device, context);
                if (!owned.empty() && BufferPool::alive())
                    BufferPool::local().give(std::move(owned));
            }
            Storage(const Storage &) = delete;
            Storage &operator=(const Storage &) = delete;
        };

        struct TensorImpl
        {
            std::shared_ptr<Storage> storage;
            std::size_t offset = 0;
            Shape shape;
            std::vector<std::ptrdiff_t> strides;
            bool requires_grad = false;
            std::shared_ptr<TensorImpl> grad;            // accumulated gradient (leaves)
            std::shared_ptr<autograd::Node> node;        // operation that produced this tensor
        };

        inline std::size_t numel(const Shape &shape)
        {
            std::size_t n = 1;
            for (auto d : shape)
                n *= d;
            return n;
        }

        inline std::vector<std::ptrdiff_t> contiguous_strides(const Shape &shape)
        {
            std::vector<std::ptrdiff_t> strides(shape.size());
            std::ptrdiff_t s = 1;
            for (std::size_t i = shape.size(); i-- > 0;)
                strides[i] = s, s *= std::ptrdiff_t(shape[i]);
            return strides;
        }

        inline std::string shape_string(const Shape &shape)
        {
            std::string s = "[";
            for (std::size_t i = 0; i < shape.size(); ++i)
                s += (i ? ", " : "") + std::to_string(shape[i]);
            return s + "]";
        }
    }

    class Tensor
    {
    public:
        Tensor() = default;

        // A new owned tensor filled with `value`.
        explicit Tensor(const Shape &shape, float value = 0.0f) : Tensor(empty(shape)) { fill(value); }

        // ---- Creation ----------------------------------------------------------------------
        // Owned tensor with unspecified contents (fastest; for outputs that are overwritten).
        static Tensor empty(const Shape &shape)
        {
            Tensor t;
            t.m = std::make_shared<detail::TensorImpl>();
            t.m->storage = std::make_shared<detail::Storage>(std::max<std::size_t>(detail::numel(shape), 1));
            t.m->shape = shape;
            t.m->strides = detail::contiguous_strides(shape);
            return t;
        }
        static Tensor zeros(const Shape &shape) { return Tensor(shape, 0.0f); }
        static Tensor ones(const Shape &shape) { return Tensor(shape, 1.0f); }
        static Tensor full(const Shape &shape, float value) { return Tensor(shape, value); }
        static Tensor scalar(float value) { return Tensor(Shape{}, value); }
        static Tensor empty(const Shape &shape, Device device);
        static Tensor zeros(const Shape &shape, Device device) { return empty(shape, device).fill(0.0f); }
        static Tensor ones(const Shape &shape, Device device) { return empty(shape, device).fill(1.0f); }
        static Tensor full(const Shape &shape, float value, Device device) { return empty(shape, device).fill(value); }
        static Tensor empty_like(const Tensor &t) { return empty(t.shape(), t.device()); }
        static Tensor zeros_like(const Tensor &t) { return zeros(t.shape(), t.device()); }
        Tensor to(Device destination) const;

        // Copies `values` (row-major) into a new tensor of `shape`.
        static Tensor from(const Shape &shape, const std::vector<float> &values)
        {
            if (values.size() != detail::numel(shape))
                throw std::invalid_argument("Tensor::from: " + std::to_string(values.size()) + " values for shape " + detail::shape_string(shape));
            Tensor t = empty(shape);
            std::copy(values.begin(), values.end(), t.data());
            return t;
        }
        static Tensor from(const std::vector<float> &values) { return from({values.size()}, values); }

        // 0, 1, ..., n - 1
        static Tensor arange(std::size_t n)
        {
            Tensor t = empty({n});
            for (std::size_t i = 0; i < n; ++i)
                t.data()[i] = float(i);
            return t;
        }

        // Wraps caller-owned memory without copying. The caller keeps `data` alive and
        // unchanged in size for as long as any tensor uses it.
        static Tensor borrow(float *data, const Shape &shape)
        {
            Tensor t;
            t.m = std::make_shared<detail::TensorImpl>();
            t.m->storage = std::make_shared<detail::Storage>(data, detail::numel(shape));
            t.m->shape = shape;
            t.m->strides = detail::contiguous_strides(shape);
            return t;
        }

        // Samples from N(mean, stddev^2) or U(lower, upper).
        static Tensor randn(const Shape &shape, std::mt19937 &rng, float mean = 0.0f, float stddev = 1.0f)
        {
            Tensor t = empty(shape);
            initializers::normal(mean, stddev)(rng, t.data(), 1, t.numel());
            return t;
        }
        static Tensor rand(const Shape &shape, std::mt19937 &rng, float lower = 0.0f, float upper = 1.0f)
        {
            Tensor t = empty(shape);
            initializers::uniform(lower, upper)(rng, t.data(), 1, t.numel());
            return t;
        }

        // ---- Inspection --------------------------------------------------------------------
        bool defined() const { return static_cast<bool>(m); }
        const Shape &shape() const { return impl().shape; }
        std::size_t dim() const { return impl().shape.size(); }
        // Size of one axis; negative axes count from the end.
        std::size_t size(int axis) const { return impl().shape[normalize_axis(axis)]; }
        std::size_t numel() const { return detail::numel(impl().shape); }
        const std::vector<std::ptrdiff_t> &strides() const { return impl().strides; }
        std::size_t offset() const { return impl().offset; }
        bool is_contiguous() const
        {
            const auto &s = impl();
            std::ptrdiff_t expected = 1;
            for (std::size_t i = s.shape.size(); i-- > 0;)
            {
                if (s.shape[i] != 1 && s.strides[i] != expected)
                    return false;
                expected *= std::ptrdiff_t(s.shape[i]);
            }
            return true;
        }
        // Pointer to the first element. Index with strides() unless is_contiguous().
        Device device() const { return impl().storage->device; }
        float *device_ptr() const
        {
            const auto &t = impl();
            return t.offset ? t.storage->data + t.offset : t.storage->data;
        }
        float *data() const
        {
            const auto &t = impl();
            if (!t.storage->device.is_cpu())
                throw std::logic_error("Tensor::data() on a " + t.storage->device.str() + " tensor; use to(nn::Device::cpu()) or device_ptr()");
            return t.offset ? t.storage->data + t.offset : t.storage->data;
        }
        // True when both tensors use the same storage.
        bool shares_storage(const Tensor &other) const { return defined() && other.defined() && m->storage == other.m->storage; }
        // Identity of the underlying tensor object (equal for copies of this handle).
        const void *id() const { return m.get(); }

        // Value of a one-element tensor.
        float item() const;

        // Element at a multi-index.
        float at(std::initializer_list<std::size_t> index) const { return data()[offset_of(index)]; }
        float &at(std::initializer_list<std::size_t> index) { return data()[offset_of(index)]; }

        // All values in row-major order.
        std::vector<float> to_vector() const;

        // ---- Values (these do not record gradients) ----------------------------------------
        Tensor &fill(float value);
        // Copies values from `source` (same number of elements, row-major order).
        Tensor &copy_from(const Tensor &source);

        // ---- Autograd ----------------------------------------------------------------------
        // Marks a leaf tensor as trainable (true): backward() will accumulate its gradient.
        Tensor &requires_grad(bool value)
        {
            if (impl().node && !value)
                throw std::invalid_argument("Cannot clear requires_grad on a computed tensor; use detach()");
            m->requires_grad = value;
            return *this;
        }
        bool requires_grad() const { return defined() && m->requires_grad; }
        bool is_leaf() const { return !impl().node; }
        // Accumulated gradient (undefined until backward() reaches this tensor).
        Tensor grad() const
        {
            Tensor g;
            g.m = impl().grad;
            return g;
        }
        void set_grad(const Tensor &g)
        {
            if (g.defined() && (g.device() != device() || g.shape() != shape()))
                throw std::invalid_argument("Tensor::set_grad: expected a gradient with the tensor's shape and device");
            impl().grad = g.m;
        }
        void zero_grad() { impl().grad.reset(); }
        const std::shared_ptr<autograd::Node> &node() const { return impl().node; }

        // Backpropagates from this tensor. `gradient` defaults to 1 for a one-element tensor.
        void backward(const Tensor &gradient = {}) const;

        // Same values and storage, without gradient history.
        Tensor detach() const
        {
            Tensor t;
            t.m = std::make_shared<detail::TensorImpl>();
            t.m->storage = impl().storage;
            t.m->offset = impl().offset;
            t.m->shape = impl().shape;
            t.m->strides = impl().strides;
            return t;
        }

        // ---- Views and copies (record gradients) ------------------------------------------
        Tensor contiguous() const;
        Tensor clone() const;
        Tensor reshape(const Shape &shape) const;  // a view when contiguous, otherwise a copy; one size may be 0 = "infer"
        Tensor flatten() const { return reshape({numel()}); }
        Tensor transpose(int a, int b) const;
        Tensor permute(const std::vector<int> &order) const;
        Tensor slice(int axis, std::size_t start, std::size_t end, std::size_t step = 1) const;
        Tensor select(int axis, std::size_t index) const; // slice and drop the axis
        Tensor unsqueeze(int axis) const;
        Tensor squeeze(int axis) const;
        Tensor expand(const Shape &shape) const; // broadcast view (stride 0) of size-1 axes

        // Shared implementation access for library code.
        detail::TensorImpl &impl() const
        {
            if (!m)
                throw std::logic_error("Operation on an undefined tensor");
            return *m;
        }
        std::size_t normalize_axis(int axis) const
        {
            const int d = int(dim());
            if (axis < -d || axis >= d)
                throw std::out_of_range("Axis " + std::to_string(axis) + " out of range for a " + std::to_string(d) + "-d tensor");
            return std::size_t(axis < 0 ? axis + d : axis);
        }

        // Calls fn(element&) for every element in row-major order.
        template <typename Fn>
        void for_each_element(Fn &&fn) const
        {
            const auto &s = impl();
            float *base = data();
            if (is_contiguous())
            {
                for (std::size_t i = 0, n = numel(); i < n; ++i)
                    fn(base[i]);
                return;
            }
            const std::size_t d = s.shape.size();
            std::vector<std::size_t> index(d, 0);
            for (std::size_t i = 0, n = numel(); i < n; ++i)
            {
                std::ptrdiff_t off = 0;
                for (std::size_t k = 0; k < d; ++k)
                    off += std::ptrdiff_t(index[k]) * s.strides[k];
                fn(base[off]);
                for (std::size_t k = d; k-- > 0;)
                {
                    if (++index[k] < s.shape[k])
                        break;
                    index[k] = 0;
                }
            }
        }

        // Builds a view of this tensor's storage (used by view operations).
        Tensor make_view(const Shape &shape, const std::vector<std::ptrdiff_t> &strides, std::size_t offset) const
        {
            if (!device().is_cpu() && shape.size() > 8)
                throw std::invalid_argument("Device tensors support at most 8 axes");
            Tensor t;
            t.m = std::make_shared<detail::TensorImpl>();
            t.m->storage = impl().storage;
            t.m->offset = offset;
            t.m->shape = shape;
            t.m->strides = strides;
            return t;
        }

    private:
        std::shared_ptr<detail::TensorImpl> m;

        std::size_t offset_of(std::initializer_list<std::size_t> index) const
        {
            if (index.size() != dim())
                throw std::invalid_argument("Index rank does not match the tensor");
            std::ptrdiff_t off = 0;
            std::size_t k = 0;
            for (auto i : index)
            {
                if (i >= impl().shape[k])
                    throw std::out_of_range("Tensor index out of range");
                off += std::ptrdiff_t(i) * impl().strides[k++];
            }
            return std::size_t(off);
        }
    };

    namespace backend
    {
        enum class BinaryOp : std::uint8_t { add, sub, mul, div, maximum, minimum, greater_equal, mul_complement, less_equal };
        enum class UnaryOp : std::uint8_t { add_scalar, mul_scalar, pow, log, sqrt, reciprocal, clamp, zero_mask };

        struct Indices { virtual ~Indices() = default; };

        struct ConvGeometry
        {
            std::size_t channels, height, width, kh, kw, oh, ow, stride, padding, dilation;
        };

        class Kernels
        {
        public:
            virtual ~Kernels() = default;
            virtual std::shared_ptr<detail::Storage> allocate(Device device, std::size_t count) = 0;
            virtual void copy(const Tensor &dst, const Tensor &src) = 0;
            virtual void transfer(const Tensor &dst, const Tensor &src) = 0;
            virtual void fill(const Tensor &dst, float value) = 0;
            virtual void binary(BinaryOp op, const Tensor &a, const Tensor &b, const Tensor &out) = 0;
            virtual void unary(UnaryOp op, const Tensor &x, const Tensor &out, float p0, float p1) = 0;
            virtual void unary_backward(UnaryOp op, const Tensor &x, const Tensor &y, const Tensor &g,
                                        const Tensor &gx, float p0, float p1) = 0;
            virtual void sum_to(const Tensor &g, const Tensor &out) = 0;
            virtual void add_into(const Tensor &dst, const Tensor &src) = 0;
            virtual void masked_fill(const Tensor &x, const Tensor &mask, float value, const Tensor &out) = 0;
            virtual float item(const Tensor &x) = 0;
            virtual void upload_small(const Tensor &dst, const float *values) = 0;
            virtual void activation(unsigned id, const Tensor &x, const Tensor &y, const Tensor &params) = 0;
            virtual void activation_backward(unsigned id, const Tensor &x, const Tensor &y, const Tensor &g,
                                             const Tensor &gx, const Tensor &params, const Tensor &gp) = 0;
            virtual void step(const Tensor &x, const Tensor &y, float threshold, bool sign) = 0;
            virtual void step_backward(const Tensor &x, const Tensor &g, const Tensor &gx, float threshold,
                                       unsigned surrogate, float k, bool sign) = 0;
            virtual void layer_activation(unsigned id, const Tensor &x, const Tensor &y) = 0;
            virtual void layer_activation_backward(unsigned id, const Tensor &y, const Tensor &gx) = 0;
            virtual void sum_axis(const Tensor &x, std::size_t outer, std::size_t n, std::size_t inner, const Tensor &out) = 0;
            virtual std::shared_ptr<Indices> max_axis(const Tensor &x, std::size_t outer, std::size_t n,
                                                      std::size_t inner, bool minimum, const Tensor &out) = 0;
            virtual void max_axis_backward(const Indices &indices, const Tensor &g, std::size_t n,
                                           std::size_t inner, const Tensor &gx) = 0;
            virtual std::vector<std::size_t> argmax_rows(const Tensor &x) = 0;
            virtual void gemm(std::size_t m, std::size_t n, std::size_t k, cpu::MatrixView a, cpu::MatrixView b,
                              float *c, std::size_t ldc, float beta, Device device) = 0;
            virtual void gather_rows(const Tensor &x, const std::vector<std::size_t> &rows, std::size_t width, const Tensor &out) = 0;
            virtual void scatter_add_rows(const Tensor &dst, const std::vector<std::size_t> &rows, std::size_t width, const Tensor &src) = 0;
            virtual void dropout_mask(const Tensor &mask, float p, std::mt19937 &rng) = 0;
            virtual void rope(const Tensor &x, std::size_t start, float base, bool inverse, const Tensor &y) = 0;
            virtual void fill_causal_mask(const Tensor &mask) = 0;
            virtual void loss(losses::Kind kind, float param, const Tensor &x, const Tensor &t, std::size_t width,
                              const Tensor &out, const Tensor &grad) = 0;
            virtual void class_loss(const Tensor &logits, const std::vector<std::size_t> &targets, float smoothing,
                                    std::size_t ignore_index, bool nll, const Tensor &out, const Tensor &grad) = 0;
            virtual void optimizer_update(const optimizers::Settings &settings, std::uint64_t step, const Tensor &w,
                                          const Tensor &g, const Tensor &m, const Tensor &v, const Tensor &extra, double lr) = 0;
            virtual void clip_total_norm(const std::vector<Tensor> &grads, double max_norm) = 0;
            virtual void normalize(const Tensor &x, const Tensor &gamma, const Tensor &beta, float eps, bool rms,
                                   const Tensor &y, const Tensor &normalized, const Tensor &rstd) = 0;
            virtual void normalize_backward(const Tensor &x, const Tensor &normalized, const Tensor &rstd, const Tensor &gamma,
                                            const Tensor &g, bool rms, const Tensor &gx, const Tensor &ggamma, const Tensor &gbeta) = 0;
            virtual void im2col(const float *x, const ConvGeometry &shape, float *cols, Device device) = 0;
            virtual void col2im(const float *cols, const ConvGeometry &shape, float *x, Device device) = 0;
            virtual std::shared_ptr<Indices> pool(const Tensor &x, const ConvGeometry &shape, bool average, const Tensor &out) = 0;
            virtual void pool_backward(const Tensor &g, const ConvGeometry &shape, bool average, const Indices &indices,
                                       const Tensor &gx) = 0;
        };

        inline std::atomic<Kernels *> &device_backend(Device::Type type)
        {
            static std::atomic<Kernels *> table[2]{};
            const auto index = static_cast<std::size_t>(type);
            if (index >= 2)
                throw std::invalid_argument("Unknown device type");
            return table[index];
        }

        inline void register_kernels(Device::Type type, Kernels *kernels)
        {
            device_backend(type).store(kernels, std::memory_order_release);
        }

        inline Kernels &kernels(Device device)
        {
            auto *k = device_backend(device.type).load(std::memory_order_acquire);
            if (!k)
                throw std::invalid_argument("No backend for " + device.str() + "; include nn_cuda.hpp");
            return *k;
        }
    }

    namespace detail
    {
        inline Device common_device(const char *op, std::initializer_list<const Tensor *> operands)
        {
            const Tensor *first = nullptr;
            for (const Tensor *operand : operands)
            {
                if (!operand || !operand->defined())
                    continue;
                if (first && first->device() != operand->device())
                    throw std::invalid_argument(std::string(op) + ": tensors on " + first->device().str() +
                                                " and " + operand->device().str());
                first = operand;
            }
            return first ? first->device() : Device::cpu();
        }
    }

    inline Tensor Tensor::empty(const Shape &shape, Device device)
    {
        if (device.is_cpu())
            return empty(shape);
        auto &kernels = backend::kernels(device);
        if (shape.size() > 8)
            throw std::invalid_argument("Device tensors support at most 8 axes");
        Tensor t;
        t.m = std::make_shared<detail::TensorImpl>();
        t.m->storage = kernels.allocate(device, detail::numel(shape));
        t.m->shape = shape;
        t.m->strides = detail::contiguous_strides(shape);
        return t;
    }

    inline Tensor &Tensor::fill(float value)
    {
        if (device().is_cpu())
            for_each_element([&](float &x) { x = value; });
        else
            backend::kernels(device()).fill(*this, value);
        return *this;
    }

    inline Tensor &Tensor::copy_from(const Tensor &source)
    {
        if (source.numel() != numel())
            throw std::invalid_argument("copy_from: element counts differ");
        const Device dst = device(), src = source.device();
        if (src == dst)
        {
            if (dst.is_cpu())
            {
                const Tensor contiguous = source.contiguous();
                const float *p = contiguous.data();
                for_each_element([&](float &x) { x = *p++; });
            }
            else
                backend::kernels(dst).copy(*this, source);
            return *this;
        }

        if (!src.is_cpu() && !dst.is_cpu())
            detail::common_device("copy_from", {this, &source});
        auto &kernels = backend::kernels(dst.is_cpu() ? src : dst);
        const Tensor contiguous = source.contiguous();
        if (is_contiguous())
            kernels.transfer(*this, contiguous);
        else
        {
            Tensor staging = empty(shape(), dst);
            kernels.transfer(staging, contiguous);
            copy_from(staging);
        }
        return *this;
    }

    inline float Tensor::item() const
    {
        if (numel() != 1)
            throw std::invalid_argument("item() requires a tensor with one element");
        return device().is_cpu() ? data()[0] : backend::kernels(device()).item(*this);
    }

    inline std::vector<float> Tensor::to_vector() const
    {
        const Tensor c = device().is_cpu() ? contiguous() : to(Device::cpu());
        return std::vector<float>(c.data(), c.data() + c.numel());
    }

    // =====================================================================================
    // Autograd engine
    // =====================================================================================
    namespace autograd
    {
        // True when an operation on these inputs must record a node.
        inline bool needs_grad(std::initializer_list<const Tensor *> inputs)
        {
            if (!is_grad_enabled())
                return false;
            for (const Tensor *t : inputs)
                if (t && t->defined() && t->requires_grad())
                    return true;
            return false;
        }

        inline bool needs_grad(const std::vector<Tensor> &inputs)
        {
            if (!is_grad_enabled())
                return false;
            for (const auto &t : inputs)
                if (t.defined() && t.requires_grad())
                    return true;
            return false;
        }

        // Attaches a backward function to `output`. This is the extension point for custom
        // differentiable operations: compute the output however you like (inside a
        // NoGradGuard or with raw loops), then call record() with the inputs and a function
        // returning one gradient per input.
        inline Tensor record(Tensor output, const char *name, std::vector<Tensor> inputs,
                             std::function<std::vector<Tensor>(const Tensor &)> backward)
        {
            if (!needs_grad(inputs))
                return output;
            auto node = std::make_shared<Node>();
            node->name = name;
            node->inputs = std::move(inputs);
            node->backward = std::move(backward);
            output.impl().node = std::move(node);
            output.impl().requires_grad = true;
            return output;
        }

        // Reverse-mode differentiation from `root`. Gradients of leaf tensors that require
        // grad are added to their grad() (so repeated calls accumulate, as in gradient
        // accumulation); call zero_grad() between steps.
        inline void backward(const Tensor &root, const Tensor &seed = {})
        {
            if (!root.requires_grad())
                throw std::invalid_argument("backward() on a tensor that does not require grad");
            Tensor start = seed;
            if (!start.defined())
            {
                if (root.numel() != 1)
                    throw std::invalid_argument("backward() without a gradient requires a one-element tensor");
                start = Tensor::ones(root.shape(), root.device());
            }
            if (start.shape() != root.shape())
                throw std::invalid_argument("backward() gradient shape does not match the tensor");

            detail::common_device("backward", {&root, &start});

            // Topological order by iterative depth-first search. Tensor handles are kept so
            // leaf gradients can be stored; impl pointers identify tensors.
            std::vector<const Tensor *> order;
            std::unordered_map<const detail::TensorImpl *, int> state; // 1 = visiting, 2 = done
            std::vector<std::pair<const Tensor *, std::size_t>> stack{{&root, 0}};
            while (!stack.empty())
            {
                auto &[t, next] = stack.back();
                const detail::TensorImpl *impl = &t->impl();
                if (next == 0 && state[impl] == 2)
                {
                    stack.pop_back();
                    continue;
                }
                state[impl] = 1;
                if (impl->node && next < impl->node->inputs.size())
                {
                    const Tensor *child = &impl->node->inputs[next++];
                    if (child->requires_grad() && state[&child->impl()] == 0)
                        stack.push_back({child, 0});
                    continue;
                }
                state[impl] = 2;
                order.push_back(t);
                stack.pop_back();
            }

            std::unordered_map<const detail::TensorImpl *, Tensor> grads;
            grads[&root.impl()] = start;
            for (auto it = order.rbegin(); it != order.rend(); ++it)
            {
                Tensor t = **it;
                auto found = grads.find(&t.impl());
                if (found == grads.end())
                    continue;
                const Tensor g = found->second;
                grads.erase(found);
                if (!t.node())
                {
                    // Leaf: add to its persistent gradient.
                    const Tensor src = g.contiguous();
                    Tensor existing = t.grad();
                    if (!existing.defined())
                    {
                        Tensor copy = Tensor::empty_like(t);
                        copy.copy_from(src);
                        t.set_grad(copy);
                    }
                    else if (t.device().is_cpu())
                        for (std::size_t k = 0, n = existing.numel(); k < n; ++k)
                            existing.data()[k] += src.data()[k];
                    else
                        backend::kernels(t.device()).add_into(existing, src);
                    continue;
                }
                std::vector<Tensor> input_grads;
                {
                    // Backward functions compute with plain values; they do not build a graph.
                    NoGradGuard no_grad;
                    input_grads = t.node()->backward(g);
                }
                const auto &inputs = t.node()->inputs;
                for (std::size_t i = 0; i < inputs.size() && i < input_grads.size(); ++i)
                {
                    if (!input_grads[i].defined() || !inputs[i].requires_grad())
                        continue;
                    if (input_grads[i].shape() != inputs[i].shape())
                        throw std::logic_error(std::string("Gradient shape mismatch in backward of ") + t.node()->name);
                    if (input_grads[i].device() != inputs[i].device())
                        throw std::invalid_argument(std::string("Gradient device mismatch in backward of ") + t.node()->name +
                                                    ": got " + input_grads[i].device().str() + " for " + inputs[i].device().str());
                    const detail::TensorImpl *target = &inputs[i].impl();
                    auto existing = grads.find(target);
                    if (existing == grads.end())
                        grads.emplace(target, input_grads[i]);
                    else
                    {
                        // Sum gradients from several uses into a fresh contiguous tensor.
                        Tensor sum = Tensor::empty_like(inputs[i]);
                        const Tensor a = existing->second.contiguous(), b = input_grads[i].contiguous();
                        if (sum.device().is_cpu())
                            for (std::size_t k = 0, n = sum.numel(); k < n; ++k)
                                sum.data()[k] = a.data()[k] + b.data()[k];
                        else
                            backend::kernels(sum.device()).binary(backend::BinaryOp::add, a, b, sum);
                        existing->second = sum;
                    }
                }
            }
        }

        // Recomputes `fn` during backward instead of storing its intermediate tensors
        // (activation checkpointing). `fn` must be deterministic.
        inline Tensor checkpoint(const std::function<Tensor(const std::vector<Tensor> &)> &fn, const std::vector<Tensor> &inputs)
        {
            Tensor output;
            {
                NoGradGuard no_grad;
                output = fn(inputs);
            }
            return record(output.detach(), "checkpoint", inputs, [fn, inputs](const Tensor &g) {
                std::vector<Tensor> detached;
                for (const auto &x : inputs)
                {
                    Tensor d = x.detach();
                    d.requires_grad(x.requires_grad());
                    detached.push_back(d);
                }
                {
                    // Recompute with recording enabled, inside the outer backward pass.
                    struct EnableGrad
                    {
                        bool previous = grad_mode();
                        EnableGrad() { grad_mode() = true; }
                        ~EnableGrad() { grad_mode() = previous; }
                    } enable;
                    Tensor again = fn(detached);
                    if (again.requires_grad())
                        autograd::backward(again, g);
                }
                std::vector<Tensor> result;
                for (auto &d : detached)
                    result.push_back(d.requires_grad() ? d.grad() : Tensor());
                return result;
            });
        }
    }

    inline void Tensor::backward(const Tensor &gradient) const { autograd::backward(*this, gradient); }

    inline Tensor Tensor::to(Device destination) const
    {
        if (device() == destination)
            return *this;
        if (!device().is_cpu() && !destination.is_cpu())
            throw std::invalid_argument("Tensor::to: tensors on " + device().str() + " and " + destination.str());
        Tensor result = empty(shape(), destination);
        {
            autograd::NoGradGuard guard;
            result.copy_from(*this);
        }
        return autograd::record(result, "to", {*this}, [source = device()](const Tensor &g) {
            return std::vector<Tensor>{g.to(source)};
        });
    }

    // =====================================================================================
    // Elementwise machinery (broadcasting, strided iteration)
    // =====================================================================================
    namespace detail
    {
        // Broadcast shape of two shapes (NumPy rules); throws if incompatible.
        inline Shape broadcast_shape(const Shape &a, const Shape &b)
        {
            const std::size_t d = std::max(a.size(), b.size());
            Shape out(d);
            for (std::size_t i = 0; i < d; ++i)
            {
                const std::size_t x = i < d - a.size() ? 1 : a[i - (d - a.size())];
                const std::size_t y = i < d - b.size() ? 1 : b[i - (d - b.size())];
                if (x != y && x != 1 && y != 1)
                    throw std::invalid_argument("Shapes " + shape_string(a) + " and " + shape_string(b) + " do not broadcast");
                out[i] = x == 1 ? y : x;
            }
            return out;
        }

        // Strides of `t` when read as a tensor of `shape` (0 on broadcast axes).
        inline std::vector<std::ptrdiff_t> broadcast_strides(const Tensor &t, const Shape &shape)
        {
            std::vector<std::ptrdiff_t> s(shape.size(), 0);
            const std::size_t lead = shape.size() - t.dim();
            for (std::size_t i = 0; i < t.dim(); ++i)
                s[lead + i] = t.shape()[i] == 1 ? 0 : t.strides()[i];
            return s;
        }

        // Calls fn(offset_0, ..., offset_k-1, i) for each element of `shape` in row-major
        // order, where offset_j indexes operand j through its strides. The innermost axis
        // runs as a tight loop.
        template <std::size_t K, typename Fn>
        void strided_loop(const Shape &shape, const std::array<const std::vector<std::ptrdiff_t> *, K> &strides, Fn &&fn)
        {
            const std::size_t d = shape.size(), n = numel(shape);
            if (n == 0)
                return;
            if (d == 0)
            {
                std::array<std::ptrdiff_t, K> off{};
                fn(off, std::size_t{0}, std::size_t{1}, std::array<std::ptrdiff_t, K>{});
                return;
            }
            const std::size_t inner = shape[d - 1];
            std::array<std::ptrdiff_t, K> inner_stride{};
            for (std::size_t k = 0; k < K; ++k)
                inner_stride[k] = (*strides[k])[d - 1];
            std::vector<std::size_t> index(d, 0);
            std::array<std::ptrdiff_t, K> off{};
            for (std::size_t done = 0; done < n; done += inner)
            {
                fn(off, done, inner, inner_stride);
                // Advance the outer index (all axes but the last).
                for (std::size_t a = d - 1; a-- > 0;)
                {
                    ++index[a];
                    for (std::size_t k = 0; k < K; ++k)
                        off[k] += (*strides[k])[a];
                    if (index[a] < shape[a])
                        break;
                    for (std::size_t k = 0; k < K; ++k)
                        off[k] -= std::ptrdiff_t(index[a]) * (*strides[k])[a];
                    index[a] = 0;
                }
            }
        }

        // out = f(a, b) with broadcasting; returns a new contiguous tensor.
        template <typename F>
        Tensor binary_map(const Tensor &a, const Tensor &b, F f)
        {
            const Shape shape = a.shape() == b.shape() ? a.shape() : broadcast_shape(a.shape(), b.shape());
            Tensor out = Tensor::empty(shape);
            float *o = out.data();
            const float *pa = a.data(), *pb = b.data();
            if (a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous())
            {
                for (std::size_t i = 0, n = out.numel(); i < n; ++i)
                    o[i] = f(pa[i], pb[i]);
                return out;
            }
            const auto sa = broadcast_strides(a, shape), sb = broadcast_strides(b, shape);
            strided_loop<2>(shape, {&sa, &sb}, [&](const std::array<std::ptrdiff_t, 2> &off, std::size_t at, std::size_t count,
                                                   const std::array<std::ptrdiff_t, 2> &step) {
                const float *x = pa + off[0], *y = pb + off[1];
                for (std::size_t i = 0; i < count; ++i)
                    o[at + i] = f(x[std::ptrdiff_t(i) * step[0]], y[std::ptrdiff_t(i) * step[1]]);
            });
            return out;
        }

        // out = f(a) as a new contiguous tensor.
        template <typename F>
        Tensor unary_map(const Tensor &a, F f)
        {
            Tensor out = Tensor::empty(a.shape());
            float *o = out.data();
            const float *pa = a.data();
            if (a.is_contiguous())
            {
                for (std::size_t i = 0, n = out.numel(); i < n; ++i)
                    o[i] = f(pa[i]);
                return out;
            }
            const auto &sa = a.strides();
            strided_loop<1>(a.shape(), {&sa}, [&](const std::array<std::ptrdiff_t, 1> &off, std::size_t at, std::size_t count,
                                                  const std::array<std::ptrdiff_t, 1> &step) {
                for (std::size_t i = 0; i < count; ++i)
                    o[at + i] = f(pa[off[0] + std::ptrdiff_t(i) * step[0]]);
            });
            return out;
        }

        template <typename F>
        Tensor binary_values(const char *name, backend::BinaryOp op, const Tensor &a, const Tensor &b, F f)
        {
            const Device d = common_device(name, {&a, &b});
            if (d.is_cpu())
                return binary_map(a, b, f);
            const Shape shape = broadcast_shape(a.shape(), b.shape());
            Tensor out = Tensor::empty(shape, d);
            backend::kernels(d).binary(op, a.expand(shape), b.expand(shape), out);
            return out;
        }

        inline Tensor masked_values(const Tensor &x, const Tensor &mask, float value)
        {
            const Device d = common_device("masked_fill", {&x, &mask});
            if (d.is_cpu())
                return binary_map(x, mask, [value](float v, float m) { return m != 0.0f ? value : v; });
            const Shape shape = broadcast_shape(x.shape(), mask.shape());
            Tensor out = Tensor::empty(shape, d);
            backend::kernels(d).masked_fill(x.expand(shape), mask.expand(shape), value, out);
            return out;
        }

        // Sums `g` (a gradient of a broadcast result) down to `shape`.
        inline Tensor sum_to(const Tensor &g, const Shape &shape)
        {
            if (g.shape() == shape)
                return g;
            Tensor out = Tensor::zeros(shape, g.device());
            if (!g.device().is_cpu())
            {
                backend::kernels(g.device()).sum_to(g, out);
                return out;
            }
            const Shape &gs = g.shape();
            // Strides of `out` as seen from g's shape: 0 where out was broadcast.
            std::vector<std::ptrdiff_t> so(gs.size(), 0);
            const std::size_t lead = gs.size() - shape.size();
            const auto os = contiguous_strides(shape);
            for (std::size_t i = 0; i < shape.size(); ++i)
                so[lead + i] = shape[i] == 1 ? 0 : os[i];
            const auto &sg = g.strides();
            float *o = out.data();
            const float *pg = g.data();
            strided_loop<2>(gs, {&sg, &so}, [&](const std::array<std::ptrdiff_t, 2> &off, std::size_t, std::size_t count,
                                                const std::array<std::ptrdiff_t, 2> &step) {
                for (std::size_t i = 0; i < count; ++i)
                    o[off[1] + std::ptrdiff_t(i) * step[1]] += pg[off[0] + std::ptrdiff_t(i) * step[0]];
            });
            return out;
        }

        // Adds `src` into the (possibly strided) view `dst`, element by element.
        inline void add_into(const Tensor &dst, const Tensor &src)
        {
            const Device d = common_device("add_into", {&dst, &src});
            if (!d.is_cpu())
            {
                backend::kernels(d).add_into(dst, src);
                return;
            }
            const Tensor s = src.contiguous();
            const float *p = s.data();
            dst.for_each_element([&](float &x) { x += *p++; });
        }
    }

    // ---- View operations ------------------------------------------------------------------
    namespace detail
    {
        // Records a view's backward: the gradient is scattered into zeros shaped like the
        // input, through the same view transformation.
        inline Tensor record_view(Tensor out, const Tensor &input, const char *name, std::function<Tensor(const Tensor &)> same_view)
        {
            return autograd::record(out, name, {input}, [shape = input.shape(), same_view](const Tensor &g) {
                Tensor gx = Tensor::zeros(shape, g.device());
                add_into(same_view(gx), g);
                return std::vector<Tensor>{gx};
            });
        }
    }

    inline Tensor Tensor::contiguous() const
    {
        if (is_contiguous())
            return *this;
        return clone();
    }

    inline Tensor Tensor::clone() const
    {
        Tensor out = Tensor::empty_like(*this);
        if (device().is_cpu())
        {
            float *o = out.data();
            for_each_element([&](float &x) { *o++ = x; });
        }
        else
            backend::kernels(device()).copy(out, *this);
        return autograd::record(out, "clone", {*this}, [](const Tensor &g) { return std::vector<Tensor>{g}; });
    }

    inline Tensor Tensor::reshape(const Shape &requested) const
    {
        Shape shape = requested;
        std::size_t known = 1, infer = shape.size();
        for (std::size_t i = 0; i < shape.size(); ++i)
            if (shape[i] == 0 && numel() != 0)
            {
                if (infer != shape.size())
                    throw std::invalid_argument("reshape: only one size may be inferred");
                infer = i;
            }
            else
                known *= shape[i];
        if (infer != shape.size())
            shape[infer] = known ? numel() / known : 0;
        if (detail::numel(shape) != numel())
            throw std::invalid_argument("reshape: cannot view " + detail::shape_string(this->shape()) + " as " + detail::shape_string(shape));
        const Tensor source = contiguous();
        Tensor out = source.make_view(shape, detail::contiguous_strides(shape), source.offset());
        return autograd::record(out, "reshape", {*this}, [original = this->shape()](const Tensor &g) {
            return std::vector<Tensor>{g.contiguous().reshape(original)};
        });
    }

    inline Tensor Tensor::permute(const std::vector<int> &order) const
    {
        if (order.size() != dim())
            throw std::invalid_argument("permute: one axis per dimension required");
        Shape shape(dim());
        std::vector<std::ptrdiff_t> strides(dim());
        std::vector<bool> used(dim(), false);
        for (std::size_t i = 0; i < dim(); ++i)
        {
            const std::size_t a = normalize_axis(order[i]);
            if (used[a])
                throw std::invalid_argument("permute: repeated axis");
            used[a] = true;
            shape[i] = this->shape()[a];
            strides[i] = this->strides()[a];
        }
        Tensor out = make_view(shape, strides, offset());
        return detail::record_view(out, *this, "permute", [order](const Tensor &t) { return t.permute(order); });
    }

    inline Tensor Tensor::transpose(int a, int b) const
    {
        std::vector<int> order(dim());
        std::iota(order.begin(), order.end(), 0);
        std::swap(order[normalize_axis(a)], order[normalize_axis(b)]);
        return permute(order);
    }

    inline Tensor Tensor::slice(int axis_in, std::size_t start, std::size_t end, std::size_t step) const
    {
        const std::size_t axis = normalize_axis(axis_in);
        end = std::min(end, shape()[axis]);
        if (step == 0 || start > end)
            throw std::invalid_argument("slice: invalid range");
        Shape shape = this->shape();
        std::vector<std::ptrdiff_t> strides = this->strides();
        shape[axis] = (end - start + step - 1) / step;
        const std::size_t off = std::size_t(std::ptrdiff_t(offset()) + std::ptrdiff_t(start) * strides[axis]);
        strides[axis] *= std::ptrdiff_t(step);
        Tensor out = make_view(shape, strides, off);
        return detail::record_view(out, *this, "slice", [=](const Tensor &t) { return t.slice(int(axis), start, end, step); });
    }

    inline Tensor Tensor::select(int axis, std::size_t index) const
    {
        const std::size_t a = normalize_axis(axis);
        if (index >= shape()[a])
            throw std::out_of_range("select: index out of range");
        return slice(int(a), index, index + 1).squeeze(int(a));
    }

    inline Tensor Tensor::unsqueeze(int axis_in) const
    {
        const int d = int(dim()) + 1;
        const std::size_t axis = std::size_t(axis_in < 0 ? axis_in + d : axis_in);
        if (axis > dim())
            throw std::out_of_range("unsqueeze: axis out of range");
        Shape shape = this->shape();
        std::vector<std::ptrdiff_t> strides = this->strides();
        const std::ptrdiff_t s = axis < dim() ? strides[axis] * std::ptrdiff_t(shape[axis]) : 1;
        shape.insert(shape.begin() + std::ptrdiff_t(axis), 1);
        strides.insert(strides.begin() + std::ptrdiff_t(axis), s);
        Tensor out = make_view(shape, strides, offset());
        return detail::record_view(out, *this, "unsqueeze", [axis_in](const Tensor &t) { return t.unsqueeze(axis_in); });
    }

    inline Tensor Tensor::squeeze(int axis_in) const
    {
        const std::size_t axis = normalize_axis(axis_in);
        if (shape()[axis] != 1)
            throw std::invalid_argument("squeeze: axis size is not 1");
        Shape shape = this->shape();
        std::vector<std::ptrdiff_t> strides = this->strides();
        shape.erase(shape.begin() + std::ptrdiff_t(axis));
        strides.erase(strides.begin() + std::ptrdiff_t(axis));
        Tensor out = make_view(shape, strides, offset());
        return detail::record_view(out, *this, "squeeze", [axis](const Tensor &t) { return t.squeeze(int(axis)); });
    }

    inline Tensor Tensor::expand(const Shape &shape) const
    {
        if (shape.size() < dim())
            throw std::invalid_argument("expand: target has fewer dimensions");
        const auto strides = detail::broadcast_strides(*this, shape);
        const std::size_t lead = shape.size() - dim();
        for (std::size_t i = 0; i < dim(); ++i)
            if (this->shape()[i] != 1 && this->shape()[i] != shape[lead + i])
                throw std::invalid_argument("expand: only size-1 axes can grow");
        Tensor out = make_view(shape, strides, offset());
        return autograd::record(out, "expand", {*this}, [original = this->shape()](const Tensor &g) {
            return std::vector<Tensor>{detail::sum_to(g, original)};
        });
    }

    // =====================================================================================
    // Tensor operations (nn::ops)
    // =====================================================================================
    //
    // Every operation returns a new tensor and, when an input requires grad, records how
    // to compute input gradients. Operations accept non-contiguous inputs (views).
    namespace ops
    {
        // ---- Arithmetic with broadcasting -------------------------------------------------
        inline Tensor add(const Tensor &a, const Tensor &b)
        {
            Tensor out = detail::binary_values("add", backend::BinaryOp::add, a, b, [](float x, float y) { return x + y; });
            return autograd::record(out, "add", {a, b}, [sa = a.shape(), sb = b.shape()](const Tensor &g) {
                return std::vector<Tensor>{detail::sum_to(g, sa), detail::sum_to(g, sb)};
            });
        }

        inline Tensor sub(const Tensor &a, const Tensor &b)
        {
            Tensor out = detail::binary_values("sub", backend::BinaryOp::sub, a, b, [](float x, float y) { return x - y; });
            return autograd::record(out, "sub", {a, b}, [sa = a.shape(), sb = b.shape()](const Tensor &g) {
                Tensor neg;
                if (g.device().is_cpu())
                    neg = detail::unary_map(g, [](float v) { return -v; });
                else
                {
                    neg = Tensor::empty_like(g);
                    backend::kernels(g.device()).unary(backend::UnaryOp::mul_scalar, g, neg, -1.0f, 0.0f);
                }
                return std::vector<Tensor>{detail::sum_to(g, sa), detail::sum_to(neg, sb)};
            });
        }

        inline Tensor mul(const Tensor &a, const Tensor &b)
        {
            Tensor out = detail::binary_values("mul", backend::BinaryOp::mul, a, b, [](float x, float y) { return x * y; });
            return autograd::record(out, "mul", {a, b}, [a = a.detach(), b = b.detach()](const Tensor &g) {
                return std::vector<Tensor>{detail::sum_to(detail::binary_values("mul", backend::BinaryOp::mul, g, b, [](float u, float v) { return u * v; }), a.shape()),
                                           detail::sum_to(detail::binary_values("mul", backend::BinaryOp::mul, g, a, [](float u, float v) { return u * v; }), b.shape())};
            });
        }

        inline Tensor div(const Tensor &a, const Tensor &b)
        {
            Tensor out = detail::binary_values("div", backend::BinaryOp::div, a, b, [](float x, float y) { return x / y; });
            return autograd::record(out, "div", {a, b}, [a = a.detach(), b = b.detach(), out = out.detach()](const Tensor &g) {
                Tensor ga = detail::binary_values("div", backend::BinaryOp::div, g, b, [](float u, float v) { return u / v; });
                Tensor gb;
                if (g.device().is_cpu())
                    gb = detail::binary_map(ga, out, [](float u, float v) { return -u * v; });
                else
                {
                    Tensor neg = Tensor::empty_like(ga);
                    backend::kernels(g.device()).unary(backend::UnaryOp::mul_scalar, ga, neg, -1.0f, 0.0f);
                    gb = detail::binary_values("mul", backend::BinaryOp::mul, neg, out, [](float u, float v) { return u * v; });
                }
                return std::vector<Tensor>{detail::sum_to(ga, a.shape()), detail::sum_to(gb, b.shape())};
            });
        }

        inline Tensor maximum(const Tensor &a, const Tensor &b)
        {
            Tensor out = detail::binary_values("maximum", backend::BinaryOp::maximum, a, b, [](float x, float y) { return x >= y ? x : y; });
            return autograd::record(out, "maximum", {a, b}, [a = a.detach(), b = b.detach()](const Tensor &g) {
                Tensor mask = detail::binary_values("maximum", backend::BinaryOp::greater_equal, a, b, [](float x, float y) { return x >= y ? 1.0f : 0.0f; });
                Tensor ga = detail::binary_values("mul", backend::BinaryOp::mul, g, mask, [](float u, float m) { return u * m; });
                Tensor gb = detail::binary_values("mul_complement", backend::BinaryOp::mul_complement, g, mask, [](float u, float m) { return u * (1.0f - m); });
                return std::vector<Tensor>{detail::sum_to(ga, a.shape()), detail::sum_to(gb, b.shape())};
            });
        }

        inline Tensor minimum(const Tensor &a, const Tensor &b)
        {
            Tensor out = detail::binary_values("minimum", backend::BinaryOp::minimum, a, b, [](float x, float y) { return x <= y ? x : y; });
            return autograd::record(out, "minimum", {a, b}, [a = a.detach(), b = b.detach()](const Tensor &g) {
                Tensor mask = detail::binary_values("minimum", backend::BinaryOp::less_equal, a, b, [](float x, float y) { return x <= y ? 1.0f : 0.0f; });
                Tensor ga = detail::binary_values("mul", backend::BinaryOp::mul, g, mask, [](float u, float m) { return u * m; });
                Tensor gb = detail::binary_values("mul_complement", backend::BinaryOp::mul_complement, g, mask, [](float u, float m) { return u * (1.0f - m); });
                return std::vector<Tensor>{detail::sum_to(ga, a.shape()), detail::sum_to(gb, b.shape())};
            });
        }

        // Elementwise map with a known derivative: y = f(x), dy/dx = df(x, y).
        template <typename F, typename DF>
        Tensor map(const Tensor &x, const char *name, F f, DF df)
        {
            Tensor out = detail::unary_map(x, f);
            return autograd::record(out, name, {x}, [x = x.detach(), out = out.detach(), df](const Tensor &g) {
                const Tensor xc = x.contiguous(), gc = g.contiguous();
                Tensor gx = Tensor::empty(x.shape());
                for (std::size_t i = 0, n = gx.numel(); i < n; ++i)
                    gx.data()[i] = gc.data()[i] * df(xc.data()[i], out.data()[i]);
                return std::vector<Tensor>{gx};
            });
        }

        template <typename F, typename DF>
        Tensor map_builtin(const Tensor &x, const char *name, backend::UnaryOp op, float p0, float p1, F f, DF df)
        {
            if (x.device().is_cpu())
                return map(x, name, f, df);
            Tensor out = Tensor::empty_like(x);
            backend::kernels(x.device()).unary(op, x, out, p0, p1);
            return autograd::record(out, name, {x}, [x = x.detach(), y = out.detach(), op, p0, p1](const Tensor &g) {
                Tensor gx = Tensor::empty_like(x);
                backend::kernels(x.device()).unary_backward(op, x, y, g, gx, p0, p1);
                return std::vector<Tensor>{gx};
            });
        }

        inline Tensor add(const Tensor &a, float s) { return map_builtin(a, "add_scalar", backend::UnaryOp::add_scalar, s, 0.0f, [s](float x) { return x + s; }, [](float, float) { return 1.0f; }); }
        inline Tensor mul(const Tensor &a, float s) { return map_builtin(a, "mul_scalar", backend::UnaryOp::mul_scalar, s, 0.0f, [s](float x) { return x * s; }, [s](float, float) { return s; }); }
        inline Tensor neg(const Tensor &a) { return mul(a, -1.0f); }
        inline Tensor pow(const Tensor &a, float e)
        {
            return map_builtin(a, "pow", backend::UnaryOp::pow, e, 0.0f, [e](float x) { return std::pow(x, e); }, [e](float x, float) { return e * std::pow(x, e - 1.0f); });
        }
        inline Tensor log(const Tensor &a) { return map_builtin(a, "log", backend::UnaryOp::log, 0.0f, 0.0f, [](float x) { return std::log(x); }, [](float x, float) { return 1.0f / x; }); }
        inline Tensor sqrt(const Tensor &a)
        {
            return map_builtin(a, "sqrt", backend::UnaryOp::sqrt, 0.0f, 0.0f, [](float x) { return std::sqrt(x); }, [](float, float y) { return 0.5f / y; });
        }
        inline Tensor reciprocal(const Tensor &a)
        {
            return map_builtin(a, "reciprocal", backend::UnaryOp::reciprocal, 0.0f, 0.0f, [](float x) { return 1.0f / x; }, [](float, float y) { return -y * y; });
        }
        inline Tensor clamp(const Tensor &a, float lower, float upper)
        {
            return map_builtin(a, "clamp", backend::UnaryOp::clamp, lower, upper, [=](float x) { return std::min(std::max(x, lower), upper); },
                       [=](float x, float) { return x > lower && x < upper ? 1.0f : 0.0f; });
        }

        // ---- Activations (the same kernels as the Level-1 engine) -------------------------

        // Applies a scalar activation with fixed parameters (empty: the defaults).
        inline Tensor activation(const Tensor &x, unsigned id, const std::vector<float> &params = {})
        {
            if (activations::info(id).layer)
                throw std::invalid_argument("Use ops::softmax-style functions for layer activations");
            const auto r = activations::resolve(id, params);
            const Tensor xc = x.contiguous();
            if (!x.device().is_cpu())
            {
                auto &kernels = backend::kernels(x.device());
                Tensor pc = Tensor::empty({r.params.size()}, x.device());
                kernels.upload_small(pc, r.params.data());
                Tensor y = Tensor::empty_like(x);
                kernels.activation(id, xc, y, pc);
                return autograd::record(y, activations::info(id).name, {x}, [xc = xc.detach(), y = y.detach(), pc, id](const Tensor &g) {
                    Tensor gx = Tensor::empty_like(xc);
                    backend::kernels(xc.device()).activation_backward(id, xc, y, g.contiguous(), gx, pc, {});
                    return std::vector<Tensor>{gx};
                });
            }
            Tensor out = Tensor::empty(x.shape());
            activations::forward(id, xc.data(), out.data(), out.numel(), r.params.data(), r.params.size());
            return autograd::record(out, activations::info(id).name, {x}, [xc = xc.detach(), out = out.detach(), r](const Tensor &g) {
                const Tensor gc = g.contiguous();
                Tensor gx = Tensor::empty(xc.shape());
                activations::backward(r.id, xc.data(), out.data(), gc.data(), gx.data(), gx.numel(), r.params.data(), r.params.size());
                return std::vector<Tensor>{gx};
            });
        }

        // Applies a scalar activation whose parameters are a tensor (for example a trainable
        // PReLU slope). `params` holds the full resolved parameter list (see
        // activations::resolve); gradients flow to the first info(id).trainable entries.
        inline Tensor activation(const Tensor &x, unsigned id, const Tensor &params)
        {
            const auto &meta = activations::info(id);
            if (meta.layer)
                throw std::invalid_argument("Parametric activation must be a scalar activation");
            const Device device = detail::common_device("activation", {&x, &params});
            const Tensor pc = params.contiguous();
            if (!device.is_cpu())
            {
                if (pc.numel() < meta.min_params || pc.numel() > meta.max_params ||
                    (id == activation_id::piecewise_linear && pc.numel() && (pc.numel() < 4 || pc.numel() % 2)))
                    throw std::invalid_argument("Wrong parameter count for activation");
                const Tensor xc = x.contiguous();
                Tensor y = Tensor::empty_like(x);
                backend::kernels(device).activation(id, xc, y, pc);
                return autograd::record(y, meta.name, {x, params}, [xc = xc.detach(), y = y.detach(), pc = pc.detach(), id](const Tensor &g) {
                    Tensor gx = Tensor::empty_like(xc), gp = Tensor::empty_like(pc);
                    backend::kernels(xc.device()).activation_backward(id, xc, y, g.contiguous(), gx, pc, gp);
                    return std::vector<Tensor>{gx, gp};
                });
            }
            activations::validate(id, pc.data(), pc.numel());
            const Tensor xc = x.contiguous();
            Tensor out = Tensor::empty(x.shape());
            activations::forward(id, xc.data(), out.data(), out.numel(), pc.data(), pc.numel());
            return autograd::record(out, meta.name, {x, params}, [xc = xc.detach(), out = out.detach(), pc = pc.detach(), id](const Tensor &g) {
                const Tensor gc = g.contiguous();
                Tensor gx = Tensor::empty(xc.shape());
                activations::backward(id, xc.data(), out.data(), gc.data(), gx.data(), gx.numel(), pc.data(), pc.numel());
                std::vector<double> gp(pc.numel(), 0.0);
                activations::parameter_backward(id, xc.data(), out.data(), gc.data(), xc.numel(), pc.data(), pc.numel(), gp.data());
                Tensor gpt = Tensor::empty(pc.shape());
                for (std::size_t i = 0; i < gp.size(); ++i)
                    gpt.data()[i] = static_cast<float>(gp[i]);
                return std::vector<Tensor>{gx, gpt};
            });
        }

        inline Tensor relu(const Tensor &x) { return activation(x, activation_id::relu); }
        inline Tensor sigmoid(const Tensor &x) { return activation(x, activation_id::sigmoid, {1.0f, 0.0f}); }
        inline Tensor tanh(const Tensor &x) { return activation(x, activation_id::tanh); }
        inline Tensor gelu(const Tensor &x) { return activation(x, activation_id::gelu); }
        inline Tensor silu(const Tensor &x) { return activation(x, activation_id::swish); }
        inline Tensor exp(const Tensor &x) { return activation(x, activation_id::exponential); }
        inline Tensor abs(const Tensor &x) { return activation(x, activation_id::absolute); }
        inline Tensor square(const Tensor &x) { return activation(x, activation_id::square); }
        inline Tensor sin(const Tensor &x) { return activation(x, activation_id::sine); }
        inline Tensor cos(const Tensor &x) { return activation(x, activation_id::cosine); }

        // Surrogate gradients for nondifferentiable activations (spiking and binary networks).
        // The forward value is exact; the backward pass uses the chosen surrogate instead of
        // the true derivative (which is zero almost everywhere).
        enum class Surrogate
        {
            none,             // true derivative (zero)
            straight_through, // 1 where |x - threshold| <= 1, else 0
            sigmoid,          // k * s * (1 - s) with s = sigmoid(k (x - threshold))
            fast_sigmoid      // 1 / (1 + k |x - threshold|)^2
        };

        // Step function x > threshold ? 1 : 0, or sign(x) when `sign` is true.
        inline Tensor step(const Tensor &x, float threshold = 0.0f, Surrogate surrogate = Surrogate::none, float k = 5.0f, bool sign = false)
        {
            if (!x.device().is_cpu())
            {
                const Tensor xc = x.contiguous();
                Tensor y = Tensor::empty_like(x);
                backend::kernels(x.device()).step(xc, y, threshold, sign);
                return autograd::record(y, "step", {x}, [xc = xc.detach(), threshold, surrogate, k, sign](const Tensor &g) {
                    Tensor gx = Tensor::empty_like(xc);
                    backend::kernels(xc.device()).step_backward(xc, g.contiguous(), gx, threshold, unsigned(surrogate), k, sign);
                    return std::vector<Tensor>{gx};
                });
            }
            Tensor out = detail::unary_map(x, [=](float v) { return sign ? nn::detail::sign_of(v - threshold) : (v > threshold ? 1.0f : 0.0f); });
            return autograd::record(out, "step", {x}, [x = x.detach(), threshold, surrogate, k, sign](const Tensor &g) {
                const float scale = sign ? 2.0f : 1.0f; // sign spans two units
                Tensor d = detail::unary_map(x, [=](float v) {
                    const float u = v - threshold;
                    switch (surrogate)
                    {
                    case Surrogate::straight_through:
                        return std::abs(u) <= 1.0f ? scale : 0.0f;
                    case Surrogate::sigmoid:
                    {
                        const float s = nn::detail::stable_sigmoid(k * u);
                        return scale * k * s * (1.0f - s);
                    }
                    case Surrogate::fast_sigmoid:
                        return scale / ((1.0f + k * std::abs(u)) * (1.0f + k * std::abs(u)));
                    default:
                        return 0.0f;
                    }
                });
                return std::vector<Tensor>{detail::binary_map(g, d, [](float a, float b) { return a * b; })};
            });
        }

        // ---- Reductions -------------------------------------------------------------------
        namespace detail_reduce
        {
            // Views x as [outer, axis, inner] (contiguous copy if needed).
            struct Split
            {
                Tensor x;
                std::size_t outer, n, inner;
                Shape kept, squeezed; // output shapes with and without the reduced axis
            };

            inline Split split(const Tensor &x, int axis_in)
            {
                const std::size_t axis = x.normalize_axis(axis_in);
                Split s{x.contiguous(), 1, x.shape()[axis], 1, x.shape(), {}};
                for (std::size_t i = 0; i < axis; ++i)
                    s.outer *= x.shape()[i];
                for (std::size_t i = axis + 1; i < x.dim(); ++i)
                    s.inner *= x.shape()[i];
                s.kept[axis] = 1;
                s.squeezed = x.shape();
                s.squeezed.erase(s.squeezed.begin() + std::ptrdiff_t(axis));
                return s;
            }
        }

        // Sum of all elements (a one-element tensor of shape []).
        inline Tensor sum(const Tensor &x)
        {
            if (!x.device().is_cpu())
            {
                Tensor out = Tensor::empty({}, x.device());
                backend::kernels(x.device()).sum_axis(x.contiguous(), 1, x.numel(), 1, out);
                return autograd::record(out, "sum", {x}, [shape = x.shape()](const Tensor &g) {
                    return std::vector<Tensor>{g.expand(shape).contiguous()};
                });
            }
            double total = 0.0;
            x.for_each_element([&](float &v) { total += v; });
            Tensor out = Tensor::scalar(static_cast<float>(total));
            return autograd::record(out, "sum", {x}, [shape = x.shape()](const Tensor &g) { return std::vector<Tensor>{Tensor::full(shape, g.item())}; });
        }

        inline Tensor mean(const Tensor &x) { return mul(sum(x), 1.0f / float(std::max<std::size_t>(x.numel(), 1))); }

        // Sum over one axis.
        inline Tensor sum(const Tensor &x, int axis, bool keepdim = false)
        {
            auto s = detail_reduce::split(x, axis);
            const Shape &shape = keepdim ? s.kept : s.squeezed;
            if (!x.device().is_cpu())
            {
                Tensor out = Tensor::empty(shape, x.device());
                backend::kernels(x.device()).sum_axis(s.x, s.outer, s.n, s.inner, out);
                return autograd::record(out, "sum_axis", {x}, [s](const Tensor &g) {
                    return std::vector<Tensor>{g.contiguous().reshape(s.kept).expand(s.x.shape()).contiguous()};
                });
            }
            Tensor out = Tensor::zeros(shape);
            const float *p = s.x.data();
            float *o = out.data();
            for (std::size_t a = 0; a < s.outer; ++a)
                for (std::size_t k = 0; k < s.n; ++k)
                    for (std::size_t i = 0; i < s.inner; ++i)
                        o[a * s.inner + i] += p[(a * s.n + k) * s.inner + i];
            return autograd::record(out, "sum_axis", {x}, [s](const Tensor &g) {
                return std::vector<Tensor>{g.contiguous().reshape(s.kept).expand(s.x.shape()).contiguous()};
            });
        }

        inline Tensor mean(const Tensor &x, int axis, bool keepdim = false)
        {
            return mul(sum(x, axis, keepdim), 1.0f / float(x.size(axis)));
        }

        // Maximum (or minimum) over one axis; the gradient goes to the first extreme element.
        inline Tensor max(const Tensor &x, int axis, bool keepdim = false, bool minimum = false)
        {
            auto s = detail_reduce::split(x, axis);
            if (!s.n && s.outer && s.inner)
                throw std::invalid_argument("max/min: cannot reduce an empty axis");
            Tensor out = Tensor::empty(keepdim ? s.kept : s.squeezed, x.device());
            if (!x.device().is_cpu())
            {
                auto arg = backend::kernels(x.device()).max_axis(s.x, s.outer, s.n, s.inner, minimum, out);
                return autograd::record(out, "max_axis", {x}, [s, arg](const Tensor &g) {
                    Tensor gx = Tensor::zeros_like(s.x);
                    backend::kernels(g.device()).max_axis_backward(*arg, g.contiguous(), s.n, s.inner, gx);
                    return std::vector<Tensor>{gx};
                });
            }
            std::vector<std::size_t> arg(s.outer * s.inner);
            const float *p = s.x.data();
            for (std::size_t a = 0; a < s.outer; ++a)
                for (std::size_t i = 0; i < s.inner; ++i)
                {
                    std::size_t best = 0;
                    for (std::size_t k = 1; k < s.n; ++k)
                    {
                        const float v = p[(a * s.n + k) * s.inner + i], b = p[(a * s.n + best) * s.inner + i];
                        if (minimum ? v < b : v > b)
                            best = k;
                    }
                    arg[a * s.inner + i] = best;
                    out.data()[a * s.inner + i] = p[(a * s.n + best) * s.inner + i];
                }
            return autograd::record(out, "max_axis", {x}, [s, arg](const Tensor &g) {
                Tensor gx = Tensor::zeros(s.x.shape());
                const Tensor gc = g.contiguous();
                for (std::size_t a = 0; a < s.outer; ++a)
                    for (std::size_t i = 0; i < s.inner; ++i)
                        gx.data()[(a * s.n + arg[a * s.inner + i]) * s.inner + i] = gc.data()[a * s.inner + i];
                return std::vector<Tensor>{gx};
            });
        }

        inline Tensor min(const Tensor &x, int axis, bool keepdim = false) { return max(x, axis, keepdim, true); }

        // Index of the largest element along the last axis, for each row (no gradient).
        inline std::vector<std::size_t> argmax(const Tensor &x)
        {
            const Tensor c = x.contiguous();
            const std::size_t n = x.size(-1);
            if (!n)
                throw std::invalid_argument("argmax: cannot reduce an empty axis");
            if (!x.device().is_cpu())
                return backend::kernels(x.device()).argmax_rows(c);
            const std::size_t rows = x.numel() / n;
            std::vector<std::size_t> out(rows);
            for (std::size_t r = 0; r < rows; ++r)
                out[r] = std::size_t(std::max_element(c.data() + r * n, c.data() + (r + 1) * n) - (c.data() + r * n));
            return out;
        }

        // Variance over one axis (population variance, dividing by n).
        inline Tensor var(const Tensor &x, int axis, bool keepdim = false)
        {
            const Tensor centered = sub(x, mean(x, axis, true));
            return mean(square(centered), axis, keepdim);
        }

        // log(sum(exp(x))) over one axis, computed stably.
        inline Tensor logsumexp(const Tensor &x, int axis, bool keepdim = false)
        {
            const Tensor top = max(x, axis, true).detach();
            Tensor r = add(log(sum(exp(sub(x, top)), axis, true)), top);
            return keepdim ? r : r.squeeze(axis);
        }

        // ---- Matrix products ---------------------------------------------------------------
        namespace detail_matmul
        {
            inline backend::cpu::MatrixView view(const Tensor &t, std::size_t batch_offset)
            {
                const std::size_t d = t.dim();
                auto *p = t.device_ptr();
                return {batch_offset ? p + batch_offset : p, t.strides()[d - 2], t.strides()[d - 1]};
            }

            inline void gemm(Device d, std::size_t m, std::size_t n, std::size_t k, backend::cpu::MatrixView a,
                             backend::cpu::MatrixView b, float *c, std::size_t ldc, float beta = 0.0f)
            {
                if (d.is_cpu())
                    backend::cpu::gemm(m, n, k, a, b, c, ldc, beta);
                else
                    backend::kernels(d).gemm(m, n, k, a, b, c, ldc, beta, d);
            }

            // C[b] = A[b] * B[b] (+ C[b] when accumulate) for 2-d or 3-d operands.
            // A 2-d operand is shared by every batch element.
            inline void batched(const Tensor &a, const Tensor &b, Tensor &c, bool accumulate)
            {
                const std::size_t m = a.size(-2), k = a.size(-1), n = b.size(-1);
                const std::size_t batch = c.dim() == 3 ? c.size(0) : 1;
                for (std::size_t i = 0; i < batch; ++i)
                {
                    const std::size_t oa = a.dim() == 3 ? std::size_t(std::ptrdiff_t(i) * a.strides()[0]) : 0;
                    const std::size_t ob = b.dim() == 3 ? std::size_t(std::ptrdiff_t(i) * b.strides()[0]) : 0;
                    gemm(c.device(), m, n, k, view(a, oa), view(b, ob), c.device_ptr() + i * m * n, n, accumulate ? 1.0f : 0.0f);
                }
            }
        }

        // Matrix product of the last two axes. Supports [m,k]@[k,n], [b,m,k]@[k,n],
        // [m,k]@[b,k,n] and [b,m,k]@[b,k,n]; tensors with more leading axes are folded
        // into one batch axis (they must match). Transposed views need no copy.
        inline Tensor matmul(const Tensor &a_in, const Tensor &b_in)
        {
            const Device device = detail::common_device("matmul", {&a_in, &b_in});
            if (a_in.dim() < 2 || b_in.dim() < 2 || a_in.size(-1) != b_in.size(-2))
                throw std::invalid_argument("matmul: shapes " + detail::shape_string(a_in.shape()) + " and " + detail::shape_string(b_in.shape()) + " do not match");
            // Fold leading axes into one batch axis.
            const auto fold = [](const Tensor &t) {
                if (t.dim() <= 3)
                    return t;
                const std::size_t batch = std::accumulate(t.shape().begin(), t.shape().end() - 2, std::size_t{1}, std::multiplies<std::size_t>());
                Shape s{batch, t.size(-2), t.size(-1)};
                return t.contiguous().reshape(s);
            };
            const Tensor a = fold(a_in), b = fold(b_in);
            Shape lead_shape(a_in.dim() >= b_in.dim() ? a_in.shape() : b_in.shape());
            lead_shape.resize(lead_shape.size() - 2);
            if (a.dim() == 3 && b.dim() == 3 && a.size(0) != b.size(0))
                throw std::invalid_argument("matmul: batch sizes differ");
            const std::size_t m = a.size(-2), n = b.size(-1);
            // A [b, m, k] @ [k, n] product with contiguous a is one large 2-d product.
            Tensor out;
            if (a.dim() == 3 && b.dim() == 2 && a.is_contiguous())
            {
                out = Tensor::empty({a.size(0), m, n}, device);
                detail_matmul::gemm(device, a.size(0) * m, n, a.size(-1), {a.device_ptr(), std::ptrdiff_t(a.size(-1)), 1},
                                    detail_matmul::view(b, 0), out.device_ptr(), n);
            }
            else
            {
                const bool batched = a.dim() == 3 || b.dim() == 3;
                const std::size_t batch = a.dim() == 3 ? a.size(0) : b.dim() == 3 ? b.size(0) : 1;
                out = Tensor::empty(batched ? Shape{batch, m, n} : Shape{m, n}, device);
                detail_matmul::batched(a, b, out, false);
            }
            Shape final_shape = lead_shape;
            final_shape.push_back(m);
            final_shape.push_back(n);
            if (out.shape() != final_shape)
                out = out.reshape(final_shape);
            return autograd::record(out, "matmul", {a_in, b_in}, [a = a.detach(), b = b.detach(), sa = a_in.shape(), sb = b_in.shape()](const Tensor &g_in) {
                Tensor g = g_in.contiguous();
                if (g.dim() > 3)
                    g = g.reshape({a.dim() == 3 ? a.size(0) : b.size(0), g.size(-2), g.size(-1)});
                std::vector<Tensor> grads(2);
                // dA = dC * B^T
                {
                    Shape s = a.shape();
                    Tensor ga = Tensor::empty(s, a.device());
                    if (a.dim() == 2 && g.dim() == 3)
                    {
                        // A shared across the batch: sum over batch elements.
                        ga.fill(0.0f);
                        for (std::size_t i = 0; i < g.size(0); ++i)
                        {
                            Tensor gi = g.select(0, i), bi = b.dim() == 3 ? b.select(0, i) : b;
                            Tensor bt = bi.transpose(0, 1);
                            detail_matmul::gemm(ga.device(), ga.size(0), ga.size(1), gi.size(1), detail_matmul::view(gi, 0), detail_matmul::view(bt, 0), ga.device_ptr(), ga.size(1), 1.0f);
                        }
                    }
                    else
                    {
                        Tensor bt = b.transpose(-2, -1);
                        Tensor gview = g;
                        detail_matmul::batched(gview, bt, ga, false);
                    }
                    grads[0] = ga.reshape(sa);
                }
                // dB = A^T * dC
                {
                    Tensor gb = Tensor::empty_like(b);
                    if (b.dim() == 2 && g.dim() == 3)
                    {
                        if (a.is_contiguous() && a.dim() == 3)
                        {
                            // One product over the folded batch: [k, b*m] x [b*m, n].
                            const std::size_t rows = a.size(0) * a.size(1), k = a.size(2);
                            detail_matmul::gemm(gb.device(), k, gb.size(1), rows, {a.device_ptr(), 1, std::ptrdiff_t(k)}, {g.device_ptr(), std::ptrdiff_t(gb.size(1)), 1}, gb.device_ptr(), gb.size(1));
                        }
                        else
                        {
                            gb.fill(0.0f);
                            for (std::size_t i = 0; i < g.size(0); ++i)
                            {
                                Tensor ai = a.dim() == 3 ? a.select(0, i) : a, gi = g.select(0, i);
                                Tensor at = ai.transpose(0, 1);
                                detail_matmul::gemm(gb.device(), gb.size(0), gb.size(1), gi.size(0), detail_matmul::view(at, 0), detail_matmul::view(gi, 0), gb.device_ptr(), gb.size(1), 1.0f);
                            }
                        }
                    }
                    else
                    {
                        Tensor at = a.transpose(-2, -1);
                        detail_matmul::batched(at, g, gb, false);
                    }
                    grads[1] = gb.reshape(sb);
                }
                return grads;
            });
        }

        // y = x W^T + b with W of shape [out, in] (the layout of nn::layers::Linear).
        // x may have any number of leading axes.
        inline Tensor linear(const Tensor &x, const Tensor &weight, const Tensor &bias = {})
        {
            const std::size_t in = weight.size(1), out_features = weight.size(0);
            if (x.size(-1) != in)
                throw std::invalid_argument("linear: input width " + std::to_string(x.size(-1)) + " != weight in_features " + std::to_string(in));
            const Device device = detail::common_device("linear", {&x, &weight, &bias});
            if (!device.is_cpu())
            {
                Shape shape = x.shape();
                shape.back() = out_features;
                const std::size_t rows = std::accumulate(x.shape().begin(), x.shape().end() - 1, std::size_t{1}, std::multiplies<std::size_t>());
                Tensor y = matmul(x.reshape({rows, in}), weight.transpose(0, 1)).reshape(shape);
                return bias.defined() ? add(y, bias) : y;
            }
            const Tensor xc = x.contiguous(), wc = weight.contiguous();
            const std::size_t rows = in ? x.numel() / in :
                std::accumulate(x.shape().begin(), x.shape().end() - 1, std::size_t{1}, std::multiplies<std::size_t>());
            Shape shape = x.shape();
            shape.back() = out_features;
            Tensor y = Tensor::empty(shape);
            backend::cpu::gemm(rows, out_features, in, {xc.data(), std::ptrdiff_t(in), 1}, {wc.data(), 1, std::ptrdiff_t(in)}, y.data(), out_features);
            if (bias.defined())
            {
                const Tensor bc = bias.contiguous();
                for (std::size_t r = 0; r < rows; ++r)
                    backend::cpu::axpy(1.0f, bc.data(), y.data() + r * out_features, out_features);
            }
            std::vector<Tensor> inputs{x, weight};
            if (bias.defined())
                inputs.push_back(bias);
            return autograd::record(y, "linear", inputs, [xc = xc.detach(), wc = wc.detach(), has_bias = bias.defined(), rows, in, out_features](const Tensor &g_in) {
                const Tensor g = g_in.contiguous();
                std::vector<Tensor> grads(has_bias ? 3 : 2);
                Tensor gx = Tensor::empty(xc.shape());
                backend::cpu::gemm(rows, in, out_features, {g.device_ptr(), std::ptrdiff_t(out_features), 1}, {wc.data(), std::ptrdiff_t(in), 1}, gx.data(), in);
                Tensor gw = Tensor::empty(wc.shape());
                backend::cpu::gemm(out_features, in, rows, {g.device_ptr(), 1, std::ptrdiff_t(out_features)}, {xc.data(), std::ptrdiff_t(in), 1}, gw.data(), in);
                grads[0] = gx, grads[1] = gw;
                if (has_bias)
                {
                    Tensor gb = Tensor::zeros({out_features});
                    for (std::size_t r = 0; r < rows; ++r)
                        backend::cpu::axpy(1.0f, g.device_ptr() + r * out_features, gb.device_ptr(), out_features);
                    grads[2] = gb;
                }
                return grads;
            });
        }

        // ---- Softmax family along the last axis --------------------------------------------
        // `id` selects softmax, log_softmax, sparsemax or entmax15.
        inline Tensor layer_activation(const Tensor &x, unsigned id)
        {
            if (!activations::info(id).layer)
                throw std::invalid_argument("layer_activation requires a layer activation ID");
            const Tensor xc = x.contiguous();
            const std::size_t n = x.size(-1), rows = n ? x.numel() / n : 0;
            Tensor out = Tensor::empty_like(x);
            if (!x.device().is_cpu())
            {
                backend::kernels(x.device()).layer_activation(id, xc, out);
                return autograd::record(out, activations::info(id).name, {x}, [out = out.detach(), id](const Tensor &g) {
                    Tensor gx = g.contiguous().clone();
                    backend::kernels(g.device()).layer_activation_backward(id, out, gx);
                    return std::vector<Tensor>{gx};
                });
            }
            for (std::size_t r = 0; r < rows; ++r)
                activations::layer_forward(id, xc.data() + r * n, out.data() + r * n, n);
            return autograd::record(out, activations::info(id).name, {x}, [out = out.detach(), id, n, rows](const Tensor &g) {
                Tensor gx = g.contiguous().clone().detach();
                for (std::size_t r = 0; r < rows; ++r)
                    activations::layer_backward(id, out.data() + r * n, gx.data() + r * n, n);
                return std::vector<Tensor>{gx};
            });
        }
        inline Tensor softmax(const Tensor &x) { return layer_activation(x, activation_id::softmax); }
        inline Tensor log_softmax(const Tensor &x) { return layer_activation(x, activation_id::log_softmax); }
        inline Tensor sparsemax(const Tensor &x) { return layer_activation(x, activation_id::sparsemax); }
        inline Tensor entmax15(const Tensor &x) { return layer_activation(x, activation_id::entmax15); }

        // ---- Shape operations ---------------------------------------------------------------

        // Joins tensors along an axis (all other sizes must match).
        inline Tensor concat(const std::vector<Tensor> &parts, int axis_in)
        {
            if (parts.empty())
                throw std::invalid_argument("concat: no tensors");
            const std::size_t axis = parts[0].normalize_axis(axis_in);
            Shape shape = parts[0].shape();
            shape[axis] = 0;
            for (const auto &p : parts)
            {
                detail::common_device("concat", {&parts[0], &p});
                const Shape &shape_part = p.shape();
                if (shape_part.size() != shape.size())
                    throw std::invalid_argument("concat: rank mismatch");
                for (std::size_t i = 0; i < shape.size(); ++i)
                    if (i != axis && shape_part[i] != shape[i])
                        throw std::invalid_argument("concat: shapes differ outside the concatenation axis");
                shape[axis] += shape_part[axis];
            }
            Tensor out = Tensor::empty(shape, parts[0].device());
            std::size_t at = 0;
            for (const auto &p : parts)
            {
                Tensor dst = out.slice(int(axis), at, at + p.size(int(axis)));
                dst.copy_from(p);
                at += p.size(int(axis));
            }
            std::vector<std::size_t> sizes;
            for (const auto &p : parts)
                sizes.push_back(p.size(int(axis)));
            return autograd::record(out, "concat", parts, [axis, sizes](const Tensor &g) {
                std::vector<Tensor> grads;
                std::size_t start = 0;
                for (auto s : sizes)
                {
                    grads.push_back(g.slice(int(axis), start, start + s).clone());
                    start += s;
                }
                return grads;
            });
        }

        inline Tensor stack(const std::vector<Tensor> &parts, int axis = 0)
        {
            std::vector<Tensor> expanded;
            for (const auto &p : parts)
                expanded.push_back(p.unsqueeze(axis));
            return concat(expanded, axis);
        }

        // Rows of `x` (along axis 0) at `indices`; the result has shape [indices.size(), ...].
        // With x as an embedding table this is an embedding lookup.
        inline Tensor index_select(const Tensor &x, const std::vector<std::size_t> &indices)
        {
            const Tensor xc = x.contiguous();
            const std::size_t source_rows = x.size(0);
            const std::size_t row = std::accumulate(x.shape().begin() + 1, x.shape().end(), std::size_t{1}, std::multiplies<std::size_t>());
            Shape shape = x.shape();
            shape[0] = indices.size();
            if (!x.device().is_cpu())
            {
                for (auto index : indices)
                    if (index >= source_rows)
                        throw std::out_of_range("index_select: index out of range");
                Tensor out = Tensor::empty(shape, x.device());
                backend::kernels(x.device()).gather_rows(xc, indices, row, out);
                return autograd::record(out, "index_select", {x}, [indices, row, shape = x.shape()](const Tensor &g) {
                    Tensor gx = Tensor::empty(shape, g.device());
                    backend::kernels(g.device()).scatter_add_rows(gx, indices, row, g.contiguous());
                    return std::vector<Tensor>{gx};
                });
            }
            Tensor out = Tensor::empty(shape);
            for (std::size_t i = 0; i < indices.size(); ++i)
            {
                if (indices[i] >= x.size(0))
                    throw std::out_of_range("index_select: index out of range");
                std::copy(xc.data() + indices[i] * row, xc.data() + (indices[i] + 1) * row, out.data() + i * row);
            }
            return autograd::record(out, "index_select", {x}, [indices, row, shape = x.shape()](const Tensor &g) {
                Tensor gx = Tensor::zeros(shape);
                const Tensor gc = g.contiguous();
                for (std::size_t i = 0; i < indices.size(); ++i)
                    backend::cpu::axpy(1.0f, gc.data() + i * row, gx.data() + indices[i] * row, row);
                return std::vector<Tensor>{gx};
            });
        }

        // Embedding lookup: ids with shape `ids_shape` (row-major) -> [*ids_shape, dim].
        inline Tensor embedding(const Tensor &table, const std::vector<std::size_t> &ids, const Shape &ids_shape)
        {
            Shape shape = ids_shape;
            shape.push_back(table.size(1));
            return index_select(table, ids).reshape(shape);
        }

        // where(mask != 0, a, b) with broadcasting; mask is a constant (no gradient).
        inline Tensor where(const Tensor &mask, const Tensor &a, const Tensor &b)
        {
            const Device d = detail::common_device("where", {&mask, &a, &b});
            const Tensor picked_a = mul(a, mask.detach());
            Tensor inverse;
            if (d.is_cpu())
                inverse = detail::unary_map(mask, [](float m) { return m != 0.0f ? 0.0f : 1.0f; });
            else
            {
                inverse = Tensor::empty_like(mask);
                backend::kernels(d).unary(backend::UnaryOp::zero_mask, mask, inverse, 0.0f, 0.0f);
            }
            return add(picked_a, mul(b, inverse));
        }

        // Replaces elements where mask != 0 with `value` (for example -infinity for attention masks).
        inline Tensor masked_fill(const Tensor &x, const Tensor &mask, float value)
        {
            Tensor out = detail::masked_values(x, mask, value);
            return autograd::record(out, "masked_fill", {x}, [mask = mask.detach(), shape = x.shape()](const Tensor &g) {
                Tensor kept = detail::masked_values(g, mask, 0.0f);
                return std::vector<Tensor>{detail::sum_to(kept, shape)};
            });
        }

        // ---- Regularization -----------------------------------------------------------------

        // Inverted dropout: zeroes each element with probability p and scales the rest by
        // 1/(1-p) while training; the identity otherwise.
        inline Tensor dropout(const Tensor &x, float p, bool training, std::mt19937 &rng)
        {
            if (!(p >= 0.0f && p < 1.0f))
                throw std::invalid_argument("dropout probability must be in [0, 1)");
            if (!training || p == 0.0f)
                return x;
            Tensor mask = Tensor::empty_like(x);
            if (!x.device().is_cpu())
            {
                backend::kernels(x.device()).dropout_mask(mask, p, rng);
                return mul(x, mask);
            }
            std::bernoulli_distribution drop(p);
            const float keep = 1.0f / (1.0f - p);
            for (std::size_t i = 0, n = mask.numel(); i < n; ++i)
                mask.data()[i] = drop(rng) ? 0.0f : keep;
            return mul(x, mask);
        }

        // ---- Normalization -----------------------------------------------------------------

        namespace detail_norm
        {
            inline Tensor device_norm(const Tensor &x, const Tensor &gamma, const Tensor &beta, float eps, bool rms)
            {
                const auto d = x.device();
                const auto width = x.size(-1);
                const Tensor gc = gamma.defined() ? gamma.contiguous() : Tensor();
                const Tensor bc = beta.defined() ? beta.contiguous() : Tensor();
                if ((gc.defined() && gc.numel() != width) || (bc.defined() && bc.numel() != width))
                    throw std::invalid_argument("Normalization affine shape does not match the last axis");
                Tensor y = Tensor::empty_like(x), normalized = Tensor::empty_like(x);
                Tensor rstd = Tensor::empty({width ? x.numel() / width : 0}, d);
                const Tensor xc = x.contiguous().detach();
                backend::kernels(d).normalize(xc, gc, bc, eps, rms, y, normalized, rstd);
                std::vector<Tensor> inputs{x};
                if (gamma.defined())
                    inputs.push_back(gamma);
                if (beta.defined())
                    inputs.push_back(beta);
                return autograd::record(y, rms ? "rms_norm" : "layer_norm", inputs, [xc, normalized, rstd, gc, bc, rms](const Tensor &g) {
                    Tensor gx = Tensor::empty_like(g);
                    Tensor gg = gc.defined() ? Tensor::empty_like(gc) : Tensor();
                    Tensor gb = bc.defined() ? Tensor::empty_like(bc) : Tensor();
                    backend::kernels(g.device()).normalize_backward(xc, normalized, rstd, gc, g.contiguous(), rms, gx, gg, gb);
                    std::vector<Tensor> grads{gx};
                    if (gg.defined())
                        grads.push_back(gg);
                    if (gb.defined())
                        grads.push_back(gb);
                    return grads;
                });
            }
        }

        // Layer normalization over the last axis: (x - mean) / sqrt(var + eps) * gamma + beta.
        // gamma and beta (shape [last]) are optional.
        inline Tensor layer_norm(const Tensor &x, const Tensor &gamma = {}, const Tensor &beta = {}, float eps = 1e-5f)
        {
            if (!detail::common_device("layer_norm", {&x, &gamma, &beta}).is_cpu())
                return detail_norm::device_norm(x, gamma, beta, eps, false);
            const Tensor xc = x.contiguous();
            const std::size_t n = x.size(-1), rows = n ? x.numel() / n : 0;
            Tensor xhat = Tensor::empty(x.shape()), out = Tensor::empty(x.shape());
            std::vector<float> inv_std(rows);
            const Tensor gc = gamma.defined() ? gamma.contiguous() : Tensor(), bc = beta.defined() ? beta.contiguous() : Tensor();
            for (std::size_t r = 0; r < rows; ++r)
            {
                const float *p = xc.data() + r * n;
                const double m = normalizations::detail::mean(p, n);
                const double inv = 1.0 / std::sqrt(normalizations::detail::variance(p, n, m) + eps);
                inv_std[r] = static_cast<float>(inv);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const float h = static_cast<float>((p[i] - m) * inv);
                    xhat.data()[r * n + i] = h;
                    out.data()[r * n + i] = h * (gc.defined() ? gc.data()[i] : 1.0f) + (bc.defined() ? bc.data()[i] : 0.0f);
                }
            }
            std::vector<Tensor> inputs{x};
            if (gamma.defined())
                inputs.push_back(gamma);
            if (beta.defined())
                inputs.push_back(beta);
            return autograd::record(out, "layer_norm", inputs, [xhat, inv_std, gc = gc.defined() ? gc.detach() : Tensor(), has_beta = beta.defined(), n, rows](const Tensor &g_in) {
                const Tensor g = g_in.contiguous();
                Tensor gx = Tensor::empty(xhat.shape());
                Tensor ggamma = gc.defined() ? Tensor::zeros({n}) : Tensor(), gbeta = has_beta ? Tensor::zeros({n}) : Tensor();
                for (std::size_t r = 0; r < rows; ++r)
                {
                    const float *gr = g.data() + r * n, *h = xhat.data() + r * n;
                    double sum = 0.0, dot = 0.0;
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const double gh = double(gr[i]) * (gc.defined() ? gc.data()[i] : 1.0f);
                        sum += gh, dot += gh * h[i];
                        if (ggamma.defined())
                            ggamma.data()[i] += gr[i] * h[i];
                        if (gbeta.defined())
                            gbeta.data()[i] += gr[i];
                    }
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const double gh = double(gr[i]) * (gc.defined() ? gc.data()[i] : 1.0f);
                        gx.data()[r * n + i] = static_cast<float>(inv_std[r] * (gh - sum / double(n) - h[i] * dot / double(n)));
                    }
                }
                std::vector<Tensor> grads{gx};
                if (ggamma.defined())
                    grads.push_back(ggamma);
                if (gbeta.defined())
                    grads.push_back(gbeta);
                return grads;
            });
        }

        // RMS normalization over the last axis: x / sqrt(mean(x^2) + eps) * gamma.
        inline Tensor rms_norm(const Tensor &x, const Tensor &gamma = {}, float eps = 1e-6f)
        {
            if (!detail::common_device("rms_norm", {&x, &gamma}).is_cpu())
                return detail_norm::device_norm(x, gamma, {}, eps, true);
            const Tensor xc = x.contiguous();
            const std::size_t n = x.size(-1), rows = n ? x.numel() / n : 0;
            Tensor out = Tensor::empty(x.shape());
            std::vector<float> inv_rms(rows);
            const Tensor gc = gamma.defined() ? gamma.contiguous() : Tensor();
            for (std::size_t r = 0; r < rows; ++r)
            {
                const float *p = xc.data() + r * n;
                const double inv = 1.0 / std::sqrt(backend::cpu::dot(p, p, n) / double(n) + eps);
                inv_rms[r] = static_cast<float>(inv);
                for (std::size_t i = 0; i < n; ++i)
                    out.data()[r * n + i] = static_cast<float>(p[i] * inv) * (gc.defined() ? gc.data()[i] : 1.0f);
            }
            std::vector<Tensor> inputs{x};
            if (gamma.defined())
                inputs.push_back(gamma);
            return autograd::record(out, "rms_norm", inputs, [xc = xc.detach(), gc = gc.defined() ? gc.detach() : Tensor(), inv_rms, n, rows](const Tensor &g_in) {
                const Tensor g = g_in.contiguous();
                Tensor gx = Tensor::empty(xc.shape());
                Tensor ggamma = gc.defined() ? Tensor::zeros({n}) : Tensor();
                for (std::size_t r = 0; r < rows; ++r)
                {
                    const float *gr = g.data() + r * n, *p = xc.data() + r * n;
                    const double inv = inv_rms[r];
                    double dot = 0.0;
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const double gh = double(gr[i]) * (gc.defined() ? gc.data()[i] : 1.0f);
                        dot += gh * p[i];
                        if (ggamma.defined())
                            ggamma.data()[i] += static_cast<float>(gr[i] * p[i] * inv);
                    }
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const double gh = double(gr[i]) * (gc.defined() ? gc.data()[i] : 1.0f);
                        gx.data()[r * n + i] = static_cast<float>(inv * gh - p[i] * inv * inv * inv * dot / double(n));
                    }
                }
                std::vector<Tensor> grads{gx};
                if (ggamma.defined())
                    grads.push_back(ggamma);
                return grads;
            });
        }

        // Group normalization for x of shape [N, C, ...]: channels split into `groups`
        // groups, each normalized over its channels and spatial positions. Instance
        // normalization is groups == C; layer normalization over channels is groups == 1.
        inline Tensor group_norm(const Tensor &x, std::size_t groups, const Tensor &gamma = {}, const Tensor &beta = {}, float eps = 1e-5f)
        {
            detail::common_device("group_norm", {&x, &gamma, &beta});
            const std::size_t n = x.size(0), c = x.size(1);
            if (groups == 0 || c % groups)
                throw std::invalid_argument("group_norm: channels must divide into groups");
            const auto spatial = std::accumulate(x.shape().begin() + 2, x.shape().end(), std::size_t{1}, std::multiplies<std::size_t>());
            const std::size_t per_group = (c / groups) * spatial;
            Tensor y = layer_norm(x.contiguous().reshape({n, groups, per_group}), {}, {}, eps).reshape(x.shape());
            Shape affine(x.dim(), 1);
            affine[1] = c;
            if (gamma.defined())
                y = mul(y, gamma.reshape(affine));
            if (beta.defined())
                y = add(y, beta.reshape(affine));
            return y;
        }

        // Batch normalization for x of shape [N, C] or [N, C, ...] over all axes but C.
        // While training, uses batch statistics and updates running_mean and running_var
        // (if given) with `momentum`; otherwise normalizes with the running statistics.
        inline Tensor batch_norm(const Tensor &x, Tensor running_mean, Tensor running_var, const Tensor &gamma, const Tensor &beta,
                                 bool training, float momentum = 0.1f, float eps = 1e-5f)
        {
            const Device d = detail::common_device("batch_norm", {&x, &running_mean, &running_var, &gamma, &beta});
            const std::size_t c = x.size(1);
            Shape affine(x.dim(), 1);
            affine[1] = c;
            // Move C last and flatten everything else: [rest, C].
            std::vector<int> order;
            for (std::size_t i = 0; i < x.dim(); ++i)
                if (i != 1)
                    order.push_back(int(i));
            order.push_back(1);
            Tensor y;
            if (training)
            {
                std::size_t rows = x.size(0);
                for (std::size_t axis = 2; axis < x.dim(); ++axis)
                    rows *= x.shape()[axis];
                const Tensor flat = x.permute(order).contiguous().reshape({rows, c});
                const Tensor mu = mean(flat, 0, true);
                const Tensor centered = sub(flat, mu);
                const Tensor variance = mean(square(centered), 0, true);
                Tensor normalized = div(centered, sqrt(add(variance, eps)));
                // Back to the original layout.
                Shape permuted;
                for (int a : order)
                    permuted.push_back(x.size(a));
                std::vector<int> inverse(order.size());
                for (std::size_t i = 0; i < order.size(); ++i)
                    inverse[std::size_t(order[i])] = int(i);
                y = normalized.reshape(permuted).permute(inverse);
                if (running_mean.defined() && running_var.defined())
                {
                    const float unbias = flat.size(0) > 1 ? float(flat.size(0)) / float(flat.size(0) - 1) : 1.0f;
                    if (d.is_cpu())
                        for (std::size_t i = 0; i < c; ++i)
                        {
                            running_mean.data()[i] = (1 - momentum) * running_mean.data()[i] + momentum * mu.data()[i];
                            running_var.data()[i] = (1 - momentum) * running_var.data()[i] + momentum * variance.data()[i] * unbias;
                        }
                    else
                    {
                        autograd::NoGradGuard guard;
                        running_mean.copy_from(add(mul(running_mean, 1 - momentum), mul(mu, momentum)));
                        running_var.copy_from(add(mul(running_var, 1 - momentum), mul(variance, momentum * unbias)));
                    }
                }
            }
            else
            {
                Tensor inv;
                if (d.is_cpu())
                {
                    inv = Tensor::empty({c});
                    for (std::size_t i = 0; i < c; ++i)
                        inv.data()[i] = 1.0f / std::sqrt(running_var.data()[i] + eps);
                }
                else
                    inv = reciprocal(sqrt(add(running_var.detach(), eps)));
                y = mul(sub(x, running_mean.detach().reshape(affine)), inv.reshape(affine));
            }
            if (gamma.defined())
                y = mul(y, gamma.reshape(affine));
            if (beta.defined())
                y = add(y, beta.reshape(affine));
            return y;
        }

        // Weight normalization (Salimans and Kingma, 2016): w = g * v / ||v|| per output row.
        // v: [out, in], g: [out].
        inline Tensor weight_norm(const Tensor &v, const Tensor &g)
        {
            const Tensor norms = sqrt(sum(square(v), 1, true));
            return mul(div(v, norms), g.reshape({g.numel(), 1}));
        }

        // Spectral normalization (Miyato et al., 2018): W / sigma(W), where sigma is the
        // largest singular value estimated by `iterations` power-iteration steps. `u`
        // (length rows) holds the iteration state between calls and is updated in place.
        inline Tensor spectral_norm(const Tensor &w, Tensor u, std::size_t iterations = 1)
        {
            const Device d = detail::common_device("spectral_norm", {&w, &u});
            const std::size_t rows = w.size(0);
            if (!rows)
                return w;
            const std::size_t cols = w.numel() / rows;
            const Tensor wc = w.contiguous().detach();
            if (!d.is_cpu())
            {
                const Tensor matrix = wc.reshape({rows, cols});
                Tensor v;
                {
                    autograd::NoGradGuard guard;
                    const auto unit = [](const Tensor &x) {
                        return div(x, sqrt(maximum(sum(square(x)), Tensor::full({}, 1e-30f, x.device()))));
                    };
                    for (std::size_t i = 0; i < std::max<std::size_t>(iterations, 1); ++i)
                    {
                        v = unit(matmul(u.reshape({1, rows}), matrix)).reshape({cols, 1});
                        u.copy_from(unit(matmul(matrix, v)));
                    }
                }
                return div(w, matmul(matmul(u.detach().reshape({1, rows}), w.reshape({rows, cols})), v).reshape({1}));
            }
            std::vector<float> v(cols);
            for (std::size_t it = 0; it < std::max<std::size_t>(iterations, 1); ++it)
            {
                backend::cpu::gemm(1, cols, rows, {u.data(), 0, 1}, {wc.data(), std::ptrdiff_t(cols), 1}, v.data(), cols);
                constraints::unit_norm(Span<float>(v.data(), v.size()));
                backend::cpu::gemv(rows, cols, wc.data(), cols, v.data(), u.data());
                constraints::unit_norm(Span<float>(u.data(), rows));
            }
            // sigma = u^T W v, differentiable in W (u and v are constants).
            const Tensor ut = u.detach().reshape({1, rows}), vt = Tensor::from({cols, 1}, v);
            const Tensor sigma = matmul(matmul(ut, w.reshape({rows, cols})), vt).reshape({1});
            return div(w, sigma);
        }

        // ---- Convolution and pooling (NCHW layout) -------------------------------------------
        struct Conv2dOptions
        {
            std::size_t stride = 1, padding = 0, dilation = 1;
        };

        namespace detail_conv
        {
            inline std::size_t out_size(std::size_t in, std::size_t k, const Conv2dOptions &o)
            {
                if (!k || !o.stride || !o.dilation)
                    throw std::invalid_argument("conv/pool: kernel, stride and dilation must be positive");
                const std::size_t span = o.dilation * (k - 1) + 1;
                if (in + 2 * o.padding < span)
                    throw std::invalid_argument("conv/pool: kernel larger than the padded input");
                return (in + 2 * o.padding - span) / o.stride + 1;
            }

            // Unfolds one image [C, H, W] into columns [C*KH*KW, OH*OW].
            inline void im2col(const float *x, std::size_t c, std::size_t h, std::size_t w, std::size_t kh, std::size_t kw,
                               std::size_t oh, std::size_t ow, const Conv2dOptions &o, float *cols)
            {
                for (std::size_t ch = 0; ch < c; ++ch)
                    for (std::size_t i = 0; i < kh; ++i)
                        for (std::size_t j = 0; j < kw; ++j)
                        {
                            float *row = cols + ((ch * kh + i) * kw + j) * oh * ow;
                            for (std::size_t y = 0; y < oh; ++y)
                            {
                                const std::ptrdiff_t iy = std::ptrdiff_t(y * o.stride + i * o.dilation) - std::ptrdiff_t(o.padding);
                                for (std::size_t xo = 0; xo < ow; ++xo)
                                {
                                    const std::ptrdiff_t ix = std::ptrdiff_t(xo * o.stride + j * o.dilation) - std::ptrdiff_t(o.padding);
                                    row[y * ow + xo] = iy >= 0 && iy < std::ptrdiff_t(h) && ix >= 0 && ix < std::ptrdiff_t(w)
                                                           ? x[(ch * h + std::size_t(iy)) * w + std::size_t(ix)]
                                                           : 0.0f;
                                }
                            }
                        }
            }

            // Adds columns back into an image (the transpose of im2col).
            inline void col2im(const float *cols, std::size_t c, std::size_t h, std::size_t w, std::size_t kh, std::size_t kw,
                               std::size_t oh, std::size_t ow, const Conv2dOptions &o, float *x)
            {
                for (std::size_t ch = 0; ch < c; ++ch)
                    for (std::size_t i = 0; i < kh; ++i)
                        for (std::size_t j = 0; j < kw; ++j)
                        {
                            const float *row = cols + ((ch * kh + i) * kw + j) * oh * ow;
                            for (std::size_t y = 0; y < oh; ++y)
                            {
                                const std::ptrdiff_t iy = std::ptrdiff_t(y * o.stride + i * o.dilation) - std::ptrdiff_t(o.padding);
                                if (iy < 0 || iy >= std::ptrdiff_t(h))
                                    continue;
                                for (std::size_t xo = 0; xo < ow; ++xo)
                                {
                                    const std::ptrdiff_t ix = std::ptrdiff_t(xo * o.stride + j * o.dilation) - std::ptrdiff_t(o.padding);
                                    if (ix >= 0 && ix < std::ptrdiff_t(w))
                                        x[(ch * h + std::size_t(iy)) * w + std::size_t(ix)] += row[y * ow + xo];
                                }
                            }
                        }
            }
        }

        // 2-d convolution: x [N, C, H, W], weight [O, C, KH, KW], bias [O] (optional).
        // Implemented as im2col followed by one matrix product per image.
        inline Tensor conv2d(const Tensor &x, const Tensor &weight, const Tensor &bias = {}, Conv2dOptions o = {})
        {
            const Device d = detail::common_device("conv2d", {&x, &weight, &bias});
            if (x.dim() != 4 || weight.dim() != 4 || x.size(1) != weight.size(1))
                throw std::invalid_argument("conv2d: expected x [N,C,H,W] and weight [O,C,KH,KW] with matching C");
            const std::size_t n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
            const std::size_t oc = weight.size(0), kh = weight.size(2), kw = weight.size(3);
            const std::size_t oh = detail_conv::out_size(h, kh, o), ow = detail_conv::out_size(w, kw, o);
            const std::size_t k = c * kh * kw, positions = oh * ow;
            const Tensor xc = x.contiguous(), wc = weight.contiguous();
            if (!d.is_cpu())
            {
                const backend::ConvGeometry geometry{c, h, w, kh, kw, oh, ow, o.stride, o.padding, o.dilation};
                Tensor columns = Tensor::empty({n, k, positions}, d);
                for (std::size_t image = 0; image < n; ++image)
                    backend::kernels(d).im2col(xc.select(0, image).device_ptr(), geometry, columns.select(0, image).device_ptr(), d);
                const Tensor unfolded = autograd::record(columns, "im2col", {x}, [geometry, shape = x.shape(), n](const Tensor &g) {
                    const Tensor gc = g.contiguous();
                    Tensor gx = Tensor::empty(shape, g.device());
                    for (std::size_t image = 0; image < n; ++image)
                        backend::kernels(g.device()).col2im(gc.select(0, image).device_ptr(), geometry,
                                                          gx.select(0, image).device_ptr(), g.device());
                    return std::vector<Tensor>{gx};
                });
                Tensor y = matmul(wc.reshape({oc, k}), unfolded).reshape({n, oc, oh, ow});
                return bias.defined() ? add(y, bias.reshape({1, oc, 1, 1})) : y;
            }
            Tensor out = Tensor::empty({n, oc, oh, ow});
            runtime::parallel_for(n, 1, [&](std::size_t b0, std::size_t b1) {
                std::vector<float> cols(k * positions);
                for (std::size_t b = b0; b < b1; ++b)
                {
                    detail_conv::im2col(xc.data() + b * c * h * w, c, h, w, kh, kw, oh, ow, o, cols.data());
                    float *dst = out.data() + b * oc * positions;
                    backend::cpu::gemm(oc, positions, k, {wc.data(), std::ptrdiff_t(k), 1}, {cols.data(), std::ptrdiff_t(positions), 1}, dst, positions);
                    if (bias.defined())
                        for (std::size_t f = 0; f < oc; ++f)
                            for (std::size_t p = 0; p < positions; ++p)
                                dst[f * positions + p] += bias.data()[f];
                }
            });
            std::vector<Tensor> inputs{x, weight};
            if (bias.defined())
                inputs.push_back(bias);
            return autograd::record(out, "conv2d", inputs, [xc = xc.detach(), wc = wc.detach(), has_bias = bias.defined(), o, n, c, h, w, oc, kh, kw, oh, ow, k, positions](const Tensor &g_in) {
                const Tensor g = g_in.contiguous();
                Tensor gx = Tensor::zeros(xc.shape()), gw = Tensor::zeros(wc.shape());
                Tensor gb = has_bias ? Tensor::zeros({oc}) : Tensor();
                std::vector<float> cols(k * positions), gcols(k * positions);
                for (std::size_t b = 0; b < n; ++b)
                {
                    const float *gb_img = g.data() + b * oc * positions;
                    detail_conv::im2col(xc.data() + b * c * h * w, c, h, w, kh, kw, oh, ow, o, cols.data());
                    // dW += dY [oc, P] * cols^T [P, k]
                    backend::cpu::gemm(oc, k, positions, {gb_img, std::ptrdiff_t(positions), 1}, {cols.data(), 1, std::ptrdiff_t(positions)}, gw.data(), k, 1.0f);
                    // dcols = W^T [k, oc] * dY [oc, P]
                    backend::cpu::gemm(k, positions, oc, {wc.data(), 1, std::ptrdiff_t(k)}, {gb_img, std::ptrdiff_t(positions), 1}, gcols.data(), positions);
                    detail_conv::col2im(gcols.data(), c, h, w, kh, kw, oh, ow, o, gx.data() + b * c * h * w);
                    if (has_bias)
                        for (std::size_t f = 0; f < oc; ++f)
                            for (std::size_t p = 0; p < positions; ++p)
                                gb.data()[f] += gb_img[f * positions + p];
                }
                std::vector<Tensor> grads{gx, gw};
                if (has_bias)
                    grads.push_back(gb);
                return grads;
            });
        }

        // Max or average pooling over [N, C, H, W] with a square window.
        inline Tensor pool2d(const Tensor &x, std::size_t kernel, std::size_t stride, std::size_t padding, bool average)
        {
            if (x.dim() != 4)
                throw std::invalid_argument("pool2d: expected [N, C, H, W]");
            const Conv2dOptions o{stride ? stride : kernel, padding, 1};
            const std::size_t n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
            const std::size_t oh = detail_conv::out_size(h, kernel, o), ow = detail_conv::out_size(w, kernel, o);
            const Tensor xc = x.contiguous();
            Tensor out = Tensor::empty({n, c, oh, ow}, x.device());
            if (!x.device().is_cpu())
            {
                const backend::ConvGeometry geometry{c, h, w, kernel, kernel, oh, ow, o.stride, padding, 1};
                auto indices = backend::kernels(x.device()).pool(xc, geometry, average, out);
                return autograd::record(out, average ? "avg_pool2d" : "max_pool2d", {x},
                                        [indices, average, geometry, shape = x.shape()](const Tensor &g) {
                    Tensor gx = Tensor::empty(shape, g.device());
                    backend::kernels(g.device()).pool_backward(g.contiguous(), geometry, average, *indices, gx);
                    return std::vector<Tensor>{gx};
                });
            }
            std::vector<std::size_t> arg(average ? 0 : out.numel());
            for (std::size_t plane = 0; plane < n * c; ++plane)
                for (std::size_t y = 0; y < oh; ++y)
                    for (std::size_t xo = 0; xo < ow; ++xo)
                    {
                        float best = -std::numeric_limits<float>::infinity();
                        double total = 0.0;
                        std::size_t best_at = std::numeric_limits<std::size_t>::max(), count = 0;
                        for (std::size_t i = 0; i < kernel; ++i)
                            for (std::size_t j = 0; j < kernel; ++j)
                            {
                                const std::ptrdiff_t iy = std::ptrdiff_t(y * o.stride + i) - std::ptrdiff_t(padding);
                                const std::ptrdiff_t ix = std::ptrdiff_t(xo * o.stride + j) - std::ptrdiff_t(padding);
                                if (iy < 0 || iy >= std::ptrdiff_t(h) || ix < 0 || ix >= std::ptrdiff_t(w))
                                    continue;
                                const std::size_t at = (plane * h + std::size_t(iy)) * w + std::size_t(ix);
                                const float v = xc.data()[at];
                                total += v, ++count;
                                if (v > best || (best_at == std::numeric_limits<std::size_t>::max() && v == best))
                                    best = v, best_at = at;
                            }
                        const std::size_t o_at = (plane * oh + y) * ow + xo;
                        // Average pooling divides by the number of in-bounds elements.
                        out.data()[o_at] = average ? static_cast<float>(total / double(std::max<std::size_t>(count, 1))) : best;
                        if (!average)
                            arg[o_at] = best_at;
                    }
            return autograd::record(out, average ? "avg_pool2d" : "max_pool2d", {x}, [arg, average, kernel, o, n, c, h, w, oh, ow, padding](const Tensor &g_in) {
                const Tensor g = g_in.contiguous();
                Tensor gx = Tensor::zeros({n, c, h, w});
                for (std::size_t plane = 0; plane < n * c; ++plane)
                    for (std::size_t y = 0; y < oh; ++y)
                        for (std::size_t xo = 0; xo < ow; ++xo)
                        {
                            const std::size_t o_at = (plane * oh + y) * ow + xo;
                            if (!average)
                            {
                                if (arg[o_at] != std::numeric_limits<std::size_t>::max())
                                    gx.data()[arg[o_at]] += g.data()[o_at];
                                continue;
                            }
                            std::size_t count = 0;
                            for (int pass = 0; pass < 2; ++pass)
                                for (std::size_t i = 0; i < kernel; ++i)
                                    for (std::size_t j = 0; j < kernel; ++j)
                                    {
                                        const std::ptrdiff_t iy = std::ptrdiff_t(y * o.stride + i) - std::ptrdiff_t(padding);
                                        const std::ptrdiff_t ix = std::ptrdiff_t(xo * o.stride + j) - std::ptrdiff_t(padding);
                                        if (iy < 0 || iy >= std::ptrdiff_t(h) || ix < 0 || ix >= std::ptrdiff_t(w))
                                            continue;
                                        if (pass == 0)
                                            ++count;
                                        else
                                            gx.data()[(plane * h + std::size_t(iy)) * w + std::size_t(ix)] += g.data()[o_at] / float(count);
                                    }
                        }
                return std::vector<Tensor>{gx};
            });
        }
        inline Tensor max_pool2d(const Tensor &x, std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0)
        {
            return pool2d(x, kernel, stride, padding, false);
        }
        inline Tensor avg_pool2d(const Tensor &x, std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0)
        {
            return pool2d(x, kernel, stride, padding, true);
        }
        // Mean over the spatial axes: [N, C, H, W] -> [N, C].
        inline Tensor global_avg_pool2d(const Tensor &x)
        {
            return mean(x.contiguous().reshape({x.size(0), x.size(1), x.size(2) * x.size(3)}), 2);
        }

        // ---- Attention ----------------------------------------------------------------------

        // Rotary position embedding (Su et al., 2021) for x of shape [..., T, D] (D even),
        // rotating pairs (x[2i], x[2i+1]) by angle position * base^(-2i/D). Positions start
        // at `start` (the number of cached tokens during generation).
        inline Tensor rope(const Tensor &x, std::size_t start = 0, float base = 10000.0f)
        {
            const std::size_t d = x.size(-1), t = x.size(-2), rows = t && d ? x.numel() / (t * d) : 0;
            if (d % 2)
                throw std::invalid_argument("rope: the last axis must be even");
            if (!x.device().is_cpu())
            {
                Tensor out = Tensor::empty_like(x);
                backend::kernels(x.device()).rope(x.contiguous(), start, base, false, out);
                return autograd::record(out, "rope", {x}, [start, base](const Tensor &g) {
                    Tensor gx = Tensor::empty_like(g);
                    backend::kernels(g.device()).rope(g.contiguous(), start, base, true, gx);
                    return std::vector<Tensor>{gx};
                });
            }
            std::vector<float> cos_table(t * d / 2), sin_table(t * d / 2);
            for (std::size_t p = 0; p < t; ++p)
                for (std::size_t i = 0; i < d / 2; ++i)
                {
                    const double angle = double(start + p) * std::pow(double(base), -2.0 * double(i) / double(d));
                    cos_table[p * d / 2 + i] = static_cast<float>(std::cos(angle));
                    sin_table[p * d / 2 + i] = static_cast<float>(std::sin(angle));
                }
            const auto rotate = [=](const Tensor &in, bool inverse) {
                const Tensor c = in.contiguous();
                Tensor out = Tensor::empty(in.shape());
                const float sign = inverse ? -1.0f : 1.0f;
                for (std::size_t r = 0; r < rows; ++r)
                    for (std::size_t p = 0; p < t; ++p)
                    {
                        const float *src = c.data() + (r * t + p) * d;
                        float *dst = out.data() + (r * t + p) * d;
                        for (std::size_t i = 0; i < d / 2; ++i)
                        {
                            const float co = cos_table[p * d / 2 + i], si = sign * sin_table[p * d / 2 + i];
                            dst[2 * i] = src[2 * i] * co - src[2 * i + 1] * si;
                            dst[2 * i + 1] = src[2 * i] * si + src[2 * i + 1] * co;
                        }
                    }
                return out;
            };
            Tensor out = rotate(x, false);
            // A rotation's transpose is the inverse rotation.
            return autograd::record(out, "rope", {x}, [rotate](const Tensor &g) { return std::vector<Tensor>{rotate(g, true)}; });
        }

        // Scaled dot-product attention. q: [B, H, Tq, D], k and v: [B, Hkv, Tk, D] with H a
        // multiple of Hkv (grouped-query attention; Hkv == H is ordinary multi-head).
        // `causal` masks keys after each query's position, assuming the queries are the last
        // Tq positions of the Tk keys (as during cached generation). `mask` (optional,
        // broadcastable to [B, H, Tq, Tk]) is added to the scores.
        inline Tensor attention(const Tensor &q, const Tensor &k, const Tensor &v, bool causal, const Tensor &mask = {})
        {
            const Device device = detail::common_device("attention", {&q, &k, &v, &mask});
            const std::size_t b = q.size(0), h = q.size(1), tq = q.size(2), d = q.size(3);
            const std::size_t hkv = k.size(1), tk = k.size(2);
            if (h % hkv)
                throw std::invalid_argument("attention: query heads must be a multiple of key/value heads");
            Tensor kk = k, vv = v;
            if (hkv != h)
            {
                // Repeat each key/value head for its group of query heads (a broadcast view).
                const std::size_t group = h / hkv;
                kk = k.unsqueeze(2).expand({b, hkv, group, tk, d}).contiguous().reshape({b, h, tk, d});
                vv = v.unsqueeze(2).expand({b, hkv, group, tk, d}).contiguous().reshape({b, h, tk, d});
            }
            Tensor scores = mul(matmul(q, kk.transpose(-2, -1)), 1.0f / std::sqrt(float(d)));
            if (causal)
            {
                Tensor future;
                if (device.is_cpu())
                {
                    future = Tensor::zeros({tq, tk});
                    for (std::size_t i = 0; i < tq; ++i)
                    {
                        const std::size_t start = tk + i + 1 >= tq ? tk + i + 1 - tq : 0;
                        for (std::size_t j = start; j < tk; ++j)
                            future.at({i, j}) = 1.0f;
                    }
                }
                else
                {
                    future = Tensor::empty({tq, tk}, device);
                    backend::kernels(device).fill_causal_mask(future);
                }
                scores = masked_fill(scores, future, -std::numeric_limits<float>::infinity());
            }
            if (mask.defined())
                scores = add(scores, mask);
            return matmul(softmax(scores), vv);
        }

        // ---- Losses (built on the same kernels as nn::losses) ------------------------------

        // Applies a losses::Kind to every row of the last axis of `prediction` against
        // `target` (same shape) and returns the mean over rows.
        inline Tensor loss(losses::Kind kind, const Tensor &prediction, const Tensor &target, float param = 0.0f)
        {
            const Device device = detail::common_device("loss", {&prediction, &target});
            if (prediction.shape() != target.shape())
                throw std::invalid_argument("loss: prediction and target shapes differ");
            const Tensor p = prediction.contiguous(), t = target.contiguous();
            const std::size_t n = prediction.dim() ? prediction.size(-1) : 1, rows = n ? prediction.numel() / n : 0;
            if (!device.is_cpu())
            {
                Tensor out = Tensor::empty({}, device), grad;
                if (autograd::needs_grad({&prediction}))
                    grad = Tensor::empty_like(prediction);
                backend::kernels(device).loss(kind, param, p, t, n, out, grad);
                return autograd::record(out, "loss", {prediction}, [grad](const Tensor &g) { return std::vector<Tensor>{mul(grad, g)}; });
            }
            Tensor grad = Tensor::empty(prediction.shape());
            double total = 0.0;
            for (std::size_t r = 0; r < rows; ++r)
                total += losses::compute(kind, p.data() + r * n, t.data() + r * n, n, grad.data() + r * n, param);
            Tensor out = Tensor::scalar(static_cast<float>(total / double(rows)));
            return autograd::record(out, "loss", {prediction}, [grad, rows](const Tensor &g) {
                const float s = g.item() / float(rows);
                return std::vector<Tensor>{detail::unary_map(grad, [s](float v) { return v * s; })};
            });
        }

        inline Tensor mse(const Tensor &p, const Tensor &t) { return loss(losses::Kind::mse, p, t); }
        inline Tensor l1_loss(const Tensor &p, const Tensor &t) { return loss(losses::Kind::mae, p, t); }
        inline Tensor huber(const Tensor &p, const Tensor &t, float delta = 1.0f) { return loss(losses::Kind::huber, p, t, delta); }
        inline Tensor smooth_l1(const Tensor &p, const Tensor &t, float beta = 1.0f) { return loss(losses::Kind::smooth_l1, p, t, beta); }
        inline Tensor binary_cross_entropy(const Tensor &p, const Tensor &t) { return loss(losses::Kind::bce, p, t); }
        inline Tensor binary_cross_entropy_with_logits(const Tensor &z, const Tensor &t) { return loss(losses::Kind::bce_logits, z, t); }
        inline Tensor kl_div(const Tensor &log_p, const Tensor &t) { return loss(losses::Kind::kl_div, log_p, t); }
        inline Tensor hinge(const Tensor &p, const Tensor &t) { return loss(losses::Kind::hinge, p, t); }
        inline Tensor focal(const Tensor &z, const Tensor &t, float gamma = 2.0f) { return loss(losses::Kind::focal, z, t, gamma); }
        inline Tensor cosine_loss(const Tensor &p, const Tensor &t) { return loss(losses::Kind::cosine, p, t); }

        // Softmax cross-entropy over the last axis of `logits` with integer class targets
        // (one per row). Rows whose target equals `ignore_index` do not count.
        // `label_smoothing` mixes the one-hot target with a uniform distribution.
        inline Tensor cross_entropy(const Tensor &logits, const std::vector<std::size_t> &targets, float label_smoothing = 0.0f,
                                    std::size_t ignore_index = std::numeric_limits<std::size_t>::max())
        {
            const Tensor z = logits.contiguous();
            const std::size_t n = logits.size(-1);
            if (!n)
                throw std::invalid_argument("cross_entropy: expected at least one class");
            const std::size_t rows = logits.numel() / n;
            if (targets.size() != rows)
                throw std::invalid_argument("cross_entropy: one target per row required");
            if (!logits.device().is_cpu())
            {
                for (auto target : targets)
                    if (target != ignore_index && target >= n)
                        throw std::out_of_range("cross_entropy: target class out of range");
                Tensor out = Tensor::empty({}, logits.device()), grad;
                if (autograd::needs_grad({&logits}))
                    grad = Tensor::empty_like(logits);
                backend::kernels(logits.device()).class_loss(z, targets, label_smoothing, ignore_index, false, out, grad);
                return autograd::record(out, "cross_entropy", {logits}, [grad](const Tensor &g) { return std::vector<Tensor>{mul(grad, g)}; });
            }
            Tensor grad = Tensor::zeros(logits.shape());
            double total = 0.0;
            std::size_t counted = 0;
            for (std::size_t r = 0; r < rows; ++r)
            {
                if (targets[r] == ignore_index)
                    continue;
                if (targets[r] >= n)
                    throw std::out_of_range("cross_entropy: target class out of range");
                const float *row = z.data() + r * n;
                float *gr = grad.data() + r * n;
                const float top = *std::max_element(row, row + n);
                double sum = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += std::exp(double(row[i]) - top);
                const double log_z = top + std::log(sum);
                double row_loss = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const double target = (i == targets[r] ? 1.0 - label_smoothing : 0.0) + label_smoothing / double(n);
                    row_loss += target * (log_z - row[i]);
                    gr[i] = static_cast<float>(std::exp(double(row[i]) - log_z) - target);
                }
                total += row_loss;
                ++counted;
            }
            const double denom = double(std::max<std::size_t>(counted, 1));
            Tensor out = Tensor::scalar(static_cast<float>(total / denom));
            return autograd::record(out, "cross_entropy", {logits}, [grad, denom](const Tensor &g) {
                const float s = static_cast<float>(g.item() / denom);
                return std::vector<Tensor>{detail::unary_map(grad, [s](float v) { return v * s; })};
            });
        }

        // Negative log-likelihood of log-probabilities with integer targets (mean over rows).
        inline Tensor nll_loss(const Tensor &log_probs, const std::vector<std::size_t> &targets)
        {
            const std::size_t n = log_probs.size(-1);
            if (!n)
                throw std::invalid_argument("nll_loss: expected at least one class");
            const std::size_t rows = log_probs.numel() / n;
            if (targets.size() != rows)
                throw std::invalid_argument("nll_loss: one target per row required");
            for (auto target : targets)
                if (target >= n)
                    throw std::out_of_range("nll_loss: target class out of range");
            if (!log_probs.device().is_cpu())
            {
                Tensor out = Tensor::empty({}, log_probs.device()), grad;
                if (autograd::needs_grad({&log_probs}))
                    grad = Tensor::empty_like(log_probs);
                backend::kernels(log_probs.device()).class_loss(log_probs.contiguous(), targets, 0.0f, 0, true, out, grad);
                return autograd::record(out, "nll_loss", {log_probs}, [grad](const Tensor &g) { return std::vector<Tensor>{mul(grad, g)}; });
            }
            Tensor onehot = Tensor::zeros(log_probs.shape());
            for (std::size_t r = 0; r < rows; ++r)
                onehot.data()[r * n + targets.at(r)] = 1.0f;
            return loss(losses::Kind::nll, log_probs, onehot);
        }

        // Contrastive loss (Hadsell et al., 2006) for pairs [N, D]: similar pairs
        // (label 1) are pulled together, dissimilar pairs pushed beyond `margin`.
        inline Tensor contrastive(const Tensor &a, const Tensor &b, const Tensor &label, float margin = 1.0f)
        {
            const Tensor dist = sqrt(add(sum(square(sub(a, b)), -1), 1e-12f));
            const Tensor similar = mul(label, square(dist));
            const Tensor apart = mul(add(neg(label), 1.0f), square(relu(add(neg(dist), margin))));
            return mul(mean(add(similar, apart)), 0.5f);
        }

        // Triplet margin loss: mean max(0, d(a, p) - d(a, n) + margin) for [N, D] inputs.
        inline Tensor triplet(const Tensor &anchor, const Tensor &positive, const Tensor &negative, float margin = 1.0f)
        {
            const auto distance = [](const Tensor &x, const Tensor &y) { return sqrt(add(sum(square(sub(x, y)), -1), 1e-12f)); };
            return mean(relu(add(sub(distance(anchor, positive), distance(anchor, negative)), margin)));
        }
    }

    // Operators for tensors.
    inline Tensor operator+(const Tensor &a, const Tensor &b) { return ops::add(a, b); }
    inline Tensor operator-(const Tensor &a, const Tensor &b) { return ops::sub(a, b); }
    inline Tensor operator*(const Tensor &a, const Tensor &b) { return ops::mul(a, b); }
    inline Tensor operator/(const Tensor &a, const Tensor &b) { return ops::div(a, b); }
    inline Tensor operator+(const Tensor &a, float s) { return ops::add(a, s); }
    inline Tensor operator-(const Tensor &a, float s) { return ops::add(a, -s); }
    inline Tensor operator*(const Tensor &a, float s) { return ops::mul(a, s); }
    inline Tensor operator/(const Tensor &a, float s) { return ops::mul(a, 1.0f / s); }
    inline Tensor operator*(float s, const Tensor &a) { return ops::mul(a, s); }
    inline Tensor operator-(const Tensor &a) { return ops::neg(a); }

    // =====================================================================================
    // Parameters and modules (Level 2)
    // =====================================================================================

    // A named trainable tensor. Frozen parameters keep requires_grad false and are skipped
    // by optimizers. Two modules holding the same Tensor share that parameter.
    struct Parameter
    {
        std::string name;
        Tensor value;
        bool trainable() const { return value.requires_grad(); }
    };

    // Base class for model components. A module owns named parameters, named buffers
    // (state that is saved but not trained, such as running statistics) and child modules.
    // Numerical work happens in nn::ops; the virtual call happens once per module call,
    // never inside a kernel.
    class Module
    {
    public:
        virtual ~Module() = default;

        // The usual single-input forward pass. Modules with other signatures add their own.
        virtual Tensor forward(const Tensor &x) = 0;
        Tensor operator()(const Tensor &x) { return forward(x); }

        // All parameters of this module and its children, in registration order, with
        // dotted names ("block0.attention.wq"). A parameter shared by several modules is
        // listed once.
        std::vector<Parameter> parameters() const
        {
            std::vector<Parameter> out;
            std::vector<const void *> seen;
            collect("", out, seen, false);
            return out;
        }

        // Trainable parameter tensors only (the usual optimizer input).
        std::vector<Tensor> trainable_parameters() const
        {
            std::vector<Tensor> out;
            for (auto &p : parameters())
                if (p.trainable())
                    out.push_back(p.value);
            return out;
        }

        // Parameters and buffers together, for saving and loading.
        std::vector<Parameter> state() const
        {
            std::vector<Parameter> out;
            std::vector<const void *> seen;
            collect("", out, seen, true);
            return out;
        }

        std::size_t parameter_count() const
        {
            std::size_t n = 0;
            for (auto &p : parameters())
                n += p.value.numel();
            return n;
        }

        // Training mode enables dropout and batch statistics.
        void train(bool on = true)
        {
            m_training = on;
            for (auto &child : m_children)
                child.second->train(on);
        }
        void eval() { train(false); }
        bool training() const { return m_training; }

        // Stops (or resumes) gradient computation for every parameter of this module.
        void freeze(bool frozen = true)
        {
            for (auto &p : parameters())
                p.value.requires_grad(!frozen);
        }

        void zero_grad()
        {
            for (auto &p : parameters())
                p.value.zero_grad();
        }

    protected:
        Module() = default;
        Module(const Module &) = delete;
        Module &operator=(const Module &) = delete;

        Tensor &add_parameter(const std::string &name, Tensor value, bool trainable = true)
        {
            value.requires_grad(trainable);
            m_parameters.push_back({name, value});
            return m_parameters.back().value;
        }

        Tensor &add_buffer(const std::string &name, Tensor value)
        {
            m_buffers.push_back({name, value});
            return m_buffers.back().value;
        }

        template <typename M>
        std::shared_ptr<M> add_module(const std::string &name, std::shared_ptr<M> module)
        {
            m_children.emplace_back(name, module);
            return module;
        }

        // Shared random engine for initialization and dropout in this module tree.
        static std::mt19937 &rng()
        {
            NN_THREAD_LOCAL_INIT(std::mt19937, engine, 42u);
            return engine;
        }

    public:
        static void seed(std::uint32_t value) { rng().seed(value); }

        Device device() const
        {
            const auto owned = parameters();
            return owned.empty() ? Device::cpu() : owned.front().value.device();
        }

        void to(Device destination)
        {
            autograd::NoGradGuard guard;
            auto entries = state();
            std::vector<std::pair<Tensor, Tensor>> moves;
            moves.reserve(entries.size());
            for (auto &p : entries)
                if (p.value.device() != destination)
                    moves.emplace_back(p.value, p.value.to(destination));
            for (auto &entry : moves)
            {
                auto &dst = entry.first.impl();
                auto &src = entry.second.impl();
                dst.storage = std::move(src.storage);
                dst.strides.swap(src.strides);
                dst.offset = 0;
                dst.grad.reset();
            }
        }

    private:
        void collect(const std::string &prefix, std::vector<Parameter> &out, std::vector<const void *> &seen, bool with_buffers) const
        {
            const auto take = [&](const Parameter &p) {
                if (std::find(seen.begin(), seen.end(), p.value.id()) != seen.end())
                    return;
                seen.push_back(p.value.id());
                out.push_back({prefix + p.name, p.value});
            };
            for (const auto &p : m_parameters)
                take(p);
            if (with_buffers)
                for (const auto &b : m_buffers)
                    take(b);
            for (const auto &child : m_children)
                child.second->collect(prefix + child.first + ".", out, seen, with_buffers);
        }

        // Deques keep references stable: layers hold references to their parameters.
        std::deque<Parameter> m_parameters, m_buffers;
        std::vector<std::pair<std::string, std::shared_ptr<Module>>> m_children;
        bool m_training = true;
    };

    namespace layers
    {
        // Fully connected layer: y = x W^T + b with W of shape [out, in].
        class Linear : public Module
        {
        public:
            Tensor &weight, *bias;

            Linear(std::size_t in, std::size_t out, bool use_bias = true, initializers::Matrix init = initializers::he_uniform())
                : weight(add_parameter("weight", make_weight(in, out, init))), bias(use_bias ? &add_parameter("bias", Tensor::zeros({out})) : nullptr) {}

            Tensor forward(const Tensor &x) override { return ops::linear(x, weight, bias ? *bias : Tensor()); }

        private:
            static Tensor make_weight(std::size_t in, std::size_t out, const initializers::Matrix &init)
            {
                Tensor w = Tensor::empty({out, in});
                init(rng(), w.data(), out, in);
                return w;
            }
        };

        // Applies an activation from the catalog. With `trainable`, the activation's
        // parameters (for example the PReLU slope) become a trainable parameter.
        class Activation : public Module
        {
        public:
            Activation(unsigned id, std::vector<float> params = {}, bool trainable = false) : m_id(id)
            {
                if (activations::info(id).layer)
                {
                    if (trainable)
                        throw std::invalid_argument("Layer activations have no trainable parameters");
                    return;
                }
                const auto resolved = activations::resolve(id, params);
                m_fixed = resolved.params;
                if (trainable)
                    m_params = &add_parameter("params", Tensor::from(m_fixed));
            }

            Tensor forward(const Tensor &x) override
            {
                if (activations::info(m_id).layer)
                    return ops::layer_activation(x, m_id);
                return m_params ? ops::activation(x, m_id, *m_params) : ops::activation(x, m_id, m_fixed);
            }

        private:
            unsigned m_id;
            std::vector<float> m_fixed;
            Tensor *m_params = nullptr;
        };

        // Arbitrary function as a module (for quick composition in Sequential).
        class Lambda : public Module
        {
        public:
            explicit Lambda(std::function<Tensor(const Tensor &)> fn) : m_fn(std::move(fn)) {}
            Tensor forward(const Tensor &x) override { return m_fn(x); }

        private:
            std::function<Tensor(const Tensor &)> m_fn;
        };

        class Dropout : public Module
        {
        public:
            explicit Dropout(float p) : m_p(p) {}
            Tensor forward(const Tensor &x) override { return ops::dropout(x, m_p, training(), rng()); }

        private:
            float m_p;
        };

        class LayerNorm : public Module
        {
        public:
            Tensor &gamma, &beta;
            explicit LayerNorm(std::size_t dim, float eps = 1e-5f)
                : gamma(add_parameter("gamma", Tensor::ones({dim}))), beta(add_parameter("beta", Tensor::zeros({dim}))), m_eps(eps) {}
            Tensor forward(const Tensor &x) override { return ops::layer_norm(x, gamma, beta, m_eps); }

        private:
            float m_eps;
        };

        class RMSNorm : public Module
        {
        public:
            Tensor &gamma;
            explicit RMSNorm(std::size_t dim, float eps = 1e-6f) : gamma(add_parameter("gamma", Tensor::ones({dim}))), m_eps(eps) {}
            Tensor forward(const Tensor &x) override { return ops::rms_norm(x, gamma, m_eps); }

        private:
            float m_eps;
        };

        // Batch normalization over channel axis 1 of [N, C] or [N, C, ...] inputs.
        class BatchNorm : public Module
        {
        public:
            Tensor &gamma, &beta, &running_mean, &running_var;
            explicit BatchNorm(std::size_t channels, float momentum = 0.1f, float eps = 1e-5f)
                : gamma(add_parameter("gamma", Tensor::ones({channels}))), beta(add_parameter("beta", Tensor::zeros({channels}))),
                  running_mean(add_buffer("running_mean", Tensor::zeros({channels}))), running_var(add_buffer("running_var", Tensor::ones({channels}))),
                  m_momentum(momentum), m_eps(eps) {}
            Tensor forward(const Tensor &x) override
            {
                return ops::batch_norm(x, running_mean, running_var, gamma, beta, training(), m_momentum, m_eps);
            }

        private:
            float m_momentum, m_eps;
        };

        // Group normalization; InstanceNorm is GroupNorm with groups == channels.
        class GroupNorm : public Module
        {
        public:
            Tensor &gamma, &beta;
            GroupNorm(std::size_t groups, std::size_t channels, float eps = 1e-5f)
                : gamma(add_parameter("gamma", Tensor::ones({channels}))), beta(add_parameter("beta", Tensor::zeros({channels}))), m_groups(groups), m_eps(eps) {}
            Tensor forward(const Tensor &x) override { return ops::group_norm(x, m_groups, gamma, beta, m_eps); }

        private:
            std::size_t m_groups;
            float m_eps;
        };

        class Conv2d : public Module
        {
        public:
            Tensor &weight, *bias;
            Conv2d(std::size_t in_channels, std::size_t out_channels, std::size_t kernel, ops::Conv2dOptions options = {}, bool use_bias = true)
                : weight(add_parameter("weight", make_weight(in_channels, out_channels, kernel))),
                  bias(use_bias ? &add_parameter("bias", Tensor::zeros({out_channels})) : nullptr), m_options(options) {}
            Tensor forward(const Tensor &x) override { return ops::conv2d(x, weight, bias ? *bias : Tensor(), m_options); }

        private:
            ops::Conv2dOptions m_options;
            static Tensor make_weight(std::size_t in, std::size_t out, std::size_t k)
            {
                Tensor w = Tensor::empty({out, in, k, k});
                initializers::he_uniform()(rng(), w.data(), out, in * k * k);
                return w;
            }
        };

        class MaxPool2d : public Module
        {
        public:
            explicit MaxPool2d(std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0) : m_k(kernel), m_s(stride), m_p(padding) {}
            Tensor forward(const Tensor &x) override { return ops::max_pool2d(x, m_k, m_s, m_p); }

        private:
            std::size_t m_k, m_s, m_p;
        };

        class AvgPool2d : public Module
        {
        public:
            explicit AvgPool2d(std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0) : m_k(kernel), m_s(stride), m_p(padding) {}
            Tensor forward(const Tensor &x) override { return ops::avg_pool2d(x, m_k, m_s, m_p); }

        private:
            std::size_t m_k, m_s, m_p;
        };

        // Flattens all axes after the first: [N, ...] -> [N, rest].
        class Flatten : public Module
        {
        public:
            Tensor forward(const Tensor &x) override
            {
                const auto batch = x.size(0);
                const auto width = batch ? x.numel() / batch : std::accumulate(x.shape().begin() + 1, x.shape().end(),
                                                                              std::size_t{1}, std::multiplies<std::size_t>());
                return x.reshape({batch, width});
            }
        };

        // Token embedding table [vocabulary, dim]. Call lookup() with token IDs.
        class Embedding : public Module
        {
        public:
            Tensor &weight;
            Embedding(std::size_t vocabulary, std::size_t dim, float stddev = 0.02f)
                : weight(add_parameter("weight", Tensor::randn({vocabulary, dim}, rng(), 0.0f, stddev))) {}
            // ids (row-major, shape ids_shape) -> [*ids_shape, dim]
            Tensor lookup(const std::vector<std::size_t> &ids, const Shape &ids_shape) { return ops::embedding(weight, ids, ids_shape); }
            // x holds token IDs as floats.
            Tensor forward(const Tensor &x) override
            {
                std::vector<std::size_t> ids;
                for (float v : x.to_vector())
                    ids.push_back(static_cast<std::size_t>(v));
                return lookup(ids, x.shape());
            }
        };

        // Runs child modules in order.
        class Sequential : public Module
        {
        public:
            Sequential() = default;

            template <typename M>
            std::shared_ptr<M> add(std::shared_ptr<M> module)
            {
                m_layers.push_back(module);
                return add_module(std::to_string(m_layers.size() - 1), module);
            }
            // Constructs a module in place: seq.emplace<layers::Linear>(4, 8).
            template <typename M, typename... Args>
            std::shared_ptr<M> emplace(Args &&...args) { return add(std::make_shared<M>(std::forward<Args>(args)...)); }

            Tensor forward(const Tensor &x) override
            {
                Tensor y = x;
                for (auto &layer : m_layers)
                    y = layer->forward(y);
                return y;
            }
            std::size_t size() const { return m_layers.size(); }
            Module &operator[](std::size_t i) { return *m_layers.at(i); }

        private:
            std::vector<std::shared_ptr<Module>> m_layers;
        };

        // y = x + f(x)
        class Residual : public Module
        {
        public:
            explicit Residual(std::shared_ptr<Module> inner) : m_inner(add_module("inner", std::move(inner))) {}
            Tensor forward(const Tensor &x) override { return ops::add(x, m_inner->forward(x)); }

        private:
            std::shared_ptr<Module> m_inner;
        };

        // ---- Recurrent layers ----------------------------------------------------------------
        // Input [B, T, in] -> outputs [B, T, hidden]. The final state is kept in last_state().
        enum class Cell
        {
            rnn,  // h' = tanh(W x + U h + b)
            lstm, // Hochreiter and Schmidhuber (1997), gates i, f, g, o
            gru   // Cho et al. (2014), gates r, z, n
        };

        class Recurrent : public Module
        {
        public:
            Recurrent(Cell cell, std::size_t in, std::size_t hidden) : m_cell(cell), m_hidden(hidden)
            {
                const std::size_t gates = cell == Cell::lstm ? 4 : cell == Cell::gru ? 3 : 1;
                const float limit = 1.0f / std::sqrt(float(hidden));
                m_wx = &add_parameter("w_input", Tensor::rand({gates * hidden, in}, rng(), -limit, limit));
                m_wh = &add_parameter("w_hidden", Tensor::rand({gates * hidden, hidden}, rng(), -limit, limit));
                m_bx = &add_parameter("b_input", Tensor::zeros({gates * hidden}));
                m_bh = &add_parameter("b_hidden", Tensor::zeros({gates * hidden}));
            }

            // Runs the sequence from zero state (or `state`, as returned by last_state()).
            Tensor forward(const Tensor &x) override { return run(x, {}); }

            Tensor run(const Tensor &x, std::vector<Tensor> state)
            {
                const std::size_t b = x.size(0), t = x.size(1), h = m_hidden;
                if (state.empty())
                {
                    state.push_back(Tensor::zeros({b, h}, x.device()));
                    if (m_cell == Cell::lstm)
                        state.push_back(Tensor::zeros({b, h}, x.device()));
                }
                // Input projections for all steps at once (one large matrix product).
                const Tensor projected = ops::linear(x, *m_wx, *m_bx); // [B, T, gates*H]
                std::vector<Tensor> outputs;
                for (std::size_t step = 0; step < t; ++step)
                {
                    const Tensor xi = projected.select(1, step);
                    const Tensor hh = ops::linear(state[0], *m_wh, *m_bh);
                    const auto gate = [&](const Tensor &m, std::size_t i) { return m.slice(1, i * h, (i + 1) * h); };
                    if (m_cell == Cell::rnn)
                        state[0] = ops::tanh(ops::add(xi, hh));
                    else if (m_cell == Cell::lstm)
                    {
                        const Tensor z = ops::add(xi, hh);
                        const Tensor i = ops::sigmoid(gate(z, 0)), f = ops::sigmoid(gate(z, 1)), g = ops::tanh(gate(z, 2)), o = ops::sigmoid(gate(z, 3));
                        state[1] = ops::add(ops::mul(f, state[1]), ops::mul(i, g));
                        state[0] = ops::mul(o, ops::tanh(state[1]));
                    }
                    else
                    {
                        const Tensor r = ops::sigmoid(ops::add(gate(xi, 0), gate(hh, 0)));
                        const Tensor z = ops::sigmoid(ops::add(gate(xi, 1), gate(hh, 1)));
                        const Tensor n = ops::tanh(ops::add(gate(xi, 2), ops::mul(r, gate(hh, 2))));
                        // h' = (1 - z) n + z h
                        state[0] = ops::add(n, ops::mul(z, ops::sub(state[0], n)));
                    }
                    outputs.push_back(state[0]);
                }
                m_state = state;
                return ops::stack(outputs, 1);
            }

            const std::vector<Tensor> &last_state() const { return m_state; }

        private:
            Cell m_cell;
            std::size_t m_hidden;
            Tensor *m_wx, *m_wh, *m_bx, *m_bh;
            std::vector<Tensor> m_state;
        };

        // ---- Transformer components -------------------------------------------------------

        // Key/value cache for autoregressive generation: one entry per attention layer,
        // holding all past keys and values ([B, Hkv, T, D]).
        struct KVCache
        {
            std::vector<Tensor> keys, values;
            std::size_t length() const { return keys.empty() || !keys[0].defined() ? 0 : keys[0].size(2); }
            void clear() { keys.clear(), values.clear(); }
        };

        struct AttentionOptions
        {
            std::size_t heads = 4;
            std::size_t kv_heads = 0; // 0: same as heads; fewer gives grouped-query attention
            bool causal = true;
            bool rope = true;         // rotary position embedding on queries and keys
            float rope_base = 10000.0f;
            bool bias = false;
        };

        // Multi-head (or grouped-query) self-attention on [B, T, dim].
        class MultiHeadAttention : public Module
        {
        public:
            std::shared_ptr<Linear> wq, wk, wv, wo;

            MultiHeadAttention(std::size_t dim, AttentionOptions options) : m_dim(dim), m_options(options)
            {
                if (!m_options.kv_heads)
                    m_options.kv_heads = m_options.heads;
                if (dim % m_options.heads || m_options.heads % m_options.kv_heads)
                    throw std::invalid_argument("Attention: dim must divide into heads, heads into kv_heads");
                m_head_dim = dim / m_options.heads;
                const auto init = initializers::xavier_uniform();
                wq = add_module("wq", std::make_shared<Linear>(dim, dim, options.bias, init));
                wk = add_module("wk", std::make_shared<Linear>(dim, m_options.kv_heads * m_head_dim, options.bias, init));
                wv = add_module("wv", std::make_shared<Linear>(dim, m_options.kv_heads * m_head_dim, options.bias, init));
                wo = add_module("wo", std::make_shared<Linear>(dim, dim, options.bias, init));
            }

            Tensor forward(const Tensor &x) override { return forward(x, nullptr, 0); }

            // With a cache, appends this call's keys and values to cache->keys[layer].
            Tensor forward(const Tensor &x, KVCache *cache, std::size_t layer)
            {
                const std::size_t b = x.size(0), t = x.size(1), h = m_options.heads, hkv = m_options.kv_heads, d = m_head_dim;
                const std::size_t start = cache && layer < cache->keys.size() && cache->keys[layer].defined() ? cache->keys[layer].size(2) : 0;
                const auto heads = [&](const Tensor &y, std::size_t n) { return y.reshape({b, t, n, d}).transpose(1, 2); };
                Tensor q = heads(wq->forward(x), h), k = heads(wk->forward(x), hkv), v = heads(wv->forward(x), hkv);
                if (m_options.rope)
                    q = ops::rope(q, start, m_options.rope_base), k = ops::rope(k, start, m_options.rope_base);
                if (cache)
                {
                    if (cache->keys.size() <= layer)
                        cache->keys.resize(layer + 1), cache->values.resize(layer + 1);
                    if (cache->keys[layer].defined())
                    {
                        k = ops::concat({cache->keys[layer], k}, 2);
                        v = ops::concat({cache->values[layer], v}, 2);
                    }
                    cache->keys[layer] = k.detach(), cache->values[layer] = v.detach();
                }
                const Tensor y = ops::attention(q, k, v, m_options.causal);
                return wo->forward(y.transpose(1, 2).reshape({b, t, h * d}));
            }

        private:
            std::size_t m_dim, m_head_dim;
            AttentionOptions m_options;
        };

        // Position-wise feed-forward network. Gated (SwiGLU, Shazeer 2020):
        // w2(silu(w1 x) * w3 x); otherwise w2(gelu(w1 x)).
        class FeedForward : public Module
        {
        public:
            std::shared_ptr<Linear> w1, w2, w3;
            FeedForward(std::size_t dim, std::size_t hidden, bool gated = true)
            {
                w1 = add_module("w1", std::make_shared<Linear>(dim, hidden, false));
                w2 = add_module("w2", std::make_shared<Linear>(hidden, dim, false, initializers::xavier_uniform()));
                if (gated)
                    w3 = add_module("w3", std::make_shared<Linear>(dim, hidden, false));
            }
            Tensor forward(const Tensor &x) override
            {
                if (w3)
                    return w2->forward(ops::mul(ops::silu(w1->forward(x)), w3->forward(x)));
                return w2->forward(ops::gelu(w1->forward(x)));
            }
        };

        // Mixture of experts (Shazeer et al., 2017): a router picks the top-k experts per
        // token and mixes their outputs with softmax weights over the chosen experts.
        // Only the chosen experts run for each token.
        class MixtureOfExperts : public Module
        {
        public:
            std::shared_ptr<Linear> router;
            std::vector<std::shared_ptr<FeedForward>> experts;

            MixtureOfExperts(std::size_t dim, std::size_t hidden, std::size_t count, std::size_t top_k = 2, bool gated = true) : m_top_k(top_k)
            {
                if (top_k == 0 || top_k > count)
                    throw std::invalid_argument("MixtureOfExperts: need 1 <= top_k <= count");
                router = add_module("router", std::make_shared<Linear>(dim, count, false, initializers::xavier_uniform()));
                for (std::size_t e = 0; e < count; ++e)
                    experts.push_back(add_module("expert" + std::to_string(e), std::make_shared<FeedForward>(dim, hidden, gated)));
            }

            Tensor forward(const Tensor &x) override
            {
                const std::size_t dim = x.size(-1), tokens = x.numel() / dim, count = experts.size();
                const Tensor flat = x.reshape({tokens, dim});
                const Tensor logits = router->forward(flat); // [tokens, count]
                // Top-k selection per token (a discrete choice: no gradient through the indices).
                Tensor mask = Tensor::zeros({tokens, count});
                {
                    const Tensor l = logits.device().is_cpu() ? logits.contiguous() : logits.to(Device::cpu()).detach();
                    std::vector<std::size_t> order(count);
                    for (std::size_t t = 0; t < tokens; ++t)
                    {
                        std::iota(order.begin(), order.end(), std::size_t{0});
                        std::partial_sort(order.begin(), order.begin() + std::ptrdiff_t(m_top_k), order.end(),
                                          [&](std::size_t a, std::size_t b) { return l.data()[t * count + a] > l.data()[t * count + b]; });
                        for (std::size_t j = m_top_k; j < count; ++j)
                            mask.data()[t * count + order[j]] = 1.0f;
                    }
                }
                Tensor active = mask;
                if (!x.device().is_cpu())
                {
                    active = Tensor::empty_like(logits);
                    backend::kernels(x.device()).upload_small(active, mask.data());
                }
                const Tensor weights = ops::softmax(ops::masked_fill(logits, active, -std::numeric_limits<float>::infinity()));
                Tensor out = Tensor::zeros({tokens, dim}, x.device());
                for (std::size_t e = 0; e < count; ++e)
                {
                    std::vector<std::size_t> chosen;
                    for (std::size_t t = 0; t < tokens; ++t)
                        if (mask.data()[t * count + e] == 0.0f)
                            chosen.push_back(t);
                    if (chosen.empty())
                        continue;
                    const Tensor y = experts[e]->forward(ops::index_select(flat, chosen));             // [n, dim]
                    const Tensor w = ops::index_select(weights.slice(1, e, e + 1).contiguous(), chosen); // [n, 1]
                    out = ops::add(out, scatter_rows(ops::mul(y, w), chosen, tokens));
                }
                return out.reshape(x.shape());
            }

        private:
            std::size_t m_top_k;

            // Places rows of y at `rows` of a zero [count, dim] tensor (differentiable in y).
            static Tensor scatter_rows(const Tensor &y, const std::vector<std::size_t> &rows, std::size_t count)
            {
                const std::size_t dim = y.size(1);
                const Tensor yc = y.contiguous();
                if (!y.device().is_cpu())
                {
                    Tensor out = Tensor::empty({count, dim}, y.device());
                    backend::kernels(y.device()).scatter_add_rows(out, rows, dim, yc);
                    return autograd::record(out, "scatter_rows", {y}, [rows](const Tensor &g) {
                        return std::vector<Tensor>{ops::index_select(g, rows)};
                    });
                }
                Tensor out = Tensor::zeros({count, dim});
                for (std::size_t i = 0; i < rows.size(); ++i)
                    std::copy(yc.data() + i * dim, yc.data() + (i + 1) * dim, out.data() + rows[i] * dim);
                return autograd::record(out, "scatter_rows", {y}, [rows, dim](const Tensor &g) {
                    const Tensor gc = g.contiguous();
                    Tensor gy = Tensor::empty({rows.size(), dim});
                    for (std::size_t i = 0; i < rows.size(); ++i)
                        std::copy(gc.data() + rows[i] * dim, gc.data() + (rows[i] + 1) * dim, gy.data() + i * dim);
                    return std::vector<Tensor>{gy};
                });
            }
        };

        struct TransformerOptions
        {
            AttentionOptions attention;
            std::size_t ffn_hidden = 0; // 0: 4 * dim (or 8/3 * dim rounded for gated FFNs)
            bool gated_ffn = true;
            bool rms_norm = true;       // RMSNorm (true) or LayerNorm (false)
            std::size_t experts = 0;    // > 0: mixture-of-experts feed-forward
            std::size_t top_k = 2;
            float dropout = 0.0f;
        };

        // Pre-norm transformer block: x + attn(norm(x)), then x + ffn(norm(x)).
        class TransformerBlock : public Module
        {
        public:
            std::shared_ptr<Module> norm1, norm2, ffn;
            std::shared_ptr<MultiHeadAttention> attention;

            TransformerBlock(std::size_t dim, TransformerOptions o) : m_dropout(o.dropout)
            {
                const auto norm = [&](const char *name) -> std::shared_ptr<Module> {
                    if (o.rms_norm)
                        return add_module(name, std::make_shared<RMSNorm>(dim));
                    return add_module(name, std::make_shared<LayerNorm>(dim));
                };
                norm1 = norm("norm1");
                attention = add_module("attention", std::make_shared<MultiHeadAttention>(dim, o.attention));
                norm2 = norm("norm2");
                const std::size_t hidden = o.ffn_hidden ? o.ffn_hidden : o.gated_ffn ? ((8 * dim / 3 + 7) / 8) * 8 : 4 * dim;
                if (o.experts)
                    ffn = add_module("ffn", std::make_shared<MixtureOfExperts>(dim, hidden, o.experts, o.top_k, o.gated_ffn));
                else
                    ffn = add_module("ffn", std::make_shared<FeedForward>(dim, hidden, o.gated_ffn));
            }

            Tensor forward(const Tensor &x) override { return forward(x, nullptr, 0); }

            Tensor forward(const Tensor &x, KVCache *cache, std::size_t layer)
            {
                Tensor h = ops::add(x, ops::dropout(attention->forward(norm1->forward(x), cache, layer), m_dropout, training(), rng()));
                return ops::add(h, ops::dropout(ffn->forward(norm2->forward(h)), m_dropout, training(), rng()));
            }

        private:
            float m_dropout;
        };
    }

    // =====================================================================================
    // Models
    // =====================================================================================
    namespace models
    {
        // A tensor-based multilayer perceptron: Linear layers with one activation between them.
        class MLP : public layers::Sequential
        {
        public:
            MLP(const std::vector<std::size_t> &widths, unsigned activation = activation_id::relu, unsigned output_activation = activation_id::linear)
            {
                if (widths.size() < 2)
                    throw std::invalid_argument("MLP needs at least input and output widths");
                for (std::size_t i = 1; i < widths.size(); ++i)
                {
                    emplace<layers::Linear>(widths[i - 1], widths[i]);
                    const unsigned id = i + 1 < widths.size() ? activation : output_activation;
                    if (id != activation_id::linear)
                        emplace<layers::Activation>(id);
                }
            }
        };

        struct LanguageModelOptions
        {
            std::size_t vocabulary = 256;
            std::size_t dim = 128;
            std::size_t layers = 4;
            std::size_t max_length = 512;          // used by learned position embeddings
            bool learned_positions = false;        // add a learned position table (in addition to or instead of RoPE)
            bool tie_embeddings = true;            // output projection shares the token embedding
            layers::TransformerOptions block;
        };

        // Decoder-only transformer language model: embeddings, transformer blocks, final
        // norm and a projection to vocabulary logits.
        class TransformerLM : public Module
        {
        public:
            std::shared_ptr<layers::Embedding> tokens, positions;
            std::vector<std::shared_ptr<layers::TransformerBlock>> blocks;
            std::shared_ptr<Module> norm;
            std::shared_ptr<layers::Linear> head;

            explicit TransformerLM(LanguageModelOptions o) : m_options(o)
            {
                tokens = add_module("tokens", std::make_shared<layers::Embedding>(o.vocabulary, o.dim));
                if (o.learned_positions)
                    positions = add_module("positions", std::make_shared<layers::Embedding>(o.max_length, o.dim));
                for (std::size_t i = 0; i < o.layers; ++i)
                    blocks.push_back(add_module("block" + std::to_string(i), std::make_shared<layers::TransformerBlock>(o.dim, o.block)));
                if (o.block.rms_norm)
                    norm = add_module("norm", std::make_shared<layers::RMSNorm>(o.dim));
                else
                    norm = add_module("norm", std::make_shared<layers::LayerNorm>(o.dim));
                if (!o.tie_embeddings)
                    head = add_module("head", std::make_shared<layers::Linear>(o.dim, o.vocabulary, false, initializers::xavier_uniform()));
            }

            const LanguageModelOptions &options() const { return m_options; }

            // ids: [B, T] token IDs (row-major) -> logits [B, T, vocabulary].
            Tensor logits(const std::vector<std::size_t> &ids, std::size_t batch, layers::KVCache *cache = nullptr)
            {
                const std::size_t t = ids.size() / batch;
                const std::size_t start = cache ? cache->length() : 0;
                Tensor x = tokens->lookup(ids, {batch, t});
                if (positions)
                {
                    std::vector<std::size_t> pos(t);
                    for (std::size_t i = 0; i < t; ++i)
                    {
                        if (start + i >= m_options.max_length)
                            throw std::out_of_range("TransformerLM: sequence longer than max_length");
                        pos[i] = start + i;
                    }
                    x = ops::add(x, positions->lookup(pos, {1, t}));
                }
                for (std::size_t i = 0; i < blocks.size(); ++i)
                    x = blocks[i]->forward(x, cache, i);
                x = norm->forward(x);
                return head ? head->forward(x) : ops::linear(x, tokens->weight);
            }

            Tensor forward(const Tensor &ids) override
            {
                std::vector<std::size_t> list;
                for (float v : ids.to_vector())
                    list.push_back(static_cast<std::size_t>(v));
                return logits(list, ids.dim() == 2 ? ids.size(0) : 1);
            }

            // Next-token cross-entropy over sequences ids [B, T]: predicts ids[t+1] from ids[..t].
            Tensor loss(const std::vector<std::size_t> &ids, std::size_t batch)
            {
                const std::size_t t = ids.size() / batch;
                std::vector<std::size_t> inputs, targets;
                for (std::size_t b = 0; b < batch; ++b)
                    for (std::size_t i = 0; i + 1 < t; ++i)
                        inputs.push_back(ids[b * t + i]), targets.push_back(ids[b * t + i + 1]);
                const Tensor z = logits(inputs, batch);
                return ops::cross_entropy(z.reshape({batch * (t - 1), m_options.vocabulary}), targets);
            }

        private:
            LanguageModelOptions m_options;
        };

        // ---- Token sampling and generation ------------------------------------------------
        struct SamplingOptions
        {
            float temperature = 1.0f; // 0: greedy (argmax)
            std::size_t top_k = 0;    // 0: no top-k filter
            float top_p = 1.0f;       // nucleus sampling threshold; 1: no filter
        };

        // Picks a token from one row of logits.
        inline std::size_t sample(const float *logits, std::size_t n, const SamplingOptions &o, std::mt19937 &rng)
        {
            if (o.temperature <= 0.0f)
                return std::size_t(std::max_element(logits, logits + n) - logits);
            std::vector<std::pair<float, std::size_t>> ranked(n);
            for (std::size_t i = 0; i < n; ++i)
                ranked[i] = {logits[i] / o.temperature, i};
            std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            std::size_t keep = o.top_k ? std::min(o.top_k, n) : n;
            std::vector<float> probs(keep);
            double total = 0.0;
            for (std::size_t i = 0; i < keep; ++i)
                total += (probs[i] = std::exp(ranked[i].first - ranked[0].first));
            if (o.top_p < 1.0f)
            {
                double cumulative = 0.0;
                std::size_t i = 0;
                for (; i < keep; ++i)
                    if ((cumulative += probs[i] / total) >= o.top_p)
                        break;
                keep = std::min(keep, i + 1);
            }
            std::discrete_distribution<std::size_t> pick(probs.begin(), probs.begin() + std::ptrdiff_t(keep));
            return ranked[pick(rng)].second;
        }

        // Autoregressive generation with a key/value cache: the prompt is processed once,
        // then each new token costs one single-position forward pass.
        inline std::vector<std::size_t> generate(TransformerLM &model, std::vector<std::size_t> prompt, std::size_t new_tokens,
                                                 const SamplingOptions &options, std::mt19937 &rng)
        {
            if (prompt.empty())
                throw std::invalid_argument("generate: the prompt needs at least one token");
            autograd::NoGradGuard no_grad;
            const bool was_training = model.training();
            model.eval();
            layers::KVCache cache;
            Tensor z = model.logits(prompt, 1, &cache);
            const std::size_t v = model.options().vocabulary;
            for (std::size_t i = 0; i < new_tokens; ++i)
            {
                std::size_t token;
                if (z.device().is_cpu())
                {
                    const Tensor last = z.contiguous();
                    token = sample(last.data() + (last.numel() - v), v, options, rng);
                }
                else
                {
                    const auto last = z.select(1, z.size(1) - 1).to_vector();
                    token = sample(last.data(), v, options, rng);
                }
                prompt.push_back(token);
                if (i + 1 < new_tokens)
                    z = model.logits({token}, 1, &cache);
            }
            model.train(was_training);
            return prompt;
        }

        // Maps text to byte IDs (0-255) and back: a tokenizer with no training needed.
        struct ByteTokenizer
        {
            std::size_t vocabulary() const { return 256; }
            std::vector<std::size_t> encode(std::string_view text) const
            {
                std::vector<std::size_t> ids;
                for (unsigned char c : text)
                    ids.push_back(c);
                return ids;
            }
            std::string decode(const std::vector<std::size_t> &ids) const
            {
                std::string text;
                for (auto id : ids)
                    text.push_back(static_cast<char>(id & 0xff));
                return text;
            }
        };
    }

    // =====================================================================================
    // Tensor optimizers
    // =====================================================================================
    namespace optimizers
    {
        // Parameters that share one learning rate and settings.
        struct Group
        {
            std::vector<Tensor> parameters;
            double learning_rate = 1e-3;
            Settings settings;
        };

        // Applies optimizers::update() to tensor parameters with accumulated gradients.
        class TensorOptimizer
        {
        public:
            TensorOptimizer(std::vector<Tensor> parameters, Settings settings, double learning_rate)
            {
                add_group({std::move(parameters), learning_rate, settings});
            }
            explicit TensorOptimizer(std::vector<Group> groups)
            {
                for (auto &g : groups)
                    add_group(std::move(g));
            }

            void add_group(Group group)
            {
                m_states.emplace_back(group.parameters.size());
                m_device_states.emplace_back();
                m_groups.push_back(std::move(group));
            }

            // Learning-rate multiplier as a function of the step count (optional).
            void set_schedule(Schedule schedule) { m_schedule = std::move(schedule); }

            // Rescales all gradients so their combined L2 norm is at most max_norm (0: off).
            void set_gradient_clipping(double max_norm) { m_clip = max_norm; }

            // One update for every parameter with a gradient. Gradients are left in place;
            // call zero_grad() before the next accumulation.
            void step()
            {
                if (m_clip > 0.0)
                {
                    double squared = 0.0;
                    std::vector<Tensor> device_grads;
                    Device device = Device::cpu();
                    bool have_device = false;
                    for (const auto &group : m_groups)
                        for (const auto &p : group.parameters)
                        {
                            const Tensor g = p.grad();
                            if (!g.defined())
                                continue;
                            if (have_device && p.device() != device)
                                throw std::invalid_argument("Optimizer clipping requires one device");
                            device = p.device();
                            have_device = true;
                            if (device.is_cpu())
                                squared += backend::cpu::dot(g.data(), g.data(), p.numel());
                            else
                                device_grads.push_back(g);
                        }
                    if (!device_grads.empty())
                        backend::kernels(device).clip_total_norm(device_grads, m_clip);
                    else
                    {
                        const double norm = std::sqrt(squared);
                        if (norm > m_clip)
                            for (const auto &group : m_groups)
                                for (const auto &p : group.parameters)
                                    if (p.grad().defined())
                                        scale(p.grad(), float(m_clip / norm));
                    }
                }
                const double factor = m_schedule ? m_schedule(m_step) : 1.0;
                for (std::size_t gi = 0; gi < m_groups.size(); ++gi)
                {
                    auto &group = m_groups[gi];
                    for (std::size_t i = 0; i < group.parameters.size(); ++i)
                    {
                        Tensor &p = group.parameters[i];
                        const Tensor g = p.grad();
                        if (!g.defined() || !p.requires_grad())
                            continue;
                        if (!p.is_contiguous())
                            throw std::invalid_argument("Optimizer parameters must be contiguous tensors");
                        const auto lr = group.learning_rate * factor;
                        if (p.device().is_cpu())
                            update(group.settings, m_states[gi][i], p.data(), g.data(), p.numel(), lr);
                        else
                            update_device(group.settings, m_device_states[gi], i, p, g.contiguous(), lr);
                    }
                }
                ++m_step;
            }

            void zero_grad()
            {
                for (auto &g : m_groups)
                    for (auto &p : g.parameters)
                        p.zero_grad();
            }

            std::size_t steps() const { return m_step; }
            std::vector<Group> &groups() { return m_groups; }

        private:
            static void scale(Tensor g, float s)
            {
                for (std::size_t i = 0, n = g.numel(); i < n; ++i)
                    g.data()[i] *= s;
            }

            struct DeviceState
            {
                Tensor m, v, extra;
                Device device{};
                std::uint64_t step = 0;
            };

            static void update_device(const Settings &s, std::vector<DeviceState> &states, std::size_t i,
                                      const Tensor &p, const Tensor &g, double lr)
            {
                if (states.size() <= i)
                    states.resize(i + 1);
                auto &state = states[i];
                if (state.device != p.device())
                {
                    state = DeviceState{};
                    state.device = p.device();
                }
                const auto ensure = [&p](Tensor &t) {
                    if (!t.defined() || t.shape() != p.shape())
                        t = Tensor::zeros_like(p);
                };
                if ((s.kind == Kind::sgd && s.momentum != 0.0) || (s.kind == Kind::rmsprop && s.momentum != 0.0) ||
                    s.kind == Kind::adadelta || s.kind == Kind::adam || s.kind == Kind::adamw || s.kind == Kind::lion)
                    ensure(state.m);
                if (s.kind != Kind::sgd && s.kind != Kind::lion)
                    ensure(state.v);
                if (s.amsgrad && (s.kind == Kind::adam || s.kind == Kind::adamw))
                    ensure(state.extra);
                backend::kernels(p.device()).optimizer_update(s, state.step + 1, p, g, state.m, state.v, state.extra, lr);
                ++state.step;
            }

            std::vector<Group> m_groups;
            std::vector<std::vector<State>> m_states;
            std::vector<std::vector<DeviceState>> m_device_states;
            Schedule m_schedule;
            double m_clip = 0.0;
            std::size_t m_step = 0;
        };

        inline TensorOptimizer adam(std::vector<Tensor> parameters, double learning_rate = 1e-3, double weight_decay = 0.0)
        {
            Settings s;
            s.kind = weight_decay > 0.0 ? Kind::adamw : Kind::adam;
            s.weight_decay = weight_decay;
            return TensorOptimizer(std::move(parameters), s, learning_rate);
        }

        inline TensorOptimizer sgd(std::vector<Tensor> parameters, double learning_rate, double momentum = 0.0, bool nesterov = false)
        {
            Settings s;
            s.momentum = momentum, s.nesterov = nesterov;
            return TensorOptimizer(std::move(parameters), s, learning_rate);
        }
    }

    // =====================================================================================
    // Saving and loading module state
    // =====================================================================================
    //
    // Format "NNSTATE" + version 1: a count, then for each tensor its name, rank, sizes and
    // float32 values (little-endian). Loading matches tensors by name and checks shapes.
    inline void save_state(const Module &module, std::ostream &out)
    {
        out.write("NNSTATE\x01", 8);
        detail::ModelWriter w(out);
        const auto state = module.state();
        w.integer(static_cast<std::uint32_t>(state.size()));
        for (const auto &p : state)
        {
            w.integer(static_cast<std::uint32_t>(p.name.size()));
            out.write(p.name.data(), std::streamsize(p.name.size()));
            w.integer(static_cast<std::uint32_t>(p.value.dim()));
            for (auto s : p.value.shape())
                w.integer(static_cast<std::uint64_t>(s));
            const Tensor c = p.value.device().is_cpu() ? p.value.contiguous() : p.value.to(Device::cpu());
            for (std::size_t i = 0; i < c.numel(); ++i)
            {
                std::uint32_t bits;
                std::memcpy(&bits, c.data() + i, 4);
                w.integer(bits);
            }
        }
        if (!out)
            throw std::runtime_error("Could not write module state");
    }

    // Loads values into the module's existing tensors. With `strict`, every saved tensor
    // must exist in the module and every module tensor must be in the file.
    inline void load_state(Module &module, std::istream &in, bool strict = true)
    {
        char header[8];
        if (!in.read(header, 8) || std::memcmp(header, "NNSTATE\x01", 8) != 0)
            throw std::runtime_error("Unrecognized module state format");
        static const ActivationRegistry no_activations;
        detail::ModelReader r(in, no_activations);
        auto state = module.state();
        std::size_t matched = 0;
        const auto count = r.integer<std::uint32_t>();
        for (std::uint32_t k = 0; k < count; ++k)
        {
            std::string name(r.integer<std::uint32_t>(), '\0');
            if (!in.read(name.data(), std::streamsize(name.size())))
                throw std::runtime_error("Truncated module state");
            Shape shape(r.integer<std::uint32_t>());
            for (auto &s : shape)
                s = static_cast<std::size_t>(r.integer<std::uint64_t>());
            const auto it = std::find_if(state.begin(), state.end(), [&](const Parameter &p) { return p.name == name; });
            if (it == state.end())
            {
                if (strict)
                    throw std::runtime_error("Module has no tensor named " + name);
                for (std::size_t i = 0, n = detail::numel(shape); i < n; ++i)
                    r.integer<std::uint32_t>();
                continue;
            }
            if (it->value.shape() != shape)
                throw std::runtime_error("Shape mismatch for " + name);
            Tensor dst = it->value.device().is_cpu() ? it->value : Tensor::empty(shape);
            for (std::size_t i = 0, n = dst.numel(); i < n; ++i)
            {
                const auto bits = r.integer<std::uint32_t>();
                std::memcpy(dst.data() + i, &bits, 4);
            }
            if (!it->value.device().is_cpu())
                it->value.copy_from(dst);
            ++matched;
        }
        if (strict && matched != state.size())
            throw std::runtime_error("Module state file is missing tensors");
    }

    // =====================================================================================
    // Computational graphs and execution plans (Level 4)
    // =====================================================================================
    //
    // A Graph describes a computation over row batches as a DAG of operations on values of
    // fixed width (each value is a batch x width matrix). It supports several inputs and
    // outputs, branching, residual connections, shared parameters (the same Tensor in
    // several operations) and recurrent state.
    //
    // The same Graph runs two ways, using the same kernels:
    //   forward()  with Tensors and autograd, for training;
    //   compile()  into a runtime::ExecutionPlan: operations in dependency order, linear +
    //              activation fused, identity operations removed, buffers assigned by
    //              liveness so values that are no longer needed share memory, and
    //              independent operations run on separate threads. Running a plan with a
    //              warmed-up Workspace allocates nothing.
    namespace runtime
    {
        class ExecutionPlan;
    }

    class Graph
    {
    public:
        using Value = std::size_t;

        // A user operation on rows: inputs are the input rows (one pointer per input value),
        // output receives `width` floats. Used by compiled plans; forward() uses
        // `tensor_fn` (which may be differentiable) if given, otherwise this function
        // without gradients.
        using RowFunction = std::function<void(const std::vector<const float *> &inputs, float *output)>;
        using TensorFunction = std::function<Tensor(const std::vector<Tensor> &)>;

        enum class Kind
        {
            input, state, linear, activation, layer_activation, add, mul, scale, concat, slice, layer_norm, rms_norm, custom
        };

        struct Node
        {
            Node(Kind k = Kind::input, std::vector<Value> in = {}, std::size_t w = 0) : kind(k), inputs(std::move(in)), width(w) {}
            Kind kind;
            std::vector<Value> inputs;
            std::size_t width = 0;
            Tensor weight, bias;                // linear (weight [out, in]), norms (weight = gamma, bias = beta)
            activations::Resolved activation;   // activation
            float a = 1.0f, b = 0.0f;           // scale: x * a + b; norms: a = epsilon
            std::size_t begin = 0;              // slice
            RowFunction row_fn;
            TensorFunction tensor_fn;
            std::string name;
        };

        Value input(std::size_t width, std::string name = "")
        {
            m_inputs.push_back(push({Kind::input, {}, width}, std::move(name)));
            return m_inputs.back();
        }

        // A recurrent state of `width` values: read as an input at each step of
        // run_sequence(); its next value comes from the value given to feedback().
        Value state(std::size_t width, std::string name = "")
        {
            m_states.push_back({push({Kind::state, {}, width}, std::move(name)), npos});
            return m_states.back().first;
        }
        void feedback(Value state_value, Value next)
        {
            for (auto &s : m_states)
                if (s.first == state_value)
                {
                    if (width(next) != width(state_value))
                        throw std::invalid_argument("Graph::feedback: width mismatch");
                    s.second = next;
                    return;
                }
            throw std::invalid_argument("Graph::feedback: not a state value");
        }

        Value linear(Value x, Tensor weight, Tensor bias = {})
        {
            if (weight.dim() != 2 || weight.size(1) != width(x) || (bias.defined() && bias.numel() != weight.size(0)))
                throw std::invalid_argument("Graph::linear: weight must be [out, in] with in = input width");
            Node n{Kind::linear, {x}, weight.size(0)};
            n.weight = weight, n.bias = bias;
            return push(std::move(n));
        }

        Value activation(Value x, unsigned id, const std::vector<float> &params = {})
        {
            if (activations::info(id).layer)
                return layer_activation(x, id);
            Node n{Kind::activation, {x}, width(x)};
            n.activation = activations::resolve(id, params);
            return push(std::move(n));
        }

        Value layer_activation(Value x, unsigned id)
        {
            if (!activations::info(id).layer)
                throw std::invalid_argument("Graph::layer_activation requires a layer activation ID");
            Node n{Kind::layer_activation, {x}, width(x)};
            n.activation.id = id;
            return push(std::move(n));
        }

        Value add(Value x, Value y) { return binary(Kind::add, x, y); }
        Value mul(Value x, Value y) { return binary(Kind::mul, x, y); }

        Value scale(Value x, float factor, float offset = 0.0f)
        {
            Node n{Kind::scale, {x}, width(x)};
            n.a = factor, n.b = offset;
            return push(std::move(n));
        }

        Value concat(const std::vector<Value> &parts)
        {
            std::size_t w = 0;
            for (auto p : parts)
                w += width(p);
            return push({Kind::concat, parts, w});
        }

        Value slice(Value x, std::size_t begin, std::size_t end)
        {
            if (begin >= end || end > width(x))
                throw std::invalid_argument("Graph::slice: invalid range");
            Node n{Kind::slice, {x}, end - begin};
            n.begin = begin;
            return push(std::move(n));
        }

        Value layer_norm(Value x, Tensor gamma = {}, Tensor beta = {}, float eps = 1e-5f)
        {
            Node n{Kind::layer_norm, {x}, width(x)};
            n.weight = gamma, n.bias = beta, n.a = eps;
            return push(std::move(n));
        }

        Value rms_norm(Value x, Tensor gamma = {}, float eps = 1e-6f)
        {
            Node n{Kind::rms_norm, {x}, width(x)};
            n.weight = gamma, n.a = eps;
            return push(std::move(n));
        }

        Value custom(const std::vector<Value> &inputs, std::size_t width, RowFunction row_fn, TensorFunction tensor_fn = {}, std::string name = "custom")
        {
            Node n{Kind::custom, inputs, width};
            n.row_fn = std::move(row_fn), n.tensor_fn = std::move(tensor_fn);
            return push(std::move(n), std::move(name));
        }

        void output(Value v)
        {
            check(v);
            m_outputs.push_back(v);
        }

        std::size_t width(Value v) const
        {
            check(v);
            return m_nodes[v].width;
        }
        const std::vector<Node> &nodes() const { return m_nodes; }
        const std::vector<Value> &inputs() const { return m_inputs; }
        const std::vector<Value> &outputs() const { return m_outputs; }
        const std::vector<std::pair<Value, Value>> &states() const { return m_states; }

        // Differentiable evaluation: inputs and states (in creation order) are [batch, width]
        // tensors; returns the outputs, then the next state values.
        std::vector<Tensor> forward(const std::vector<Tensor> &inputs) const
        {
            if (inputs.size() != m_inputs.size() + m_states.size())
                throw std::invalid_argument("Graph::forward: one tensor per input and state required");
            std::vector<Tensor> v(m_nodes.size());
            for (std::size_t i = 0; i < m_inputs.size(); ++i)
                v[m_inputs[i]] = inputs[i];
            for (std::size_t i = 0; i < m_states.size(); ++i)
                v[m_states[i].first] = inputs[m_inputs.size() + i];
            for (std::size_t id = 0; id < m_nodes.size(); ++id)
            {
                const Node &n = m_nodes[id];
                const auto in = [&](std::size_t k) { return v[n.inputs[k]]; };
                switch (n.kind)
                {
                case Kind::input:
                case Kind::state:
                    break;
                case Kind::linear:
                    v[id] = ops::linear(in(0), n.weight, n.bias);
                    break;
                case Kind::activation:
                    v[id] = ops::activation(in(0), n.activation.id, n.activation.params);
                    break;
                case Kind::layer_activation:
                    v[id] = ops::layer_activation(in(0), n.activation.id);
                    break;
                case Kind::add:
                    v[id] = ops::add(in(0), in(1));
                    break;
                case Kind::mul:
                    v[id] = ops::mul(in(0), in(1));
                    break;
                case Kind::scale:
                    v[id] = ops::add(ops::mul(in(0), n.a), n.b);
                    break;
                case Kind::concat:
                {
                    std::vector<Tensor> parts;
                    for (auto p : n.inputs)
                        parts.push_back(v[p]);
                    v[id] = ops::concat(parts, 1);
                    break;
                }
                case Kind::slice:
                    v[id] = in(0).slice(1, n.begin, n.begin + n.width);
                    break;
                case Kind::layer_norm:
                    v[id] = ops::layer_norm(in(0), n.weight, n.bias, n.a);
                    break;
                case Kind::rms_norm:
                    v[id] = ops::rms_norm(in(0), n.weight, n.a);
                    break;
                case Kind::custom:
                {
                    std::vector<Tensor> args;
                    for (auto p : n.inputs)
                        args.push_back(v[p]);
                    if (n.tensor_fn)
                        v[id] = n.tensor_fn(args);
                    else
                    {
                        const std::size_t batch = args[0].size(0);
                        Tensor out = Tensor::empty({batch, n.width});
                        std::vector<Tensor> cs;
                        for (auto &a : args)
                            cs.push_back(a.contiguous());
                        std::vector<const float *> rows(cs.size());
                        for (std::size_t r = 0; r < batch; ++r)
                        {
                            for (std::size_t k = 0; k < cs.size(); ++k)
                                rows[k] = cs[k].data() + r * cs[k].size(1);
                            n.row_fn(rows, out.data() + r * n.width);
                        }
                        v[id] = out;
                    }
                    break;
                }
                }
            }
            std::vector<Tensor> result;
            for (auto o : m_outputs)
                result.push_back(v[o]);
            for (const auto &s : m_states)
                result.push_back(s.second == npos ? v[s.first] : v[s.second]);
            return result;
        }

        runtime::ExecutionPlan compile() const;

    private:
        static constexpr Value npos = std::numeric_limits<Value>::max();
        std::vector<Node> m_nodes;
        std::vector<Value> m_inputs, m_outputs;
        std::vector<std::pair<Value, Value>> m_states; // state value, next value

        void check(Value v) const
        {
            if (v >= m_nodes.size())
                throw std::invalid_argument("Graph: unknown value");
        }
        Value push(Node n, std::string name = "")
        {
            for (auto i : n.inputs)
                check(i);
            n.name = std::move(name);
            m_nodes.push_back(std::move(n));
            return m_nodes.size() - 1;
        }
        Value binary(Kind kind, Value x, Value y)
        {
            if (width(x) != width(y))
                throw std::invalid_argument("Graph: elementwise operands need equal widths");
            return push({kind, {x, y}, width(x)});
        }
    };

    namespace runtime
    {
        // A compiled Graph. See Graph for what compilation does.
        class ExecutionPlan
        {
        public:
            struct Step
            {
                Graph::Node node;                // the operation (with a fused activation for linear)
                std::vector<std::size_t> inputs; // value slots read
                std::size_t output = 0;          // value slot written
                bool fused_activation = false;
                std::size_t level = 0;           // steps with equal level do not depend on each other
            };

            const std::vector<Step> &steps() const { return m_steps; }
            const std::vector<std::size_t> &slot_widths() const { return m_slot_width; }
            const std::vector<std::size_t> &input_slots() const { return m_external_inputs; }
            const std::vector<std::size_t> &output_slots() const { return m_external_outputs; }
            const std::vector<std::size_t> &input_widths() const { return m_input_width; }
            const std::vector<std::size_t> &output_widths() const { return m_output_width; }
            const std::vector<std::size_t> &state_widths() const { return m_state_width; }

            // Runs `batch` rows. inputs: one pointer per graph input, then per state (each
            // batch x width, row-major). outputs: one pointer per graph output, then per state
            // (receives the next state). Single-threaded per call; see run_parallel().
            void run(std::initializer_list<const float *> inputs, std::size_t batch, std::initializer_list<float *> outputs, Workspace &ws) const
            {
                run(Span<const float *const>(inputs.begin(), inputs.size()), batch, Span<float *const>(outputs.begin(), outputs.size()), ws);
            }

            void run(Span<const float *const> inputs, std::size_t batch, Span<float *const> outputs, Workspace &ws) const
            {
                if (inputs.size() != m_external_inputs.size() || outputs.size() != m_external_outputs.size())
                    throw std::invalid_argument("ExecutionPlan::run: wrong number of inputs or outputs");
                // Slot pointers: external inputs are read in place, other slots live in the workspace.
                std::vector<const float *> &read = m_read_cache();
                std::vector<float *> &write = m_write_cache();
                read.assign(m_slot_width.size(), nullptr);
                write.assign(m_slot_width.size(), nullptr);
                for (std::size_t s = 0; s < m_slot_width.size(); ++s)
                    if (!m_slot_external[s])
                        read[s] = write[s] = ws.buffer(s, batch * m_slot_width[s]);
                for (std::size_t i = 0; i < inputs.size(); ++i)
                    read[m_external_inputs[i]] = inputs[i];

                std::size_t at = 0;
                while (at < m_steps.size())
                {
                    std::size_t end = at;
                    while (end < m_steps.size() && m_steps[end].level == m_steps[at].level)
                        ++end;
                    // Independent steps of one level run concurrently when there is enough work.
                    const double work = level_work(at, end, batch);
                    if (end - at > 1 && work > 2.0e5 && !ThreadPool::inside_parallel_region())
                        parallel_for(end - at, 1, [&](std::size_t b, std::size_t e) {
                            for (std::size_t i = b; i < e; ++i)
                                execute(m_steps[at + i], batch, read, write);
                        });
                    else
                        for (std::size_t i = at; i < end; ++i)
                            execute(m_steps[i], batch, read, write);
                    at = end;
                }
                // Copy each result by its own width: a slot may be wider than the value it holds.
                for (std::size_t o = 0; o < outputs.size(); ++o)
                {
                    const std::size_t s = m_external_outputs[o];
                    std::copy(read[s], read[s] + batch * m_external_output_width[o], outputs[o]);
                }
            }

            // Splits the batch across threads (each with its own workspace).
            void run_parallel(std::initializer_list<const float *> inputs, std::size_t batch, std::initializer_list<float *> outputs) const
            {
                run_parallel(Span<const float *const>(inputs.begin(), inputs.size()), batch, Span<float *const>(outputs.begin(), outputs.size()));
            }

            void run_parallel(Span<const float *const> inputs, std::size_t batch, Span<float *const> outputs) const
            {
                const std::size_t grain = std::max<std::size_t>(1, static_cast<std::size_t>(2.0e5 / std::max(1.0, level_work(0, m_steps.size(), 1))));
                runtime::parallel_for(batch, grain, [&](std::size_t b0, std::size_t b1) {
                    std::vector<const float *> in(inputs.size());
                    std::vector<float *> out(outputs.size());
                    for (std::size_t i = 0; i < inputs.size(); ++i)
                        in[i] = inputs[i] + b0 * m_input_width[i];
                    for (std::size_t i = 0; i < outputs.size(); ++i)
                        out[i] = outputs[i] + b0 * m_output_width[i];
                    run(Span<const float *const>(in), b1 - b0, Span<float *const>(out), thread_workspace());
                });
            }

            // Runs a recurrent graph for `steps` steps: inputs_per_step[t] holds the graph
            // inputs at step t; states start at `initial_states` (or zero) and are updated in
            // place. Returns the graph outputs of every step (steps x outputs x batch*width).
            std::vector<std::vector<std::vector<float>>> run_sequence(const std::vector<std::vector<const float *>> &inputs_per_step, std::size_t batch,
                                                                      std::vector<std::vector<float>> &states, Workspace &ws) const
            {
                if (states.size() != m_state_width.size())
                {
                    states.clear();
                    for (auto w : m_state_width)
                        states.emplace_back(batch * w, 0.0f);
                }
                std::vector<std::vector<std::vector<float>>> result;
                for (const auto &step_inputs : inputs_per_step)
                {
                    std::vector<const float *> in = step_inputs;
                    for (auto &s : states)
                        in.push_back(s.data());
                    std::vector<std::vector<float>> outs;
                    for (auto w : m_output_width)
                        outs.emplace_back(batch * w);
                    std::vector<std::vector<float>> next;
                    for (auto w : m_state_width)
                        next.emplace_back(batch * w);
                    std::vector<float *> out;
                    for (auto &o : outs)
                        out.push_back(o.data());
                    for (auto &n : next)
                        out.push_back(n.data());
                    run(Span<const float *const>(in), batch, Span<float *const>(out), ws);
                    states = std::move(next);
                    result.push_back(std::move(outs));
                }
                return result;
            }

            std::size_t step_count() const { return m_steps.size(); }
            std::size_t slot_count() const { return m_slot_width.size(); }
            // Floats of workspace memory needed for one row (sum of non-external slot widths).
            std::size_t floats_per_row() const
            {
                std::size_t total = 0;
                for (std::size_t s = 0; s < m_slot_width.size(); ++s)
                    if (!m_slot_external[s])
                        total += m_slot_width[s];
                return total;
            }

            // One line per step, for inspecting what compilation produced.
            std::string describe() const
            {
                static const char *names[] = {"input", "state", "linear", "activation", "layer_activation", "add", "mul", "scale", "concat", "slice", "layer_norm", "rms_norm", "custom"};
                std::string s;
                for (const auto &st : m_steps)
                {
                    s += "L" + std::to_string(st.level) + " slot" + std::to_string(st.output) + " = " + names[int(st.node.kind)];
                    if (st.fused_activation)
                        s += std::string("+") + activations::info(st.node.activation.id).name;
                    else if (st.node.kind == Graph::Kind::activation)
                        s += std::string("(") + activations::info(st.node.activation.id).name + ")";
                    s += " <-";
                    for (auto i : st.inputs)
                        s += " slot" + std::to_string(i);
                    s += "\n";
                }
                return s;
            }

        private:
            friend class nn::Graph;
            std::vector<Step> m_steps;
            std::vector<std::size_t> m_slot_width;
            std::vector<bool> m_slot_external;
            std::vector<std::size_t> m_external_inputs, m_external_outputs; // slots
            std::vector<std::size_t> m_input_width, m_output_width, m_state_width;
            std::vector<std::size_t> m_external_output_width; // outputs, then next states

            static std::vector<const float *> &m_read_cache()
            {
                NN_THREAD_LOCAL(std::vector<const float *>, cache);
                return cache;
            }
            static std::vector<float *> &m_write_cache()
            {
                NN_THREAD_LOCAL(std::vector<float *>, cache);
                return cache;
            }

            double level_work(std::size_t begin, std::size_t end, std::size_t batch) const
            {
                double work = 0;
                for (std::size_t i = begin; i < end; ++i)
                {
                    const auto &n = m_steps[i].node;
                    work += double(batch) * double(n.width) * (n.kind == Graph::Kind::linear ? double(n.weight.size(1)) : 1.0);
                }
                return work;
            }

            static void execute(const Step &st, std::size_t batch, const std::vector<const float *> &read, const std::vector<float *> &write)
            {
                const Graph::Node &n = st.node;
                float *out = write[st.output];
                const auto in = [&](std::size_t k) { return read[st.inputs[k]]; };
                const std::size_t w = n.width, total = batch * w;
                switch (n.kind)
                {
                case Graph::Kind::input:
                case Graph::Kind::state:
                    return;
                case Graph::Kind::linear:
                {
                    const std::size_t k = n.weight.size(1);
                    const float *wt = n.weight.data();
                    if (batch == 1)
                        backend::cpu::gemv(w, k, wt, k, in(0), out, n.bias.defined() ? n.bias.data() : nullptr);
                    else
                    {
                        backend::cpu::gemm(batch, w, k, {in(0), std::ptrdiff_t(k), 1}, {wt, 1, std::ptrdiff_t(k)}, out, w);
                        if (n.bias.defined())
                            for (std::size_t r = 0; r < batch; ++r)
                                backend::cpu::axpy(1.0f, n.bias.data(), out + r * w, w);
                    }
                    if (st.fused_activation)
                        activations::forward(n.activation.id, out, out, total, n.activation.params.data(), n.activation.params.size());
                    return;
                }
                case Graph::Kind::activation:
                    return activations::forward(n.activation.id, in(0), out, total, n.activation.params.data(), n.activation.params.size());
                case Graph::Kind::layer_activation:
                    for (std::size_t r = 0; r < batch; ++r)
                        activations::layer_forward(n.activation.id, in(0) + r * w, out + r * w, w);
                    return;
                case Graph::Kind::add:
                {
                    const float *a = in(0), *b = in(1);
                    for (std::size_t i = 0; i < total; ++i)
                        out[i] = a[i] + b[i];
                    return;
                }
                case Graph::Kind::mul:
                {
                    const float *a = in(0), *b = in(1);
                    for (std::size_t i = 0; i < total; ++i)
                        out[i] = a[i] * b[i];
                    return;
                }
                case Graph::Kind::scale:
                {
                    const float *a = in(0);
                    for (std::size_t i = 0; i < total; ++i)
                        out[i] = a[i] * n.a + n.b;
                    return;
                }
                case Graph::Kind::concat:
                {
                    // compile() stores each part's width in node.inputs.
                    std::size_t offset = 0;
                    for (std::size_t k = 0; k < st.inputs.size(); ++k)
                    {
                        const std::size_t pw = n.inputs[k];
                        const float *src = in(k);
                        for (std::size_t r = 0; r < batch; ++r)
                            std::copy(src + r * pw, src + (r + 1) * pw, out + r * w + offset);
                        offset += pw;
                    }
                    return;
                }
                case Graph::Kind::slice:
                {
                    const std::size_t from_width = n.inputs[0]; // input width (see compile())
                    for (std::size_t r = 0; r < batch; ++r)
                        std::copy(in(0) + r * from_width + n.begin, in(0) + r * from_width + n.begin + w, out + r * w);
                    return;
                }
                case Graph::Kind::layer_norm:
                case Graph::Kind::rms_norm:
                {
                    const float *x = in(0);
                    const float *g = n.weight.defined() ? n.weight.data() : nullptr, *bt = n.bias.defined() ? n.bias.data() : nullptr;
                    for (std::size_t r = 0; r < batch; ++r)
                    {
                        const float *p = x + r * w;
                        float *o = out + r * w;
                        double shift = 0.0, inv;
                        if (n.kind == Graph::Kind::layer_norm)
                        {
                            shift = normalizations::detail::mean(p, w);
                            inv = 1.0 / std::sqrt(normalizations::detail::variance(p, w, shift) + n.a);
                        }
                        else
                            inv = 1.0 / std::sqrt(backend::cpu::dot(p, p, w) / double(w) + n.a);
                        for (std::size_t i = 0; i < w; ++i)
                            o[i] = static_cast<float>((p[i] - shift) * inv) * (g ? g[i] : 1.0f) + (bt ? bt[i] : 0.0f);
                    }
                    return;
                }
                case Graph::Kind::custom:
                {
                    std::vector<const float *> rows(st.inputs.size());
                    for (std::size_t r = 0; r < batch; ++r)
                    {
                        for (std::size_t k = 0; k < rows.size(); ++k)
                            rows[k] = in(k) + r * n.inputs[k]; // n.inputs holds input widths here
                        n.row_fn(rows, out + r * w);
                    }
                    return;
                }
                }
            }
        };
    }

    inline runtime::ExecutionPlan Graph::compile() const
    {
        using runtime::ExecutionPlan;
        ExecutionPlan plan;
        const std::size_t count = m_nodes.size();
        // Uses of each value; outputs and state feedback count as uses that never end.
        std::vector<std::size_t> uses(count, 0);
        for (const auto &n : m_nodes)
            for (auto i : n.inputs)
                ++uses[i];
        std::vector<bool> pinned(count, false);
        for (auto o : m_outputs)
            pinned[o] = true;
        for (const auto &s : m_states)
            pinned[s.second == npos ? s.first : s.second] = true;

        // Values that are just another value (identity scale, linear activation) are aliased.
        std::vector<Value> alias(count);
        std::iota(alias.begin(), alias.end(), Value{0});
        // Linear steps fused with a following activation.
        std::vector<bool> fused_into_linear(count, false);
        std::vector<Value> fused_activation_of(count, npos);
        for (Value id = 0; id < count; ++id)
        {
            const Node &n = m_nodes[id];
            const bool identity = (n.kind == Kind::scale && n.a == 1.0f && n.b == 0.0f) ||
                                  (n.kind == Kind::activation && n.activation.id == activation_id::linear);
            if (identity && !pinned[id])
            {
                alias[id] = alias[n.inputs[0]];
                continue;
            }
            if (n.kind == Kind::activation)
            {
                const Value src = alias[n.inputs[0]];
                if (m_nodes[src].kind == Kind::linear && uses[src] == 1 && !pinned[src] && fused_activation_of[src] == npos)
                {
                    fused_activation_of[src] = id;
                    fused_into_linear[id] = true;
                    alias[id] = src;
                }
            }
        }

        // Levels: a step's level is one more than the deepest level among its inputs.
        std::vector<std::size_t> level(count, 0);
        std::vector<Value> order;
        for (Value id = 0; id < count; ++id)
        {
            if (alias[id] != id)
                continue;
            const Node &n = m_nodes[id];
            if (n.kind == Kind::input || n.kind == Kind::state)
                continue;
            std::size_t l = 1;
            for (auto i : n.inputs)
                l = std::max(l, level[alias[i]] + 1);
            level[id] = l;
            order.push_back(id);
        }
        std::stable_sort(order.begin(), order.end(), [&](Value a, Value b) { return level[a] < level[b]; });

        // Last level at which each value is read.
        std::vector<std::size_t> last_use(count, 0);
        for (auto id : order)
            for (auto i : m_nodes[id].inputs)
                last_use[alias[i]] = std::max(last_use[alias[i]], level[id]);
        for (Value id = 0; id < count; ++id)
            if (pinned[id])
                last_use[alias[id]] = std::numeric_limits<std::size_t>::max();

        // Slot assignment: external inputs get their own slots; computed values reuse a free
        // slot (freed after the level of its last use) or take a new one.
        std::vector<std::size_t> slot(count, npos);
        std::vector<std::pair<std::size_t, std::size_t>> free_after; // (level, slot)
        std::vector<std::size_t> free_slots;
        const auto new_slot = [&](std::size_t width, bool external) {
            plan.m_slot_width.push_back(width);
            plan.m_slot_external.push_back(external);
            return plan.m_slot_width.size() - 1;
        };
        for (auto v : m_inputs)
            plan.m_external_inputs.push_back(slot[v] = new_slot(m_nodes[v].width, true)), plan.m_input_width.push_back(m_nodes[v].width);
        for (const auto &s : m_states)
            plan.m_external_inputs.push_back(slot[s.first] = new_slot(m_nodes[s.first].width, true)), plan.m_state_width.push_back(m_nodes[s.first].width);
        std::size_t current_level = 0;
        for (auto id : order)
        {
            if (level[id] != current_level)
            {
                // Release slots whose values are no longer read by this or later levels.
                current_level = level[id];
                for (auto it = free_after.begin(); it != free_after.end();)
                    if (it->first < current_level)
                        free_slots.push_back(it->second), it = free_after.erase(it);
                    else
                        ++it;
            }
            const std::size_t w = m_nodes[id].width;
            std::size_t chosen = npos;
            for (std::size_t k = 0; k < free_slots.size(); ++k)
                if (plan.m_slot_width[free_slots[k]] >= w)
                {
                    chosen = free_slots[k];
                    free_slots.erase(free_slots.begin() + std::ptrdiff_t(k));
                    break;
                }
            if (chosen == npos && !free_slots.empty())
            {
                // Grow a free slot rather than adding one.
                chosen = free_slots.back();
                free_slots.pop_back();
                plan.m_slot_width[chosen] = w;
            }
            if (chosen == npos)
                chosen = new_slot(w, false);
            slot[id] = chosen;
            if (last_use[id] != std::numeric_limits<std::size_t>::max())
                free_after.push_back({last_use[id], chosen});

            ExecutionPlan::Step st;
            st.node = m_nodes[id];
            st.level = level[id];
            st.output = chosen;
            for (auto i : m_nodes[id].inputs)
                st.inputs.push_back(slot[alias[i]]);
            // The executor needs input widths for concat, slice and custom; store them in node.inputs.
            if (st.node.kind == Kind::concat || st.node.kind == Kind::slice || st.node.kind == Kind::custom)
                for (auto &i : st.node.inputs)
                    i = m_nodes[i].width;
            if (fused_activation_of[id] != npos)
            {
                st.fused_activation = true;
                st.node.activation = m_nodes[fused_activation_of[id]].activation;
            }
            plan.m_steps.push_back(std::move(st));
        }
        for (auto o : m_outputs)
            plan.m_external_outputs.push_back(slot[alias[o]]), plan.m_output_width.push_back(m_nodes[o].width),
                plan.m_external_output_width.push_back(m_nodes[o].width);
        for (const auto &s : m_states)
            plan.m_external_outputs.push_back(slot[alias[s.second == npos ? s.first : s.second]]),
                plan.m_external_output_width.push_back(m_nodes[s.first].width);
        return plan;
    }

    // =====================================================================================
    // Quantized inference (int8)
    // =====================================================================================
    //
    // Dynamic symmetric quantization: each weight row is stored as int8 with its own scale
    // (w ~ q * scale); each input vector is quantized on the fly with one scale. Products
    // accumulate exactly in int32 and are rescaled to float. Inference only.
    namespace quantization
    {
        struct Matrix
        {
            std::size_t rows = 0, cols = 0;
            std::vector<std::int8_t> values; // rows x cols
            std::vector<float> scales;       // one per row
            std::vector<float> bias;         // empty: no bias
        };

        // Quantizes a rows x cols matrix whose rows are `ld` floats apart.
        inline Matrix quantize(const float *w, std::size_t rows, std::size_t cols, std::size_t ld, const float *bias = nullptr, std::size_t bias_stride = 1)
        {
            if (cols > (std::size_t{1} << 17))
                throw std::invalid_argument("quantize: rows longer than 2^17 values would overflow int32 accumulation");
            Matrix m{rows, cols, std::vector<std::int8_t>(rows * cols), std::vector<float>(rows), {}};
            for (std::size_t r = 0; r < rows; ++r)
            {
                float top = 0.0f;
                for (std::size_t c = 0; c < cols; ++c)
                    top = std::max(top, std::abs(w[r * ld + c]));
                const float scale = top > 0.0f ? top / 127.0f : 1.0f;
                m.scales[r] = scale;
                for (std::size_t c = 0; c < cols; ++c)
                    m.values[r * cols + c] = static_cast<std::int8_t>(std::lround(std::clamp(w[r * ld + c] / scale, -127.0f, 127.0f)));
            }
            if (bias)
                for (std::size_t r = 0; r < rows; ++r)
                    m.bias.push_back(bias[r * bias_stride]);
            return m;
        }

        // Quantizes x into q with one scale; returns the scale.
        inline float quantize_vector(const float *x, std::size_t n, std::int8_t *q)
        {
            float top = 0.0f;
            for (std::size_t i = 0; i < n; ++i)
                top = std::max(top, std::abs(x[i]));
            const float scale = top > 0.0f ? top / 127.0f : 1.0f, inv = 1.0f / scale;
            for (std::size_t i = 0; i < n; ++i)
                q[i] = static_cast<std::int8_t>(std::lround(x[i] * inv));
            return scale;
        }

        // y = W x (+ bias) using int8 products. `scratch` needs m.cols bytes.
        inline void gemv(const Matrix &m, const float *x, float *y, std::int8_t *scratch)
        {
            const float sx = quantize_vector(x, m.cols, scratch);
            for (std::size_t r = 0; r < m.rows; ++r)
            {
                const std::int32_t acc = backend::cpu::dot_i8(m.values.data() + r * m.cols, scratch, m.cols);
                y[r] = static_cast<float>(acc) * (m.scales[r] * sx) + (m.bias.empty() ? 0.0f : m.bias[r]);
            }
        }

        // An int8 copy of a NeuralNetwork whose layers are all plain dense layers (the fast
        // path: weighted sums, one native activation per layer, no attributes, no layer
        // activations other than softmax-family ones, which run in float).
        class Network
        {
        public:
            explicit Network(const NeuralNetwork &network)
            {
                const NetworkConfig config = network.get_network();
                if (config.inputs_normalization || config.outputs_normalization)
                    throw std::invalid_argument("quantization::Network: input/output normalization is not supported");
                m_inputs = config.n_inputs;
                for (std::size_t i = 1; i < config.layers.size(); ++i)
                {
                    const auto &layer = config.layers[i];
                    Layer q;
                    const std::size_t in = config.layers[i - 1].neuron_count, out = layer.neuron_count;
                    std::vector<float> w(out * in), b(out, 0.0f);
                    for (std::size_t j = 0; j < out; ++j)
                    {
                        const auto &n = layer.neurons[j];
                        if (!n.special_attributes.empty() || !layer.special_attributes.empty() || !n.activation.is_native ||
                            detail::effective_sum(layer, n) != NeuronSum::weighted || n.activation.index != layer.neurons[0].activation.index ||
                            n.activation.extra_parameters != layer.neurons[0].activation.extra_parameters)
                            throw std::invalid_argument("quantization::Network: only plain dense layers are supported");
                        std::copy(n.weights.begin(), n.weights.end(), w.begin() + std::ptrdiff_t(j * in));
                        b[j] = layer.has_bias && n.has_bias ? n.bias : 0.0f;
                    }
                    q.matrix = quantize(w.data(), out, in, in, b.data());
                    q.activation = activations::resolve(layer.neurons[0].activation.index,
                                                        layer.neurons[0].activation.index <= activation_id::relu ? std::vector<float>{} : layer.neurons[0].activation.extra_parameters);
                    if (layer.activation)
                    {
                        if (!layer.activation->is_native)
                            throw std::invalid_argument("quantization::Network: custom layer activations are not supported");
                        q.layer_activation = layer.activation->index;
                    }
                    m_max_width = std::max({m_max_width, in, out});
                    m_layers.push_back(std::move(q));
                }
            }

            std::size_t input_size() const { return m_inputs; }
            std::size_t output_size() const { return m_layers.back().matrix.rows; }

            // Allocates nothing once `ws` has been used with this network.
            void forward(Span<const float> x, Span<float> y, Workspace &ws) const
            {
                float *a = ws.buffer(0, m_max_width), *b = ws.buffer(1, m_max_width);
                auto *scratch = reinterpret_cast<std::int8_t *>(ws.buffer(2, m_max_width / 4 + 1));
                std::copy(x.begin(), x.end(), a);
                for (const auto &l : m_layers)
                {
                    gemv(l.matrix, a, b, scratch);
                    activations::forward(l.activation.id, b, b, l.matrix.rows, l.activation.params.data(), l.activation.params.size());
                    if (l.layer_activation)
                        activations::layer_forward(*l.layer_activation, b, b, l.matrix.rows);
                    std::swap(a, b);
                }
                std::copy(a, a + output_size(), y.begin());
            }

            std::vector<float> forward(const std::vector<float> &x) const
            {
                std::vector<float> y(output_size());
                forward(x, y, runtime::thread_workspace());
                return y;
            }

            // Bytes used by the int8 weights (compare with parameter_count() * 4 for float32).
            std::size_t weight_bytes() const
            {
                std::size_t n = 0;
                for (const auto &l : m_layers)
                    n += l.matrix.values.size() + 4 * (l.matrix.scales.size() + l.matrix.bias.size());
                return n;
            }

        private:
            struct Layer
            {
                Matrix matrix;
                activations::Resolved activation;
                std::optional<unsigned> layer_activation;
            };
            std::vector<Layer> m_layers;
            std::size_t m_inputs = 0, m_max_width = 0;
        };
    }

    // =====================================================================================
    // Evolutionary training
    // =====================================================================================
    //
    // Genetic operators work on parameter spans, so they apply to any model. Population
    // evolves any genome type with `Span<float> parameters()` and a copy constructor
    // (NeuralNetwork, or VectorGenome for raw parameter vectors). Networks in a population
    // share one compiled architecture; mutating parameters never copies the configuration.
    // No differentiable operations are needed.
    namespace evolution
    {
        // A plain parameter vector as a genome (for example a flattened tensor model).
        struct VectorGenome
        {
            std::vector<float> values;
            Span<float> parameters() { return {values.data(), values.size()}; }
            Span<const float> parameters() const { return {values.data(), values.size()}; }
        };

        // ---- Operators -------------------------------------------------------------------
        // Adds N(0, strength^2) to each parameter with probability `rate`.
        namespace detail
        {
            // Visits each index of [0, n) with probability `rate` by drawing the gaps between
            // chosen indices (geometric distribution), so the cost grows with the number of
            // chosen indices instead of n.
            template <typename Fn>
            void for_each_chosen(std::size_t n, float rate, std::mt19937 &rng, Fn &&fn)
            {
                if (rate <= 0.0f || n == 0)
                    return;
                if (rate >= 1.0f)
                {
                    for (std::size_t i = 0; i < n; ++i)
                        fn(i);
                    return;
                }
                std::geometric_distribution<std::size_t> gap(rate);
                for (std::size_t i = gap(rng); i < n; i += 1 + gap(rng))
                    fn(i);
            }
        }

        inline void mutate_gaussian(Span<float> w, float rate, float strength, std::mt19937 &rng)
        {
            std::normal_distribution<float> noise(0.0f, strength);
            detail::for_each_chosen(w.size(), rate, rng, [&](std::size_t i) { w[i] += noise(rng); });
        }

        // Replaces each parameter with probability `rate` by a value in [-range, range].
        inline void mutate_uniform(Span<float> w, float rate, float range, std::mt19937 &rng)
        {
            std::uniform_real_distribution<float> value(-range, range);
            detail::for_each_chosen(w.size(), rate, rng, [&](std::size_t i) { w[i] = value(rng); });
        }

        // Each child parameter comes from parent a or b with equal probability.
        inline void crossover_uniform(Span<const float> a, Span<const float> b, Span<float> child, std::mt19937 &rng)
        {
            // One 32-bit random draw decides 32 parameters.
            for (std::size_t i = 0; i < child.size(); i += 32)
            {
                std::uint32_t bits = rng();
                for (std::size_t j = i; j < std::min(child.size(), i + 32); ++j, bits >>= 1)
                    child[j] = (bits & 1u) ? a[j] : b[j];
            }
        }

        // child = alpha * a + (1 - alpha) * b, with alpha drawn uniformly from [0, 1].
        inline void crossover_arithmetic(Span<const float> a, Span<const float> b, Span<float> child, std::mt19937 &rng)
        {
            const float alpha = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
            for (std::size_t i = 0; i < child.size(); ++i)
                child[i] = alpha * a[i] + (1.0f - alpha) * b[i];
        }

        // Index of the fittest of `k` random individuals (higher fitness is better).
        inline std::size_t select_tournament(const std::vector<double> &fitness, std::size_t k, std::mt19937 &rng)
        {
            std::uniform_int_distribution<std::size_t> pick(0, fitness.size() - 1);
            std::size_t best = pick(rng);
            for (std::size_t i = 1; i < k; ++i)
            {
                const std::size_t c = pick(rng);
                if (fitness[c] > fitness[best])
                    best = c;
            }
            return best;
        }

        // Rank selection: probability proportional to rank (worst = 1, best = n).
        inline std::size_t select_rank(const std::vector<double> &fitness, std::mt19937 &rng)
        {
            std::vector<std::size_t> order(fitness.size());
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return fitness[a] < fitness[b]; });
            const std::size_t n = fitness.size();
            std::uniform_int_distribution<std::size_t> pick(1, n * (n + 1) / 2);
            std::size_t ticket = pick(rng), rank = 0;
            while (ticket > rank + 1)
                ticket -= ++rank;
            return order[std::min(rank, n - 1)];
        }

        // ---- Architecture mutations for NeuralNetwork --------------------------------------
        // Gives one random neuron a random activation from `choices` (rebuilds the plan).
        inline NeuralNetwork mutate_activation(const NeuralNetwork &network, const std::vector<unsigned> &choices, std::mt19937 &rng)
        {
            NetworkConfig config = network.get_network();
            std::vector<Neuron *> candidates;
            for (std::size_t i = 1; i + 1 < config.layers.size(); ++i)
                for (auto &n : config.layers[i].neurons)
                    if (n.activation.is_native)
                        candidates.push_back(&n);
            if (candidates.empty() || choices.empty())
                return network;
            Neuron &n = *candidates[std::uniform_int_distribution<std::size_t>(0, candidates.size() - 1)(rng)];
            n.activation.index = choices[std::uniform_int_distribution<std::size_t>(0, choices.size() - 1)(rng)];
            n.activation.extra_parameters = n.activation.index == activation_id::sigmoid ? std::vector<float>{1.0f, 0.0f} : std::vector<float>{};
            return NeuralNetwork(std::move(config));
        }

        // Adds or removes one hidden neuron. Adding is function-preserving (the new neuron's
        // outgoing weights start at zero); removing deletes its incoming and outgoing weights.
        inline NeuralNetwork mutate_topology(const NeuralNetwork &network, std::mt19937 &rng, std::size_t max_width = 256)
        {
            NetworkConfig config = network.get_network();
            if (config.layers.size() < 3)
                return network;
            const std::size_t layer = std::uniform_int_distribution<std::size_t>(1, config.layers.size() - 2)(rng);
            auto &hidden = config.layers[layer];
            auto &next = config.layers[layer + 1];
            const bool grow = hidden.neuron_count < 2 || (hidden.neuron_count < max_width && std::bernoulli_distribution(0.5)(rng));
            if (!next.special_attributes.empty() || !hidden.special_attributes.empty())
                return network; // attributes may depend on the width
            if (grow)
            {
                Neuron n = hidden.neurons[std::uniform_int_distribution<std::size_t>(0, hidden.neurons.size() - 1)(rng)];
                std::normal_distribution<float> noise(0.0f, 0.1f);
                for (auto &w : n.weights)
                    w += noise(rng);
                n.special_attributes.clear();
                hidden.neurons.push_back(n);
                for (auto &m : next.neurons)
                    if (!m.weights.empty())
                        m.weights.push_back(0.0f);
            }
            else
            {
                const std::size_t j = std::uniform_int_distribution<std::size_t>(0, hidden.neurons.size() - 1)(rng);
                hidden.neurons.erase(hidden.neurons.begin() + std::ptrdiff_t(j));
                for (auto &m : next.neurons)
                    if (m.weights.size() > j)
                        m.weights.erase(m.weights.begin() + std::ptrdiff_t(j));
            }
            hidden.neuron_count = static_cast<unsigned>(hidden.neurons.size());
            try
            {
                return NeuralNetwork(std::move(config));
            }
            catch (const std::invalid_argument &)
            {
                return network; // the change would break an index-based attribute
            }
        }

        enum class Selection
        {
            tournament,
            rank
        };
        enum class Crossover
        {
            none,
            uniform,
            arithmetic
        };
        enum class Mutation
        {
            gaussian,
            uniform
        };

        struct Options
        {
            std::size_t population = 64;
            std::size_t elites = 2;            // copied unchanged into the next generation
            Selection selection = Selection::tournament;
            std::size_t tournament_size = 3;
            Crossover crossover = Crossover::uniform;
            float crossover_rate = 0.5f;       // probability a child has two parents
            Mutation mutation = Mutation::gaussian;
            float mutation_rate = 0.1f;        // per parameter
            float mutation_strength = 0.2f;    // standard deviation (gaussian) or range (uniform)
            float initial_range = 1.0f;        // initial parameters uniform in [-range, range]; 0 keeps the prototype's
            // NeuralNetwork only: architecture mutations (each rebuilds a plan, so they are slower).
            float activation_mutation_rate = 0.0f; // probability per child
            std::vector<unsigned> activation_choices{activation_id::relu, activation_id::tanh, activation_id::sigmoid, activation_id::gelu};
            float topology_mutation_rate = 0.0f;   // probability per child
            std::uint32_t seed = 1;
            unsigned threads = 0;              // 0: library default; 1: evaluate serially
        };

        // Fitness: higher is better. Called concurrently from several threads when
        // threads != 1, so it must not modify shared state without synchronization.
        template <typename Genome>
        using Fitness = std::function<double(const Genome &)>;

        template <typename Genome>
        using BatchFitness = std::function<void(const std::vector<Genome> &, std::vector<double> &)>;

        template <typename Genome = NeuralNetwork>
        class Population
        {
        public:
            Population(const Genome &prototype, Options options) : m_options(options), m_rng(options.seed)
            {
                if (options.population == 0 || options.elites > options.population)
                    throw std::invalid_argument("Population: need population > 0 and elites <= population");
                for (std::size_t i = 0; i < options.population; ++i)
                {
                    Genome g = prototype;
                    if (options.initial_range > 0.0f && i > 0)
                        mutate_uniform(g.parameters(), 1.0f, options.initial_range, m_rng);
                    m_individuals.push_back(std::move(g));
                }
                m_fitness.assign(options.population, -std::numeric_limits<double>::infinity());
            }

            // Evaluates every individual (in parallel unless options.threads == 1).
            void evaluate(const Fitness<Genome> &fitness)
            {
                const auto body = [&](std::size_t b, std::size_t e) {
                    for (std::size_t i = b; i < e; ++i)
                        m_fitness[i] = fitness(m_individuals[i]);
                };
                if (m_options.threads == 1)
                    body(0, m_individuals.size());
                else
                    runtime::parallel_for(m_individuals.size(), 1, body);
                m_best = std::size_t(std::max_element(m_fitness.begin(), m_fitness.end()) - m_fitness.begin());
            }

            void evaluate_all(const BatchFitness<Genome> &fitness)
            {
                std::vector<double> values(m_individuals.size(), -std::numeric_limits<double>::infinity());
                fitness(m_individuals, values);
                if (values.size() != m_individuals.size())
                    throw std::invalid_argument("Population::evaluate_all: expected one fitness per individual");
                m_fitness = std::move(values);
                m_best = std::size_t(std::max_element(m_fitness.begin(), m_fitness.end()) - m_fitness.begin());
            }

            // Builds the next generation from the evaluated one.
            void next_generation()
            {
                const std::size_t n = m_individuals.size();
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), std::size_t{0});
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return m_fitness[a] > m_fitness[b]; });
                std::vector<Genome> next;
                next.reserve(n);
                for (std::size_t i = 0; i < m_options.elites; ++i)
                    next.push_back(m_individuals[order[i]]);
                std::bernoulli_distribution do_cross(m_options.crossover_rate);
                while (next.size() < n)
                {
                    const std::size_t a = pick(), b = pick();
                    Genome child = m_individuals[a];
                    if (m_options.crossover != Crossover::none && do_cross(m_rng) && compatible(m_individuals[a], m_individuals[b]))
                    {
                        const Genome &pb = m_individuals[b];
                        if (m_options.crossover == Crossover::uniform)
                            crossover_uniform(const_params(m_individuals[a]), const_params(pb), child.parameters(), m_rng);
                        else
                            crossover_arithmetic(const_params(m_individuals[a]), const_params(pb), child.parameters(), m_rng);
                    }
                    if (m_options.mutation == Mutation::gaussian)
                        mutate_gaussian(child.parameters(), m_options.mutation_rate, m_options.mutation_strength, m_rng);
                    else
                        mutate_uniform(child.parameters(), m_options.mutation_rate, m_options.mutation_strength, m_rng);
                    if constexpr (std::is_same_v<Genome, NeuralNetwork>)
                    {
                        if (m_options.activation_mutation_rate > 0.0f && std::bernoulli_distribution(m_options.activation_mutation_rate)(m_rng))
                            child = mutate_activation(child, m_options.activation_choices, m_rng);
                        if (m_options.topology_mutation_rate > 0.0f && std::bernoulli_distribution(m_options.topology_mutation_rate)(m_rng))
                            child = mutate_topology(child, m_rng);
                    }
                    next.push_back(std::move(child));
                }
                m_individuals = std::move(next);
                std::fill(m_fitness.begin(), m_fitness.end(), -std::numeric_limits<double>::infinity());
                ++m_generation;
            }

            // Runs `generations` rounds of evaluate + next_generation and leaves the last
            // generation evaluated. `on_generation(generation, best_fitness)` is optional.
            const Genome &evolve(const Fitness<Genome> &fitness, std::size_t generations,
                                 const std::function<void(std::size_t, double)> &on_generation = {})
            {
                for (std::size_t g = 0; g < generations; ++g)
                {
                    evaluate(fitness);
                    if (on_generation)
                        on_generation(m_generation, m_fitness[m_best]);
                    if (g + 1 < generations)
                        next_generation();
                }
                return best();
            }

            const Genome &evolve_all(const BatchFitness<Genome> &fitness, std::size_t generations,
                                     const std::function<void(std::size_t, double)> &on_generation = {})
            {
                for (std::size_t g = 0; g < generations; ++g)
                {
                    evaluate_all(fitness);
                    if (on_generation)
                        on_generation(m_generation, m_fitness[m_best]);
                    if (g + 1 < generations)
                        next_generation();
                }
                return best();
            }

            const Genome &best() const { return m_individuals[m_best]; }
            double best_fitness() const { return m_fitness[m_best]; }
            const std::vector<Genome> &individuals() const { return m_individuals; }
            std::vector<Genome> &individuals() { return m_individuals; }
            const std::vector<double> &fitness() const { return m_fitness; }
            std::size_t generation() const { return m_generation; }

        private:
            Options m_options;
            std::mt19937 m_rng;
            std::vector<Genome> m_individuals;
            std::vector<double> m_fitness;
            std::size_t m_best = 0, m_generation = 0;

            std::size_t pick()
            {
                return m_options.selection == Selection::rank ? select_rank(m_fitness, m_rng)
                                                              : select_tournament(m_fitness, m_options.tournament_size, m_rng);
            }
            static Span<const float> const_params(const Genome &g) { return g.parameters(); }
            static bool compatible(const Genome &a, const Genome &b)
            {
                if constexpr (std::is_same_v<Genome, NeuralNetwork>)
                    return a.shares_architecture(b);
                else
                    return a.parameters().size() == b.parameters().size();
            }
        };
    }

} // namespace nn
