// Checks every CPU kernel against a scalar double-precision reference on every
// instruction set this machine supports, and stress-tests the thread pool.
#include "../nn.hpp"
#include "test_util.hpp"

#include <atomic>

using namespace nn::backend::cpu;

namespace
{
    std::vector<float> random_vector(std::size_t n, unsigned seed)
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        std::vector<float> v(n);
        for (auto &x : v)
            x = d(rng);
        return v;
    }

    std::vector<Isa> isas()
    {
        std::vector<Isa> list{Isa::scalar};
        if (supported_isa() >= Isa::avx2)
            list.push_back(Isa::avx2);
        if (supported_isa() >= Isa::avx512)
            list.push_back(Isa::avx512);
        return list;
    }

    void test_dot_axpy()
    {
        for (Isa isa : isas())
        {
            set_isa(isa);
            for (std::size_t n : {0u, 1u, 7u, 8u, 15u, 16u, 33u, 64u, 100u, 1000u})
            {
                auto a = random_vector(n, 1), b = random_vector(n, 2);
                double ref = 0;
                for (std::size_t i = 0; i < n; ++i)
                    ref += double(a[i]) * b[i];
                CHECK_NEAR(dot(a.data(), b.data(), n), ref, 1e-4 * (1 + std::sqrt(double(n))));
                auto y = b;
                axpy(0.5f, a.data(), y.data(), n);
                for (std::size_t i = 0; i < n; ++i)
                    CHECK_NEAR(y[i], b[i] + 0.5 * a[i], 1e-6);
                std::vector<std::int8_t> qa(n), qb(n);
                std::int32_t qref = 0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    qa[i] = static_cast<std::int8_t>(int(a[i] * 127));
                    qb[i] = static_cast<std::int8_t>(int(b[i] * 127));
                    qref += qa[i] * qb[i];
                }
                CHECK(dot_i8(qa.data(), qb.data(), n) == qref);
            }
        }
        reset_isa();
    }

    void test_gemv()
    {
        for (Isa isa : isas())
        {
            set_isa(isa);
            for (std::size_t rows : {1u, 3u, 4u, 9u, 17u})
                for (std::size_t cols : {1u, 5u, 16u, 31u})
                {
                    const std::size_t ld = cols + 1; // The Level-1 layout: bias after each row.
                    auto w = random_vector(rows * ld, 3), x = random_vector(cols, 4);
                    std::vector<float> y(rows);
                    gemv(rows, cols, w.data(), ld, x.data(), y.data(), w.data() + cols, ld);
                    for (std::size_t r = 0; r < rows; ++r)
                    {
                        double ref = w[r * ld + cols];
                        for (std::size_t c = 0; c < cols; ++c)
                            ref += double(w[r * ld + c]) * x[c];
                        CHECK_NEAR(y[r], ref, 1e-5);
                    }
                }
        }
        reset_isa();
    }

    void test_gemm()
    {
        const std::size_t shapes[][3] = {{1, 1, 1}, {1, 7, 5}, {5, 1, 3}, {6, 16, 8}, {7, 17, 9},
                                         {13, 33, 300}, {97, 65, 31}, {200, 150, 260}, {300, 40, 513}};
        for (Isa isa : isas())
        {
            set_isa(isa);
            for (const auto &s : shapes)
            {
                const std::size_t m = s[0], n = s[1], k = s[2];
                auto a = random_vector(m * k, 5), b = random_vector(k * n, 6);
                std::vector<float> ref(m * n), c(m * n, 0.0f);
                matmul_reference(a.data(), b.data(), ref.data(), m, n, k);
                const double tol = 1e-5 * (1 + double(k));
                matmul(a.data(), b.data(), c.data(), m, n, k);
                for (std::size_t i = 0; i < m * n; ++i)
                    CHECK_NEAR(c[i], ref[i], tol);

                // Transposed operands through strides: store A^T and B^T, then multiply.
                std::vector<float> at(k * m), bt(n * k);
                for (std::size_t i = 0; i < m; ++i)
                    for (std::size_t p = 0; p < k; ++p)
                        at[p * m + i] = a[i * k + p];
                for (std::size_t p = 0; p < k; ++p)
                    for (std::size_t j = 0; j < n; ++j)
                        bt[j * k + p] = b[p * n + j];
                std::fill(c.begin(), c.end(), 1.0f);
                matmul(at.data(), bt.data(), c.data(), m, n, k, true, true, 1.0f); // beta = 1 accumulates.
                for (std::size_t i = 0; i < m * n; ++i)
                    CHECK_NEAR(c[i], ref[i] + 1.0, tol);
            }
        }
        reset_isa();
    }

    void test_exp()
    {
        std::vector<float> x;
        for (float v = -100.0f; v < 100.0f; v += 0.0173f)
            x.push_back(v);
        x.insert(x.end(), {0.0f, -0.0f, 88.5f, 88.7f, 88.73f, -87.3f, -87.4f, std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()});
        for (Isa isa : isas())
        {
            set_isa(isa);
            std::vector<float> y(x.size());
            exp(x.data(), y.data(), x.size());
            for (std::size_t i = 0; i < x.size(); ++i)
            {
                const double ref = std::exp(double(x[i]));
                if (std::isnan(x[i]))
                    CHECK(std::isnan(y[i]));
                else if (ref > std::numeric_limits<float>::max())
                    CHECK(std::isinf(y[i]));
                else if (ref < 1.1754943508222875e-38) // below the smallest normal float: 0 is allowed
                    CHECK(y[i] >= 0.0f && y[i] <= 1.2e-38f);
                else
                    CHECK_NEAR(y[i] / ref, 1.0, 2e-7);
            }
        }
        reset_isa();
    }

    void test_thread_pool()
    {
        nn::runtime::ThreadPool pool(8);
        for (int round = 0; round < 2000; ++round)
        {
            std::vector<int> hits(1000, 0);
            pool.parallel_for(hits.size(), 1 + round % 50, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i)
                    ++hits[i];
            });
            for (int h : hits)
                CHECK(h == 1);
        }
        // Nested loops run serially inside the outer chunk instead of deadlocking.
        std::atomic<long> total{0};
        pool.parallel_for(64, 1, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i)
                pool.parallel_for(10, 1, [&](std::size_t b2, std::size_t e2) { total += long(e2 - b2); });
        });
        CHECK(total == 640);
        // An exception in a chunk reaches the caller and leaves the pool usable.
        CHECK_THROWS(std::runtime_error, pool.parallel_for(100, 1, [](std::size_t b, std::size_t) {
            if (b > 50)
                throw std::runtime_error("chunk failure");
        }));
        int count = 0;
        pool.parallel_for(1, 1, [&](std::size_t, std::size_t) { ++count; });
        CHECK(count == 1);
        // Calls from several external threads at once must all complete.
        std::vector<std::thread> callers;
        std::atomic<long> sum{0};
        for (int t = 0; t < 4; ++t)
            callers.emplace_back([&] {
                for (int r = 0; r < 200; ++r)
                    pool.parallel_for(256, 8, [&](std::size_t b, std::size_t e) { sum += long(e - b); });
            });
        for (auto &c : callers)
            c.join();
        CHECK(sum == 4L * 200 * 256);
    }
}

int main()
{
    std::printf("CPU kernels: supported ISA = %s\n", isa_name(supported_isa()));
    return test::run({
        {"dot, axpy and int8 dot on every ISA", test_dot_axpy},
        {"gemv with strided rows and bias", test_gemv},
        {"gemm against reference, strides and accumulation", test_gemm},
        {"vectorized exp: accuracy and edge values on every ISA", test_exp},
        {"thread pool: coverage, nesting, exceptions, concurrency", test_thread_pool},
    });
}
