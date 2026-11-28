#include "cuda_test_util.hpp"

namespace
{
    namespace gpu = nn::cuda;
    namespace raw = nn::backend::cuda;
    namespace cpu = nn::backend::cpu;

    std::vector<float> download(const gpu::Buffer &b)
    {
        std::vector<float> result(b.size());
        b.download(result);
        return result;
    }

    template <typename T>
    std::vector<T> download_as(const gpu::Buffer &b)
    {
        std::vector<T> result(b.size() * sizeof(float) / sizeof(T));
        gpu::detail::copy_to_host(result.data(), reinterpret_cast<unsigned long long>(b.data()),
                                 result.size() * sizeof(T), gpu::Stream::current());
        return result;
    }

    void test_axpy_scale_fill()
    {
        for (std::size_t n : {0u, 1u, 255u, 256u, 257u, 1u << 20})
        {
            const auto values = cudatest::random(n, 8);
            gpu::Buffer x(n), y(n);
            x.upload(values);
            const auto before = gpu::debug::launches();
            raw::fill(y.data(), 1.25f, n);
            raw::axpy(0.625f, x.data(), y.data(), n);
            raw::scale(1.5f, y.data(), n);
            CHECK(gpu::debug::launches() == before + (n == 0 ? 0 : 3));
            std::vector<float> expected(n, 1.25f);
            cpu::axpy(0.625f, values.data(), expected.data(), n);
            for (auto &value : expected)
                value *= 1.5f;
            cudatest::expect_close(download(y), expected, 1e-5, 1e-6, "fill/axpy/scale");
        }
    }

    void test_copy_strided()
    {
        const auto flat = nn::Tensor::arange(24);
        gpu::Buffer input(24);
        input.upload(flat.to_vector());
        for (const nn::Tensor &view : {flat.reshape({4, 6}).transpose(0, 1), flat.reshape({2, 3, 4}).permute({2, 0, 1}),
                                       flat.slice(0, 4, 8).reshape({1, 4}).expand({8, 4}), flat.slice(0, 3, 24, 2),
                                       flat.slice(0, 12, 13).reshape({})})
        {
            gpu::Buffer output(view.numel());
            const auto source = raw::layout_of(view.shape(), view.strides());
            const auto destination = raw::layout_of({view.numel()}, {1});
            const auto offset = view.data() - flat.data();
            raw::copy_strided(destination, output.data(), source, input.data() + offset);
            cudatest::expect_close(download(output), view.to_vector(), 0, 0, "copy strided");
        }
        CHECK_THROWS(std::invalid_argument, raw::layout_of(std::vector<std::size_t>(9, 1), std::vector<std::ptrdiff_t>(9, 1)));
    }

    void test_dot_deterministic()
    {
        const auto a = cudatest::random(10007, 8), b = cudatest::random(a.size(), 13);
        gpu::Buffer da(a.size()), db(b.size());
        da.upload(a);
        db.upload(b);
        const double expected = cpu::dot(a.data(), b.data(), a.size());
        const double first = raw::dot(da.data(), db.data(), a.size()), second = raw::dot(da.data(), db.data(), a.size());
        CHECK_NEAR(first, expected, 1e-6 + 1e-5 * std::abs(expected));
        CHECK(std::memcmp(&first, &second, sizeof(first)) == 0);
        CHECK(raw::dot(nullptr, nullptr, 0) == 0.0);
        gpu::Buffer zero(2);
        raw::dot_device(nullptr, nullptr, 0, reinterpret_cast<double *>(zero.data()));
        CHECK(download_as<double>(zero)[0] == 0.0);
    }

    struct MatrixShape { std::size_t m, n, k; };
    constexpr MatrixShape gemm_cases[] = {{1, 1, 1}, {1, 257, 3}, {127, 129, 65}, {256, 256, 256}, {300, 1, 400}, {5, 7, 0}};

    void compare_gemm(MatrixShape shape, bool ta, bool tb, float beta, bool general = false)
    {
        const auto m = shape.m, n = shape.n, k = shape.k;
        const auto a = cudatest::random(m * k * (general ? 2 : 1), 12), b = cudatest::random(k * n, 13);
        const auto initial = cudatest::random(m * n, 14);
        gpu::Buffer da(a.size()), db(b.size()), dc(initial.size());
        da.upload(a);
        db.upload(b);
        dc.upload(initial);
        const auto ars = std::ptrdiff_t(ta ? 1 : general ? 2 * k : k), acs = std::ptrdiff_t(ta ? m : general ? 2 : 1);
        const auto brs = std::ptrdiff_t(tb ? 1 : n), bcs = std::ptrdiff_t(tb ? k : 1);
        raw::gemm(m, n, k, {da.data(), ars, acs}, {db.data(), brs, bcs}, dc.data(), n, beta);
        const raw::MatrixView av{a.data(), ars, acs}, bv{b.data(), brs, bcs};
        const auto actual = download(dc);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
            {
                double reference = beta == 0.0f ? 0.0 : double(beta) * initial[i * n + j];
                double absolute_sum = 0.0;
                for (std::size_t x = 0; x < k; ++x)
                {
                    const double product = double(av(i, x)) * bv(x, j);
                    reference += product;
                    absolute_sum += std::abs(product);
                }
                const double tol = raw::tf32() ? 1e-7 + 2e-3 * absolute_sum : 1e-7 + 1e-6 * double(k) * absolute_sum;
                CHECK_NEAR(actual[i * n + j], reference, tol);
            }
    }

    void test_gemm_shapes()
    {
        CHECK(!raw::tf32());
        raw::set_gemm(raw::Gemm::builtin);
        for (const auto &shape : gemm_cases)
            for (bool ta : {false, true})
                for (bool tb : {false, true})
                    for (float beta : {0.0f, 1.0f})
                        compare_gemm(shape, ta, tb, beta);
        compare_gemm({31, 35, 32}, false, false, 0.0f, true);
        const auto before = gpu::debug::launches();
        raw::gemm(0, 12, 13, {}, {}, nullptr, 12);
        CHECK(gpu::debug::launches() == before);
    }

    void test_gemm_batched_and_gemv()
    {
        constexpr std::size_t batch = 3, m = 33, n = 32, k = 65;
        const auto a = cudatest::random(batch * m * k, 202), b = cudatest::random(k * n, 203);
        gpu::Buffer da(a.size()), db(b.size()), result(batch * m * n), loop(batch * m * n);
        da.upload(a);
        db.upload(b);
        for (const auto backend : {raw::Gemm::builtin, raw::Gemm::automatic})
        {
            raw::set_gemm(backend);
            raw::gemm_batched(batch, m, n, k, {da.data(), k, 1}, m * k, {db.data(), n, 1}, 0, result.data(), n, m * n);
            for (std::size_t j = 0; j < batch; ++j)
                raw::gemm(m, n, k, {da.data() + j * m * k, k, 1}, {db.data(), n, 1}, loop.data() + j * m * n, n);
            cudatest::expect_close(download(result), download(loop), 1e-5, 1e-5, "batched GEMM");
        }

        const auto xin = cudatest::random(k, 14), bias = cudatest::random(m * 3, 15);
        gpu::Buffer dx(k), dbias(bias.size()), y(m);
        dx.upload(xin);
        dbias.upload(bias);
        raw::gemv(m, k, da.data(), k, dx.data(), y.data(), dbias.data(), 3);
        std::vector<float> expected(m);
        cpu::gemv(m, k, a.data(), k, xin.data(), expected.data(), bias.data(), 3);
        cudatest::expect_close(download(y), expected, 1e-5, 1e-5, "GEMV");
    }

    void test_automatic_and_tf32()
    {
        if (!raw::cublas_available())
        {
            CHECK(!cudatest::required());
            std::puts("SKIP cuBLAS not found under CUDA_PATH");
            return;
        }
        raw::set_gemm(raw::Gemm::cublas);
        for (const auto &shape : gemm_cases)
            for (bool ta : {false, true})
                for (bool tb : {false, true})
                    compare_gemm(shape, ta, tb, 1.0f);
        raw::set_gemm(raw::Gemm::automatic);
        compare_gemm({31, 32, 35}, false, false, 0.0f);
        CHECK(raw::debug::last_gemm() == raw::Gemm::cublas);
        compare_gemm({31, 32, 35}, false, false, 0.0f, true);
        CHECK(raw::debug::last_gemm() == raw::Gemm::builtin);
        CHECK(!raw::tf32());
        raw::set_tf32(true);
        compare_gemm({128, 128, 128}, false, false, 0.0f);
        raw::set_tf32(false);
    }

    std::vector<float> activation_parameters(unsigned id)
    {
        namespace aid = nn::activation_id;
        switch (id)
        {
        case aid::leaky_relu: return {0.2f};
        case aid::sigmoid: return {2.0f, 0.5f};
        case aid::elu: return {0.5f};
        case aid::swish: return {1.5f};
        case aid::softplus: return {2.0f};
        case aid::prelu: return {0.1f};
        case aid::rrelu: return {0.1f, 0.3f};
        case aid::clipped_relu: return {6.0f};
        case aid::celu: return {0.7f};
        case aid::hard_tanh: return {-2.0f, 3.0f};
        case aid::softshrink: return {0.3f};
        case aid::hardshrink: return {0.4f};
        case aid::threshold: return {0.5f, -1.0f};
        case aid::rbf: return {2.0f, 0.5f};
        case aid::power: return {3.0f};
        case aid::step: return {0.5f};
        case aid::snake: return {2.0f};
        case aid::polynomial: return {0.0f, 1.0f, -0.125f, 0.0f, 0.0625f, -0.03125f, 0.0f, 0.015625f, 0.0f, -0.00390625f, 0.0f, 0.001953125f};
        case aid::piecewise_linear: return {-3, -2, -2, -1, -1, 0, 0, 1, 1, 4, 3, 5};
        default: return {};
        }
    }

    void test_scalar_activations()
    {
        const std::size_t regular = 4099;
        auto x = cudatest::random(regular, 13);
        x.insert(x.end(), cudatest::special_values().begin(), cudatest::special_values().end());
        const auto g = cudatest::random(x.size(), 14);
        gpu::Buffer dx(x.size()), dy(x.size()), dg(g.size()), dgx(x.size());
        dx.upload(x);
        dg.upload(g);
        for (unsigned id = 0; id < nn::activation_id::count; ++id)
        {
            const auto &info = nn::activations::info(id);
            if (info.layer)
                continue;
            for (const auto &custom : {std::vector<float>{}, activation_parameters(id)})
            {
                const auto resolved = nn::activations::resolve(id, custom);
                const auto &p = resolved.params;
                std::vector<float> y(x.size()), gx(x.size());
                nn::activations::forward(id, x.data(), y.data(), x.size(), p.data(), p.size());
                nn::activations::backward(id, x.data(), y.data(), g.data(), gx.data(), x.size(), p.data(), p.size());
                raw::activation_forward(id, dx.data(), dy.data(), x.size(), p.data(), p.size());
                raw::activation_backward(id, dx.data(), dy.data(), dg.data(), dgx.data(), x.size(), p.data(), p.size());
                cudatest::expect_close(download(dy), y, 1e-5, 1e-6, std::string(info.name) + " forward");
                cudatest::expect_close(download(dgx), gx, 1e-5, 1e-6, std::string(info.name) + " backward");
                if (info.trainable)
                {
                    std::vector<double> gp(p.size(), 0.0);
                    gpu::Buffer dgp(2 * p.size());
                    raw::fill(dgp.data(), 0, dgp.size());
                    nn::activations::parameter_backward(id, x.data(), y.data(), g.data(), regular, p.data(), p.size(), gp.data());
                    raw::activation_parameter_backward(id, dx.data(), dy.data(), dg.data(), regular, p.data(), p.size(),
                                                       reinterpret_cast<double *>(dgp.data()));
                    const auto actual = download_as<double>(dgp);
                    for (std::size_t j = 0; j < std::min<std::size_t>(p.size(), info.trainable); ++j)
                        CHECK_NEAR(actual[j], gp[j], 1e-6 + 1e-5 * std::abs(gp[j]));
                }
            }
        }
    }

    void test_layer_activations()
    {
        namespace aid = nn::activation_id;
        for (unsigned id : {aid::softmax, aid::log_softmax, aid::sparsemax, aid::entmax15})
            for (std::size_t rows : {1u, 5u, 1000u})
                for (std::size_t n : {1u, 2u, 7u, 33u, 1024u, 5000u})
                {
                    const auto x = cudatest::random(rows * n, 13);
                    auto g = cudatest::random(rows * n, 14);
                    std::vector<float> expected(x.size());
                    gpu::Buffer dx(x.size()), dy(x.size()), dg(g.size());
                    dx.upload(x);
                    dg.upload(g);
                    for (std::size_t row = 0; row < rows; ++row)
                    {
                        nn::activations::layer_forward(id, x.data() + row * n, expected.data() + row * n, n);
                        nn::activations::layer_backward(id, expected.data() + row * n, g.data() + row * n, n);
                    }
                    raw::layer_activation_forward(id, dx.data(), dy.data(), rows, n);
                    raw::layer_activation_backward(id, dy.data(), dg.data(), rows, n);
                    const auto name = std::string(nn::activations::info(id).name);
                    cudatest::expect_close(download(dy), expected, 1e-5, 1e-6, name + " forward");
                    cudatest::expect_close(download(dg), g, 1e-5, 1e-6, name + " backward");
                }
    }

    void test_losses()
    {
        constexpr unsigned rows = 64;
        for (unsigned kind = 0; kind <= static_cast<unsigned>(nn::losses::Kind::cosine); ++kind)
            for (std::size_t n : {1u, 10u, 1000u})
            {
                using nn::losses::Kind;
                const auto loss = static_cast<Kind>(kind);
                auto y = cudatest::random(rows * n, 1), t = cudatest::random(rows * n, 2, 0.0f, 1.0f);
                if (loss == Kind::bce || loss == Kind::cross_entropy)
                    y = cudatest::random(rows * n, 1, 0.01f, 0.99f);
                if (loss == Kind::hinge)
                    for (auto &value : t)
                        value = value > 0.5f ? 1.0f : -1.0f;
                if (loss == Kind::cross_entropy || loss == Kind::cross_entropy_logits || loss == Kind::nll)
                {
                    std::fill(t.begin(), t.end(), 0.0f);
                    for (std::size_t row = 0; row < rows; ++row)
                        t[row * n + row % n] = 1.0f;
                }
                gpu::Buffer dy(y.size()), dt(t.size()), dl(2 * rows), dg(y.size());
                dy.upload(y);
                dt.upload(t);
                const float param = loss == Kind::cross_entropy_logits ? 0.1f : 0.7f;
                raw::loss_rows(loss, param, dy.data(), dt.data(), rows, n, reinterpret_cast<double *>(dl.data()), dg.data(), 0.5f);
                const auto actual = download_as<double>(dl);
                std::vector<float> expected_gradient(y.size());
                for (std::size_t row = 0; row < rows; ++row)
                {
                    const double expected = nn::losses::compute(loss, y.data() + row * n, t.data() + row * n, n,
                                                                expected_gradient.data() + row * n, param);
                    CHECK_NEAR(actual[row], expected, 1e-6 + 1e-5 * std::abs(expected));
                }
                for (auto &value : expected_gradient)
                    value *= 0.5f;
                cudatest::expect_close(download(dg), expected_gradient, 1e-5, 1e-6, "loss gradient");
            }
    }

    void test_optimizers()
    {
        using nn::optimizers::Kind;
        const auto w = cudatest::random(10007, 13), g = cudatest::random(w.size(), 14);
        std::vector<nn::optimizers::Settings> settings;
        for (unsigned i = 0; i <= static_cast<unsigned>(Kind::lion); ++i)
        {
            nn::optimizers::Settings cfg;
            cfg.kind = static_cast<Kind>(i);
            settings.push_back(cfg);
        }
        for (Kind kind : {Kind::sgd, Kind::rmsprop, Kind::adam, Kind::adamw})
        {
            nn::optimizers::Settings cfg;
            cfg.kind = kind;
            cfg.momentum = 0.8;
            cfg.amsgrad = kind == Kind::adam;
            cfg.weight_decay = kind == Kind::adamw ? 0.01 : 0.0;
            settings.push_back(cfg);
            if (kind == Kind::sgd)
            {
                cfg.nesterov = true;
                settings.push_back(cfg);
            }
        }
        for (const auto &cfg : settings)
        {
            auto expected = w;
            nn::optimizers::State state;
            gpu::Buffer dw(w.size()), dg(g.size()), m(w.size()), v(w.size()), extra(w.size());
            dw.upload(w);
            dg.upload(g);
            for (auto *moment : {&m, &v, &extra})
                raw::fill(moment->data(), 0, moment->size());
            for (unsigned step = 1; step <= 10; ++step)
            {
                nn::optimizers::update(cfg, state, expected.data(), g.data(), w.size(), 0.003);
                raw::optimizer_update(cfg, step, dw.data(), dg.data(), m.data(), v.data(), extra.data(), w.size(), 0.003);
            }
            cudatest::expect_close(download(dw), expected, 1e-6, 1e-7, "optimizer parameters");
        }
    }

    void test_regularization_and_commit()
    {
        const auto weights = cudatest::random(10007, 24);
        auto grad = cudatest::random(weights.size(), 25);
        std::vector<std::uint8_t> mask(weights.size());
        for (std::size_t i = 0; i < mask.size(); ++i)
            mask[i] = static_cast<std::uint8_t>(i % 3 != 0);
        gpu::Buffer dw(weights.size()), dg(grad.size()), dm((mask.size() + 3) / 4), dloss(2);
        dw.upload(weights);
        dg.upload(grad);
        gpu::detail::copy_to_device(reinterpret_cast<unsigned long long>(dm.data()), mask.data(), mask.size(), gpu::Stream::current());
        raw::add_penalty(dw.data(), dg.data(), grad.size(), 0.1, 0.2, reinterpret_cast<const std::uint8_t *>(dm.data()),
                         reinterpret_cast<double *>(dloss.data()));
        const double expected = nn::regularization::add_penalty(weights.data(), grad.data(), grad.size(), 0.1, 0.2, mask.data());
        CHECK_NEAR(download_as<double>(dloss)[0], expected, 1e-6 + 1e-5 * std::abs(expected));
        raw::clip_value(dg.data(), grad.size(), 0.25);
        raw::clip_norm(dg.data(), grad.size(), 2.5);
        nn::regularization::clip_value(grad.data(), grad.size(), 0.25);
        nn::regularization::clip_norm(grad.data(), grad.size(), 2.5);
        cudatest::expect_close(download(dg), grad, 1e-5, 1e-6, "regularization clipping");

        auto values = weights;
        values[371] = std::numeric_limits<float>::quiet_NaN();
        gpu::Buffer source(values.size()), flag(1);
        source.upload(values);
        raw::commit_if_finite(dw.data(), source.data(), values.size(), reinterpret_cast<int *>(flag.data()));
        CHECK(download_as<int>(flag)[0] == 1);
        cudatest::expect_close(download(dw), weights, 0, 0, "commit rejects nonfinite values");
        raw::commit_if_finite(dw.data(), dg.data(), values.size(), reinterpret_cast<int *>(flag.data()));
        CHECK(download_as<int>(flag)[0] == 0);
        cudatest::expect_close(download(dw), download(dg), 0, 0, "commit accepts finite values");
    }
}

int main()
{
    if (!cudatest::gpu_ready())
        return cudatest::skip_or_fail("test_cuda_kernels");
    return test::run({{"fill, axpy and scale", test_axpy_scale_fill},
                      {"strided copies and rank limit", test_copy_strided},
                      {"deterministic dot", test_dot_deterministic},
                      {"builtin GEMM shapes", test_gemm_shapes},
                      {"batched GEMM and GEMV", test_gemm_batched_and_gemv},
                      {"cuBLAS selection and TF32", test_automatic_and_tf32},
                      {"scalar activations", test_scalar_activations},
                      {"layer activations", test_layer_activations},
                      {"losses", test_losses},
                      {"optimizers", test_optimizers},
                      {"regularization and finite commit", test_regularization_and_commit}});
}
