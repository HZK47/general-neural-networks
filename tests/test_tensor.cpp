// Tensor, autograd and operation tests. Every differentiable operation is checked against
// central finite differences of the same float32 computation.
#include "../nn.hpp"
#include "test_util.hpp"

using nn::Tensor;
namespace ops = nn::ops;

namespace
{
    std::mt19937 rng(1234);

    Tensor random(const nn::Shape &shape, float lo = -1.0f, float hi = 1.0f)
    {
        return Tensor::rand(shape, rng, lo, hi).requires_grad(true);
    }

    // Compares d f / d inputs from backward() with central differences.
    void gradcheck(const char *what, const std::function<Tensor(const std::vector<Tensor> &)> &f, std::vector<Tensor> inputs,
                   double eps = 1e-2, double tol = 2e-2)
    {
        // Project a non-scalar output onto fixed random weights to get one scalar.
        Tensor projection;
        {
            nn::autograd::NoGradGuard guard;
            Tensor probe = f(inputs);
            projection = Tensor::rand(probe.shape(), rng, 0.5f, 1.5f);
        }
        const auto objective = [&]() {
            Tensor out = f(inputs);
            return out.numel() == 1 && projection.numel() == 1 ? ops::mul(out, projection.reshape(out.shape())) : ops::sum(ops::mul(out, projection));
        };
        for (auto &x : inputs)
            x.zero_grad();
        objective().backward();
        for (std::size_t k = 0; k < inputs.size(); ++k)
        {
            Tensor &x = inputs[k];
            if (!x.requires_grad())
                continue;
            const Tensor analytic = x.grad();
            CHECK(analytic.defined());
            for (std::size_t i = 0; i < x.numel(); ++i)
            {
                const float original = x.data()[i];
                double up, down;
                {
                    nn::autograd::NoGradGuard guard;
                    x.data()[i] = original + float(eps);
                    up = objective().item();
                    x.data()[i] = original - float(eps);
                    down = objective().item();
                }
                x.data()[i] = original;
                const double numeric = (up - down) / (2 * eps), a = analytic.data()[i];
                if (!(std::abs(numeric - a) <= tol * (1.0 + std::abs(numeric))))
                    throw test::Failure(std::string(what) + ": input " + std::to_string(k) + " element " + std::to_string(i) +
                                        " analytic " + std::to_string(a) + " numeric " + std::to_string(numeric));
            }
        }
    }

    void test_views_and_ownership()
    {
        Tensor a = Tensor::from({2, 3}, {0, 1, 2, 3, 4, 5});
        Tensor t = a.transpose(0, 1);
        CHECK(t.shape() == (nn::Shape{3, 2}) && !t.is_contiguous() && t.shares_storage(a));
        CHECK(t.at({2, 1}) == 5.0f && t.at({0, 1}) == 3.0f);
        CHECK(t.contiguous().to_vector() == (std::vector<float>{0, 3, 1, 4, 2, 5}));
        Tensor s = a.slice(1, 0, 3, 2);
        CHECK(s.to_vector() == (std::vector<float>{0, 2, 3, 5}));
        Tensor r = a.reshape({3, 0});
        CHECK(r.shape() == (nn::Shape{3, 2}) && r.shares_storage(a));
        Tensor e = Tensor::from({1, 3}, {1, 2, 3}).expand({2, 3});
        CHECK(e.to_vector() == (std::vector<float>{1, 2, 3, 1, 2, 3}));
        Tensor c = a.clone();
        c.data()[0] = 100.0f;
        CHECK(a.data()[0] == 0.0f);
        std::vector<float> external{1, 2, 3, 4};
        Tensor b = Tensor::borrow(external.data(), {2, 2});
        b.at({1, 1}) = 9.0f;
        CHECK(external[3] == 9.0f); // borrowed: writes go to the caller's memory
        CHECK((a + Tensor::from({3}, {10, 20, 30})).to_vector() == (std::vector<float>{10, 21, 32, 13, 24, 35}));
        CHECK_THROWS(std::invalid_argument, a + Tensor::from({2}, {1, 2}));
        CHECK(ops::sum(a, 0).to_vector() == (std::vector<float>{3, 5, 7}));
        CHECK(ops::argmax(a) == (std::vector<std::size_t>{2, 2}));
    }

    void test_arithmetic_gradients()
    {
        gradcheck("add/mul broadcast", [](const std::vector<Tensor> &x) { return ops::mul(ops::add(x[0], x[1]), x[2]); },
                  {random({3, 4}), random({4}), random({3, 1})});
        gradcheck("sub/div", [](const std::vector<Tensor> &x) { return ops::div(ops::sub(x[0], x[1]), x[2]); },
                  {random({2, 3}), random({2, 3}), random({2, 3}, 1.0f, 2.0f)});
        gradcheck("max/min", [](const std::vector<Tensor> &x) { return ops::add(ops::maximum(x[0], x[1]), ops::minimum(x[0], x[1])); },
                  {random({5}), random({5})});
        gradcheck("pow/log/sqrt", [](const std::vector<Tensor> &x) { return ops::add(ops::pow(x[0], 3.0f), ops::add(ops::log(x[0]), ops::sqrt(x[0]))); },
                  {random({4}, 0.5f, 2.0f)});
        gradcheck("views", [](const std::vector<Tensor> &x) {
            return ops::mul(x[0].transpose(0, 1).slice(1, 1, 3).reshape({4}), x[0].reshape({2, 3}).slice(1, 0, 3, 2).flatten());
        }, {random({3, 2})});
        gradcheck("reductions", [](const std::vector<Tensor> &x) {
            return ops::add(ops::add(ops::sum(x[0], 1), ops::max(x[0], 1)), ops::add(ops::var(x[0], 1), ops::logsumexp(x[0], 1)));
        }, {random({3, 5})});
        gradcheck("concat/stack/index_select", [](const std::vector<Tensor> &x) {
            Tensor c = ops::concat({x[0], x[1]}, 1);
            Tensor s = ops::stack({x[0], x[0]}, 0);
            return ops::add(ops::sum(ops::index_select(c, {2, 0, 2})), ops::sum(ops::mul(s, s)));
        }, {random({3, 2}), random({3, 4})});
        gradcheck("masked_fill/where", [](const std::vector<Tensor> &x) {
            Tensor mask = Tensor::from({2, 2}, {1, 0, 0, 1});
            return ops::add(ops::masked_fill(x[0], mask, 3.0f), ops::where(mask, x[0], x[1]));
        }, {random({2, 2}), random({2, 2})});
    }

    void test_matmul_gradients()
    {
        gradcheck("matmul 2d", [](const std::vector<Tensor> &x) { return ops::matmul(x[0], x[1]); }, {random({3, 4}), random({4, 5})});
        gradcheck("matmul transposed views", [](const std::vector<Tensor> &x) { return ops::matmul(x[0].transpose(0, 1), x[1].transpose(0, 1)); },
                  {random({4, 3}), random({5, 4})});
        gradcheck("matmul 3d x 2d", [](const std::vector<Tensor> &x) { return ops::matmul(x[0], x[1]); }, {random({2, 3, 4}), random({4, 2})});
        gradcheck("matmul 2d x 3d", [](const std::vector<Tensor> &x) { return ops::matmul(x[0], x[1]); }, {random({3, 4}), random({2, 4, 2})});
        gradcheck("matmul batched", [](const std::vector<Tensor> &x) { return ops::matmul(x[0], x[1]); }, {random({2, 3, 4}), random({2, 4, 3})});
        gradcheck("matmul 4d", [](const std::vector<Tensor> &x) { return ops::matmul(x[0], x[1]); }, {random({2, 2, 3, 4}), random({2, 2, 4, 2})});
        gradcheck("linear", [](const std::vector<Tensor> &x) { return ops::linear(x[0], x[1], x[2]); }, {random({2, 3, 4}), random({5, 4}), random({5})});
        // Large product: compare with the reference kernel (multithreaded path).
        Tensor a = Tensor::rand({300, 200}, rng), b = Tensor::rand({200, 250}, rng);
        Tensor c = ops::matmul(a, b);
        std::vector<float> ref(300 * 250);
        nn::backend::cpu::matmul_reference(a.data(), b.data(), ref.data(), 300, 250, 200);
        for (std::size_t i = 0; i < ref.size(); ++i)
            CHECK_NEAR(c.data()[i], ref[i], 1e-3);
    }

    void test_activation_gradients()
    {
        for (unsigned id = 0; id < nn::activation_id::count; ++id)
        {
            const auto &info = nn::activations::info(id);
            if (!info.differentiable)
                continue;
            std::vector<float> params;
            if (id == nn::activation_id::polynomial)
                params = {0.5f, -1.0f, 0.3f, 0.2f};
            if (id == nn::activation_id::piecewise_linear)
                params = {-1.0f, 0.5f, 0.0f, -0.5f, 2.0f, 1.0f};
            if (id == nn::activation_id::sigmoid)
                params = {1.3f, 0.2f};
            // Inputs away from kinks (|x| in [0.15, 1.4], not near +-1, 0.5, 6, 3, 2).
            Tensor x = Tensor::from({8}, {-1.37f, -1.21f, -0.73f, -0.31f, 0.18f, 0.37f, 0.83f, 1.31f}).requires_grad(true);
            if (info.layer)
                gradcheck(info.name, [id](const std::vector<Tensor> &v) { return ops::layer_activation(v[0].reshape({2, 4}), id); }, {x}, 1e-3, 3e-2);
            else
                gradcheck(info.name, [id, params](const std::vector<Tensor> &v) { return ops::activation(v[0], id, params); }, {x}, 1e-3, 2e-2);
            // Trainable parameters.
            if (info.trainable && !info.layer)
            {
                auto resolved = nn::activations::resolve(id, params);
                if (id == nn::activation_id::power)
                    resolved.params = {1.7f};
                Tensor p = Tensor::from(resolved.params).requires_grad(true);
                gradcheck((std::string(info.name) + " params").c_str(), [id](const std::vector<Tensor> &v) { return ops::activation(v[0], id, v[1]); },
                          {x, p}, 1e-3, 2e-2);
            }
        }
        // Surrogate gradients: exact step forward, chosen backward.
        Tensor x = Tensor::from({3}, {-0.5f, 0.1f, 2.0f}).requires_grad(true);
        Tensor y = ops::step(x, 0.0f, ops::Surrogate::straight_through);
        CHECK(y.to_vector() == (std::vector<float>{0, 1, 1}));
        ops::sum(y).backward();
        CHECK(x.grad().to_vector() == (std::vector<float>{1, 1, 0}));
    }

    void test_normalization_gradients()
    {
        gradcheck("layer_norm", [](const std::vector<Tensor> &x) { return ops::layer_norm(x[0], x[1], x[2]); }, {random({3, 5}), random({5}), random({5})});
        gradcheck("rms_norm", [](const std::vector<Tensor> &x) { return ops::rms_norm(x[0], x[1]); }, {random({3, 5}), random({5})});
        gradcheck("group_norm", [](const std::vector<Tensor> &x) { return ops::group_norm(x[0], 2, x[1], x[2]); },
                  {random({2, 4, 3}), random({4}), random({4})});
        gradcheck("batch_norm", [](const std::vector<Tensor> &x) { return ops::batch_norm(x[0], {}, {}, x[1], x[2], true); },
                  {random({4, 3, 2}), random({3}), random({3})});
        gradcheck("weight_norm", [](const std::vector<Tensor> &x) { return ops::weight_norm(x[0], x[1]); }, {random({3, 4}), random({3})});
        Tensor u = Tensor::from({3}, {1, 0, 0});
        gradcheck("spectral_norm", [&u](const std::vector<Tensor> &x) {
            Tensor state = Tensor::from({3}, {0.6f, 0.0f, 0.8f}); // fixed start so every call agrees
            (void)u;
            return ops::spectral_norm(x[0], state, 20);
        }, {random({3, 4})}, 1e-3, 5e-2);
        // Running statistics: eval mode uses them.
        Tensor mean = Tensor::zeros({2}), var = Tensor::ones({2});
        Tensor batch = Tensor::from({4, 2}, {1, 10, 2, 20, 3, 30, 4, 40});
        ops::batch_norm(batch, mean, var, {}, {}, true, 1.0f);
        CHECK_NEAR(mean.data()[0], 2.5, 1e-5);
        CHECK_NEAR(var.data()[1], 500.0 / 3.0, 1e-3); // unbiased
    }

    void test_conv_pool_gradients()
    {
        for (auto o : {ops::Conv2dOptions{1, 0, 1}, ops::Conv2dOptions{2, 1, 1}, ops::Conv2dOptions{1, 1, 2}})
            gradcheck("conv2d", [o](const std::vector<Tensor> &x) { return ops::conv2d(x[0], x[1], x[2], o); },
                      {random({2, 2, 5, 5}), random({3, 2, 3, 3}), random({3})});
        gradcheck("max_pool2d", [](const std::vector<Tensor> &x) { return ops::max_pool2d(x[0], 2); }, {random({1, 2, 4, 4})}, 1e-3);
        gradcheck("avg_pool2d", [](const std::vector<Tensor> &x) { return ops::avg_pool2d(x[0], 3, 2, 1); }, {random({1, 2, 5, 5})});
        gradcheck("global_avg_pool2d", [](const std::vector<Tensor> &x) { return ops::global_avg_pool2d(x[0]); }, {random({2, 3, 2, 2})});
        // conv2d against a direct loop.
        Tensor x = Tensor::rand({1, 2, 4, 4}, rng), w = Tensor::rand({1, 2, 3, 3}, rng);
        Tensor y = ops::conv2d(x, w, {}, {1, 1, 1});
        double direct = 0;
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j)
                {
                    const int yy = int(i) - 1 + 1, xx = int(j) - 1 + 2;
                    direct += double(x.at({0, c, std::size_t(yy), std::size_t(xx)})) * w.at({0, c, i, j});
                }
        CHECK_NEAR(y.at({0, 0, 1, 2}), direct, 1e-5);
    }

    void test_attention_gradients()
    {
        gradcheck("rope", [](const std::vector<Tensor> &x) { return ops::rope(x[0], 3); }, {random({2, 3, 4})});
        gradcheck("attention causal", [](const std::vector<Tensor> &x) { return ops::attention(x[0], x[1], x[2], true); },
                  {random({1, 2, 3, 4}), random({1, 2, 3, 4}), random({1, 2, 3, 4})});
        gradcheck("attention grouped-query", [](const std::vector<Tensor> &x) { return ops::attention(x[0], x[1], x[2], false); },
                  {random({1, 4, 2, 2}), random({1, 2, 3, 2}), random({1, 2, 3, 2})});
        // Causal masking: the first query sees only the first key.
        Tensor q = Tensor::rand({1, 1, 3, 2}, rng), k = Tensor::rand({1, 1, 3, 2}, rng), v = Tensor::from({1, 1, 3, 2}, {1, 2, 3, 4, 5, 6});
        Tensor out = ops::attention(q, k, v, true);
        CHECK_NEAR(out.at({0, 0, 0, 0}), 1.0, 1e-6);
        CHECK_NEAR(out.at({0, 0, 0, 1}), 2.0, 1e-6);
    }

    void test_loss_gradients()
    {
        using K = nn::losses::Kind;
        const std::pair<K, const char *> kinds[] = {{K::mse, "mse"}, {K::mae, "mae"}, {K::huber, "huber"}, {K::smooth_l1, "smooth_l1"},
                                                    {K::bce, "bce"}, {K::bce_logits, "bce_logits"}, {K::cross_entropy, "cross_entropy"},
                                                    {K::cross_entropy_logits, "cross_entropy_logits"}, {K::nll, "nll"}, {K::kl_div, "kl_div"},
                                                    {K::hinge, "hinge"}, {K::focal, "focal"}, {K::cosine, "cosine"}};
        for (const auto &[kind, name] : kinds)
        {
            const bool probabilities = kind == K::bce || kind == K::cross_entropy;
            Tensor p = probabilities ? random({2, 3}, 0.1f, 0.9f) : random({2, 3});
            Tensor t = kind == K::hinge ? Tensor::from({2, 3}, {1, -1, 1, -1, -1, 1}) : Tensor::rand({2, 3}, rng, 0.05f, 0.95f);
            if (kind == K::mae || kind == K::huber || kind == K::smooth_l1 || kind == K::hinge)
                p = Tensor::from({2, 3}, {0.71f, -0.43f, 1.66f, -2.2f, 0.37f, -0.13f}).requires_grad(true); // away from kinks
            gradcheck(name, [kind, t](const std::vector<Tensor> &x) { return ops::loss(kind, x[0], t, 0.7f); }, {p}, 1e-3, 2e-2);
        }
        gradcheck("cross_entropy targets", [](const std::vector<Tensor> &x) { return ops::cross_entropy(x[0], {2, 0, 1}, 0.1f); }, {random({3, 4})}, 1e-3);
        gradcheck("nll_loss", [](const std::vector<Tensor> &x) { return ops::nll_loss(ops::log_softmax(x[0]), {1, 3}); }, {random({2, 4})}, 1e-3);
        gradcheck("contrastive", [](const std::vector<Tensor> &x) { return ops::contrastive(x[0], x[1], Tensor::from({3}, {1, 0, 0}), 2.0f); },
                  {random({3, 2}), random({3, 2})}, 1e-3);
        gradcheck("triplet", [](const std::vector<Tensor> &x) { return ops::triplet(x[0], x[1], x[2], 0.5f); }, {random({3, 2}), random({3, 2}), random({3, 2})}, 1e-3);
        // cross_entropy equals the span kernel with one-hot targets.
        Tensor z = Tensor::rand({2, 5}, rng);
        const float a = ops::cross_entropy(z, {1, 4}).item();
        Tensor onehot = Tensor::zeros({2, 5});
        onehot.at({0, 1}) = 1, onehot.at({1, 4}) = 1;
        CHECK_NEAR(a, ops::loss(K::cross_entropy_logits, z, onehot).item(), 1e-5);
    }

    void test_autograd_engine()
    {
        // A tensor used twice gets the sum of both gradients.
        Tensor x = Tensor::from({2}, {1, 2}).requires_grad(true);
        ops::sum(ops::add(ops::mul(x, x), x)).backward();
        CHECK(x.grad().to_vector() == (std::vector<float>{3, 5}));
        // Gradients accumulate across backward() calls until zero_grad().
        ops::sum(x).backward();
        CHECK(x.grad().to_vector() == (std::vector<float>{4, 6}));
        x.zero_grad();
        // No-grad mode records nothing.
        {
            nn::autograd::NoGradGuard guard;
            CHECK(!ops::mul(x, x).requires_grad());
        }
        // Custom differentiable operation through autograd::record.
        const auto cube = [](const Tensor &t) {
            Tensor out = nn::detail::unary_map(t, [](float v) { return v * v * v; });
            return nn::autograd::record(out, "cube", {t}, [t = t.detach()](const Tensor &g) {
                return std::vector<Tensor>{ops::mul(g, ops::mul(ops::mul(t, t), 3.0f))};
            });
        };
        gradcheck("custom op", [&](const std::vector<Tensor> &v) { return cube(v[0]); }, {random({4})});
        // Checkpointing gives the same gradients as the plain computation.
        Tensor w = random({3, 3}), in = random({2, 3});
        const auto block = [&](const std::vector<Tensor> &v) { return ops::tanh(ops::matmul(ops::tanh(ops::matmul(v[0], w)), w)); };
        ops::sum(block({in})).backward();
        const auto gw = w.grad().to_vector(), gin = in.grad().to_vector();
        w.zero_grad(), in.zero_grad();
        ops::sum(nn::autograd::checkpoint(block, {in})).backward();
        for (std::size_t i = 0; i < gw.size(); ++i)
            CHECK_NEAR(w.grad().data()[i], gw[i], 1e-6);
        for (std::size_t i = 0; i < gin.size(); ++i)
            CHECK_NEAR(in.grad().data()[i], gin[i], 1e-6);
    }

    void test_devices_on_cpu()
    {
        Tensor t = Tensor::zeros({2, 3});
        CHECK(t.device() == nn::Device::cpu());
        CHECK(t.to(nn::Device::cpu()).shares_storage(t));
        CHECK(nn::Device::cuda(1).str() == "cuda:1");
        CHECK(t.device_ptr() == t.data());
        try
        {
            Tensor::empty({2}, nn::Device::cuda());
            CHECK(false);
        }
        catch (const std::invalid_argument &e)
        {
            CHECK(std::string(e.what()).find("nn_cuda.hpp") != std::string::npos);
        }
    }

    void test_buffer_reuse()
    {
        // After warm-up, repeated operations of the same sizes reuse pooled buffers.
        Tensor a = Tensor::rand({64, 64}, rng), b = Tensor::rand({64, 64}, rng);
        for (int i = 0; i < 3; ++i)
            ops::matmul(a, b);
        const void *first = nullptr;
        for (int i = 0; i < 3; ++i)
        {
            Tensor c = ops::matmul(a, b);
            if (!first)
                first = c.data();
            else
                CHECK(c.data() == first);
        }
    }
}

int main()
{
    return test::run({
        {"views, broadcasting and ownership", test_views_and_ownership},
        {"arithmetic, view and reduction gradients", test_arithmetic_gradients},
        {"matrix product gradients", test_matmul_gradients},
        {"activation catalog gradients (inputs and parameters)", test_activation_gradients},
        {"normalization gradients", test_normalization_gradients},
        {"convolution and pooling gradients", test_conv_pool_gradients},
        {"attention and rotary embedding gradients", test_attention_gradients},
        {"loss gradients", test_loss_gradients},
        {"autograd engine: accumulation, no-grad, custom ops, checkpointing", test_autograd_engine},
        {"CPU device and unregistered backend", test_devices_on_cpu},
        {"tensor buffer reuse", test_buffer_reuse},
    });
}
