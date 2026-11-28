// Loads the NNMODEL version-1 files written by the original library (tests/data, generated once
// with its header, since removed) and checks that this library reproduces their outputs, gradients and bytes.
#include "../nn.hpp"
#include "test_util.hpp"

#include <fstream>
#include <iterator>
#include <sstream>

namespace
{
    std::string read_file(const std::string &path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("Missing test data " + path + " (run from tests/)");
        return {std::istreambuf_iterator<char>(f), {}};
    }

    void test_golden_models()
    {
        std::ifstream expected("data/golden_v1.txt");
        CHECK(expected.good());
        std::string name;
        std::size_t models = 0;
        while (expected >> name)
        {
            std::size_t samples;
            expected >> samples;
            const std::string bytes = read_file("data/" + name + ".nnmodel");
            std::istringstream in(bytes);
            const auto network = nn::NeuralNetwork::load(in);
            std::vector<nn::TrainingSample> batch;
            for (std::size_t s = 0; s < samples; ++s)
            {
                std::size_t n_in, n_out;
                expected >> n_in;
                std::vector<float> x(n_in);
                for (auto &v : x)
                    expected >> v;
                expected >> n_out;
                std::vector<float> y(n_out);
                for (auto &v : y)
                    expected >> v;
                const auto out = network.forward(x);
                CHECK(out.size() == n_out);
                for (std::size_t i = 0; i < n_out; ++i)
                    CHECK_NEAR(out[i], y[i], 2e-6 * (1 + std::abs(y[i])));
                batch.push_back({x, std::vector<float>(n_out, 0.25f)});
            }
            double loss;
            std::size_t count;
            expected >> loss >> count;
            const auto g = network.differentiate(batch);
            CHECK_NEAR(g.loss, loss, 1e-6 * (1 + std::abs(loss)));
            CHECK(g.parameters.size() == count);
            for (std::size_t i = 0; i < count; ++i)
            {
                double v;
                expected >> v;
                CHECK_NEAR(g.parameters[i], v, 2e-5 * (1 + std::abs(v)));
            }
            // A version-1 model must be written back unchanged.
            std::ostringstream again;
            network.save(again);
            CHECK(again.str() == bytes);
            ++models;
        }
        CHECK(models == 13);
    }

    void test_version_two_header()
    {
        nn::NeuralNetwork v1({3u, 2u}, nn::activation_id::tanh);
        std::ostringstream a;
        v1.save(a);
        CHECK(a.str()[7] == '\x01');
        nn::NeuralNetwork v2({3u, 2u}, nn::activation_id::mish);
        std::ostringstream b;
        v2.save(b);
        CHECK(b.str()[7] == '\x02');
        std::istringstream in(b.str());
        const auto restored = nn::NeuralNetwork::load(in);
        CHECK(restored.forward({1, 2, 3}) == v2.forward({1, 2, 3}));
        std::istringstream bad("NNMODEL\x03");
        CHECK_THROWS(std::runtime_error, nn::NeuralNetwork::load(bad));
    }
}

int main()
{
    return test::run({
        {"NNMODEL v1 golden files: outputs, gradients, bytes", test_golden_models},
        {"version 2 header for new IDs", test_version_two_header},
    });
}
