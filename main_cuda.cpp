#include "nn_cuda.hpp"

#include <iostream>

int main()
{
    namespace gpu = nn::cuda;
    namespace raw = nn::backend::cuda;
    nn::NeuralNetwork net({2, 16, 1}, nn::activation_id::relu, nn::activation_id::linear);
    const std::vector<float> example{0.25f, 0.75f};

    if (!gpu::available())
    {
        std::cout << "SKIP CUDA demo - " << gpu::unavailable_reason() << '\n';
        std::cout << "CPU prediction " << net.forward(example).front() << '\n';
        return gpu::detail::env_flag("NN_CUDA_REQUIRED") ? 1 : 0;
    }

    const auto device = gpu::device();
    std::cout << "CUDA device " << gpu::properties(device).name << '\n';

    gpu::Network engine(net);
    std::cout << "Level 1 prediction " << engine.forward(example).front() << '\n';

    nn::layers::Linear model(2, 1);
    model.to(device);
    auto optimizer = nn::optimizers::adam(model.trainable_parameters(), 0.01);
    const auto input = nn::Tensor::from({1, 2}, example).to(device);
    const auto target = nn::Tensor::ones({1, 1}, device);
    auto loss = nn::ops::mse(model(input), target);
    loss.backward();
    optimizer.step();
    std::cout << "Level 2 training loss " << loss.item() << '\n';

    // This small PTX module also runs on systems with only the NVIDIA driver installed.
    const auto module = gpu::Module::from_ptx(R"ptx(
.version 7.0
.target sm_75
.address_size 64

.visible .entry twice(.param .u64 src, .param .u64 dst)
{
    .reg .u64 source, destination;
    .reg .f32 value;
    ld.param.u64 source, [src];
    ld.param.u64 destination, [dst];
    ld.global.f32 value, [source];
    add.f32 value, value, value;
    st.global.f32 [destination], value;
    ret;
}
)ptx", device);
    auto value = nn::Tensor::empty({}, device);
    gpu::launch(module.kernel("twice"), {1}, {1}, 0, gpu::Stream::current(device), input.device_ptr(), value.device_ptr());
    std::cout << "Level 3 custom kernel " << value.item() << '\n';

    gpu::Stream stream(device);
    gpu::StreamGuard use_stream(stream);
    raw::set_gemm(raw::Gemm::automatic);
    raw::set_tf32(false);
    auto graph = engine.capture_forward(1);
    gpu::Buffer input_buffer(2, stream);
    input_buffer.upload(example, stream);
    const auto flat = raw::layout_of({2}, {1});
    raw::copy_strided(flat, graph.input, flat, input_buffer.data(), stream);
    graph.graph.replay(stream);
    stream.synchronize();
    std::cout << "Level 4 CUDA Graph replayed for batch " << graph.batch << '\n';
}
