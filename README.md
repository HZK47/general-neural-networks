# nn.hpp

A header-only C++17 neural network library for the CPU. One file, no dependencies.

It covers small networks for games and evolution, conventional deep learning (MLPs, CNNs, RNNs, transformers, small language models) and experimental research (custom operations, trainable activation parameters, unusual aggregations). Every part runs on the same computational core: one set of CPU kernels, one activation catalog, one set of loss and optimizer rules.

```cpp
#include "nn.hpp"

nn::NeuralNetwork model({9, 16, 16, 9}, nn::activation_id::relu);
std::vector<float> scores = model.forward(board);
```

## Contents

- [Building](#building)
- [The four levels](#the-four-levels)
- [CUDA](#cuda)
- [Feature catalog](#feature-catalog)
- [Performance](#performance)
- [Tests](#tests)
- [Design](#design)
- [Compatibility](#compatibility)
- [Limitations](#limitations)

## Building

Copy `nn.hpp` into your project and include it. A C++17 compiler is the only requirement.

```sh
g++ -std=c++17 -O2 main.cpp -o demo          # GCC or Clang (add -pthread on Linux)
cl /std:c++17 /O2 /EHsc main.cpp             # MSVC
```

Don't use `-march=native` or `-ffast-math`. The library picks SIMD kernels at run time from the CPU's reported features, so one binary uses AVX-512 on a machine that has it and falls back to AVX2 or portable code elsewhere. It also keeps exact IEEE semantics, which its tests rely on.

`main.cpp` is a runnable tour of the API.

## The four levels

The API gets more detailed as you ask for more control. All four levels share the same kernels.

### Level 1: networks for games, evolution and quick experiments

```cpp
// Create and run
nn::NeuralNetwork net({2, 32, 1}, nn::activation_id::tanh, nn::activation_id::linear);
float y = net.forward({0.5f, -1.0f})[0];

// No heap allocation in hot loops: reuse a workspace
nn::Workspace ws;
std::vector<float> out(1);
net.forward(input, out, ws);

// Train
nn::TrainingOptions options;
options.optimizer = nn::optimizers::adam();
options.learning_rate = 0.01;
net.fit(samples, /*epochs*/ 300, /*batch size*/ 32, options);

// Evolve, without gradients
nn::evolution::Population<> population(net, nn::evolution::Options{});
population.evolve(fitness, /*generations*/ 100); // fitness(const NeuralNetwork&) -> double

// Save and load
net.save(file);
auto restored = nn::NeuralNetwork::load(file);
```

`NetworkConfig` gives full control over every neuron: weights, bias, activation, aggregation and special attributes. `get_network()` returns it, and `NeuralNetwork(config)` builds from it.

### Level 2: models from layers

```cpp
nn::layers::Sequential cnn;
cnn.emplace<nn::layers::Conv2d>(1, 8, 3, nn::ops::Conv2dOptions{1, 1});
cnn.emplace<nn::layers::Activation>(nn::activation_id::relu);
cnn.emplace<nn::layers::MaxPool2d>(2);
cnn.emplace<nn::layers::Flatten>();
cnn.emplace<nn::layers::Linear>(8 * 4 * 4, 10);

auto optimizer = nn::optimizers::adam(cnn.trainable_parameters(), 1e-3);
optimizer.zero_grad();
nn::Tensor loss = nn::ops::cross_entropy(cnn(images), labels);
loss.backward();
optimizer.step();
```

A language model:

```cpp
nn::models::LanguageModelOptions o;   // RoPE, RMSNorm and SwiGLU by default
o.vocabulary = 256; o.dim = 128; o.layers = 4;
o.block.attention.heads = 8;
o.block.attention.kv_heads = 2;       // grouped-query attention
nn::models::TransformerLM lm(o);
nn::Tensor loss = lm.loss(token_ids, batch);   // next-token cross-entropy
auto text = nn::models::generate(lm, prompt, 100, {0.8f, 40, 0.95f}, rng); // KV-cached sampling
nn::save_state(lm, file);
```

### Level 3: custom operations and research

Any computation becomes differentiable by attaching a backward function:

```cpp
nn::Tensor y = /* compute with raw loops or other ops */;
y = nn::autograd::record(y, "my_op", {x}, [x](const nn::Tensor &g) {
    return std::vector<nn::Tensor>{/* dL/dx */};
});
```

Activation parameters can be trained, for example a PReLU slope or a swish beta:

```cpp
nn::Tensor slope = nn::Tensor::from({0.25f}).requires_grad(true);
nn::Tensor h = nn::ops::activation(x, nn::activation_id::prelu, slope);
```

Nondifferentiable functions can use explicit surrogate gradients (`ops::step(x, t, Surrogate::fast_sigmoid)`). Activation checkpointing trades compute for memory (`autograd::checkpoint`).

### Level 4: systems control

```cpp
nn::Graph g;                                  // a static DAG of row operations
auto x = g.input(256);
auto h = g.activation(g.linear(x, w1, b1), nn::activation_id::gelu);
g.output(g.layer_norm(g.add(g.linear(h, w2), x)));
nn::runtime::ExecutionPlan plan = g.compile(); // fuses, reuses buffers, finds parallel steps
plan.run({in.data()}, batch, {out.data()}, ws); // no allocations after the first run

nn::runtime::set_max_threads(8);                          // cap library threads
nn::runtime::default_pool().set_spin_time(std::chrono::microseconds(0));
nn::backend::cpu::set_isa(nn::backend::cpu::Isa::avx2);   // restrict the kernels
nn::backend::cpu::gemm(m, n, k, A_view, B_view, C, ldc);  // strided GEMM, any transposes
nn::quantization::Network q(net);                         // int8 inference
```

## Feature catalog

### Activations (46, IDs 0-45, `nn::activation_id`)

| Group | Activations |
|---|---|
| Linear family | linear, relu, leaky_relu, prelu (trainable slope), rrelu (evaluation form), relu6, clipped_relu, threshold |
| Exponential family | elu, selu, celu, softplus, exponential |
| Gated | sigmoid (slope, midpoint), hard_sigmoid, log_sigmoid, swish/SiLU, hard_swish, mish, hard_mish, gelu (exact), gelu_tanh |
| Bounded | tanh, hard_tanh, tanh_shrink, softsign, softshrink, hardshrink |
| Layer (whole vector) | softmax, log_softmax, sparsemax, entmax15 |
| Radial and periodic | gaussian, rbf, sine, cosine, snake (trainable frequency) |
| Algebraic | symlog, power, absolute, square, signed_sqrt, polynomial (any coefficients), piecewise_linear (any knots) |
| Binary | step, sign (zero derivative; surrogates available in `ops::step`) |
| Custom | any callback, with an optional derivative callback |

Each activation has a vector forward kernel, a backward kernel, and an exact parameter gradient wherever it has parameters.

### Aggregations (`nn::NeuronSum`)

weighted, unweighted, skip, mean, weighted_mean, product, minimum, maximum, median, geometric_mean, harmonic_mean, power_mean, logsumexp (with temperature), lp_norm, and attention (softmax over the neuron's own weighted inputs). Each mode has defined behavior on empty inputs and an exact backward rule.

### Special attributes (45, `nn::attribute_id`)

These attach small operations to neurons or layers at three phases: before aggregation, after aggregation, and after activation.

| Scope | Operations |
|---|---|
| A neuron's inputs | ignore, keep, scale, offset, clip, permute, quantize, power, gate, normalize, Gaussian and uniform noise, dropout |
| A neuron's accumulator | offset, scale, clamp, abs, sign, power/root, threshold, sigmoid gate, saturation, noise, dropout, quantize, conditional scaling, any scalar activation |
| A layer's vector | scale, offset, clamp, center, L1 and L2 normalization, standardize, min-max, mask, dropout, noise, gate, permute, top-k sparsify, residual connection, quantize, any scalar activation |

Noise and dropout are active only while training, and use a reproducible seed.

### Normalization

- **Vector preprocessing** (network inputs and outputs, `nn::normalization_id`): min-max, z-score, centering, max-abs, L1, L2/unit-vector, Lp, robust (median/IQR), decimal, log scaling, softmax.
- **Layers**: batch norm (running statistics), layer norm, RMS norm, group norm, instance norm (group norm with one group per channel).
- **Weight reparameterization**: weight normalization and spectral normalization (power iteration).

### Losses

MSE, MAE, Huber, Smooth L1, binary cross-entropy (on probabilities or on logits), categorical cross-entropy (probabilities, logits with label smoothing, or integer targets with an ignore index), NLL, KL divergence, hinge, focal, cosine, contrastive and triplet. Custom losses can be callbacks (Level 1) or tensor expressions.

### Optimizers and training

- **Optimizers**: SGD (with momentum or Nesterov momentum), AdaGrad, RMSProp, AdaDelta, Adam, AMSGrad, AdamW and Lion, with parameter groups.
- **Schedules**: step, exponential, cosine, and warm-up plus cosine.
- **Regularization**: L1 and L2 penalties, decoupled weight decay, gradient clipping by norm and by value, dropout, label smoothing, and persistent constraints (clip, non-negative, mask, max-norm, unit-norm, top-k).
- **Gradients**: accumulate until `zero_grad()`.

### Initializers

uniform, normal, truncated normal, constant, zeros, Xavier/Glorot, He/Kaiming, LeCun, orthogonal and sparse.

### Layers and models

Linear, Conv2d, MaxPool2d, AvgPool2d, global average pooling, Flatten, Embedding, Dropout, the normalization layers above, Activation, Sequential, Residual, Lambda, and recurrent RNN, LSTM and GRU layers.

Transformer components: multi-head and grouped-query attention, rotary and learned position embeddings, causal masking, KV caching, gated (SwiGLU) and GELU feed-forward blocks, mixture-of-experts routing (top-k), pre-norm transformer blocks, `TransformerLM` with tied embeddings, greedy/temperature/top-k/top-p sampling, a byte tokenizer, and module state files (`NNSTATE`).

### Evolution

Gaussian and uniform mutation, uniform and arithmetic crossover, tournament and rank selection, elitism, reproducible seeds, and parallel fitness evaluation. It also evolves activations, and topology by growing or pruning hidden neurons. `Population<Genome>` works with networks or with raw parameter vectors (`VectorGenome`). Networks in a population share one compiled architecture, so mutation never copies a configuration.

## CUDA

Copy `nn.hpp`, `nn_cuda.hpp` and `nn_cuda_kernels.hpp` into your project. Include `nn_cuda.hpp` and use the same C++17 build command. CUDA headers, nvcc and CUDA libraries at link time are unnecessary. On Linux with glibc older than 2.34, link `-ldl`. Windows x86-64 was tested with an RTX 4070 SUPER (compute capability 8.9) and driver 617.42. The backend requires driver R570 or newer, an x86-64 host and a GPU with compute capability 7.5 or higher. The Linux paths compile with GCC 15.2. GPU execution was verified on Windows.

```cpp
#include "nn_cuda.hpp"

if (nn::cuda::available()) {
    nn::NeuralNetwork net({64, 256, 256, 10}, nn::activation_id::relu);
    nn::cuda::Network gpu(net);
    gpu.forward_batch(inputs, batch_size, outputs);
}
```

- **Level 1** uses `cuda::Network` for inference and training and `cuda::NetworkBatch` for population inference. Host-span methods transfer inputs and results. The device-pointer methods enqueue work on the supplied stream. Small supported networks use a single fused forward launch.
- **Level 2** uses `model.to(nn::cuda::device())`, `tensor.to(device)` and the regular layer and optimizer APIs. Operands must already be on the same device. Class labels and embedding indices may stay in host vectors.
- **Level 3** uses `cuda::Module::from_ptx` and `cuda::launch` with `Tensor::device_ptr()`. `cuda::compile` compiles CUDA source when NVRTC is installed. Record custom gradients with `nn::autograd::record`.
- **Level 4** exposes devices, streams, events, memory limits, raw kernels, CUDA Graphs, and compiled execution plans. Use `backend::cuda::set_gemm` to choose builtin or cuBLAS GEMM and `set_tf32(true)` to enable reduced precision where supported. Raw and tensor GEMM select cuBLAS for eligible layouts when it is available. Level-1 layered forward uses fixed-order builtin GEMM in automatic FP32 mode to keep forward values within the CPU tolerance near zero. Explicit cuBLAS and opt-in TF32 are available for eligible matrices.

Use `cuda::available()` before selecting a device and `cuda::unavailable_reason()` for the diagnostic. Set `NN_CUDA_DISABLE=1` or call `cuda::set_enabled(false)` to disable CUDA. The runnable tour is `main_cuda.cpp`.

### Host synchronization

- Tensor reads through `item()`, `to_vector()`, `to(Device::cpu())`, `ops::argmax` and `save_state` synchronize. `data()`, `at()` and `for_each_element()` are CPU-only.
- Generation reads the last logits once per generated token. Mixture-of-experts routing reads the router output once per call. Embedding and language-model calls with device ID tensors read those IDs once.
- Level-1 host-span forward, training, gradient and download methods synchronize. `fit` synchronizes once per epoch. `last_loss`, `to_network`, population host forward and `Buffer::download` also wait for results.
- Explicit stream, event and device synchronization, `memory::empty_cache` and raw `backend::cuda::dot` synchronize. `cuda::debug::set_sync_after_launch(true)` also synchronizes at each launch. Devices without stream-ordered allocation support use driver allocation and release calls.
- Use events when ordered work crosses streams. Keep the owning storage alive until other streams finish using its raw pointer, and order the release after those uses.

GPU reductions and scatter-adds use fixed accumulation orders. Dropout uses Philox and a key drawn from the supplied random engine. Results are reproducible for the same GPU, driver and settings. CPU and GPU floating-point results can differ by rounding. The required TransformerBlock tests compare gradients from the same MSE objective under automatic and builtin GEMM. The optional `NN_CUDA_STRESS_GRADIENTS=1` test uses a larger arbitrary output gradient. Near cancellation, one GCC/cuBLAS difference was 2.08e-6 against a 1.91e-6 bound, and one MSVC/builtin difference was 1.98e-6 against a 1.79e-6 bound.

### CUDA performance

The measurements below are medians from `tests/bench_cuda.cpp`. The RTX 4070 SUPER was already at 100% utilization before the CUDA benchmark started. GPU timings reflect contention on the active Windows desktop.

| Workload | CPU | GPU | Result |
|---|---:|---:|---|
| B1 FP32 GEMM, 1024 / 4096 | — | 5.64 / 6.98 TFLOP/s builtin | 71.4% / 61.5% of cuBLAS, target met |
| B2 Level-1 forward, batch 4096, resident | 0.587 ms | 0.330 ms | 1.78×, target 4× |
| B3 Fused Level-1 forward, batch 65536, resident | 0.260 ms | 0.214 ms | 1.21×, target 5× |
| B4 4096 networks × 64 forwards, resident | — | 1.127 ms | Target 0.3 ms |
| B4 4096 networks × 64 forwards, including upload and scoring | 1.525 ms | 3.386 ms | 0.45×, target 2× |
| B5 Level-1 training, batch 1024 | 1.489 ms | 1.037 ms | Crossover at 1024, target met |
| B6 Transformer LM 128-token forward | 11.803 ms | 8.072 ms | 1.46×, target 3× |
| B6 Transformer LM training step | 47.320 ms | 38.770 ms | 1.22×, target 3× |

The CPU regression check (B7) exceeded its 3% budget on 10 of 37 rows against the committed baseline. Transformer LM training took 45.717 ms against 38.747 ms in that baseline. Two runs of the identical baseline binary differed by more than 3% on eight rows before implementation, and a final paired run also exceeded 3% on unchanged CPU GEMM rows. Workspace forward, compiled-plan execution and CPU inference retained zero allocations per operation in the measured hot paths.

In an earlier run under heavier GPU load, Nsight Systems recorded 2.06 ms of CPU launch calls for the B6 forward path and 7.13 ms for training. The synchronization waits were 597 ms and 2330 ms. The trace showed long gaps in GPU execution while the desktop GPU was saturated.

| Level-1 workload with host spans | Measured GPU crossover |
|---|---|
| Forward, `{64,256,256,10}` | None through batch 4096 |
| Forward, `{9,16,16,9}` | None through batch 4096 |
| Training, `{64,128,128,10}` | Batch 1024 |

At batch one (B8), observed host-to-host forward took 3.063 µs CPU and 568.380 µs GPU for the wide network, and 0.137 µs CPU and 539.000 µs GPU for the small network under load. The raw results, including graph replay and the profiler summary, are in `tests/data/bench_cuda.txt`.

### CUDA limitations

For trainable activation parameters stored in device tensors, the caller supplies values that satisfy the activation's numeric domain. Parameter counts are checked on the host. Keep a Level-1 Network or NetworkBatch alive while replaying a captured forward graph, and order custom streams before reusing its storage.

GPU execution uses FP32. FP16, BF16, int8, sparse kernels, multi-GPU collectives and peer copies are outside this backend. Device indices are supported and cross-device tensor operations require explicit placement. CUDA Graphs cover Level-1 forward and compiled plans. Level-1 GPU engines require supported dense layers and built-in activations, aggregations, optimizers and losses. Level-1 custom neuron/layer attributes, custom aggregations and activations, training constraints and callback losses are outside the CUDA path. GPU execution on Linux and macOS is outside the verification matrix.

## Performance

Measured on an AMD Ryzen 9 9950X (16 cores, 32 threads, AVX-512) under Windows 11 with GCC 15.2 (MSYS2 UCRT64), `-std=c++17 -O2 -static`. Each figure is the median of 5 runs. The raw output is in `tests/data/`, and `tests/run_tests.sh --bench` reproduces it. The "Original" column was recorded with the original library's header (`tests/data/bench_baseline.txt`) before that header was removed from the repository, so it can no longer be re-run.

### Level-1 engine against the original library (`tests/bench_legacy.cpp`)

| Workload | Original | nn.hpp | Speed-up |
|---|---|---|---|
| Game net {9,16,16,9}, one forward | 435.5 ns, 3 allocations | 82.4 ns, 0 allocations | 5.3× |
| {256,512,512,10}, one forward | 123.7 µs | 12.1 µs | 10.3× |
| {1024,2048,1024}, one forward | 1489 µs | 134 µs | 11.1× |
| 4096 networks × 64 forwards, single thread | 119.2 ms | 21.6 ms | 5.5× |
| Same workload through `Population::evaluate` on 32 threads | — | 1.42 ms | 84× |
| `train_batch` {64,128,128,10}, batch 32 | 942.7 µs, 204 allocations | 149.2 µs, 2 allocations | 6.3× |

### Kernels and threads (`tests/bench_models.cpp`)

| GEMM, square n | scalar | AVX2 | AVX-512 |
|---|---|---|---|
| n=256, 1 thread | 23 GFLOP/s | 134 GFLOP/s | 236 GFLOP/s |
| n=1024, 1 thread | 24 GFLOP/s | 151 GFLOP/s | 282 GFLOP/s |
| n=256, 32 threads | 108 GFLOP/s | 406 GFLOP/s | 522 GFLOP/s |
| n=1024, 32 threads | 382 GFLOP/s | 1162 GFLOP/s | 1475 GFLOP/s |

| Other measurements | Result |
|---|---|
| Thread-pool round trip (empty loop, 32 threads) | 10 µs, down from 98 µs before spin-then-sleep workers |
| Vectorized activations (AVX-512, ns per element, before → after) | sigmoid 3.74 → 0.51, tanh 6.68 → 0.93, GELU 10.98 → 1.24, SiLU 4.96 → 0.73 |
| Batch inference, 4096 rows × {64,256,256,10} | 4.10 ms on 1 thread, 0.47 ms on 32 threads |
| int8 against float32, {1024,2048,1024}, single vector | 57 µs against 135 µs (2.4×); weights about 4× smaller |
| Compiled plan against the tensor path (batch 32) | 132 µs with 0 allocations, against 144 µs with 91 allocations |
| Transformer LM (dim 256, 4 layers, 128 tokens) | forward 9.5 ms; training step 37 ms |
| Generating 64 tokens | 35.8 ms with the KV cache, 285 ms recomputing (8.0×) |

Small workloads stay on one thread. GEMM uses about one thread per 4 MFLOP, and batch inference splits rows only when each thread gets enough work.

## Tests

```sh
tests/run_tests.sh            # build and run every test and the demo
tests/run_tests.sh --bench    # also run the benchmarks
# or: cmake -S tests -B tests/build && cmake --build tests/build && ctest --test-dir tests/build
```

| Program | What it checks |
|---|---|
| `test_legacy` | The original library's 16 tests, unchanged except for the include path |
| `test_compat` | 13 `NNMODEL` v1 files written by the original library (kept in `tests/data/`): outputs, gradients, and byte-identical re-saving |
| `test_kernels` | dot, axpy, GEMV, GEMM (odd shapes, transposes, accumulation), int8 dot and exp against references on every instruction set; thread-pool coverage, nesting, exceptions and concurrent callers |
| `test_tensor` | Views and ownership; finite-difference gradient checks of every operation, every activation (inputs and parameters), every normalization, conv/pool, attention, RoPE and every loss; autograd accumulation, no-grad mode, custom operations, checkpointing and buffer reuse |
| `test_network` | Finite-difference gradients of every new activation, attribute, aggregation and normalization inside networks; fast and general paths agreeing; batched against per-sample results; concurrent inference; optimizers, regularization, constraints; reproducible dropout; initializers |
| `test_models` | MLP, CNN, RNN/LSTM/GRU gradients; transformer gradients (standard, grouped-query, mixture-of-experts); KV-cache logits equal to full recomputation; training and generation; state files; shared and tied parameters; graph against plan (including recurrent state); evolution reproducibility; int8 accuracy |
| `test_multi_tu` | The header included in two linked translation units |

All 51 test cases pass with GCC 15.2 (`-Wall -Wextra -Wpedantic -Wshadow`) and MSVC 19.50 (`/W4 /permissive-`), with no warnings from either.

Run `tests/run_tests.sh --cuda` to build and require the CUDA tests. Use `--only test_cuda_tensor` to select a program, `--bench-cuda --only bench_cuda` to refresh the CUDA benchmark data, or `-DNN_CUDA_REQUIRED=ON` for a GPU-required CTest build. The PTX freshness check runs without a GPU.

| CUDA test | Coverage |
|---|---|
| `test_cuda_embed` | PTX assembly, source hash and line-ending normalization |
| `test_cuda_runtime`, `test_cuda_exit`, `test_cuda_multi_tu` | Driver loading, streams, memory, exit safety and multiple translation units |
| `test_cuda_kernels`, `test_cuda_network` | Raw kernels, Level-1 inference, training and population batching |
| `test_cuda_tensor`, `test_cuda_models` | Tensor operations, gradients, models, and synchronization budgets |
| `test_cuda_control` | CUDA Graphs, compiled plans and custom kernels |

## Design

- **One computational core.** The activation catalog (vector forward, backward and parameter-gradient kernels) is used by Level-1 networks, tensor operations, graph plans and the original free functions. Loss and optimizer rules are span kernels shared by flat parameter vectors and tensors. Matrix work always goes through `backend::cpu::gemm`/`gemv`.
- **Two execution paths for Level 1.** Conventional dense layers (weighted sums, one activation, no attributes) run as one matrix product per layer over the batch. Layers with attributes or custom aggregations take a general per-neuron path. Both use the same kernels, and `test_network` checks that they agree.
- **Separation of definition, parameters and execution.** `NetworkConfig` defines a network. Construction validates it once and compiles it into an immutable, shared plan, with defaults resolved, attributes converted and memory offsets computed. Each network then owns only its flat parameter vector, in the original traversal order.
- **Memory.** Workspaces keep their buffers between calls. Tensors draw their buffers from a per-thread cache. GEMM packing buffers are per thread.
- **Threads.** One persistent pool. Nested parallel loops run serially, and concurrent callers fall back to serial execution, which prevents oversubscription and deadlock.
- **Numerics.** Accumulations that need it (reductions, normalization statistics, loss sums) use double precision. The vectorized `exp` stays within 8.2×10⁻⁸ relative error, and exact GELU uses an `erf` approximation within 4.7×10⁻⁷ absolute error. No fast-math is used.

## Compatibility

- Original activation and attribute IDs, `NeuronSum` values and public functions are unchanged; new IDs are appended.
- `NNMODEL` version-1 files load, and save back byte-identical. Networks that use new IDs save as version 2 (the same layout with a new version byte), so older readers reject them cleanly instead of misreading them.
- Parameter traversal order (layer, neuron, weights, bias) is unchanged.

## Limitations

- **Tested platforms.** All tests pass with GCC 15.2 (MinGW-w64 UCRT64, `-Wall -Wextra -Wpedantic -Wshadow`) and MSVC 19.50 (Visual Studio 18, `/W4 /permissive-`), both without warnings, on Windows 11 x86-64 with AVX-512 hardware. Clang, Linux and macOS have not been tested.
- **ARM.** No hand-written NEON kernels. On ARM the portable scalar kernels run, and the compiler may auto-vectorize them. ARM builds have not been tested.
- **Number formats.** Computation is float32, with double-precision accumulation where noted. Reduced precision is limited to int8 dynamic quantization for dense inference (`quantization::Network`, `quantization::Matrix`). There is no float16 or bfloat16, and no float64 tensor type.
- **Allocations.** Zero-allocation inference is available through `NeuralNetwork::forward(span, span, Workspace&)`, `ExecutionPlan::run` and `quantization::Network`. The eager tensor path (modules, transformers) still allocates small metadata per new tensor: the handle, shape and strides. The KV cache is extended by concatenation, which copies the cache every step.
- **Graph and ExecutionPlan.** These support linear, activations, add, mul, scale, concat, slice, layer and RMS norm, and custom row functions. Plans are for inference; graphs train through `Graph::forward`, the tensor path.
- **Level-1 engine.** Activation and attribute parameters are not trained by gradient there; they can be evolved, or trained with `ops::activation(x, id, Tensor)`. Shape-changing layer transforms (pooling, reshaping) exist only as tensor operations.
- **Gradients.** Robust and decimal normalization treat their statistics as constants. Quantize, sign and step have zero gradient in the Level-1 engine; surrogate gradients are in `ops::step`. RReLU uses its evaluation form (the mean slope); random-slope training is not implemented. Entmax is provided for α = 1.5 only.
- **Missing components.** Batch norm and group norm are built from primitive operations, which is slower than fused kernels. Convolutions have no groups. There are no sparse matrix kernels (sparsity is modeled with masks and constraints over dense storage), no checkpoint importers for external formats, and the only tokenizer is byte-level. Topology evolution only grows or prunes hidden neurons.
- **MinGW.** MinGW-w64 runtimes (observed with GCC 15.2 / UCRT64) corrupt the heap when destructors of `thread_local` objects run at thread exit. On MinGW the library therefore keeps per-thread scratch buffers until the process ends.

## Project layout

- `nn_cuda.hpp` provides the opt-in CUDA API and `nn_cuda_kernels.hpp` embeds the PTX.
- `cuda/` contains the kernel sources and `tools/cuda_embed.cpp` regenerates the PTX header with NVRTC.
- `main_cuda.cpp` demonstrates the four CUDA API levels.

```text
nn.hpp        the library
main.cpp      runnable examples of the public API
README.md     this file
tests/        tests, benchmarks and golden model files
```
