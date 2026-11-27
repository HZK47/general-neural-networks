#pragma once

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <istream>
#include <limits>
#include <numeric>
#include <ostream>
#include <random>
#include <stdexcept>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace nn
{
    // Activation functions

    // Neuron activations transform one neuron's sum into one output value.
    // Layer activations receive all of a layer's outputs and return a vector of the same size.
    // Both signatures accept an optional list of activation parameters.
    using ActivationFunction = float (*)(float, std::vector<float>);
    using ExternalActivationFunction = std::function<float(float, std::vector<float>)>;
    using LayerActivationFunction = std::vector<float> (*)(std::vector<float>, std::vector<float>);
    using ExternalLayerActivationFunction = std::function<std::vector<float>(std::vector<float>, std::vector<float>)>;
    using NativeActivation = std::variant<ActivationFunction, LayerActivationFunction>;
    using ExternalActivation = std::variant<ExternalActivationFunction, ExternalLayerActivationFunction>;
    using ScalarActivationBackward = std::function<double(float input, float output, double upstream, const std::vector<float> &parameters)>;
    using LayerActivationBackward = std::function<void(const std::vector<float> &input, const std::vector<float> &output, std::vector<double> &upstream, const std::vector<float> &parameters)>;
    using ActivationBackward = std::variant<ScalarActivationBackward, LayerActivationBackward>;

    struct RegisteredActivation
    {
        ExternalActivation forward;
        std::optional<ActivationBackward> backward;
    };

    using ActivationRegistry = std::unordered_map<std::string, RegisteredActivation>;

    namespace activation_id
    {
        inline constexpr unsigned int linear = 0;
        inline constexpr unsigned int relu = 1;
        inline constexpr unsigned int sigmoid = 2;
        inline constexpr unsigned int softmax = 3;
        inline constexpr unsigned int leaky_relu = 4;
        inline constexpr unsigned int tanh = 5;
        inline constexpr unsigned int elu = 6;
        inline constexpr unsigned int gelu = 7;
        inline constexpr unsigned int swish = 8;
        inline constexpr unsigned int softplus = 9;
        inline constexpr unsigned int log_softmax = 10;
    }

    inline float linear(float x, std::vector<float> = {}) { return x; }
    inline float ReLu(float x, std::vector<float> = {}) { return std::max(0.0f, x); }
    namespace detail
    {
        inline double sigmoid_probability(double scaled)
        {
            const double exponential = std::exp(-std::abs(scaled));
            return (scaled < 0.0 ? exponential : 1.0) / (1.0 + exponential);
        }

        inline float sigmoid_value(float x, float slope, float midpoint)
        {
            return static_cast<float>(sigmoid_probability(slope * (static_cast<double>(x) - midpoint)));
        }

        inline float activation_parameter_value(unsigned int id, const std::vector<float> &args)
        {
            return args.empty() ? (id == activation_id::leaky_relu ? 0.01f : 1.0f) : args.front();
        }

        inline float activation_parameter(unsigned int id, const std::vector<float> &args)
        {
            if (args.size() > 1)
                throw std::invalid_argument("Activation accepts at most one scalar parameter");
            const float value = activation_parameter_value(id, args);
            if (!std::isfinite(value) || (id == activation_id::leaky_relu && (value < 0.0f || value > 1.0f)) ||
                ((id == activation_id::elu || id == activation_id::softplus) && value <= 0.0f))
                throw std::invalid_argument("Activation parameter is outside its supported range");
            return value;
        }

        inline float leaky_relu_value(float x, float slope) { return x < 0.0f ? slope * x : x; }
        inline float elu_value(float x, float alpha) { return x < 0.0f ? alpha * std::expm1(x) : x; }
        inline float swish_value(float x, float beta)
        {
            return static_cast<float>(x * sigmoid_probability(static_cast<double>(x) * beta));
        }

        inline bool has_scalar_parameter(unsigned int id)
        {
            return id == activation_id::leaky_relu || id == activation_id::elu ||
                   id == activation_id::swish || id == activation_id::softplus;
        }

        inline float checked_float_result(double value)
        {
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                throw std::overflow_error("Result exceeds the finite float range");
            return static_cast<float>(value);
        }

        inline float softplus_value(float x, float beta)
        {
            const double scaled = static_cast<double>(x) * beta;
            return checked_float_result(std::max(static_cast<double>(x), 0.0) +
                                        std::log1p(std::exp(-std::abs(scaled))) / beta);
        }

        inline float max_finite(const std::vector<float> &values)
        {
            float maximum = values.front();
            for (float value : values)
            {
                if (!std::isfinite(value))
                    throw std::invalid_argument("Layer activation requires finite inputs");
                maximum = std::max(maximum, value);
            }
            return maximum;
        }
    }

    inline float sigmoid(float x, std::vector<float> args = {1.0f, 0.0f})
    {
        if (args.size() != 2)
            throw std::invalid_argument("Sigmoid requires a slope and a midpoint");
        return detail::sigmoid_value(x, args[0], args[1]);
    }

    inline float leaky_relu(float x, std::vector<float> args = {})
    {
        return detail::leaky_relu_value(x, detail::activation_parameter(activation_id::leaky_relu, args));
    }

    inline float tanh_activation(float x, std::vector<float> = {}) { return std::tanh(x); }

    inline float elu(float x, std::vector<float> args = {})
    {
        return detail::elu_value(x, detail::activation_parameter(activation_id::elu, args));
    }

    inline float gelu(float x, std::vector<float> = {})
    {
        return static_cast<float>(0.5 * x * std::erfc(-static_cast<double>(x) / std::sqrt(2.0)));
    }

    inline float swish(float x, std::vector<float> args = {})
    {
        return detail::swish_value(x, detail::activation_parameter(activation_id::swish, args));
    }

    inline float softplus(float x, std::vector<float> args = {})
    {
        return detail::softplus_value(x, detail::activation_parameter(activation_id::softplus, args));
    }

    inline std::vector<float> softmax(std::vector<float> values, std::vector<float> = {})
    {
        if (values.empty())
            return values;

        // Subtract the largest value before exponentiating to avoid overflow.
        const double maximum = detail::max_finite(values);
        double total = 0.0;
        for (float &value : values)
        {
            value = static_cast<float>(std::exp(static_cast<double>(value) - maximum));
            total += value;
        }
        for (float &value : values)
            value = static_cast<float>(value / total);
        return values;
    }

    inline std::vector<float> log_softmax(std::vector<float> values, std::vector<float> = {})
    {
        if (values.empty())
            return values;
        const double maximum = detail::max_finite(values);
        double total = 0.0;
        for (float value : values)
            total += std::exp(value - maximum);
        const double log_total = std::log(total);
        for (auto &value : values)
            value = detail::checked_float_result((value - maximum) - log_total);
        return values;
    }

    // IDs are stored in model files. Append new entries without reordering existing ones.
    inline constexpr std::array<NativeActivation, 11> activate{
        linear,
        ReLu,
        sigmoid,
        softmax,
        leaky_relu,
        tanh_activation,
        elu,
        gelu,
        swish,
        softplus,
        log_softmax,
    };

    // Special attributes

    // Neuron attributes can modify the scalar accumulator or a private copy of its inputs.
    // Layer attributes operate on the full input or output vector.

    using SpecialAttributeParameters = std::vector<std::variant<int, double, float, std::string, char, bool>>;
    using SpecialNeuronAttributeFunction = std::vector<float> (*)(float *, std::vector<float>, const std::vector<float> &, const SpecialAttributeParameters &);
    using SpecialLayerAttributeFunction = void (*)(std::vector<float> *, const SpecialAttributeParameters &);
    using SpecialAttributeFunction = std::variant<SpecialNeuronAttributeFunction, SpecialLayerAttributeFunction>;

    namespace attribute_id
    {
        inline constexpr unsigned int ignore_inputs = 0;
        inline constexpr unsigned int offset_neuron = 1;
        inline constexpr unsigned int scale_layer = 2;
        inline constexpr unsigned int scale_neuron = 3;
        inline constexpr unsigned int clamp_neuron = 4;
        inline constexpr unsigned int scale_input = 5;
        inline constexpr unsigned int offset_layer = 6;
        inline constexpr unsigned int clamp_layer = 7;
        inline constexpr unsigned int center_layer = 8;
        inline constexpr unsigned int normalize_layer_l2 = 9;
    }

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
            const float lower = attribute_number(args[0]);
            const float upper = attribute_number(args[1]);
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

        inline float l2_epsilon(const SpecialAttributeParameters &args)
        {
            if (args.empty())
                return 1e-6f;
            if (args.size() != 1)
                throw std::invalid_argument("L2 normalization accepts at most one epsilon");
            const float value = attribute_number(args.front());
            if (value <= 0.0f)
                throw std::invalid_argument("L2 normalization requires positive epsilon");
            return value;
        }

        inline double l2_denominator(const std::vector<float> &values, double epsilon)
        {
            double squared_norm = epsilon * epsilon;
            for (double value : values)
                squared_norm += value * value;
            return std::sqrt(squared_norm);
        }

        inline bool transforms_neuron_inputs(unsigned int id)
        {
            return id == attribute_id::ignore_inputs || id == attribute_id::scale_input;
        }

        inline bool records_layer_inputs(unsigned int id)
        {
            return id == attribute_id::clamp_layer || id == attribute_id::normalize_layer_l2;
        }
    }

    inline std::vector<float> ignore_neuron_inputs(float *, std::vector<float> inputs, const std::vector<float> &, const SpecialAttributeParameters &parameters)
    {
        for (const auto &parameter : parameters)
            inputs[detail::input_index(parameter, inputs.size())] = 0.0f;
        return inputs;
    }

    inline float special_attribute_number(const SpecialAttributeParameters &parameters)
    {
        if (parameters.size() != 1)
            throw std::invalid_argument("Attribute requires one numeric parameter");
        return detail::attribute_number(parameters.front());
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
        if (values->empty())
            return;
        const double mean = std::accumulate(values->begin(), values->end(), 0.0) / static_cast<double>(values->size());
        for (auto &value : *values)
            value = detail::checked_float_result(value - mean);
    }

    inline void normalize_layer_values_l2(std::vector<float> *values, const SpecialAttributeParameters &parameters)
    {
        const double denominator = detail::l2_denominator(*values, detail::l2_epsilon(parameters));
        for (auto &value : *values)
            value = detail::checked_float_result(value / denominator);
    }

    inline constexpr std::array<SpecialAttributeFunction, 10> transform{
        ignore_neuron_inputs,
        offset_neuron_sum,
        scale_layer_inputs,
        scale_neuron_sum,
        clamp_neuron_sum,
        scale_neuron_input,
        offset_layer_values,
        clamp_layer_values,
        center_layer_values,
        normalize_layer_values_l2,
    };

    enum class AttributePhase
    {
        before_sum,
        after_sum,
        after_activation
    };
    enum class NeuronSum
    {
        inherit,
        weighted,
        unweighted,
        skip
    };

    // Normalization functions
    using NormalizationParam = std::variant<int, double, float, char, bool>;
    using NormalizationFunction = void (*)(std::vector<float> *, std::vector<NormalizationParam>);

    inline void no_norm(std::vector<float> *, std::vector<NormalizationParam>) { return; }
    inline void minmax(std::vector<float> *inputs, std::vector<NormalizationParam>)
    {
        if (inputs == nullptr || inputs->empty())
            return;

        const auto [min_it, max_it] = std::minmax_element(inputs->begin(), inputs->end());
        const float minimum = *min_it;
        const float maximum = *max_it;
        if (minimum == maximum)
        {
            std::fill(inputs->begin(), inputs->end(), 0.0f);
            return;
        }

        // A finite range can exceed the float limit only if it crosses zero.
        if (minimum < 0.0f && maximum > 0.0f)
        {
            const double range = static_cast<double>(maximum) - minimum;
            if (range > std::numeric_limits<float>::max())
            {
                for (float &value : *inputs)
                    value = static_cast<float>((static_cast<double>(value) - minimum) / range);
                return;
            }
        }

        const float range = maximum - minimum;
        for (float &value : *inputs)
            value = (value - minimum) / range;
    }

    inline constexpr std::array<NormalizationFunction, 2> normalize = {
        no_norm,
        minmax,
    };

    // Network structures
    struct ActivationConfig
    {
        // The neuron or layer that owns this config determines the required signature.
        // Native activations use the table index. External activations use the stored callback.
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
        NeuronSum sum = NeuronSum::inherit;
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
        // An empty slot leaves the collected neuron outputs as they are.
        std::optional<ActivationConfig> activation;
        std::vector<SpecialAttribute> special_attributes;
    };

    struct NetworkConfig
    {
        std::vector<LayerConfig> layers;

        unsigned int inputs_normalization = 1;
        std::vector<NormalizationParam> inputs_normalization_extra_parameters = {};

        unsigned int outputs_normalization = 1;
        std::vector<NormalizationParam> outputs_normalization_extra_parameters = {};

        unsigned int n_inputs = 0;
        unsigned int n_outputs = 0;
    };

    struct InitializationOptions
    {
        std::optional<std::uint32_t> seed;
        std::array<float, 2> weight_limits{-1.0f, 1.0f};
        float bias = 0.0f;
        // Receives the engine, fan-in, and fan-out. An empty callback uses weight_limits.
        std::function<float(std::mt19937 &, unsigned int, unsigned int)> weight_initializer;
    };

    struct TrainingSample
    {
        std::vector<float> inputs;
        std::vector<float> targets;
    };

    struct LossResult
    {
        double loss;
        std::vector<double> output_gradient;
    };

    using LossFunction = std::function<LossResult(const std::vector<float> &, const std::vector<float> &)>;
    using Optimizer = std::function<void(std::vector<float> &, const std::vector<double> &, double)>;

    inline LossResult mean_squared_error(const std::vector<float> &prediction, const std::vector<float> &target);
    inline void stochastic_gradient_descent(std::vector<float> &parameters, const std::vector<double> &gradient, double learning_rate);

    struct TrainingOptions
    {
        double learning_rate = 0.01;
        LossFunction loss = mean_squared_error;
        Optimizer optimizer = stochastic_gradient_descent;
    };

    struct BatchGradient
    {
        double loss = 0.0;
        std::vector<double> parameters;
    };

    // Network class
    class NeuralNetwork
    {
    private:
        NetworkConfig m_config;
        std::size_t m_max_width;

        struct LayerTape
        {
            std::vector<float> inputs;
            std::vector<float> neuron_sums;
            std::vector<float> neuron_outputs;
            std::vector<float> activation_inputs;
            std::vector<float> activation_outputs;
            std::vector<float> neuron_clamp_inputs;
            std::vector<std::vector<float>> layer_attribute_inputs;
        };

        struct ForwardTape
        {
            std::vector<LayerTape> layers;
            std::vector<float> before_output_normalization;
        };

        static NetworkConfig validate_config(NetworkConfig config);

        static NeuronSum effective_sum(const LayerConfig &layer, const Neuron &neuron)
        {
            for (const auto &attribute : neuron.special_attributes)
            {
                if (attribute.sum != NeuronSum::inherit)
                    return attribute.sum;
            }
            return layer.has_weights && neuron.has_weights ? NeuronSum::weighted : NeuronSum::unweighted;
        }

        template <typename Config, typename Visitor>
        static void visit_parameters(Config &config, Visitor visit)
        {
            for (std::size_t i = 1; i < config.layers.size(); ++i)
            {
                auto &layer = config.layers[i];
                for (auto &neuron : layer.neurons)
                {
                    if (effective_sum(layer, neuron) == NeuronSum::weighted)
                        for (auto &weight : neuron.weights)
                            visit(weight);
                    if (layer.has_bias && neuron.has_bias)
                        visit(neuron.bias);
                }
            }
        }

        std::vector<float> evaluate(std::vector<float> inputs, ForwardTape *tape) const;
        void backpropagate(const ForwardTape &tape, const std::vector<float> &prediction,
                           std::vector<double> gradient, std::vector<double> &parameters) const;

        static ActivationConfig native_activation(unsigned int index)
        {
            ActivationConfig config;
            config.index = index;
            return config;
        }

        static NetworkConfig make_network(const std::vector<unsigned int> &widths,
                                          std::vector<ActivationConfig> activations,
                                          const InitializationOptions &options = {})
        {
            if (widths.size() < 2 || std::find(widths.begin(), widths.end(), 0u) != widths.end())
                throw std::invalid_argument("Network widths must include positive input and output sizes");
            if (activations.size() != 1 && activations.size() != widths.size() - 1)
                throw std::invalid_argument("Supply one shared activation or one per non-input layer");
            if (!std::isfinite(options.bias) ||
                (!options.weight_initializer &&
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
            // Sample in double precision so extreme finite float bounds have a finite range.
            std::uniform_real_distribution<double> random_weight;
            if (!options.weight_initializer)
                random_weight.param(decltype(random_weight)::param_type{options.weight_limits[0], options.weight_limits[1]});
            for (std::size_t i = 1; i < widths.size(); ++i)
            {
                auto activation = activations[activations.size() == 1 ? 0 : i - 1];
                bool layer_activation;
                if (activation.is_native)
                {
                    if (activation.index >= activate.size())
                        throw std::invalid_argument("Unknown native activation index");
                    const auto &function = activate[activation.index];
                    layer_activation = std::holds_alternative<LayerActivationFunction>(function);
                    if (activation.index == activation_id::sigmoid && activation.extra_parameters.empty())
                        activation.extra_parameters = {1.0f, 0.0f};
                }
                else
                {
                    layer_activation = std::holds_alternative<ExternalLayerActivationFunction>(activation.external_function);
                    if (!std::visit([](const auto &callback)
                                    { return static_cast<bool>(callback); }, activation.external_function))
                        throw std::invalid_argument("An external activation callback is required");
                }

                auto &layer = config.layers[i];
                layer.neuron_count = widths[i];
                layer.neurons.resize(widths[i]);
                if (layer_activation)
                    layer.activation = activation;
                for (auto &neuron : layer.neurons)
                {
                    if (!layer_activation)
                        neuron.activation = activation;
                    neuron.bias = options.bias;
                    neuron.weights.resize(widths[i - 1]);
                    for (auto &weight : neuron.weights)
                        weight = options.weight_initializer ? options.weight_initializer(engine, widths[i - 1], widths[i])
                                                            : static_cast<float>(random_weight(engine));
                }
            }
            return config;
        }

        static std::vector<unsigned int> repeated_widths(unsigned int inputs, unsigned int hidden_layers,
                                                         unsigned int hidden_width, unsigned int outputs)
        {
            std::vector<unsigned int> widths;
            widths.push_back(inputs);
            widths.insert(widths.end(), hidden_layers, hidden_width);
            widths.push_back(outputs);
            return widths;
        }

        static unsigned int unsigned_argument(const std::any &arg)
        {
            if (const auto *value = std::any_cast<unsigned int>(&arg))
                return *value;
            if (const auto *value = std::any_cast<int>(&arg); value && *value >= 0)
                return static_cast<unsigned int>(*value);
            throw std::invalid_argument("Expected a nonnegative integer construction argument");
        }

        static NetworkConfig make_network(std::vector<std::any> args, unsigned int method)
        {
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
                        return make_network(std::any_cast<const std::vector<unsigned int> &>(args[0]),
                                            {native_activation(unsigned_argument(args[1]))});
                    break;
                case 2:
                    if (args.size() == 2)
                        return make_network(std::any_cast<const std::vector<unsigned int> &>(args[0]),
                                            std::any_cast<std::vector<ActivationConfig>>(std::move(args[1])));
                    break;
                case 3:
                    if (args.size() == 5)
                        return make_network(repeated_widths(unsigned_argument(args[0]), unsigned_argument(args[1]),
                                                            unsigned_argument(args[2]), unsigned_argument(args[3])),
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

        template <typename Value>
        static Value apply_activation(const ActivationConfig &config, Value value)
        {
            if (config.is_native)
            {
                if constexpr (std::is_same_v<Value, float>)
                {
                    switch (config.index)
                    {
                    case activation_id::sigmoid:
                        return detail::sigmoid_value(value, config.extra_parameters[0], config.extra_parameters[1]);
                    case activation_id::leaky_relu:
                        return detail::leaky_relu_value(value, detail::activation_parameter_value(config.index, config.extra_parameters));
                    case activation_id::elu:
                        return detail::elu_value(value, detail::activation_parameter_value(config.index, config.extra_parameters));
                    case activation_id::swish:
                        return detail::swish_value(value, detail::activation_parameter_value(config.index, config.extra_parameters));
                    case activation_id::softplus:
                        return detail::softplus_value(value, detail::activation_parameter_value(config.index, config.extra_parameters));
                    }
                }
                using Function = Value (*)(Value, std::vector<float>);
                return std::get<Function>(activate[config.index])(std::move(value), {});
            }

            using Callback = std::function<Value(Value, std::vector<float>)>;
            return std::get<Callback>(config.external_function)(std::move(value), config.extra_parameters);
        }

    public:
        // Method 0 validates the supplied topology and fills in unspecified counts.
        explicit NeuralNetwork(NetworkConfig config);

        // Generated networks use widths in input-to-output order, random weights,
        // zero biases, and no input or output normalization.
        // Method 1 uses a shared native activation index on all non-input layers.
        NeuralNetwork(const std::vector<unsigned int> &widths, unsigned int activation_index)
            : NeuralNetwork(make_network(widths, {native_activation(activation_index)})) {}

        NeuralNetwork(std::initializer_list<unsigned int> widths, unsigned int activation_index)
            : NeuralNetwork(std::vector<unsigned int>(widths), activation_index) {}

        // Method 2 takes one shared config or one per non-input layer in order.
        NeuralNetwork(const std::vector<unsigned int> &widths, std::vector<ActivationConfig> activations)
            : NeuralNetwork(make_network(widths, std::move(activations))) {}

        NeuralNetwork(const std::vector<unsigned int> &widths, unsigned int activation_index,
                      const InitializationOptions &options)
            : NeuralNetwork(make_network(widths, {native_activation(activation_index)}, options)) {}

        NeuralNetwork(const std::vector<unsigned int> &widths, std::vector<ActivationConfig> activations,
                      const InitializationOptions &options)
            : NeuralNetwork(make_network(widths, std::move(activations), options)) {}

        // Method 3 repeats one hidden width. A count of zero gives input and output only.
        NeuralNetwork(unsigned int inputs, unsigned int hidden_layers, unsigned int hidden_width,
                      unsigned int outputs, unsigned int activation_index)
            : NeuralNetwork(repeated_widths(inputs, hidden_layers, hidden_width, outputs), activation_index) {}

        // Pass an explicit vector<any> to select a numbered construction method.
        NeuralNetwork(std::vector<std::any> args, unsigned int construction_method = 0)
            : NeuralNetwork(make_network(std::move(args), construction_method)) {}

        NetworkConfig get_network() const { return m_config; }

        std::vector<float> forward(std::vector<float> inputs) const { return evaluate(std::move(inputs), nullptr); }
        std::vector<float> foward(std::vector<float> inputs) { return forward(std::move(inputs)); }

        // Gradients are averaged across samples. The order is layer, neuron, active weights, then active bias.
        BatchGradient differentiate(const std::vector<TrainingSample> &batch, const LossFunction &loss = mean_squared_error) const;
        double train_batch(const std::vector<TrainingSample> &batch, const TrainingOptions &options = {});

        void save(std::ostream &output) const;
        static NeuralNetwork load(std::istream &input, const ActivationRegistry &activations = {});
    };

    namespace detail
    {
        template <typename Value, typename Backward>
        void validate_activation(const ActivationConfig &activation)
        {
            for (float value : activation.extra_parameters)
                if (!std::isfinite(value))
                    throw std::invalid_argument("Activation parameters must be finite");

            if (activation.is_native)
            {
                using Function = Value (*)(Value, std::vector<float>);
                if (activation.index >= activate.size() || !std::holds_alternative<Function>(activate[activation.index]))
                    throw std::invalid_argument("Activation index does not match the neuron or layer slot");
                if (activation.index == activation_id::sigmoid && activation.extra_parameters.size() != 2)
                    throw std::invalid_argument("Sigmoid requires a slope and a midpoint");
                if (has_scalar_parameter(activation.index))
                    activation_parameter(activation.index, activation.extra_parameters);
                else if (activation.index >= activation_id::leaky_relu && !activation.extra_parameters.empty())
                    throw std::invalid_argument("This activation takes no parameters");
                return;
            }

            using Callback = std::function<Value(Value, std::vector<float>)>;
            const auto *forward = std::get_if<Callback>(&activation.external_function);
            if (forward == nullptr || !*forward)
                throw std::invalid_argument("A matching external activation callback is required");
            if (activation.external_backward)
            {
                const auto *backward = std::get_if<Backward>(&*activation.external_backward);
                if (backward == nullptr || !*backward)
                    throw std::invalid_argument("External activation derivative must match its forward callback");
            }
        }

        inline void validate_attribute(const SpecialAttribute &attribute, bool is_layer, std::size_t input_width)
        {
            if (attribute.phase != AttributePhase::before_sum && attribute.phase != AttributePhase::after_sum &&
                attribute.phase != AttributePhase::after_activation)
                throw std::invalid_argument("Unknown attribute phase");
            if (attribute.sum != NeuronSum::inherit && attribute.sum != NeuronSum::weighted &&
                attribute.sum != NeuronSum::unweighted && attribute.sum != NeuronSum::skip)
                throw std::invalid_argument("Unknown neuron sum mode");
            if (!attribute.is_native || attribute.id >= transform.size())
                throw std::invalid_argument("Unknown built-in attribute");
            if (std::holds_alternative<SpecialLayerAttributeFunction>(transform[attribute.id]) != is_layer)
                throw std::invalid_argument("Attribute ID does not match the neuron or layer slot");
            if (is_layer && (attribute.phase == AttributePhase::after_sum || attribute.sum != NeuronSum::inherit))
                throw std::invalid_argument("Layer attributes run before the sum or after activation");
            if (attribute.phase != AttributePhase::before_sum &&
                (attribute.sum != NeuronSum::inherit || transforms_neuron_inputs(attribute.id)))
                throw std::invalid_argument("Input masking and sum overrides must run before the sum");

            switch (attribute.id)
            {
            case attribute_id::ignore_inputs:
                for (const auto &parameter : attribute.parameters)
                    input_index(parameter, input_width);
                break;
            case attribute_id::scale_input:
                input_scale(attribute.parameters, input_width);
                break;
            case attribute_id::clamp_neuron:
            case attribute_id::clamp_layer:
                clamp_bounds(attribute.parameters);
                break;
            case attribute_id::center_layer:
                if (!attribute.parameters.empty())
                    throw std::invalid_argument("Mean centering takes no parameters");
                break;
            case attribute_id::normalize_layer_l2:
                l2_epsilon(attribute.parameters);
                break;
            default:
                special_attribute_number(attribute.parameters);
            }
        }
    }

    inline NetworkConfig NeuralNetwork::validate_config(NetworkConfig config)
    {
        if (config.layers.empty())
            throw std::invalid_argument("Network requires an input layer");
        if (config.inputs_normalization >= normalize.size() || config.outputs_normalization >= normalize.size())
            throw std::invalid_argument("Unknown normalization index");

        for (std::size_t i = 0; i < config.layers.size(); ++i)
        {
            auto &layer = config.layers[i];
            if (layer.neuron_count == 0 && layer.neurons.size() <= std::numeric_limits<unsigned int>::max())
                layer.neuron_count = static_cast<unsigned int>(layer.neurons.size());
            if (layer.neuron_count == 0 || ((i != 0 || !layer.neurons.empty()) && layer.neuron_count != layer.neurons.size()))
                throw std::invalid_argument("Layer width must be positive and match its neuron count");
            if (i == 0)
                continue; // The input layer only provides its width to the evaluator.

            const std::size_t previous_width = config.layers[i - 1].neuron_count;
            if (layer.activation)
                detail::validate_activation<std::vector<float>, LayerActivationBackward>(*layer.activation);
            for (const auto &attribute : layer.special_attributes)
                detail::validate_attribute(attribute, true, previous_width);

            for (const auto &neuron : layer.neurons)
            {
                detail::validate_activation<float, ScalarActivationBackward>(neuron.activation);
                NeuronSum override = NeuronSum::inherit;
                for (const auto &attribute : neuron.special_attributes)
                {
                    detail::validate_attribute(attribute, false, previous_width);
                    if (attribute.sum == NeuronSum::inherit)
                        continue;
                    if (override != NeuronSum::inherit && override != attribute.sum)
                        throw std::invalid_argument("Neuron attributes specify conflicting sum modes");
                    override = attribute.sum;
                }
                if (effective_sum(layer, neuron) == NeuronSum::weighted && neuron.weights.size() != previous_width)
                    throw std::invalid_argument("Neuron weight count must match its input width");
                if (!std::isfinite(neuron.bias) ||
                    std::any_of(neuron.weights.begin(), neuron.weights.end(), [](float value)
                                { return !std::isfinite(value); }))
                    throw std::invalid_argument("Weights and biases must be finite");
            }
        }

        const auto inputs = config.layers.front().neuron_count;
        const auto outputs = config.layers.back().neuron_count;
        if ((config.n_inputs != 0 && config.n_inputs != inputs) || (config.n_outputs != 0 && config.n_outputs != outputs))
            throw std::invalid_argument("Network input and output counts must match the topology");
        config.n_inputs = inputs;
        config.n_outputs = outputs;
        return config;
    }

    inline NeuralNetwork::NeuralNetwork(NetworkConfig config)
        : m_config(validate_config(std::move(config))), m_max_width(m_config.n_inputs)
    {
        for (const auto &layer : m_config.layers)
            m_max_width = std::max(m_max_width, static_cast<std::size_t>(layer.neuron_count));
    }

    inline std::vector<float> NeuralNetwork::evaluate(std::vector<float> inputs, ForwardTape *tape) const
    {
        if (m_config.layers.empty() || m_config.n_inputs != inputs.size())
            throw std::invalid_argument("The network input must match the input layer width");

        normalize[m_config.inputs_normalization](&inputs, m_config.inputs_normalization_extra_parameters);
        inputs.reserve(m_max_width);
        std::vector<float> next;
        next.reserve(m_max_width);
        std::vector<float> neuron_inputs;
        if (tape)
            tape->layers.resize(m_config.layers.size() - 1);

        for (std::size_t i = 1; i < m_config.layers.size(); ++i)
        {
            const auto &layer = m_config.layers[i];
            auto *saved = tape ? &tape->layers[i - 1] : nullptr;
            if (saved)
                saved->neuron_clamp_inputs.clear();
            std::size_t recorded_layer_attributes = 0;
            const auto apply_layer_attributes = [&](AttributePhase phase, std::vector<float> &values)
            {
                for (const auto &attribute : layer.special_attributes)
                {
                    if (attribute.phase != phase)
                        continue;
                    if (saved && detail::records_layer_inputs(attribute.id))
                    {
                        auto &inputs_before_attribute = saved->layer_attribute_inputs;
                        if (recorded_layer_attributes == inputs_before_attribute.size())
                            inputs_before_attribute.emplace_back();
                        inputs_before_attribute[recorded_layer_attributes++] = values;
                    }
                    std::get<SpecialLayerAttributeFunction>(transform[attribute.id])(&values, attribute.parameters);
                }
            };
            apply_layer_attributes(AttributePhase::before_sum, inputs);
            next.resize(layer.neurons.size());

            if (saved)
            {
                saved->inputs = inputs;
                saved->neuron_sums.resize(layer.neurons.size());
                saved->neuron_outputs.resize(layer.neurons.size());
            }

            for (std::size_t j = 0; j < layer.neurons.size(); ++j)
            {
                const auto &neuron = layer.neurons[j];
                float sum = layer.has_bias && neuron.has_bias ? neuron.bias : 0.0f;
                const auto *values = &inputs;
                const auto apply_neuron_attributes = [&](AttributePhase phase)
                {
                    for (const auto &attribute : neuron.special_attributes)
                    {
                        if (attribute.phase != phase)
                            continue;
                        const auto function = std::get<SpecialNeuronAttributeFunction>(transform[attribute.id]);
                        if (!detail::transforms_neuron_inputs(attribute.id))
                        {
                            if (saved && attribute.id == attribute_id::clamp_neuron)
                                saved->neuron_clamp_inputs.push_back(sum);
                            function(&sum, {}, neuron.weights, attribute.parameters);
                            continue;
                        }
                        if (values == &inputs)
                            neuron_inputs = inputs;
                        neuron_inputs = function(&sum, std::move(neuron_inputs), neuron.weights, attribute.parameters);
                        values = &neuron_inputs;
                    }
                };
                apply_neuron_attributes(AttributePhase::before_sum);
                const auto sum_mode = effective_sum(layer, neuron);
                if (sum_mode == NeuronSum::weighted)
                    sum = std::inner_product(values->begin(), values->end(), neuron.weights.begin(), sum);
                else if (sum_mode == NeuronSum::unweighted)
                    sum = std::accumulate(values->begin(), values->end(), sum);

                apply_neuron_attributes(AttributePhase::after_sum);
                if (saved)
                    saved->neuron_sums[j] = sum;
                sum = apply_activation(neuron.activation, sum);
                if (saved)
                    saved->neuron_outputs[j] = sum;
                apply_neuron_attributes(AttributePhase::after_activation);
                next[j] = sum;
            }

            if (layer.activation)
            {
                if (saved)
                    saved->activation_inputs = next;
                next = apply_activation(*layer.activation, std::move(next));
                if (next.size() != layer.neurons.size())
                    throw std::invalid_argument("Layer activation must preserve the number of outputs");
                if (saved)
                    saved->activation_outputs = next;
            }
            apply_layer_attributes(AttributePhase::after_activation, next);
            if (saved)
                saved->layer_attribute_inputs.resize(recorded_layer_attributes);
            inputs.swap(next);
        }
        if (tape && m_config.outputs_normalization != 0)
            tape->before_output_normalization = inputs;
        normalize[m_config.outputs_normalization](&inputs, m_config.outputs_normalization_extra_parameters);
        return inputs;
    }

    // Training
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

    inline void stochastic_gradient_descent(std::vector<float> &parameters, const std::vector<double> &gradient, double learning_rate)
    {
        if (parameters.size() != gradient.size() || !std::isfinite(learning_rate) || learning_rate <= 0.0)
            throw std::invalid_argument("SGD requires matching parameters and gradients and a positive finite learning rate");

        const auto updated_value = [&](std::size_t i)
        { return parameters[i] - learning_rate * gradient[i]; };
        for (std::size_t i = 0; i < parameters.size(); ++i)
        {
            const double value = updated_value(i);
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                throw std::overflow_error("SGD update exceeds the finite float range");
        }
        for (std::size_t i = 0; i < parameters.size(); ++i)
            parameters[i] = static_cast<float>(updated_value(i));
    }

    namespace detail
    {
        template <typename T>
        bool all_finite(const std::vector<T> &values)
        {
            return std::all_of(values.begin(), values.end(), [](T value)
                               { return std::isfinite(value); });
        }

        inline double backward_scalar(const ActivationConfig &activation, float input, float output, double upstream)
        {
            if (!activation.is_native)
            {
                if (!activation.external_backward)
                    throw std::invalid_argument("Training requires a backward callback for each custom activation");
                return std::get<ScalarActivationBackward>(*activation.external_backward)(
                    input, output, upstream, activation.extra_parameters);
            }

            switch (activation.index)
            {
            case activation_id::linear:
                return upstream;
            case activation_id::relu:
                return input > 0.0f ? upstream : 0.0;
            case activation_id::sigmoid:
            {
                const double slope = activation.extra_parameters[0];
                const double scaled = slope * (static_cast<double>(input) - activation.extra_parameters[1]);
                const double tail = sigmoid_probability(-std::abs(scaled));
                return upstream * slope * tail * (1.0 - tail);
            }
            case activation_id::leaky_relu:
                return upstream * (input < 0.0f ? activation_parameter_value(activation.index, activation.extra_parameters) : 1.0);
            case activation_id::tanh:
                return upstream * (1.0 - static_cast<double>(output) * output);
            case activation_id::elu:
                return upstream * (input < 0.0f ? activation_parameter_value(activation.index, activation.extra_parameters) *
                                                      std::exp(static_cast<double>(input))
                                                : 1.0);
            case activation_id::gelu:
            {
                const double x = input;
                const double cdf = 0.5 * std::erfc(-x / std::sqrt(2.0));
                constexpr double inverse_sqrt_two_pi = 0.39894228040143268;
                const double pdf = inverse_sqrt_two_pi * std::exp(-0.5 * x * x);
                return upstream * (cdf + x * pdf);
            }
            case activation_id::swish:
            {
                const double scaled = static_cast<double>(input) * activation_parameter_value(activation.index, activation.extra_parameters);
                const double tail = sigmoid_probability(-std::abs(scaled));
                return upstream * (sigmoid_probability(scaled) + scaled * tail * (1.0 - tail));
            }
            case activation_id::softplus:
                return upstream * sigmoid_probability(static_cast<double>(input) *
                                                      activation_parameter_value(activation.index, activation.extra_parameters));
            }
            throw std::logic_error("Unsupported native scalar activation");
        }

        inline void backward_layer(const ActivationConfig &activation, const std::vector<float> &input,
                                   const std::vector<float> &output, std::vector<double> &gradient)
        {
            if (!activation.is_native)
            {
                if (!activation.external_backward)
                    throw std::invalid_argument("Training requires a backward callback for each custom activation");
                std::get<LayerActivationBackward> (*activation.external_backward)(input, output, gradient, activation.extra_parameters);
                if (gradient.size() != input.size())
                    throw std::invalid_argument("A layer backward callback must preserve the gradient width");
                return;
            }

            // Both Jacobian products need only one reduction and one pass over the vector.
            if (activation.index == activation_id::log_softmax)
            {
                const double sum = std::accumulate(gradient.begin(), gradient.end(), 0.0);
                for (std::size_t i = 0; i < gradient.size(); ++i)
                    gradient[i] -= std::exp(static_cast<double>(output[i])) * sum;
                return;
            }
            const double dot = std::inner_product(gradient.begin(), gradient.end(), output.begin(), 0.0);
            for (std::size_t i = 0; i < gradient.size(); ++i)
                gradient[i] = output[i] * (gradient[i] - dot);
        }

        inline void backward_minmax(const std::vector<float> &input, const std::vector<float> &output,
                                    std::vector<double> &gradient)
        {
            // At ties use the same extrema as minmax. A constant vector maps to zeros.
            const auto [min_it, max_it] = std::minmax_element(input.begin(), input.end());
            const double range = static_cast<double>(*max_it) - *min_it;
            if (range == 0.0)
            {
                std::fill(gradient.begin(), gradient.end(), 0.0);
                return;
            }
            double min_gradient = 0.0;
            double max_gradient = 0.0;
            for (std::size_t i = 0; i < gradient.size(); ++i)
            {
                gradient[i] /= range;
                min_gradient -= gradient[i] * (1.0 - output[i]);
                max_gradient -= gradient[i] * output[i];
            }
            gradient[static_cast<std::size_t>(min_it - input.begin())] += min_gradient;
            gradient[static_cast<std::size_t>(max_it - input.begin())] += max_gradient;
        }

        inline double backward_neuron_attributes(const Neuron &neuron, AttributePhase phase, double gradient,
                                                 const std::vector<float> &clamp_inputs, std::size_t &clamp_cursor)
        {
            for (auto it = neuron.special_attributes.rbegin(); it != neuron.special_attributes.rend(); ++it)
            {
                if (it->phase != phase)
                    continue;
                if (it->id == attribute_id::scale_neuron)
                    gradient *= special_attribute_number(it->parameters);
                else if (it->id == attribute_id::clamp_neuron)
                {
                    const auto [lower, upper] = clamp_bounds(it->parameters);
                    const float input = clamp_inputs[--clamp_cursor];
                    if (!(input > lower && input < upper))
                        gradient = 0.0;
                }
            }
            return gradient;
        }

        inline void backward_layer_attributes(const LayerConfig &layer, AttributePhase phase, std::vector<double> &gradient,
                                              const std::vector<std::vector<float>> &attribute_inputs,
                                              std::size_t &attribute_cursor)
        {
            for (auto it = layer.special_attributes.rbegin(); it != layer.special_attributes.rend(); ++it)
            {
                if (it->phase != phase)
                    continue;
                switch (it->id)
                {
                case attribute_id::scale_layer:
                {
                    const double factor = special_attribute_number(it->parameters);
                    for (auto &value : gradient)
                        value *= factor;
                    break;
                }
                case attribute_id::clamp_layer:
                {
                    const auto &inputs = attribute_inputs[--attribute_cursor];
                    const auto [lower, upper] = clamp_bounds(it->parameters);
                    for (std::size_t k = 0; k < gradient.size(); ++k)
                        if (!(inputs[k] > lower && inputs[k] < upper))
                            gradient[k] = 0.0;
                    break;
                }
                case attribute_id::center_layer:
                {
                    const double mean = std::accumulate(gradient.begin(), gradient.end(), 0.0) / static_cast<double>(gradient.size());
                    for (auto &value : gradient)
                        value -= mean;
                    break;
                }
                case attribute_id::normalize_layer_l2:
                {
                    const auto &inputs = attribute_inputs[--attribute_cursor];
                    const double norm = l2_denominator(inputs, l2_epsilon(it->parameters));
                    double dot = 0.0;
                    for (std::size_t k = 0; k < gradient.size(); ++k)
                        dot += gradient[k] * (inputs[k] / norm);
                    for (std::size_t k = 0; k < gradient.size(); ++k)
                        gradient[k] = (gradient[k] - (inputs[k] / norm) * dot) / norm;
                    break;
                }
                }
            }
        }

        inline void replay_input_attributes(const Neuron &neuron, const std::vector<float> &inputs,
                                            std::vector<float> &transformed, std::vector<double> &derivative)
        {
            derivative.clear();
            for (const auto &attribute : neuron.special_attributes)
            {
                if (!transforms_neuron_inputs(attribute.id))
                    continue;
                if (derivative.empty())
                {
                    transformed = inputs;
                    derivative.assign(inputs.size(), 1.0);
                }
                if (attribute.id == attribute_id::ignore_inputs)
                {
                    for (const auto &parameter : attribute.parameters)
                    {
                        const auto index = input_index(parameter, inputs.size());
                        transformed[index] = 0.0f;
                        derivative[index] = 0.0;
                    }
                }
                else
                {
                    const auto [index, factor] = input_scale(attribute.parameters, inputs.size());
                    transformed[index] *= factor;
                    derivative[index] *= factor;
                }
            }
        }
    }

    inline void NeuralNetwork::backpropagate(const ForwardTape &tape, const std::vector<float> &prediction,
                                             std::vector<double> gradient, std::vector<double> &parameters) const
    {
        if (m_config.outputs_normalization == 1)
            detail::backward_minmax(tape.before_output_normalization, prediction, gradient);

        // Parameter traversal is reversed, so weights and biases line up with visit_parameters.
        std::size_t parameter = parameters.size();
        std::vector<double> input_gradient;
        std::vector<float> transformed_inputs;
        std::vector<double> input_derivative;
        for (std::size_t i = tape.layers.size(); i > 0; --i)
        {
            const auto &layer = m_config.layers[i];
            const auto &saved = tape.layers[i - 1];
            auto attribute_cursor = saved.layer_attribute_inputs.size();
            auto clamp_cursor = saved.neuron_clamp_inputs.size();
            detail::backward_layer_attributes(layer, AttributePhase::after_activation, gradient,
                                              saved.layer_attribute_inputs, attribute_cursor);
            if (layer.activation)
                detail::backward_layer(*layer.activation, saved.activation_inputs, saved.activation_outputs, gradient);

            if (i > 1)
                input_gradient.assign(saved.inputs.size(), 0.0);
            for (std::size_t j = layer.neurons.size(); j-- > 0;)
            {
                const auto &neuron = layer.neurons[j];
                double delta = detail::backward_neuron_attributes(neuron, AttributePhase::after_activation, gradient[j],
                                                                  saved.neuron_clamp_inputs, clamp_cursor);
                delta = detail::backward_scalar(neuron.activation, saved.neuron_sums[j], saved.neuron_outputs[j], delta);
                delta = detail::backward_neuron_attributes(neuron, AttributePhase::after_sum, delta,
                                                           saved.neuron_clamp_inputs, clamp_cursor);
                if (!std::isfinite(delta))
                    throw std::overflow_error("Activation backward pass produced a nonfinite gradient");
                const double bias_delta = detail::backward_neuron_attributes(neuron, AttributePhase::before_sum, delta,
                                                                             saved.neuron_clamp_inputs, clamp_cursor);
                if (layer.has_bias && neuron.has_bias)
                    parameters[--parameter] += bias_delta;

                const auto sum = effective_sum(layer, neuron);
                if (sum == NeuronSum::skip)
                    continue;
                const bool weighted = sum == NeuronSum::weighted;
                if (weighted)
                    parameter -= neuron.weights.size();

                detail::replay_input_attributes(neuron, saved.inputs, transformed_inputs, input_derivative);
                const bool transformed = !input_derivative.empty();
                const auto &inputs = transformed ? transformed_inputs : saved.inputs;
                for (std::size_t k = 0; k < inputs.size(); ++k)
                {
                    if (weighted)
                        parameters[parameter + k] += delta * inputs[k];
                    if (i > 1)
                    {
                        const double contribution = weighted ? delta * neuron.weights[k] : delta;
                        input_gradient[k] += transformed ? contribution * input_derivative[k] : contribution;
                    }
                }
            }

            if (i > 1)
            {
                detail::backward_layer_attributes(layer, AttributePhase::before_sum, input_gradient,
                                                  saved.layer_attribute_inputs, attribute_cursor);
                gradient.swap(input_gradient);
            }
        }
    }

    inline BatchGradient NeuralNetwork::differentiate(const std::vector<TrainingSample> &batch, const LossFunction &loss) const
    {
        if (batch.empty() || !loss)
            throw std::invalid_argument("Differentiation requires a nonempty batch and loss function");

        BatchGradient result;
        std::size_t parameter_count = 0;
        visit_parameters(m_config, [&](float)
                         { ++parameter_count; });
        result.parameters.resize(parameter_count);
        ForwardTape tape;
        for (const auto &sample : batch)
        {
            if (sample.targets.size() != m_config.n_outputs || !detail::all_finite(sample.inputs) || !detail::all_finite(sample.targets))
                throw std::invalid_argument("Training inputs and targets must be finite and match the topology");
            const auto prediction = evaluate(sample.inputs, &tape);
            if (!detail::all_finite(prediction) ||
                (m_config.outputs_normalization != 0 && !detail::all_finite(tape.before_output_normalization)))
                throw std::overflow_error("Forward pass produced nonfinite training outputs");

            auto objective = loss(prediction, sample.targets);
            if (!std::isfinite(objective.loss) || objective.output_gradient.size() != prediction.size() ||
                !detail::all_finite(objective.output_gradient))
                throw std::invalid_argument("Loss must return a finite value and finite gradient matching the output width");

            result.loss += objective.loss;
            backpropagate(tape, prediction, std::move(objective.output_gradient), result.parameters);
        }

        const double batch_size = static_cast<double>(batch.size());
        result.loss /= batch_size;
        for (auto &gradient : result.parameters)
            gradient /= batch_size;
        if (!std::isfinite(result.loss) || !detail::all_finite(result.parameters))
            throw std::overflow_error("Nonfinite batch loss or parameter gradient");
        return result;
    }

    inline double NeuralNetwork::train_batch(const std::vector<TrainingSample> &batch, const TrainingOptions &options)
    {
        if (!options.optimizer || !std::isfinite(options.learning_rate) || options.learning_rate <= 0.0)
            throw std::invalid_argument("Training requires an optimizer and a positive finite learning rate");

        const auto result = differentiate(batch, options.loss);
        std::vector<float> parameters;
        parameters.reserve(result.parameters.size());
        visit_parameters(m_config, [&](float value)
                         { parameters.push_back(value); });

        // Give optimizers a copy so rejected or failed updates leave the network untouched.
        options.optimizer(parameters, result.parameters, options.learning_rate);
        if (parameters.size() != result.parameters.size() || !detail::all_finite(parameters))
            throw std::invalid_argument("Optimizer must preserve the parameter count and return finite values");
        auto value = parameters.cbegin();
        visit_parameters(m_config, [&](float &parameter)
                         { parameter = *value++; });
        return result.loss;
    }

    // Model serialization
    namespace detail
    {
        inline constexpr char model_header[] = "NNMODEL\x01";
        static_assert(std::numeric_limits<unsigned char>::digits == 8, "Model format requires 8-bit bytes");
        static_assert(sizeof(float) == 4 && sizeof(double) == 8 &&
                          std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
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

        private:
            std::ostream &m_output;

            template <typename UInt>
            void integer(UInt value)
            {
                unsigned char bytes[sizeof(UInt)];
                for (auto &byte : bytes)
                {
                    byte = static_cast<unsigned char>(value & 0xffu);
                    value >>= 8u;
                }
                m_output.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
                if (!m_output)
                    throw std::runtime_error("Could not write model");
            }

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
                std::visit([&](const auto &item)
                           { field(item); }, value);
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

        private:
            std::istream &m_input;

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
                // Grow with decoded data so a bogus count in a short file cannot force a large allocation.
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
            void field(std::variant<Types...> &value)
            {
                read_alternative(value, integer<std::uint32_t>());
            }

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
                archive(record.inputs_normalization, record.inputs_normalization_extra_parameters,
                        record.outputs_normalization, record.outputs_normalization_extra_parameters,
                        record.n_inputs, record.n_outputs, record.layers);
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
        for (const auto &layer : m_config.layers)
        {
            if (layer.activation)
                detail::require_named_activation(*layer.activation);
            for (const auto &neuron : layer.neurons)
                detail::require_named_activation(neuron.activation);
        }

        output.write(detail::model_header, sizeof(detail::model_header) - 1);
        detail::ModelWriter writer(output);
        writer(m_config);
    }

    inline NeuralNetwork NeuralNetwork::load(std::istream &input, const ActivationRegistry &activations)
    {
        char header[sizeof(detail::model_header) - 1];
        if (!input.read(header, sizeof(header)) || std::memcmp(header, detail::model_header, sizeof(header)) != 0)
            throw std::runtime_error("Unrecognized model format or version");
        detail::ModelReader reader(input, activations);
        NetworkConfig config;
        reader(config);
        return NeuralNetwork(std::move(config));
    }
}
