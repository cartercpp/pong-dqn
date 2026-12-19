//
// Created by cartercpp on 12/18/26.
//

#include "neural_network.hpp"
#include <vector>
#include <mdspan>
#include <utility>
#include <algorithm>
#include <random>
#include <ranges>
#include <cmath>
#include <cstddef>

float neural_network::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float neural_network::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

std::vector<float> neural_network::OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg)
{
    const std::size_t rows = lArg.size(),
                      columns = rArg.size();

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t i = 0; i < lArg.size(); ++i)
        for (std::size_t i2 = 0; i2 < rArg.size(); ++i2)
            std::mdspan(output.data(), rows, columns)[i, i2] = lArg[i] * rArg[i2];

    return output;
}

std::vector<float> neural_network::MatrixMatrix(Matrix lArg, Matrix rArg)
{
    const std::size_t rows = lArg.extent(0),
                      columns = rArg.extent(1),
                      iterCount = lArg.extent(1);

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            for (std::size_t iter = 0; iter < iterCount; ++iter)
                std::mdspan(output.data(), rows, columns)[row, column] += lArg[row, iter] * rArg[iter, column];

    return output;
}

std::vector<float> neural_network::MatrixVector(Matrix mat, const std::vector<float>& vec)
{
    const std::size_t rows = mat.extent(0),
                      iterCount = vec.size();

    std::vector<float> output(rows, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t iter = 0; iter < iterCount; ++iter)
            output[row] += mat[row, iter] * vec[iter];

    return output;
}

std::vector<float> neural_network::VectorMatrix(const std::vector<float>& vec, Matrix mat)
{
    const std::size_t columns = mat.extent(1),
                      iterCount = vec.size();

    std::vector<float> output(columns, 0.0f);
    for (std::size_t column = 0; column < columns; ++column)
        for (std::size_t iter = 0; iter < iterCount; ++iter)
            output[column] += mat[iter, column] * vec[iter];

    return output;
}

std::vector<float> neural_network::forward(const std::vector<float>& input) const
{
    std::vector<std::vector<float>> activations;
    activations.reserve(m_layerSizes.size());
    activations.push_back(input);

    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::vector<float> layerActivations = MatrixVector(
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]},
            activations[weightIndex]
        );

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
        {
            layerActivations[neuron] += m_biases[weightIndex][neuron];

            if (weightIndex + 1 < m_weights.size())
                layerActivations[neuron] = Relu(layerActivations[neuron]);
        }

        activations.emplace_back(std::move(layerActivations));
    }

    m_cachedOutput = std::move(activations);

    return m_cachedOutput.back();
}

std::vector<float> neural_network::backward(std::vector<float> gradient)
{
    for (std::size_t weightIndex = m_weights.size(); weightIndex-- > 0;)
    {
        if (weightIndex + 1 < m_weights.size())
            for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
                gradient[neuron] *= ReluDerivative(m_cachedOutput[weightIndex + 1][neuron]);

        const std::vector<float> weightGradient{OuterProduct(gradient, m_cachedOutput[weightIndex])};

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex] * m_layerSizes[weightIndex + 1]; ++neuron)
            m_weightGradients[weightIndex][neuron] += weightGradient[neuron];

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
            m_biasGradients[weightIndex][neuron] += gradient[neuron];

        gradient = VectorMatrix(
            gradient,
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]}
        );
    }

    return gradient;
}

void neural_network::zero_gradients()
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::ranges::for_each(m_weightGradients[weightIndex], [](float& gradientRef){gradientRef = 0.0f;});
        std::ranges::for_each(m_biasGradients[weightIndex], [](float& gradientRef){gradientRef = 0.0f;});
    }
}

void neural_network::update_weights_and_biases()
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        const std::size_t rows = m_layerSizes[weightIndex + 1],
                          columns = m_layerSizes[weightIndex];

        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column)
            {
                float& gradientRef = std::mdspan(m_weightGradients[weightIndex].data(), rows, columns)[row, column];
                std::mdspan(m_weights[weightIndex].data(), rows, columns)[row, column] -= m_learningRate * gradientRef;
                gradientRef = 0.0f;
            }

        for (std::size_t i = 0; i < m_layerSizes[weightIndex + 1]; ++i)
        {
            m_biases[weightIndex][i] -= m_learningRate * m_biasGradients[weightIndex][i];
            m_biasGradients[weightIndex][i] = 0.0f;
        }
    }
}

void neural_network::scale_gradients(float scale)
{
    for (std::size_t weightIndex = 0; weightIndex < m_weightGradients.size(); ++weightIndex)
    {
        std::ranges::for_each(m_weightGradients[weightIndex], [scale](float& gradientRef){gradientRef *= scale;});
        std::ranges::for_each(m_biasGradients[weightIndex], [scale](float& gradientRef){gradientRef *= scale;});
    }
}

neural_network::neural_network(const std::vector<std::size_t>& layerSizes, float learningRate)
    : m_layerSizes{layerSizes},
      m_learningRate{learningRate}
{
    std::mt19937_64 rng{std::random_device{}()};

    for (std::size_t i = 1; i < m_layerSizes.size(); ++i)
    {
        const std::size_t inputs = m_layerSizes[i - 1],
                          outputs = m_layerSizes[i];

        const float variance = (i + 1 == m_layerSizes.size())
            ? 1.0f / static_cast<float>(inputs)
            : 2.0f / static_cast<float>(inputs);

        std::normal_distribution<float> dist(0.0f, std::sqrt(variance));

        m_weights.emplace_back(inputs * outputs);
        m_weightGradients.emplace_back(inputs * outputs, 0.0f);
        m_biases.emplace_back(outputs, 0.0f);
        m_biasGradients.emplace_back(outputs, 0.0f);

        for (float& weight : m_weights.back())
            weight = dist(rng);
    }
}