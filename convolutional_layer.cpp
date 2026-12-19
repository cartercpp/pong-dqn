//
// Created by cartercpp on 12/18/26.
//

#include "convolutional_layer.hpp"
#include <vector>
#include <mdspan>
#include <random>
#include <algorithm>
#include <thread>
#include <cstddef>
#include <cmath>
#include "thread_pool.hpp"
#include "feature_map.hpp"

float convolutional_layer::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float convolutional_layer::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

feature_map convolutional_layer::forward(const feature_map& input)
{
    const std::size_t inputRows = input.m_rows,
                      inputColumns = input.m_columns,
                      outputRows = (inputRows + 2 * m_padding - m_filterSize) / m_stride + 1,
                      outputColumns = (inputColumns + 2 * m_padding - m_filterSize) / m_stride + 1;

    m_cachedInput = input;

    std::vector<float> output(m_filters * outputRows * outputColumns, 0.0f);

    m_threadPool.parallel_for(m_filters, [&](std::size_t filter) {
        for (std::size_t paddedRow = 0; paddedRow + m_filterSize <= inputRows + 2 * m_padding; paddedRow += m_stride)
            for (std::size_t paddedColumn = 0; paddedColumn + m_filterSize <= inputColumns + 2 * m_padding; paddedColumn += m_stride)
            {
                const std::size_t outputRow = paddedRow / m_stride,
                                  outputColumn = paddedColumn / m_stride;

                float preactivation = m_biases[filter];

                for (std::size_t i = 0; i < m_filterSize * m_filterSize; ++i)
                {
                    const std::ptrdiff_t row = static_cast<std::ptrdiff_t>(paddedRow + i / m_filterSize)
                                               - static_cast<std::ptrdiff_t>(m_padding);

                    const std::ptrdiff_t column = static_cast<std::ptrdiff_t>(paddedColumn + (i % m_filterSize))
                                                  - static_cast<std::ptrdiff_t>(m_padding);

                    if ((row < 0) || (row >= inputRows) || (column < 0) || (column >= inputColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        const float pixel = std::mdspan(input.m_data.data(), m_inputChannels, inputRows, inputColumns)
                                            [inputChannel, row, column];

                        const float weight = std::mdspan(m_weights.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                                             [filter, inputChannel, i / m_filterSize, i % m_filterSize];

                        preactivation += pixel * weight;
                    }
                }

                std::mdspan(output.data(), m_filters, outputRows, outputColumns)
                    [filter, outputRow, outputColumn] = Relu(preactivation);
            }
    });

    m_cachedOutput = feature_map{
                .m_data = std::move(output),
                .m_inputChannels = m_filters,
                .m_rows = outputRows,
                .m_columns = outputColumns
            };

    return m_cachedOutput;
}

feature_map convolutional_layer::backward(const feature_map& outputGradient)
{
    const std::size_t inputRows = m_cachedInput.m_rows,
                      inputColumns = m_cachedInput.m_columns,
                      outputRows = outputGradient.m_rows,
                      outputColumns = outputGradient.m_columns;

    std::vector<float> inputGradient(m_inputChannels * inputRows * inputColumns, 0.0f);

    for (std::size_t filter = 0; filter < m_filters; ++filter)
        for (std::size_t paddedRow = 0; paddedRow + m_filterSize <= inputRows + 2 * m_padding; paddedRow += m_stride)
            for (std::size_t paddedColumn = 0; paddedColumn + m_filterSize <= inputColumns + 2 * m_padding; paddedColumn += m_stride)
            {
                const float activation = std::mdspan(m_cachedOutput.m_data.data(), m_filters, outputRows, outputColumns)
                                         [filter, paddedRow / m_stride, paddedColumn / m_stride];

                const float gradient = std::mdspan(outputGradient.m_data.data(), m_filters, outputRows, outputColumns)
                                       [filter, paddedRow / m_stride, paddedColumn / m_stride]
                                       * ReluDerivative(activation);

                for (std::size_t i = 0; i < m_filterSize * m_filterSize; ++i)
                {
                    const std::ptrdiff_t row = static_cast<std::ptrdiff_t>(paddedRow + i / m_filterSize)
                                               - static_cast<std::ptrdiff_t>(m_padding);

                    const std::ptrdiff_t column = static_cast<std::ptrdiff_t>(paddedColumn + (i % m_filterSize))
                                                  - static_cast<std::ptrdiff_t>(m_padding);

                    if ((row < 0) || (row >= inputRows) || (column < 0) || (column >= inputColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        const float pixel = std::mdspan(m_cachedInput.m_data.data(), m_inputChannels, inputRows, inputColumns)
                                            [inputChannel, row, column];

                        const float weight = std::mdspan(m_weights.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                                             [filter, inputChannel, i / m_filterSize, i % m_filterSize];

                        std::mdspan(inputGradient.data(), m_inputChannels, inputRows, inputColumns)
                            [inputChannel, row, column] += weight * gradient;

                        std::mdspan(m_weightGradients.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                            [filter, inputChannel, i / m_filterSize, i % m_filterSize] += pixel * gradient;
                    }
                }

                m_biasGradients[filter] += gradient;
            }

    return feature_map{
                .m_data = std::move(inputGradient),
                .m_inputChannels = m_inputChannels,
                .m_rows = inputRows,
                .m_columns = inputColumns
            };
}

void convolutional_layer::zero_gradients()
{
    std::ranges::for_each(m_weightGradients, [](float& gradientRef){gradientRef = 0.0f;});
    std::ranges::for_each(m_biasGradients, [](float& gradientRef){gradientRef = 0.0f;});
}

void convolutional_layer::update_weights_and_biases()
{
    for (std::size_t i = 0; i < m_weights.size(); ++i)
    {
        m_weights[i] -= m_learningRate * m_weightGradients[i];
        m_weightGradients[i] = 0.0f;
    }

    for (std::size_t i = 0; i < m_biases.size(); ++i)
    {
        m_biases[i] -= m_learningRate * m_biasGradients[i];
        m_biasGradients[i] = 0.0f;
    }
}

void convolutional_layer::scale_gradients(float scale)
{
    std::ranges::for_each(m_weightGradients, [scale](float& gradientRef){gradientRef *= scale;});
    std::ranges::for_each(m_biasGradients, [scale](float& gradientRef){gradientRef *= scale;});
}

convolutional_layer::convolutional_layer(std::size_t inputChannels,
                                         std::size_t filters,
                                         std::size_t filterSize,
                                         std::size_t stride,
                                         std::size_t padding,
                                         float learningRate,
                                         unsigned int threadPoolCapacity)
    : m_weights(filters * inputChannels * filterSize * filterSize),
      m_weightGradients(m_weights.size(), 0.0f),
      m_biases(filters, 0.0f),
      m_biasGradients(filters, 0.0f),
      m_cachedInput{},
      m_cachedOutput{},
      m_inputChannels{inputChannels},
      m_filters{filters},
      m_filterSize{filterSize},
      m_stride{stride},
      m_padding{padding},
      m_learningRate{learningRate},
      m_threadPool{threadPoolCapacity}
{
    std::mt19937_64 rng{std::random_device{}()};

    const std::size_t fanIn = inputChannels * filterSize * filterSize;

    std::normal_distribution<float> dist(
        0.0f, std::sqrt(2.0f / static_cast<float>(fanIn))
    );

    for (float &weight: m_weights)
        weight = dist(rng);
}