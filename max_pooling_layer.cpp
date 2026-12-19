//
// Created by cartercpp on 12/18/26.
//

#include "max_pooling_layer.hpp"
#include <vector>
#include <limits>
#include <mdspan>
#include <utility>
#include <thread>
#include <cstddef>
#include "thread_pool.hpp"
#include "feature_map.hpp"

feature_map max_pooling_layer::forward(const feature_map& input)
{
    m_cachedInputRows = input.m_rows;
    m_cachedInputColumns = input.m_columns;

    const std::size_t outputRows = (m_cachedInputRows + 2 * m_padding - m_poolSize) / m_stride + 1,
                      outputColumns = (m_cachedInputColumns + 2 * m_padding - m_poolSize) / m_stride + 1;

    m_maxIndices.resize(m_inputChannels * outputRows * outputColumns);

    std::vector<float> output(m_inputChannels * outputRows * outputColumns, 0.0f);

    m_threadPool.parallel_for(m_inputChannels, [&](std::size_t inputChannel) {
        for (std::size_t paddedRow = 0; paddedRow + m_poolSize <= m_cachedInputRows + 2 * m_padding; paddedRow += m_stride)
            for (std::size_t paddedColumn = 0; paddedColumn + m_poolSize <= m_cachedInputColumns + 2 * m_padding; paddedColumn += m_stride)
            {
                const std::size_t outputRow = paddedRow / m_stride,
                                  outputColumn = paddedColumn / m_stride;

                float maxActivation = std::numeric_limits<float>::lowest();
                std::size_t maxIndex = 0;

                for (std::size_t i = 0; i < m_poolSize * m_poolSize; ++i)
                {
                    const std::ptrdiff_t row = static_cast<std::ptrdiff_t>(paddedRow + i / m_poolSize)
                                                - static_cast<std::ptrdiff_t>(m_padding);

                    const std::ptrdiff_t column = static_cast<std::ptrdiff_t>(paddedColumn + (i % m_poolSize))
                                                  - static_cast<std::ptrdiff_t>(m_padding);

                    if ((row < 0) || (row >= m_cachedInputRows) || (column < 0) || (column >= m_cachedInputColumns))
                        continue;

                    const float activation = std::mdspan(input.m_data.data(), m_inputChannels, m_cachedInputRows, m_cachedInputColumns)
                                             [inputChannel, row, column];

                    if (activation > maxActivation)
                    {
                        maxActivation = activation;
                        maxIndex = inputChannel * m_cachedInputRows * m_cachedInputColumns
                                    + row * m_cachedInputColumns + column;
                    }
                }

                std::mdspan(output.data(), m_inputChannels, outputRows, outputColumns)
                    [inputChannel, outputRow, outputColumn] = maxActivation;

                std::mdspan(m_maxIndices.data(), m_inputChannels, outputRows, outputColumns)
                    [inputChannel, outputRow, outputColumn] = maxIndex;
            }
    });

    return feature_map{
                .m_data = std::move(output),
                .m_inputChannels = m_inputChannels,
                .m_rows = outputRows,
                .m_columns = outputColumns
            };
}

feature_map max_pooling_layer::backward(const feature_map& outputGradient)
{
    std::vector<float> inputGradient(m_inputChannels * m_cachedInputRows * m_cachedInputColumns, 0.0f);

    for (std::size_t i = 0; i < outputGradient.m_data.size(); ++i)
    {
        const float gradient = outputGradient.m_data[i];
        inputGradient[m_maxIndices[i]] += gradient;
    }

    m_maxIndices.clear();

    return feature_map{
        .m_data = std::move(inputGradient),
        .m_inputChannels = m_inputChannels,
        .m_rows = m_cachedInputRows,
        .m_columns = m_cachedInputColumns
    };
}

max_pooling_layer::max_pooling_layer(std::size_t inputChannels,
                                     std::size_t poolSize,
                                     std::size_t stride,
                                     std::size_t padding,
                                     unsigned int threadPoolCapacity)
    : m_inputChannels{inputChannels},
      m_poolSize{poolSize},
      m_padding{padding},
      m_stride{stride},
      m_cachedInputRows{0},
      m_cachedInputColumns{0},
      m_threadPool{threadPoolCapacity}
{
}