//
// Created by cartercpp on 12/18/26.
//

#pragma once

#include <vector>
#include <cstddef>
#include "feature_map.hpp"
#include "thread_pool.hpp"

class max_pooling_layer
{
public:

    // CONSTRUCTORS

    explicit max_pooling_layer(std::size_t inputChannels,
                               std::size_t poolSize,
                               std::size_t stride,
                               std::size_t padding,
                               unsigned int threadPoolCapacity);

    // METHODS

    feature_map forward(const feature_map& input);
        //pre(input.m_inputChannels == m_inputChannels);

    feature_map backward(const feature_map& outputGradient);
        //pre(outputGradient.m_inputChannels == m_inputChannels)
        //pre(outputGradient.m_rows == m_cachedInputRows)
        //pre(outputGradient.m_columns == m_cachedInputColumns);

private:

    thread_pool m_threadPool;
    std::vector<std::size_t> m_maxIndices;
    std::size_t m_inputChannels,
                m_poolSize,
                m_padding,
                m_stride,
                m_cachedInputRows,
                m_cachedInputColumns;
};