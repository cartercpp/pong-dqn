//
// Created by cartercpp on 12/18/26.
//

#pragma once

#include <vector>
#include <cstddef>
#include "feature_map.hpp"
#include "thread_pool.hpp"
#include "adam.hpp"

class convolutional_layer
{
public:

    // CONSTRUCTORS

    explicit convolutional_layer(std::size_t inputChannels,
                    std::size_t filters,
                    std::size_t filterSize,
                    std::size_t stride,
                    std::size_t padding,
                    float learningRate,
                    unsigned int threadPoolCapacity);

    // METHODS

    feature_map forward(const feature_map& input);
    //pre(input.m_inputChannels == m_inputChannels);

    feature_map backward(const feature_map& outputGradient);
    //pre(outputGradient.m_inputChannels == m_cachedOutput.m_inputChannels)
    //pre(outputGradient.m_rows == m_cachedOutput.m_rows)
    //pre(outputGradient.m_columns == m_cachedOutput.m_columns);

    void zero_gradients();
    void update_weights_and_biases();
    void scale_gradients(float scale);

private:

    static float Relu(float x) noexcept;
    static float ReluDerivative(float x) noexcept;

    thread_pool m_threadPool;
    std::vector<float> m_weights,
                       m_weightGradients,
                       m_biases,
                       m_biasGradients;
    feature_map m_cachedInput,
                m_cachedOutput;
    std::size_t m_inputChannels,
                m_filters,
                m_filterSize,
                m_stride,
                m_padding;
    float m_learningRate;
    adam_state m_weightAdam,
               m_biasAdam;
};