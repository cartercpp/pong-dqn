//
// Created by cartercpp on 12/18/26.
//

#pragma once

#include <vector>
#include <optional>
#include "feature_map.hpp"
#include "convolutional_layer.hpp"
#include "max_pooling_layer.hpp"
#include "neural_network.hpp"

class convolutional_neural_network
{
public:

    // CONSTRUCTORS

    explicit convolutional_neural_network(
        std::vector<convolutional_layer> convLayers,
        std::vector<std::optional<max_pooling_layer> > poolLayers,
        neural_network predictor
    );

    // METHODS

    std::vector<float> forward(const feature_map& input);

    feature_map backward(const std::vector<float>& outputGradient);

    void update_weights_and_biases();
    void zero_gradients();
    void scale_gradients(float scale);

private:

    std::vector<convolutional_layer> m_convLayers;
    std::vector<std::optional<max_pooling_layer>> m_poolLayers;
    neural_network m_predictor;
    std::size_t m_finalChannels,
                m_finalRows,
                m_finalColumns;
};