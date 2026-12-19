//
// Created by cartercpp on 12/18/26.
//

#include "convolutional_neural_network.hpp"
#include <stdexcept>
#include <vector>
#include <optional>
#include <utility>
#include "feature_map.hpp"
#include "convolutional_layer.hpp"
#include "max_pooling_layer.hpp"
#include "neural_network.hpp"

std::vector<float> convolutional_neural_network::forward(const feature_map& input)
{
    feature_map map{input};

    for (std::size_t layer = 0; layer < m_convLayers.size(); ++layer)
    {
        map = m_convLayers[layer].forward(map);

        if (m_poolLayers[layer])
            map = m_poolLayers[layer]->forward(map);
    }

    m_finalChannels = map.m_inputChannels;
    m_finalRows = map.m_rows;
    m_finalColumns = map.m_columns;

    return m_predictor.forward(map.m_data);
}

feature_map convolutional_neural_network::backward(const std::vector<float>& outputGradient)
{
    std::vector<float> flattenedGradient{m_predictor.backward(outputGradient)};

    feature_map gradient{
        .m_data = std::move(flattenedGradient),
        .m_inputChannels = m_finalChannels,
        .m_rows = m_finalRows,
        .m_columns = m_finalColumns
    };
    for (std::size_t layer = m_convLayers.size(); layer-- > 0;)
    {
        if (m_poolLayers[layer])
            gradient = m_poolLayers[layer]->backward(gradient);

        gradient = m_convLayers[layer].backward(gradient);
    }

    return gradient;
}

void convolutional_neural_network::update_weights_and_biases()
{
    for (convolutional_layer& convLayerRef : m_convLayers)
        convLayerRef.update_weights_and_biases();

    m_predictor.update_weights_and_biases();
}

void convolutional_neural_network::zero_gradients()
{
    for (convolutional_layer& convLayerRef : m_convLayers)
        convLayerRef.zero_gradients();

    m_predictor.zero_gradients();
}

void convolutional_neural_network::scale_gradients(float scale)
{
    for (convolutional_layer& convLayerRef : m_convLayers)
        convLayerRef.scale_gradients(scale);

    m_predictor.scale_gradients(scale);
}

convolutional_neural_network::convolutional_neural_network(
    std::vector<convolutional_layer> convLayers,
    std::vector<std::optional<max_pooling_layer>> poolLayers,
    neural_network predictor
)
    : m_convLayers{std::move(convLayers)},
      m_poolLayers{std::move(poolLayers)},
      m_predictor{std::move(predictor)},
      m_finalChannels{0},
      m_finalRows{0},
      m_finalColumns{0}
{
    if (m_convLayers.size() != m_poolLayers.size())
        throw std::invalid_argument("Mismatched layer counts");
}
