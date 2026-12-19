//
// Created by cartercpp on 12/18/26.
//

#include "deep_q_network.hpp"
#include <stdexcept>
#include <deque>
#include <set>
#include <random>
#include <ranges>
#include <algorithm>
#include <iterator>
#include <cstddef>
#include "experience.hpp"
#include "convolutional_neural_network.hpp"

void deep_q_network::store_experience(const experience& ex)
{
    if (m_replayBuffer.size() == s_replayBufferCapacity)
        m_replayBuffer.pop_front();

    m_replayBuffer.push_back(ex);
}

std::size_t deep_q_network::select_action(const feature_map& state)
{
    if (m_explorationDist(m_rng) > m_epsilon)
    {
        const std::vector<float> qValues{m_onlineNetwork.forward(state)};
        return std::ranges::max_element(qValues) - std::ranges::begin(qValues);
    }
    else
        return m_actionDist(m_rng);
}

void deep_q_network::train()
{
    if (m_replayBuffer.size() < s_batchSize)
        return;

    std::uniform_int_distribution<std::size_t> dist(0, m_replayBuffer.size() - 1);

    for (std::size_t iter = 0; iter < s_batchSize; ++iter)
    {
        const experience& ex{m_replayBuffer[dist(m_rng)]};
        const std::size_t action = ex.m_action;
        float targetQValue = ex.m_reward;

        if (!ex.m_done)
        {
            const std::vector<float> nextQValues{m_targetNetwork.forward(ex.m_nextState)};
            const float maxQValue = std::ranges::max(nextQValues);
            targetQValue += maxQValue * m_gamma;
        }

        const std::vector<float> currentQValues{m_onlineNetwork.forward(ex.m_state)};
        const float predictedQValue = currentQValues[action];

        std::vector<float> gradient(m_actions, 0.0f);
        gradient[action] = predictedQValue - targetQValue;

        m_onlineNetwork.backward(gradient);
    }

    m_onlineNetwork.scale_gradients(1.0f / static_cast<float>(s_batchSize));
    m_onlineNetwork.update_weights_and_biases();

    m_epsilon = std::max(0.05f, m_epsilon * 0.9999f);
    ++m_trainingSteps;

    if (m_trainingSteps % s_targetUpdateInterval == 0)
        m_targetNetwork = m_onlineNetwork;
}

deep_q_network::deep_q_network(convolutional_neural_network onlineNetwork,
                               std::size_t actions,
                               float epsilon,
                               float gamma)
    : m_onlineNetwork{std::move(onlineNetwork)},
      m_targetNetwork{m_onlineNetwork},
      m_rng{std::random_device{}()},
      m_explorationDist(0.0f, 1.0f),
      m_actionDist(0, actions - 1),
      m_epsilon{epsilon},
      m_gamma{gamma},
      m_trainingSteps{0},
      m_actions{actions}
{
    if (actions == 0)
        throw std::invalid_argument("Must have at least one action");
}
