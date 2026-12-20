//
// Created by cartercpp on 12/18/26.
//

#pragma once

#include <deque>
#include <random>
#include <cstddef>
#include "experience.hpp"
#include "convolutional_neural_network.hpp"

class deep_q_network
{
public:

    // CONSTRUCTORS

    explicit deep_q_network(
        convolutional_neural_network onlineNetwork,
        std::size_t actions,
        float epsilon,
        float gamma
    );

    // METHODS

    std::size_t select_action(const feature_map& state);
    void store_experience(const experience& ex);
    void train();
    void set_epsilon(float epsilon) noexcept { m_epsilon = epsilon; }

private:

    static constexpr std::size_t s_replayBufferCapacity = 5000,
                                 s_targetUpdateInterval = 500,
                                 s_batchSize = 32;

    convolutional_neural_network m_onlineNetwork,
                                 m_targetNetwork;
    std::deque<experience> m_replayBuffer;
    std::mt19937_64 m_rng;
    std::uniform_real_distribution<float> m_explorationDist;
    std::uniform_int_distribution<std::size_t> m_actionDist;
    float m_epsilon,
          m_gamma;
    std::size_t m_trainingSteps,
                m_actions;
};