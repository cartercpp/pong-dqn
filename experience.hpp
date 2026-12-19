//
// Created by cartercpp on 12/18/26.
//

#pragma once

#include <cstddef>
#include "feature_map.hpp"

struct experience
{
    feature_map m_state,
                m_nextState;
    std::size_t m_action;
    float m_reward;
    bool m_done;
};