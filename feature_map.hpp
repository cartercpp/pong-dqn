//
// Created by cartercpp on 12/18/26.
//

#pragma once

#include <vector>
#include <cstddef>

struct feature_map
{
    std::vector<float> m_data;
    std::size_t m_inputChannels,
                m_rows,
                m_columns;
};