cmake_minimum_required(VERSION 4.4)
project(PongDQN)

set(CMAKE_CXX_STANDARD 26)

add_executable(PongDQN main.cpp
        neural_network.hpp
        neural_network.cpp
        feature_map.hpp
        convolutional_layer.hpp
        convolutional_layer.cpp
        max_pooling_layer.hpp
        max_pooling_layer.cpp
        convolutional_neural_network.hpp
        convolutional_neural_network.cpp
        deep_q_network.hpp
        deep_q_network.cpp
        experience.hpp
        thread_pool.hpp
        thread_pool.cpp
        adam.hpp)
