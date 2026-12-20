#include <iostream>
#include <format>
#include <vector>
#include <deque>
#include <mdspan>
#include <random>
#include <algorithm>
#include <ranges>
#include <utility>
#include <chrono>
#include <thread>
#include <stop_token>
#include "experience.hpp"
#include "feature_map.hpp"
#include "deep_q_network.hpp"

enum class ACTION{UP, DOWN, STILL};

int main()
{
    constexpr ACTION actions[]{ACTION::UP, ACTION::DOWN, ACTION::STILL};

    constexpr std::size_t frameHeight = 42,
                          frameWidth = 42,
                          paddleHeight = 10,
                          maxEpisodeSteps = 1'000,
                          frameStackSize = 4;
    constexpr float paddleSpeed = 3.0f,
                    minX = 0.0f,
                    maxX = static_cast<float>(frameWidth) - 1.0f,
                    minY = 0.0f,
                    maxY = static_cast<float>(frameHeight) - 1.0f,
                    stepReward = 0.0f,
                    paddleHitReward = 0.1f,
                    winReward = 1.0f;
    constexpr float learningRate = 0.0005f,   // Adam; was 0.001f with plain SGD
                    epsilon = 1.0f,
                    gamma = 0.99f;

    constexpr unsigned int convWorkers = 4u,
                           poolWorkers = 0u;

    auto createAgent = [&]() {
        return deep_q_network{
            convolutional_neural_network{
                {
                    convolutional_layer{4, 8, 3, 1, 1, learningRate, convWorkers},
                    convolutional_layer{8, 16, 3, 1, 1, learningRate, convWorkers}
                },
                {
                    max_pooling_layer{8, 2, 2, 0, poolWorkers},
                    max_pooling_layer{16, 2, 2, 0, poolWorkers}
                },
                neural_network{{1600, 64, 3}, learningRate}
            },
            3,
            epsilon,
            gamma
        };
    };

    deep_q_network agent = createAgent();

    std::mt19937_64 rng{std::random_device{}()};
    std::uniform_real_distribution<float> initialVelocityDist(2.0f, 3.0f),
                                          initialYDist(4.0, 37.0f),
                                          signDist(0.0f, 1.0f);

    std::cout << "\033[2J"; // clear screen
    std::cout << "\033[?25l"; // hide cursor

    {
        std::jthread thr{[&](std::stop_token st) {
            std::size_t episodes = 0,
                        windowEpisodes = 0,
                        windowHits = 0;

            while (!st.stop_requested())
            {
                float ballX = static_cast<float>(frameWidth) / 2.0f,
                      ballY = initialYDist(rng),
                      ballVelocityX = initialVelocityDist(rng) * ((signDist(rng) < 0.5) ? 1.0f : -1.0f),
                      ballVelocityY = initialVelocityDist(rng) * ((signDist(rng) < 0.5) ? 1.0f : -1.0f);

                float leftPaddleY = static_cast<float>(frameHeight) / 2.0f - static_cast<float>(paddleHeight) / 2.0f,
                      rightPaddleY = static_cast<float>(frameHeight) / 2.0f - static_cast<float>(paddleHeight) / 2.0f;

                auto createFrame = [&]() {
                    std::vector<float> frame(frameHeight * frameWidth, 0.0f);

                    if ((ballX >= minX) && (ballX <= maxX) && (ballY >= minY) && (ballY <= maxY))
                    {
                        const auto ballRow = static_cast<std::size_t>(ballY);
                        const auto ballColumn = static_cast<std::size_t>(ballX);
                        std::mdspan(frame.data(), frameHeight, frameWidth)[ballRow, ballColumn] = 1.0f;
                    }

                    for (std::size_t i = 0; i < paddleHeight; ++i)
                    {
                        if (static_cast<std::size_t>(leftPaddleY) + i < frameHeight)
                        {
                            const auto row = static_cast<std::size_t>(leftPaddleY) + i;
                            std::mdspan(frame.data(), frameHeight, frameWidth)[row, 0] = 0.5f;
                        }

                        if (static_cast<std::size_t>(rightPaddleY) + i < frameHeight)
                        {
                            const auto row = static_cast<std::size_t>(rightPaddleY) + i;
                            std::mdspan(frame.data(), frameHeight, frameWidth)[row, frameWidth - 1] = 0.5f;
                        }
                    }

                    return frame;
                };

                std::deque<std::vector<float>> recentFrames;

                for (std::size_t i = 0; i < frameStackSize; ++i)
                    recentFrames.emplace_back(createFrame());

                auto createFeatureMap = [&]() {
                    std::vector<float> data;
                    data.reserve(frameStackSize * frameHeight * frameWidth);

                    for (const std::vector<float>& frame : recentFrames)
                        data.insert(data.end(), frame.begin(), frame.end());

                    return feature_map{
                        .m_data = std::move(data),
                        .m_inputChannels = frameStackSize,
                        .m_rows = frameHeight,
                        .m_columns = frameWidth
                    };
                };

                auto mirrorFeatureMap = [](const feature_map& map) {
                    feature_map mirrored = map;

                    for (std::size_t line = 0; line < map.m_inputChannels * map.m_rows; ++line)
                    {
                        const auto first = mirrored.m_data.begin() + line * map.m_columns;
                        std::ranges::reverse(first, first + map.m_columns);
                    }

                    return mirrored;
                };

                std::size_t episodeSteps = 0,
                            paddleHits = 0;
                while (episodeSteps < maxEpisodeSteps && !st.stop_requested())
                {
                    const auto initialState = createFeatureMap();
                    const auto mirroredInitialState = mirrorFeatureMap(initialState);

                    const std::size_t leftAgentAction = agent.select_action(initialState),
                                      rightAgentAction = agent.select_action(mirroredInitialState);

                    bool leftHit = false,
                         rightHit = false;

                    switch (actions[leftAgentAction])
                    {
                        case ACTION::UP:
                            leftPaddleY -= paddleSpeed;
                            leftPaddleY = std::clamp(leftPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                        case ACTION::DOWN:
                            leftPaddleY += paddleSpeed;
                            leftPaddleY = std::clamp(leftPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                    }

                    switch (actions[rightAgentAction])
                    {
                        case ACTION::UP:
                            rightPaddleY -= paddleSpeed;
                            rightPaddleY = std::clamp(rightPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                        case ACTION::DOWN:
                            rightPaddleY += paddleSpeed;
                            rightPaddleY = std::clamp(rightPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                    }

                    ballX += ballVelocityX;
                    ballY += ballVelocityY;

                    if ((ballY < minY) || (ballY > maxY))
                    { // out of bounds
                        ballY = std::clamp(ballY, minY, maxY);
                        ballVelocityY = -ballVelocityY;
                    }

                    if ((ballVelocityX < 0) && (ballX <= minX) && (ballY >= leftPaddleY) && (ballY < leftPaddleY + paddleHeight))
                    { // hit by left paddle
                        ballX = minX;
                        ballVelocityX = -ballVelocityX;
                        leftHit = true;
                        ++paddleHits;
                    }
                    else if ((ballVelocityX > 0) && (ballX >= maxX) && (ballY >= rightPaddleY) && (ballY < rightPaddleY + paddleHeight))
                    { // hit by right paddle
                        ballX = maxX;
                        ballVelocityX = -ballVelocityX;
                        rightHit = true;
                        ++paddleHits;
                    }

                    const bool gameOver = (ballX < minX) || (ballX > maxX);

                    recentFrames.pop_front();
                    recentFrames.emplace_back(createFrame());

                    const auto currentState = createFeatureMap();
                    const auto mirroredCurrentState = mirrorFeatureMap(currentState);

                    const experience leftAgentExperience{
                        .m_state = initialState,
                        .m_nextState = currentState,
                        .m_action = leftAgentAction,
                        .m_reward = (gameOver ? ((ballX <= minX) ? -winReward : winReward) : stepReward)
                                    + (leftHit ? paddleHitReward : 0.0f),
                        .m_done = gameOver
                    };

                    const experience rightAgentExperience{
                        .m_state = mirroredInitialState,
                        .m_nextState = mirroredCurrentState,
                        .m_action = rightAgentAction,
                        .m_reward = (gameOver ? ((ballX >= maxX) ? -winReward : winReward) : stepReward)
                                    + (rightHit ? paddleHitReward : 0.0f),
                        .m_done = gameOver
                    };

                    agent.store_experience(leftAgentExperience);
                    agent.store_experience(rightAgentExperience);
                    ++episodeSteps;

                    if (episodeSteps % 4 == 0)
                        agent.train();

                    if (gameOver)
                        break;
                }

                windowHits += paddleHits;
                if (++windowEpisodes == 100)
                {
                    std::cout << std::format("Episode {}: {:.2f} paddle hits per episode (last 100)\n",
                                             episodes + 1, static_cast<double>(windowHits) / 100.0);
                    windowEpisodes = windowHits = 0;
                }

                ++episodes;
            }
        }};
        std::cin.get();
    }

    agent.set_epsilon(0.0f); // watch the greedy policy, no random moves

    {
        std::jthread thr{[&](std::stop_token st) {
            std::size_t episodes = 0;

            while (!st.stop_requested())
            {
                float ballX = static_cast<float>(frameWidth) / 2.0f,
                      ballY = initialYDist(rng),
                      ballVelocityX = initialVelocityDist(rng) * ((signDist(rng) < 0.5) ? 1.0f : -1.0f),
                      ballVelocityY = initialVelocityDist(rng) * ((signDist(rng) < 0.5) ? 1.0f : -1.0f);

                float leftPaddleY = static_cast<float>(frameHeight) / 2.0f - static_cast<float>(paddleHeight) / 2.0f,
                      rightPaddleY = static_cast<float>(frameHeight) / 2.0f - static_cast<float>(paddleHeight) / 2.0f;

                auto createFrame = [&]() {
                    std::vector<float> frame(frameHeight * frameWidth, 0.0f);

                    if ((ballX >= minX) && (ballX <= maxX) && (ballY >= minY) && (ballY <= maxY))
                    {
                        const auto ballRow = static_cast<std::size_t>(ballY);
                        const auto ballColumn = static_cast<std::size_t>(ballX);
                        std::mdspan(frame.data(), frameHeight, frameWidth)[ballRow, ballColumn] = 1.0f;
                    }

                    for (std::size_t i = 0; i < paddleHeight; ++i)
                    {
                        if (static_cast<std::size_t>(leftPaddleY) + i < frameHeight)
                        {
                            const auto row = static_cast<std::size_t>(leftPaddleY) + i;
                            std::mdspan(frame.data(), frameHeight, frameWidth)[row, 0] = 0.5f;
                        }

                        if (static_cast<std::size_t>(rightPaddleY) + i < frameHeight)
                        {
                            const auto row = static_cast<std::size_t>(rightPaddleY) + i;
                            std::mdspan(frame.data(), frameHeight, frameWidth)[row, frameWidth - 1] = 0.5f;
                        }
                    }

                    return frame;
                };

                std::deque<std::vector<float>> recentFrames;

                for (std::size_t i = 0; i < frameStackSize; ++i)
                    recentFrames.emplace_back(createFrame());

                auto createFeatureMap = [&]() {
                    std::vector<float> data;
                    data.reserve(frameStackSize * frameHeight * frameWidth);

                    for (const std::vector<float>& frame : recentFrames)
                        data.insert(data.end(), frame.begin(), frame.end());

                    return feature_map{
                        .m_data = std::move(data),
                        .m_inputChannels = frameStackSize,
                        .m_rows = frameHeight,
                        .m_columns = frameWidth
                    };
                };

                auto mirrorFeatureMap = [](const feature_map& map) {
                    feature_map mirrored = map;

                    for (std::size_t line = 0; line < map.m_inputChannels * map.m_rows; ++line)
                    {
                        const auto first = mirrored.m_data.begin() + line * map.m_columns;
                        std::ranges::reverse(first, first + map.m_columns);
                    }

                    return mirrored;
                };

                std::size_t episodeSteps = 0;
                while (episodeSteps < maxEpisodeSteps && !st.stop_requested())
                {
                    // visualize:
                    {
                        const std::vector<float> frame{createFrame()};

                        std::string output;
                        output.reserve(frameHeight * (frameWidth + 1) + 23);

                        output += "\033[2J\033[?25l\033[0H";

                        for (std::size_t row = 0; row < frameHeight; ++row)
                        {
                            for (std::size_t column = 0; column < frameWidth; ++column)
                            {
                                const float pixel = frame[row * frameWidth + column];

                                if (pixel == 0.0f)
                                    output += ' ';
                                else if (pixel == 0.5f)
                                    output += '|';
                                else
                                    output += 'o';
                            }

                            if (row + 1 < frameHeight)
                                output += '\n';
                        }

                        std::cout << output << std::flush;
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }

                    const auto initialState = createFeatureMap();
                    const auto mirroredInitialState = mirrorFeatureMap(initialState);

                    const std::size_t leftAgentAction = agent.select_action(initialState),
                                      rightAgentAction = agent.select_action(mirroredInitialState);

                    switch (actions[leftAgentAction])
                    {
                        case ACTION::UP:
                            leftPaddleY -= paddleSpeed;
                            leftPaddleY = std::clamp(leftPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                        case ACTION::DOWN:
                            leftPaddleY += paddleSpeed;
                            leftPaddleY = std::clamp(leftPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                    }

                    switch (actions[rightAgentAction])
                    {
                        case ACTION::UP:
                            rightPaddleY -= paddleSpeed;
                            rightPaddleY = std::clamp(rightPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                        case ACTION::DOWN:
                            rightPaddleY += paddleSpeed;
                            rightPaddleY = std::clamp(rightPaddleY, minY, static_cast<float>(frameHeight - paddleHeight));
                            break;
                    }

                    ballX += ballVelocityX;
                    ballY += ballVelocityY;

                    if ((ballY < minY) || (ballY > maxY))
                    { // out of bounds
                        ballY = std::clamp(ballY, minY, maxY);
                        ballVelocityY = -ballVelocityY;
                    }

                    if ((ballVelocityX < 0) && (ballX <= minX) && (ballY >= leftPaddleY) && (ballY < leftPaddleY + paddleHeight))
                    { // hit by left paddle
                        ballX = minX;
                        ballVelocityX = -ballVelocityX;
                    }
                    else if ((ballVelocityX > 0) && (ballX >= maxX) && (ballY >= rightPaddleY) && (ballY < rightPaddleY + paddleHeight))
                    { // hit by right paddle
                        ballX = maxX;
                        ballVelocityX = -ballVelocityX;
                    }

                    const bool gameOver = (ballX < minX) || (ballX > maxX);

                    recentFrames.pop_front();
                    recentFrames.emplace_back(createFrame());

                    ++episodeSteps;

                    if (gameOver)
                        break;
                }

                ++episodes;
            }
        }};
        std::cin.get();
    }

    std::cout << "\033[?25h" << std::flush; // show cursor again
}