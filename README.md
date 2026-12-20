# Pong DQN

A single deep Q-learning agent learns to play Pong against itself from pixels. It controls both paddles: the right paddle sees the same four stacked frames mirrored horizontally, so the one network always plays from the left side, and both paddles' experiences train the same network. The frame sequence lets it infer the ball's direction and speed without access to the game's coordinates or velocities.

The game, convolutional networks, backpropagation, experience replay, the Adam optimizer, and the thread pool are implemented from scratch in C++ using the standard library.

## Build and run

On Linux, use a compiler and standard library with support for `std::mdspan` and `std::format`. To build directly with GCC 16:

```bash
git clone https://github.com/cartercpp/pong-dqn.git
cd pong-dqn
g++-16 -std=c++23 -O3 -march=native -flto=auto -DNDEBUG -pthread *.cpp -o pong
./pong
```

The included [CMake project](CMakeLists.txt) requires CMake 4.4 or newer and requests C++26. From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build --parallel
./build/PongDQN
```

## Running it

Training runs headless first. Every 100 episodes, the terminal prints the average number of paddle hits per episode over the last 100 episodes. Each episode ends when someone scores or after 1,000 simulation steps.

Press **Enter** to stop training and watch: exploration turns off, and the game renders in the terminal at 100 ms per frame. Press **Enter** again to quit. Training starts from scratch on each run.

## Network architecture

The agent has an online network and a target network. Each convolutional layer splits its filters across a four-worker thread pool during the forward pass.

| Layer | Output shape |
| --- | --- |
| Four consecutive frames | 4 × 42 × 42 |
| 3 × 3 convolution, 8 filters, stride 1, padding 1, ReLU | 8 × 42 × 42 |
| 2 × 2 max pooling, stride 2 | 8 × 21 × 21 |
| 3 × 3 convolution, 16 filters, stride 1, padding 1, ReLU | 16 × 21 × 21 |
| 2 × 2 max pooling, stride 2 | 16 × 10 × 10 |
| Flatten | 1,600 |
| Fully connected, ReLU | 64 |
| Linear output | 3 Q-values (up, down, stay) |

## How the agent learns

Each step earns **+1** for scoring, **−1** for conceding, and **+0.1** for returning the ball. Other steps have zero reward. Both paddles' experiences go into the same replay buffer.

Every four steps within an episode, the agent samples 32 transitions with replacement once its replay buffer has enough entries. For each transition, the online network updates the Q-value of the action actually taken toward the following target:

```text
If someone scored:  reward
Otherwise:          reward + 0.99 × max(targetNetwork(nextState))
```

Gradients are averaged across the batch, and the weights are updated with Adam (β1 = 0.9, β2 = 0.999). Every 500 training updates, the online weights are copied into the target network.

| Setting | Default |
| --- | --- |
| Replay capacity | 5,000 transitions |
| Learning rate | 0.0005 (Adam) |
| Exploration probability | Starts at 1.0, multiplied by 0.9995 per update, minimum 0.05 |

Game settings and rewards are in [main.cpp](main.cpp). Replay and synchronization settings are in [deep_q_network.hpp](deep_q_network.hpp). The training loop for a single batch is in [deep_q_network.cpp](deep_q_network.cpp), and the Adam update is in [adam.hpp](adam.hpp).
