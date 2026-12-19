#include "thread_pool.hpp"
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

// Everything the worker threads touch lives here, on the heap, at an address that never changes.
// That is what makes thread_pool itself safe to move.
struct thread_pool::state
{
    explicit state(unsigned int threadCount)
    {
        threads.reserve(threadCount);
        for (unsigned int i = 0; i < threadCount; ++i)
            threads.emplace_back([this] { run(); });
    }

    ~state()
    {
        {
            std::lock_guard<std::mutex> lck{ mtx };
            shouldStop = true;
        }
        cv.notify_all();

        for (std::thread& thr : threads)
            thr.join();
    }

    void run()
    {
        std::unique_lock<std::mutex> lck{ mtx };

        while (true)
        {
            cv.wait(lck, [this] { return !tasks.empty() || shouldStop; });

            if (tasks.empty())      // only reachable when shouldStop is set: queue drained, exit
                return;

            std::function<void()> task{ std::move(tasks.front()) };
            tasks.pop();

            lck.unlock();
            task();
            lck.lock();
        }
    }

    std::mutex mtx;
    std::condition_variable cv;
    std::queue<std::function<void()>> tasks;
    std::vector<std::thread> threads;
    bool shouldStop = false;
};

thread_pool::thread_pool(unsigned int threadCount)
    : m_state{ std::make_unique<state>(threadCount) }
{
}

thread_pool::~thread_pool() = default;

thread_pool::thread_pool(thread_pool&&) noexcept = default;
thread_pool& thread_pool::operator=(thread_pool&&) noexcept = default;

thread_pool::thread_pool(const thread_pool& other)
    : thread_pool{ other.size() }
{
}

thread_pool& thread_pool::operator=(const thread_pool& other)
{
    if (!m_state || size() != other.size())
        resize(other.size());

    return *this;
}

unsigned int thread_pool::size() const noexcept
{
    return m_state ? static_cast<unsigned int>(m_state->threads.size()) : 0u;
}

void thread_pool::resize(unsigned int threadCount)
{
    // New state first (strong guarantee); the old one drains its queue and joins as it is destroyed.
    m_state = std::make_unique<state>(threadCount);
}

void thread_pool::deploy(std::function<void()> task)
{
    {
        std::lock_guard<std::mutex> lck{ m_state->mtx };
        m_state->tasks.push(std::move(task));
    }
    m_state->cv.notify_one();
}

void thread_pool::parallel_for(std::size_t count, const std::function<void(std::size_t)>& fn)
{
    if (count == 0)
        return;

    if (size() == 0)
    {
        for (std::size_t i = 0; i < count; ++i)
            fn(i);
        return;
    }

    // Lives on this stack frame; safe because we do not return until every task is finished with it.
    struct batch
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::size_t remaining;
    } pending;
    pending.remaining = count;

    for (std::size_t i = 0; i < count; ++i)
        deploy([&pending, &fn, i] {
            fn(i);

            std::lock_guard<std::mutex> lck{ pending.mtx };
            if (--pending.remaining == 0)
                pending.cv.notify_one();    // notified while locked, so the waiter cannot return early
        });

    std::unique_lock<std::mutex> lck{ pending.mtx };
    pending.cv.wait(lck, [&pending] { return pending.remaining == 0; });
}