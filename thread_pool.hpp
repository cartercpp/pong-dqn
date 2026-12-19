#pragma once

#include <cstddef>
#include <functional>
#include <memory>

class thread_pool
{
public:

    //CONSTRUCTORS & STUFF

    explicit thread_pool(unsigned int threadCount);
    ~thread_pool();

    // Move: transfers the running workers. A moved-from pool may only be destroyed or assigned to
    // (parallel_for on one still works, serially, but deploy does not).
    thread_pool(thread_pool&&) noexcept;
    thread_pool& operator=(thread_pool&&) noexcept;

    // Copy: builds a NEW pool with the same thread count. Queued tasks are not copied.
    thread_pool(const thread_pool&);
    thread_pool& operator=(const thread_pool&);

    //METHODS & STUFF

    unsigned int size() const noexcept;
    void resize(unsigned int);
    void deploy(std::function<void()>);

    // Calls fn(0), fn(1), ..., fn(count - 1) spread across the workers and BLOCKS until every
    // call has finished, so fn may safely capture locals by reference. With no workers the calls
    // run serially on the calling thread. Do not call this from inside a task of the same pool.
    void parallel_for(std::size_t count, const std::function<void(std::size_t)>& fn);

private:

    struct state;
    std::unique_ptr<state> m_state;
};