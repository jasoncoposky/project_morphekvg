#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace morphekvg {

/**
 * @brief Lightweight header-only C++20 worker thread pool with graceful shutdown.
 */
class ThreadPool {
public:
    explicit ThreadPool(size_t threads = std::max<size_t>(2, std::thread::hardware_concurrency())) {
        const size_t n = threads == 0 ? 1 : threads;
        workers_.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    template <class F, class... Args>
    auto enqueue(F&& f, Args&&... args) -> std::future<std::invoke_result_t<F, Args...>> {
        using return_type = std::invoke_result_t<F, Args...>;
        auto task_fn = std::make_shared<std::decay_t<F>>(std::forward<F>(f));
        auto task = std::make_shared<std::packaged_task<return_type()>>(
            [task_fn, ... args = std::forward<Args>(args)]() mutable {
                return std::invoke(std::move(*task_fn), std::move(args)...);
            });
        std::future<return_type> res = task->get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                throw std::runtime_error("morphekvg::ThreadPool::enqueue on stopped pool");
            }
            tasks_.emplace_back([task]() { (*task)(); });
        }
        cv_.notify_one();
        return res;
    }

    void parallel_for(size_t first, size_t last, std::function<void(size_t, size_t)> fn) {
        if (last <= first || !fn) return;
        const size_t total = last - first;
        const size_t n = std::min(total, workers_.size());
        if (n <= 1 || is_worker_thread()) {
            fn(first, last);
            return;
        }
        const size_t chunk = (total + n - 1) / n;
        std::vector<std::future<void>> futs;
        futs.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t b = first + i * chunk;
            if (b >= last) break;
            const size_t e = std::min(last, b + chunk);
            futs.push_back(enqueue([&fn, b, e]() { fn(b, e); }));
        }
        for (auto& f : futs) f.get();
    }

    [[nodiscard]] size_t size() const noexcept { return workers_.size(); }

    [[nodiscard]] static bool is_worker_thread() noexcept { return tls_is_worker_; }

private:
    void worker_loop() {
        tls_is_worker_ = true;
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) break;
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            if (task) task();
        }
        tls_is_worker_ = false;
    }

    static inline thread_local bool tls_is_worker_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> tasks_;
    bool stop_{false};
    std::vector<std::thread> workers_;
};

} // namespace morphekvg
