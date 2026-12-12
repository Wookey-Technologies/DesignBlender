// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <atomic>
#include <memory>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
namespace SansarClothFit {
// Bounded preview executor. Host adapters can instead provide ParallelFor.
// Single submitting thread; jobs join before returning. Caller shares chunks.
class CpuExecutor {
  public:
    using ThreadFactory = std::function<std::thread(std::function<void()>)>;
    explicit CpuExecutor(uint32_t threads = 1, ThreadFactory factory = {});
    static uint32_t recommendedThreads();
    uint32_t threadCount() const { return uint32_t(workers.size()) + 1; }
    ~CpuExecutor();
    CpuExecutor(const CpuExecutor&) = delete;
    CpuExecutor& operator=(const CpuExecutor&) = delete;
    void run(uint32_t begin, uint32_t end, const std::function<void(uint32_t)>&);

  private:
    std::vector<std::thread> workers;
    struct alignas(64) Signal { std::atomic<uint32_t> epoch{0}; std::atomic<bool> parked{false}; };
    std::vector<std::unique_ptr<Signal>> signals;
    std::mutex errorMutex, parkMutex;
    std::condition_variable parked;
    const std::function<void(uint32_t)>* kernel = nullptr;
    alignas(64) std::atomic<uint32_t> next{0};
    alignas(64) std::atomic<uint32_t> pending{0};
    uint32_t end = 0, grain = 1;
    std::atomic<bool> stopping{false};
    std::exception_ptr error;
    void work(uint32_t id);
    void consume();
    void wake(uint32_t id);
};
} // namespace SansarClothFit
