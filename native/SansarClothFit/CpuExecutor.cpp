// SPDX-License-Identifier: Apache-2.0
#include "CpuExecutor.h"
#include "SpeedProfile.h"
#include "../thread_priority.h"
#include <algorithm>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <immintrin.h>
#pragma comment(lib, "Synchronization.lib")
#endif
namespace SansarClothFit {
static void relaxCpu() {
#if defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}
CpuExecutor::CpuExecutor(uint32_t count, ThreadFactory factory) {
    if(count==0)count=recommendedThreads();
    if (count > 256)
        throw std::runtime_error("preview thread count must be 0 (auto) or 1..256");
    workers.reserve(count - 1);
    signals.reserve(count - 1);
    for(uint32_t i = 1; i < count; ++i)
        signals.emplace_back(std::make_unique<Signal>());
    try {
        for (uint32_t i = 0; i+1 < count; ++i)
            workers.push_back(factory ? factory([this,i]{work(i);}) : std::thread([this,i]{work(i);}));
    } catch (...) {
        stopping.store(true);
        for(uint32_t i = 0; i < workers.size(); ++i)wake(i);
        for(auto& w : workers)w.join();
        throw;
    }
}
uint32_t CpuExecutor::recommendedThreads() {
    // I1: sixteen total participants meet the small-mesh step target with
    // roughly half the 7950X's logical CPUs. Larger explicit budgets remain.
    return std::max(1u,std::min(16u,std::thread::hardware_concurrency()));
}
void CpuExecutor::wake(uint32_t id) {
    // Release publishes the immutable descriptor. A parked worker rechecks
    // this same epoch before sleeping, so a wake cannot be lost.
    signals[id]->epoch.fetch_add(1,std::memory_order_release);
    if(signals[id]->parked.load(std::memory_order_acquire)) {
#ifdef _WIN32
        WakeByAddressSingle(&signals[id]->epoch);
#else
        std::lock_guard<std::mutex> lock(parkMutex);parked.notify_all();
#endif
    }
}
CpuExecutor::~CpuExecutor() {
    stopping.store(true,std::memory_order_release);
    for(uint32_t i=0;i<workers.size();++i)wake(i);
    for(auto& w:workers)w.join();
}
void CpuExecutor::consume() {
    try {
        for(;;){
            auto first = next.fetch_add(grain, std::memory_order_relaxed);
            if(first >= end)break;
            for(auto i = first; i < first + std::min(grain, end - first); ++i)
                (*kernel)(i);
        }
    }catch(...){
        std::lock_guard<std::mutex> lock(errorMutex);
        if(!error)error = std::current_exception();
    }
}
void CpuExecutor::work(uint32_t id) {
    DesignBlender::ThreadPriority priority;
    auto& signal=*signals[id];uint32_t seen=0;
    for (;;) {
        for(unsigned spin=0;spin<2048&&signal.epoch.load(std::memory_order_acquire)==seen;++spin)relaxCpu();
        if(signal.epoch.load(std::memory_order_acquire)==seen) {
            signal.parked.store(true,std::memory_order_release);
#ifdef _WIN32
            while(signal.epoch.load(std::memory_order_acquire)==seen&&!stopping.load(std::memory_order_acquire))
                WaitOnAddress(&signal.epoch,&seen,sizeof(seen),INFINITE);
#else
            std::unique_lock<std::mutex> lock(parkMutex);
            parked.wait(lock,[&]{return stopping.load()||signal.epoch.load(std::memory_order_acquire)!=seen;});
#endif
            signal.parked.store(false,std::memory_order_release);
        }
        if(stopping.load(std::memory_order_acquire))return;
        seen=signal.epoch.load(std::memory_order_acquire);
        if(speedProfileEnabled()){SpeedScope profile(SpeedKernel::Worker);consume();}else consume();
        pending.fetch_sub(1,std::memory_order_acq_rel);
    }
}
void CpuExecutor::run(uint32_t a, uint32_t b, const std::function<void(uint32_t)>& f) {
    if(a>=b)return;
    // Up to 64 indices are coarse partition jobs in this solver. Larger ranges
    // are vertex kernels. Eight-index chunks balance irregular contact work
    // in cloth colors without reducing their participants to a handful.
    uint32_t minimum=b-a<=64?1u:8u;
    auto participants=std::min(uint32_t(workers.size()+1),std::max(1u,(b-a)/minimum));
    if(participants==1){for(auto i=a;i<b;++i)f(i);return;}
    // Borrow the callable through the joined dispatch; no std::function copy.
    kernel=&f;end=b;grain=std::max(minimum,(b-a)/(participants*4));error={};
    next.store(a,std::memory_order_relaxed);pending.store(participants-1,std::memory_order_relaxed);
    for(uint32_t i=0;i+1<participants;++i)wake(i);
    consume();
    while(pending.load(std::memory_order_acquire))relaxCpu();
    kernel=nullptr;if(error)std::rethrow_exception(error);
}
} // namespace SansarClothFit
