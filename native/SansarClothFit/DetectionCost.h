// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <array>
#include <chrono>
#include <cstdlib>
#include <thread>
namespace SansarClothFit {
// Opt-in, partition-owned diagnostics. No atomics or shared writes in a query.
inline bool detectionCostEnabled() {
    static const bool enabled=std::getenv("SANSAR_CLOTH_GATHER_DETAIL")!=nullptr;
    return enabled;
}
struct DetectionCost {
    uint64_t worker=0,wall=0,query=0,closest=0,rest=0,plane=0,ogc=0;
    uint64_t queries=0,nodes=0,capacityGrowth=0,capacityBytes=0;
};
inline thread_local std::array<DetectionCost,64> detectionCosts{};
struct DetectionCostScope {
    uint64_t& total;
    std::chrono::steady_clock::time_point start;
    bool enabled;
    explicit DetectionCostScope(uint64_t& value):total(value),enabled(detectionCostEnabled()) {
        if(enabled)start=std::chrono::steady_clock::now();
    }
    ~DetectionCostScope(){if(enabled)total+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count());}
};
}
