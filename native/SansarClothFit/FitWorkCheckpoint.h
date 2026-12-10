// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cstdint>

namespace SansarClothFit {
struct FitRecoveryCheckpoint {
    void* context = nullptr;
    void (*check)(void*) = nullptr;
};
// Only the calling worker can suspend. Parallel kernels retain their original
// dispatch and reduction order.
struct FitWorkCheckpoint {
    void* context;
    void (*yield)(void*, bool);
    std::chrono::steady_clock::duration* suspended;
    const bool* discarded;
    FitRecoveryCheckpoint recovery;
};
inline thread_local FitWorkCheckpoint* fitWork = nullptr;
inline thread_local FitRecoveryCheckpoint fitRecoveryCheckpoint;
inline bool fitWorkDiscarded() { return fitWork && *fitWork->discarded; }
inline const FitRecoveryCheckpoint& fitRecoveryDeadline() {
    return fitWork?fitWork->recovery:fitRecoveryCheckpoint;
}
inline void fitCheckRecoveryDeadline() {
    const auto& recovery=fitRecoveryDeadline();
    if (recovery.check) recovery.check(recovery.context);
}

// Bookkeeping and presentation are outside the physical recovery work cap.
struct FitWorkExclusion {
    using Clock = std::chrono::steady_clock;
    Clock::duration* excluded;
    Clock::time_point began;
    explicit FitWorkExclusion(Clock::duration* excluded)
        : excluded(excluded), began(excluded?Clock::now():Clock::time_point{}) {}
    ~FitWorkExclusion() { if(excluded)*excluded+=Clock::now()-began; }
};

inline void fitCheckpoint(bool substep = false) {
    const auto* work=fitWork;
    if (work) {
        FitWorkExclusion bookkeeping(work->suspended);
        work->yield(work->context,substep);
    }
    fitCheckRecoveryDeadline();
}
inline void fitScanCheckpoint(uint64_t cursor) {
    if ((cursor & 255) == 0) fitCheckpoint();
}
inline auto fitWorkTime() {
    const auto now = std::chrono::steady_clock::now();
    return fitWork ? now - *fitWork->suspended : now;
}

// Separate from numerical exceptions. A discarded pass is never a failed fit.
struct FitWorkDiscarded {};
}
