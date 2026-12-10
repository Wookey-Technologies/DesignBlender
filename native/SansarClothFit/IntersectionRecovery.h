// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "FitWorkCheckpoint.h"
#include "VbdScene.h"

namespace SansarClothFit {
struct IntersectionRecoveryExpired {};

// Kept outside all physical snapshots. Rollback and worker yields never
// replenish the wall deadline or the shared substep balance.
class IntersectionRecoveryBudget {
    VbdScene& scene;

public:
    using Time = VbdScene::WorkClock::time_point;
    static constexpr double openingSeconds = 18, certificationSeconds = 2, legacySeconds = 1;
    static constexpr double repairReserveSeconds = 12;
    static constexpr uint32_t totalSteps = 900, legacySteps = 12, certificationSteps = 1;

    IntersectionRecoveryBudget(VbdScene& scene, bool enabled)
        : scene(scene), started(enabled ? now() : Time{}), active(enabled),
          deadline(started + duration(openingSeconds)), phaseDeadline(deadline - duration(certificationSeconds)),
          checkpoint(fitWork?fitWork->recovery:fitRecoveryCheckpoint), previous(checkpoint) {
        if (active) checkpoint={this,[](void* context) {
            static_cast<IntersectionRecoveryBudget*>(context)->check();
        }};
    }
    ~IntersectionRecoveryBudget() {
        if (!active) return;
        checkpoint = previous;
    }
    IntersectionRecoveryBudget(const IntersectionRecoveryBudget&) = delete;
    IntersectionRecoveryBudget& operator=(const IntersectionRecoveryBudget&) = delete;

    Time now() const {
        return scene.recoveryClockForTesting ? scene.recoveryWorkTime() : VbdScene::WorkClock::now();
    }
    double elapsed(Time since) const { return std::chrono::duration<double>(now() - since).count(); }
    void check() const {
        if (active && now() >= phaseDeadline) {
            expired_ = true;
            throw IntersectionRecoveryExpired{};
        }
    }
    bool openingExpired() const {
        if (active && now() >= deadline) {
            expired_ = true;
            return true;
        }
        return false;
    }
    double beginLegacy() {
        const auto start = now();
        const auto reserveStart = deadline - duration(certificationSeconds + repairReserveSeconds);
        phaseDeadline = std::min(reserveStart, start + duration(legacySeconds));
        return std::max(0., std::chrono::duration<double>(phaseDeadline - start).count());
    }
    void beginRepair(uint32_t legacyUsed) {
        used = legacyUsed;
        phaseDeadline = deadline - duration(certificationSeconds);
    }
    bool spendRepairStep() {
        check();
        if (used >= totalSteps - certificationSteps) {
            expired_ = true;
            return false;
        }
        ++used;
        return true;
    }
    void beginCertification() { phaseDeadline = deadline; }
    void endCertification() { phaseDeadline = deadline - duration(certificationSeconds); }
    bool canRepair() const {
        if (now() < phaseDeadline) return true;
        expired_ = true;
        return false;
    }
    bool exhausted() const { return expired_ || openingExpired() || used >= totalSteps - certificationSteps; }

    const Time started;
    const bool active;
private:
    static auto duration(double seconds) -> VbdScene::WorkClock::duration {
        return std::chrono::duration_cast<VbdScene::WorkClock::duration>(std::chrono::duration<double>(seconds));
    }
    const Time deadline;
    Time phaseDeadline;
    uint32_t used = 0;
    mutable bool expired_ = false;
    FitRecoveryCheckpoint& checkpoint;
    const FitRecoveryCheckpoint previous;
};
}
