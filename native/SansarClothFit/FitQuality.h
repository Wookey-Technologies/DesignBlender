// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

namespace SansarClothFit {
enum class FitOutcome : uint8_t { Recovering, Simulating, UsableWithWarnings, BrokenInput };
enum class FitWarningCode : uint8_t {
    Burial, BodyCrossing, SelfCrossing, UncertainShellSign, Stretch,
    DetachedPin, ConflictingPin, SeamResidual, LayerResidual, WorkCap, PendingAudit
};
struct FitWarning {
    static constexpr uint32_t maxPrimitiveIds = 8;
    FitWarningCode code{};
    uint32_t count = 0; // UINT32_MAX means Pending.
    float depth = 0; // Metres, or stretch ratio for Stretch.
    uint32_t primitiveIds[maxPrimitiveIds]{}, primitiveCount = 0;
    float localAabb[6]{};
    bool hasBounds = false;
};
struct FitQuality {
    static constexpr uint32_t maxWarnings = 8;
    FitOutcome outcome = FitOutcome::Recovering;
    bool canAccept = false, qualityClean = false, auditComplete = false, truncated = false;
    uint64_t generation = 0;
    uint32_t warningCount = 0;
    FitWarning warnings[maxWarnings]{};

    FitWarning* warning(FitWarningCode code) {
        for (uint32_t i = 0; i < warningCount; ++i)
            if (warnings[i].code == code) return &warnings[i];
        if (warningCount == maxWarnings) {
            truncated = true;
            return nullptr;
        }
        auto& result = warnings[warningCount++];
        result.code = code;
        return &result;
    }
    void witness(FitWarning& warning, uint32_t id, double x, double y, double z) {
        if (id != UINT32_MAX) {
            const auto end = warning.primitiveIds + warning.primitiveCount;
            if (std::find(warning.primitiveIds, end, id) == end) {
                if (warning.primitiveCount == FitWarning::maxPrimitiveIds) truncated = true;
                else warning.primitiveIds[warning.primitiveCount++] = id;
            }
        }
        const float p[] = {float(x), float(y), float(z)};
        for (unsigned i = 0; i < 3; ++i) {
            warning.localAabb[i] = warning.hasBounds ? std::min(warning.localAabb[i], p[i]) : p[i];
            warning.localAabb[i + 3] = warning.hasBounds ? std::max(warning.localAabb[i + 3], p[i]) : p[i];
        }
        warning.hasBounds = true;
    }
    void workCapped() {
        if(auto* record=warning(FitWarningCode::WorkCap))record->count=1;
        qualityClean=false;
    }
    void pending(FitWarningCode code) {
        if (auto* record = warning(code)) record->count = UINT32_MAX;
        pending();
    }
    void pending() {
        auditComplete = false;
        qualityClean = false;
        if (auto* record = warning(FitWarningCode::PendingAudit)) record->count = UINT32_MAX;
    }
};
} // namespace SansarClothFit
