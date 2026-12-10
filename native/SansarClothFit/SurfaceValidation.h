// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Topology.h"
#include "Bvh.h"
#include "FitQuality.h"
#include <functional>
#include <memory>
namespace SansarClothFit {
// Scene-owned stage storage. Topology stays immutable until recook; geometry
// updates refit boxes and moments, retaining frozen-body moments for cloth moves.
struct SurfaceWorkspace {
    Soa3 positions;
    Bvh tree, solidTree;
    std::vector<std::vector<uint8_t>> wornNodes;
    std::unique_ptr<BodyWinding> moments;
    std::vector<Vec3> wornNormals;
    std::vector<uint8_t> wornDecidable;
    // Exact-key reuse only: all solid geometry and this query point must be
    // unchanged. Moving points still receive the full certified classifier.
    Soa3 insidePoints;
    std::vector<uint8_t> insideKnown, insideResult;
    bool layerDirty = true;
    const Topology* anchor = nullptr;
    bool dirty = false, activeOnly = true;
    void update(const Topology&, const Soa3&);
    const BodyWinding& winding(const Topology&);
    bool outsideWornLayers(const Topology&,const Soa3&,std::string&,
        const std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>& = {});
};
enum class CheckPhase { Transformed, Target, Seed, CoreContainment, Guess, Color, Tool, Body, Epoch, Final, FitAudit, StrictFinal };
enum class FitMeasure : uint8_t {
    Burial, BodyCrossing, SelfCrossing, LayerCrossing, Clearance, LayerOrder,
    Seam, Pin, Stretch, ShellSign
};
struct SurfaceCheck {
    uint16_t pendingMeasures = 0;
    void markPending(FitMeasure measure, FitWarningCode warning) {
        pendingMeasures |= uint16_t(1) << unsigned(measure);
        auditComplete = false;
        quality.pending(warning);
    }
    bool isPending(FitMeasure measure) const {
        return (pendingMeasures & (uint16_t(1) << unsigned(measure))) != 0;
    }
    bool valid = true;
    // Set only by an oracle that identified every refusal as an order/band warning.
    bool warningOnlyFailure = false;
    uint32_t crossings = 0, inside = 0, ambiguous = 0, sweptAmbiguous = 0, clearanceDeficits = 0;
    uint32_t bodyCrossings = 0, selfCrossings = 0, layerCrossings = 0;
    uint32_t orderViolations = 0; // separate from solid inside features
    double maxDeficit = 0, maxInsideDepth = 0, maxOrderDepth = 0;
    uint32_t seamResiduals = 0, pinResiduals = 0, stretchResiduals = 0;
    double maxSeamResidual = 0, maxPinResidual = 0, maxStretchResidual = 0;
    bool improves(const SurfaceCheck& incumbent) const;
    FitQuality quality;
    bool auditComplete = false;
    uint32_t proper = 0, coplanar = 0, witnessMeshA = invalidId, witnessMeshB = invalidId,
             witnessFaceA = invalidId, witnessFaceB = invalidId;
    uint64_t epoch = UINT64_MAX;
    CheckPhase phase = CheckPhase::Epoch;
    double minClearance = 1e100;
    uint32_t mesh = invalidId, vertex = invalidId;
    std::string region, reason;
    bool acceptable() const {
        return !crossings && !inside && !ambiguous && !sweptAmbiguous &&
            (valid || (warningOnlyFailure && (orderViolations || clearanceDeficits)));
    }
    bool certifiesStrictEndpoint() const {
        return phase==CheckPhase::StrictFinal && auditComplete && !pendingMeasures &&
            acceptable() && !bodyCrossings && !selfCrossings && !layerCrossings && !orderViolations;
    }
};
// Mandatory independent full-surface implementation supplied by harness/host.
// No OGC predicates or BVH are used by the bring-up checker.
using SurfaceValidator =
    std::function<SurfaceCheck(const Topology&, const Soa3& from, const Soa3& to, CheckPhase)>;
using SurfaceExecutor = std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>;
std::string approximateRegion(Vec3); // explicitly approximate, replace with S0a labels/cage
void validateElements(const Topology&, const Soa3&, bool activeOnly = false,
    const std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>& executor = {});
bool validElementPath(const Topology&, const Soa3&, const Soa3&, bool activeOnly = false,
    const std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>& executor = {});
double elementPathFraction(const Topology&, const Soa3& from, const Soa3& current,
                           uint32_t vertex, Vec3 proposal);
bool validPrescribedSelfPath(const Topology&,const Soa3& from,const Soa3& to,std::string* reason=nullptr);
bool validateCoreContainment(const Topology&, const Soa3& target, const Soa3& core, std::string&);
// scope: 0 all cloth-involving pairs, 1 selected surface, 2 collider
// element/solid-volume sanity only. Collider mutual crossings are permitted.
bool validateSeed(const Topology&, const Soa3&, std::string& reason, unsigned scope = 0, const SurfaceExecutor& = {}, SurfaceWorkspace* = nullptr);
// Runtime representation exclusion, not fresh-seed or quality acceptance.
// Contact inside its thickness activation band is allowed, but complete
// surfaces retain a positive 1 um numerical separation floor.
bool validateTargetExclusion(const Topology&, const Soa3&, std::string& reason, const SurfaceExecutor& = {}, SurfaceWorkspace* = nullptr);
// Private handoff retains positive separation; wear order is an oracle warning.
bool validatePushOutExclusion(const Topology&, const Soa3&, std::string& reason, const SurfaceExecutor& = {}, SurfaceWorkspace* = nullptr);
// Only selected/worn pairs and layer order; solid and collider-only crossings do not participate.
bool validateWornExclusion(const Topology&, const Soa3&, std::string& reason, const SurfaceExecutor& = {});
bool exactBodyCrossing(const std::array<Vec3,3>&, const std::array<Vec3,3>&);
struct ResidualBodyMask;
bool validateResidualSurface(const Topology&, const Soa3&, const ResidualBodyMask&, uint32_t& crossings,
                             std::string& reason, const SurfaceExecutor& = {}, SurfaceWorkspace* = nullptr);
bool validateRuntimeSurface(const Topology&, const Soa3&, std::string& reason, bool activeOnly = false, const SurfaceExecutor& = {}, SurfaceWorkspace* = nullptr);
} // namespace SansarClothFit
