// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Topology.h"
#include <functional>
namespace SansarClothFit {
// The target is usable even when the registered proxy recipe cannot seed it.
struct CapsuleRecoveryUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct SurfaceWorkspace;
struct BoneCapsule {
    Vec3 a, b;
    double radius = .02;
    std::string name;
    bool operator==(const BoneCapsule& c) const { return a==c.a && b==c.b && radius==c.radius && name==c.name; }
};
struct BodyTrajectory {
    Soa3 seed, target;
    Soa3 nearestCore; // alternate unblended capsule projection, host diagnostics
    std::vector<uint32_t> vertices;
    uint64_t requestedRevision = 1;
    double acceptedProgress = 0, desiredProgress = 0;
    bool enabled = false;
    std::vector<uint32_t> owner, secondary;
    std::vector<double> blend, progress, desired;
    std::vector<std::string> regionNames;
    // Analytic union is the physical collider until exact target handoff. The
    // mapped point array is only the reversible linear trajectory driver.
    std::vector<BoneCapsule> capsuleSeed;
    std::vector<double> capsuleTargetRadius;
    bool targetContainedCapsules = false;
    std::vector<BoneCapsule> handoffCapsules;
    double handoffFromProgress = 0;
    bool cageHandoff = false;
    double cageRetainedFraction = 0;
    bool cageProgressFromCore = false; // warm progress retains the original core parameterization
    bool handoffByExclusion = false;
    Soa3 handoffPositions;
    bool analytic() const { return enabled && !capsuleSeed.empty() && !cageHandoff && !exact(); }
    std::vector<BoneCapsule> currentCapsules() const;
    void capture(const Topology&, const Soa3&, bool solidOnly = false);
    void initialize(const Soa3& proxy);
    void intend(const Soa3& current, double progressIncrement, Soa3& displacement);
    void accept(double fraction, Soa3& positions);
    void acceptRegions(const std::vector<double>& fractions, Soa3& positions);
    double residual(const Soa3&) const;
    bool exact() const { return enabled && acceptedProgress == 1; }
};
Soa3 deriveCapsuleCore(const Topology&, const Soa3&, std::vector<BoneCapsule>&,
                      BodyTrajectory&, bool jointProfile = false,
                      const std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>& executor = {},
                      SurfaceWorkspace* workspace = nullptr);
// Mesh-only practical core: connected axial-slice centroids, smoothed on the
// original topology. This is a PROPOSED proxy, never a certified medial axis.
// Owned full-surface and core-containment validation decides acceptance;
// independent checks observe it. Arbitrary rigs do not fabricate skeletons.
Soa3 deriveAxialCore(const Topology&, const Soa3& target, double sliceHeight = .04);
Soa3 deriveInnerOffsetCore(const Topology&, const Soa3& target, double offset);
} // namespace SansarClothFit
