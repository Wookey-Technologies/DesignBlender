// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "BodyTrajectory.h"
#include "OgcContact.h"
namespace SansarClothFit {
struct CapsuleTriangle {
    Vec3 cloth, axis;
    std::array<double,3> bary{};
    double distance = 0;
};
CapsuleTriangle closestCapsuleTriangle(const BoneCapsule&, const std::array<Vec3,3>&);
void appendCapsuleContacts(const Topology&, const Soa3&, const std::vector<BoneCapsule>&, ContactBatch&);
// One convex capsule owns each target facet. Distance to its segment is convex,
// so the maximum at the three vertices bounds the entire facet, including joints.
std::vector<double> capsuleEnvelope(const Topology&, const Soa3&, const std::vector<BoneCapsule>&,
    const ContactExecutor& = {});
// Lipschitz-certified radius along each axis; the whole capsule stays in skin.
std::vector<double> capsuleInscribedRadii(const Topology&, const Soa3&, const std::vector<BoneCapsule>&);
bool capsuleCoversTarget(const Topology&, const Soa3&, const std::vector<BoneCapsule>&);
bool validateCapsuleSeed(const Topology&, const Soa3&, const std::vector<BoneCapsule>&, std::string&,
    const ContactExecutor& = {}, SurfaceWorkspace* = nullptr);
} // namespace SansarClothFit
