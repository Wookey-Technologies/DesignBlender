// SPDX-License-Identifier: Apache-2.0
// Newton reference: 1a7c55167183dca71b3ad3b33c3d5ab8354b54b3, Apache-2.0.
#pragma once
#include "OgcContact.h"
namespace SansarClothFit {
enum class BoundMode { Spherical, Planar };
struct DatResult {
    std::vector<double> fractions;
    std::vector<double> regionFractions;
    uint32_t limited = 0, uncertified = 0;
};
struct DatWorkspace {
    struct Partition { std::vector<double> fractions, radius; std::vector<uint32_t> touched; uint32_t uncertified=0; };
    std::vector<Partition> partitions;
};
// The same two sets of corners and separation reserve apply to the
// per-vertex bounds, a coupled weld and the final displacement check.
struct DatPair {
    std::array<uint32_t,4> ids;
    unsigned positive;
    double activation;
    DatPair(const Topology&,const ContactBatch&,const Candidate&);
    double gap(const std::array<double,4>& supports, double& minus) const;
    double reserve(const Topology&,const ContactBatch&,double gap,bool skinCertified=false) const;
};
// Fixed half-spaces and query-band ball, relative to ONE detection anchor.
// Each vertex owns its constraints; color proposals consume remaining slack.
struct PreparedDat {
    struct Plane { Vec3 normal; double slack; uint32_t pairIndex = invalidId; };
    struct Entry { uint32_t vertex;Plane plane; };
    struct Partition {
        std::vector<Entry> entries;
        std::vector<uint32_t> counts, frozen;
        uint32_t uncertified = 0;
    };
    std::vector<Partition> partitions;
    Soa3 reference;
    std::vector<uint32_t> offsets;
    std::vector<Plane> planes;
    std::vector<uint8_t> frozen;
    std::vector<uint8_t> hasCandidate;
    std::vector<double> vertexRadius;
    double radius = 0;
    double floorZ = -std::numeric_limits<double>::infinity();
    double floorGamma = .85;
    uint32_t uncertified = 0;
    bool pruneBallPlanes = true; // diagnostic parity switch; never changes the ball
    bool bodySkinCertified = false; // fixed-body offset retained by this epoch's planes and ball
    double boundRadius(uint32_t v) const { return v < vertexRadius.size() ? vertexRadius[v] : radius; }
    void prepare(const Topology&, const Soa3&, const ContactBatch&, double gamma = .85,
                 const std::vector<uint32_t>& movingColliders = {}, const Soa3* intent = nullptr,
                 const ContactExecutor& executor = {});
    double fraction(uint32_t vertex, Vec3 current, Vec3 proposal, uint32_t* cause = nullptr) const;
    // Epoch reuse requires the current endpoint inside its original certificate.
    bool contains(uint32_t vertex, Vec3 current) const;
    // Shape the proposal inside the SAME epoch certificate before scalar DAT.
    // Bounds closing normals without scalar suppression of the whole tangent.
    // The final fraction certifies every original plane and the query ball.
    Vec3 project(uint32_t vertex, Vec3 current, Vec3 proposal, uint32_t* cause = nullptr,
                 const Mat3* newtonMetric = nullptr) const;
};
// Explicit epoch reference + TOTAL intended displacement since that reference.
// Reduction order is canonical candidate order, no mutable shared refresh flag.
DatResult truncate(const Topology&, const Soa3& reference, const Soa3& totalDisplacement, const ContactBatch&,
                   BoundMode, double gamma = .85, bool commonFraction = false,
                   const ContactExecutor& executor = {}, DatWorkspace* workspace = nullptr);
} // namespace SansarClothFit
