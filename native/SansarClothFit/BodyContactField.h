// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Bvh.h"

namespace SansarClothFit {
enum class BodyContactKind : uint8_t { Shell, Volume };
enum class BodyContactSign : uint8_t { Uncertain, Outside, Inside };
enum class BodyContactConfidence : uint8_t { Unknown, Confident };

struct BodyContactSample {
    uint32_t face = invalidId;
    std::array<double,3> bary{};
    Vec3 point, normal;
    double unsignedDistance = 1e100;
    BodyContactSign sign = BodyContactSign::Uncertain;
    BodyContactConfidence confidence = BodyContactConfidence::Unknown;
    uint32_t component = invalidId;
    BodyContactKind kind = BodyContactKind::Shell;
    ColliderFaceSource source;
};

struct ColliderSeamEdge {
    Vec3 start, end;
    uint32_t face, corner, element;
    bool boundary, hasSourceVertexIds;
};
struct ColliderSeamMatch {
    uint32_t first, second;
};
struct ColliderSeamResult {
    std::vector<ColliderSeamMatch> matches;
    uint32_t openKeys = 0;
    bool capped = false;
};
double colliderSeamTolerance(const Aabb& bodyBounds);
ColliderSeamResult matchColliderSeams(const std::vector<ColliderSeamEdge>&, const Aabb& bodyBounds);

struct BodyContactDiagnostic {
    uint32_t ignoredZeroArea = 0, openEdges = 0, nonmanifoldEdges = 0;
    uint32_t windingRepairs = 0, contradictoryEdges = 0, shells = 0, volumes = 0;
    uint32_t stitchedPairs = 0, openSeamKeys = 0, seamWorkCapHits = 0;
    std::pair<uint32_t,uint32_t> crossing{invalidId,invalidId};
    bool crossingScanComplete = true;
};

// One immutable collision view for the current body topology, descriptor and
// evaluated pose. Rebuilt with the owner's BodyWinding on a fixed-body refit.
class BodyContactField {
  public:
    BodyContactField(const Topology&, const Soa3&, const Bvh&);
    BodyContactField(const BodyContactField&) = delete;
    BodyContactField& operator=(const BodyContactField&) = delete;
    bool inside(Vec3, uint32_t mesh) const;
    BodyContactSample query(Vec3, uint32_t mesh = invalidId, bool volumesOnly = false) const;
    Vec3 faceNormal(uint32_t face) const { return faces.at(face).normal; }
    BodyContactSample sampleFace(uint32_t face, Vec3, Vec3 shellSide = {}) const;
    BodyContactSample sampleFaceOriented(uint32_t face, Vec3, Vec3 shellSide = {}) const;
    bool isOrientedShell(uint32_t component) const {
        return component < components.size() && components[component].orientedShell;
    }
    const BodyContactDiagnostic& diagnostics() const { return diagnostic; }

  private:
    struct Face {
        uint32_t component = invalidId;
        ColliderFaceSource source;
        Vec3 normal;
        std::array<Vec3,3> edgeNormals{}, vertexNormals{};
    };
    struct Component {
        Aabb bounds;
        uint32_t windingMesh = invalidId;
        uint32_t bodyMesh = invalidId;
        double boundaryTolerance = 0;
        bool orientedShell = false;
    };
    const Topology& topology;
    const Soa3& positions;
    const Bvh& tree;
    std::vector<Face> faces;
    std::vector<Component> components;
    std::vector<std::vector<uint32_t>> componentsByMesh;
    BodyContactDiagnostic diagnostic;
    Topology oriented;
    Bvh volumeTree;
    std::unique_ptr<BodyWinding> winding;
    void build();
    void findCrossing();
    BodyContactSign classifyVolume(Vec3, const Component&) const;
};
} // namespace SansarClothFit
