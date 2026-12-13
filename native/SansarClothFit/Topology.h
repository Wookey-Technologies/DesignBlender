// SPDX-License-Identifier: Apache-2.0
// Changed for DesignBlender: optional triangle fabrics; see native/README.md.
#pragma once
#include "Numeric.h"
#include "ColliderPolicy.h"
#include <memory>
#include "SeamModel.h"
#include "FabricModel.h"
#include <string>
#include <type_traits>
namespace SansarClothFit {
using Triangle = std::array<uint32_t, 3>;
struct ColliderInput {
    ColliderPolicy policy = ColliderPolicy::LegacyRegistered;
    uint64_t bodyGeneration = 0, poseGeneration = 0;
    std::vector<ColliderFaceSource> faces;
    std::vector<ColliderSeam> seams;
    ColliderFaceSource faceSource(uint32_t mesh, uint32_t ordinal) const {
        return faces.empty() ? ColliderFaceSource{mesh, ordinal*3, 0, !seams.empty()} : faces[ordinal];
    }
};
struct ArbitraryCollider {
    ColliderInput input;
    std::vector<uint32_t> faceOrdinals, vertexOrdinals;
    uint32_t ignoredZeroArea = 0;
    bool sameSource(const ArbitraryCollider& other) const {
        return input.bodyGeneration == other.input.bodyGeneration &&
               input.poseGeneration == other.input.poseGeneration &&
               input.faces == other.input.faces && input.seams == other.input.seams &&
               faceOrdinals == other.faceOrdinals && vertexOrdinals == other.vertexOrdinals && ignoredZeroArea == other.ignoredZeroArea;
    }
};
struct MeshInput {
    std::vector<Vec3> positions, rest;
    std::vector<std::array<Vec3,3>> cornerRest; // optional sewn pattern rest
    std::vector<Triangle> triangles;
    std::vector<double> pins;
    std::vector<uint8_t> locked; // prescribed cloth, independent of temporary pin tools
    std::vector<double> pointMasses; // optional added kg per original point
    double density = .2, young = 15000, halfThickness = .0015, friction = .3, bending = .0002;
    double bodySkinOffset = 0; // raw coupons opt out; garment conversion supplies the fabric default
    std::string name;
    bool solid = false;
    ColliderInput collider;
    int32_t wornLayerSide = 1; // +1 worn UNDER selected cloth; -1 worn OVER it
    std::vector<SeamChain> seams;
    FabricParameters fabric;
    std::vector<FabricParameters> triangleFabrics; // empty => mesh fabric
    bool calibratedFabric = false;
    std::string fabricName = "legacy isotropic";
    std::vector<TriangleChart> charts; // empty => isotropic metric from v1 rest
    std::vector<double> foldAngles; // optional per cooked edge, radians
};
struct MeshRange {
    uint32_t vertexBegin = 0, vertexEnd = 0, faceBegin = 0, faceEnd = 0, edgeBegin = 0, edgeEnd = 0;
    uint32_t active = 0, solid = 0;
    int32_t wornLayerSide = 1;
    double halfThickness = 0, friction = 0;
    double bodySkinOffset = 0;
};
struct MeshTopologyDiagnostic {
    uint32_t boundaryEdges = 0, nonmanifoldEdges = 0, components = 0, orientationConflicts = 0;
};
static_assert(std::is_standard_layout<MeshRange>::value && std::is_trivially_copyable<MeshRange>::value,
              "kernel mesh records must remain flat POD data");
// Global indices are unique across meshes. Primitive identity includes mesh and
// type in contact keys; equal local IDs in different meshes cannot alias.
struct Topology {
    // Strict trajectory seed/target checks certify wear-order sides.
    // Private push-out handoff and runtime/final order are warnings.
    bool requireWornLayerOrder = true;
    bool outfit = false; // independent garments; keep the single-garment trajectory unchanged
    Soa3 contactRest; // Immutable material-space rest, never refitted/current positions.
    static constexpr double sewnRestContactScale = .5;
    bool scaledSewnRestGap = false; // S1.3i experiment, explicit opt-in only.
    Csr restStitches; // Local oriented stitch paths, including incident edge interiors.
    double restStitchRadius = 0;
    std::vector<uint32_t> faceA, faceB, faceC, faceMesh, edgeA, edgeB, edgeMesh, edgeOpp0, edgeOpp1,
        vertexMesh;
    std::vector<uint8_t> vertexLocked;
    bool movingVertex(uint32_t v) const { return meshes[vertexMesh[v]].active && !vertexLocked[v]; }
    bool movingFace(uint32_t f) const { return movingVertex(faceA[f]) || movingVertex(faceB[f]) || movingVertex(faceC[f]); }
    bool movingEdge(uint32_t e) const { return movingVertex(edgeA[e]) || movingVertex(edgeB[e]); }
    std::vector<MeshRange> meshes;
    std::vector<MeshTopologyDiagnostic> meshDiagnostics; // reported, not body admission gates
    std::vector<uint32_t> faceComponent; // one root vertex per connected shell
    std::vector<std::shared_ptr<const ArbitraryCollider>> arbitraryColliders;
    const ArbitraryCollider* arbitraryCollider(uint32_t mesh) const {
        return mesh < arbitraryColliders.size() ? arbitraryColliders[mesh].get() : nullptr;
    }
    std::vector<std::string> meshNames; // CPU diagnostics only, outside kernel records
    Csr neighbors, faces, vertexEdges, colors;
    Csr seamNeighbors; // Energy adjacency only; never panel-wide contact adjacency.
    std::vector<std::pair<uint32_t,uint32_t>> stitched;
    bool isStitched(uint32_t a,uint32_t b) const {
        return std::binary_search(stitched.begin(),stitched.end(),std::make_pair(a,b));
    }
    uint32_t add(const MeshInput&, bool active, Soa3& positions, Soa3& rest);
    double skinOffset(uint32_t a, uint32_t b) const {
        const auto& x=meshes[a];const auto& y=meshes[b];
        return x.active&&!y.active&&y.solid?x.bodySkinOffset:
               y.active&&!x.active&&x.solid?y.bodySkinOffset:0;
    }
    double contactBand(uint32_t a,uint32_t b,double clearance=.0005) const {
        return meshes[a].halfThickness+meshes[b].halfThickness+clearance+skinOffset(a,b);
    }
    void cook();
    Triangle face(uint32_t f) const { return {faceA[f], faceB[f], faceC[f]}; }
    void cookRestContacts();
    double vertexFaceContactGap(uint32_t v, Triangle face, double nominalGap) const;
    double edgeContactGap(uint32_t a, uint32_t b, uint32_t c, uint32_t d, double nominalGap) const;
  private:
    uint32_t addInPlace(const MeshInput&, bool, Soa3&, Soa3&);
};
} // namespace SansarClothFit
