// SPDX-License-Identifier: Apache-2.0
// Adapted equations/feasible regions from AnkaChan/Gaia (Apache-2.0)
// c229692045465a76233f9fba9197fb22bbfb3694; see NOTICE and port-map.json.
#pragma once
#include <functional>
#include "Bvh.h"
#include "Geometry.h"
namespace SansarClothFit {
using ContactExecutor = std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>;
enum class PairType : uint32_t { VertexFace, EdgeEdge, CapsuleTriangle };
struct Candidate {
    PairType type;
    uint32_t a, b;
    double distance;
    double gap = -1; // Precomputed sewn-rest activation; supplied batches recompute if unset.
};
// One read-only geometry record per unique contact. Signed weights match both
// forward and reverse participation. All writers are per-vertex, via CSR.
struct Contact {
    std::array<uint32_t, 4> vertices{};
    std::array<double, 4> weights{};
    Vec3 normal;
    Vec3 offset{}; // fixed analytic point or mesh body's skin-barrier inset
    double gap = 0, friction = 0, mollifier = 1;
    double laggedNormalLoad = -1; // N, frozen per collision epoch
    PairType type;
    uint32_t meshA = 0, meshB = 0, primitiveA = 0, primitiveB = 0, feature = 0;
    double supportArea = 1; // m^2 in the area-integrated scene profile; raw coupons default to 1
};
struct ContactBatch {
    struct DatPlane { Vec3 normal; std::array<double,4> supports; };
    // Prepared from the same binary64 closest features as the candidates.
    // A reference copy makes reuse safe for callers supplying a different frame.
    Soa3 datReference;
    std::vector<DatPlane> datPlanes;
    struct SewingSupport { std::array<uint32_t,4> vertices; std::array<double,4> weights; Vec3 normal; double gap; };
    std::vector<SewingSupport> sewingSupports;
    struct CapsulePair { uint32_t face, region; Vec3 normal; double supportGap, reserve; };
    std::vector<CapsulePair> capsulePairs;
    std::vector<double> capsuleGrowth;
    std::vector<Candidate> candidates;
    std::vector<Contact> contacts;
    Csr participation;
    double queryRadius = 0;
    double clearance = .0005; // Nominal band before same-garment sewn-rest scaling.
    double separationReserve = separationEpsilon;
    bool keepZeroGapReserve = false; // optional runtime numerical inset; private admission stays unchanged
    bool bodySkinCoverage = false; // complete fixed-solid vertex/face query coverage
};
// Private recovery may omit a registered crossing pair or temporarily lower
// its force band. A nonnegative return always retains the geometric DAT plane.
using ContactBandPolicy = std::function<double(PairType, uint32_t, uint32_t,
    double distance, double band, const ContactBatch::DatPlane&)>;
// Flat margined broadphase plus immutable rest gaps. Closest planes can be
// retained only when all four participants are unchanged; OGC stays fresh.
// A margin covers the combined motion of both queried primitives, across steps.
struct CandidateCache {
    struct Pairs {
        // Face rows have independent begin/end offsets when queries execute
        // spatially; edge rows retain their original consecutive offsets.
        std::vector<uint32_t> offsets, ends, ids;
        std::vector<double> gaps;
        std::vector<double> distances;
        std::vector<ContactBatch::DatPlane> planes;
        std::vector<uint8_t> sewn;
        void clear() { offsets.clear(); ends.clear(); ids.clear(); gaps.clear(); sewn.clear(); distances.clear(); planes.clear(); }
    };
    struct QueryKey {uint32_t code,vertex;bool operator<(const QueryKey& b) const {return code<b.code||(code==b.code&&vertex<b.vertex);} };
    struct Bucket { Pairs faces, edges; ContactBatch scratch;std::vector<QueryKey> queries; };
    struct QueryRow { uint32_t candidateBegin=0,candidateEnd=0,contactBegin=0,contactEnd=0; };
    std::vector<QueryRow> queryRows;
    std::vector<uint8_t> changed;
    struct SortKey { uint64_t key;uint32_t index;
        bool operator<(const SortKey& b) const {return key<b.key||(key==b.key&&index<b.index);} };
    std::vector<uint32_t> edgeCandidateBegin,edgeContactBegin,cursor;
    std::vector<SortKey> contactOrder,radixScratch;
    std::vector<Contact> sortedContacts;
    std::vector<std::vector<std::pair<Candidate,ContactBatch::DatPlane>>> restPlanes;
    std::vector<uint32_t> restVertexBase,restEdgeBase;
    std::vector<double> contactDegree;
    Soa3 anchor;
    Soa3 narrowReference;
    Soa3 materialReference;
    // Identical immutable query points share geometry work, never records.
    Soa3 fixedReference;
    std::vector<uint32_t> fixedVertexRepresentative;
    uint32_t fixedQueryDuplicateCount = 0;
    bool shareFixedQueries = true; // diagnostic parity switch
    bool fixedQueriesShared = false;
    bool pruneFixedBroadphase = true; // the existing query ball proves distant fixed pairs redundant
    bool fixedBroadphasePruned = false;
    bool narrowSewing = false;
    const Topology* source = nullptr;
    std::vector<MeshRange> meshes;
    std::vector<std::pair<uint32_t,uint32_t>> stitches;
    bool scaledRestGap = false;
    std::vector<Bucket> buckets;
    double radius = 0, clearance = 0;
    bool animated = false, activeOnly = false, restNear = false, valid = false;
};
bool vertexFeasible(Vec3, const Topology&, const Soa3&, uint32_t);
bool edgeFeasible(Vec3, const Topology&, const Soa3&, uint32_t);
ContactBatch detectContacts(const Topology&, const Soa3&, Bvh&, Bvh&, double queryRadius,
                            double clearance = 0.0005, bool animatedColliderPairs = false,
                            const ContactExecutor& executor = {}, bool activeOnly = false,
                            CandidateCache* cache = nullptr, ContactBatch* recycle = nullptr,
                            double preparedGamma = 0, double reserve = separationEpsilon,
                            const ContactBandPolicy* = nullptr, bool restNear = false);
void contactBlock(const Contact&, uint32_t vertex, const Soa3&, const Soa3& previous, double dt,
                  double stiffness, Vec3& force, Mat3& hessian);
void lagFriction(ContactBatch&, const Soa3&, double stiffness);
// Zero-gap geometric self bounds for rest-near pairs; no contact force is added.
// Pass the cache only immediately after detectContacts with the same geometry
// and clearance. Its rows replace the tree queries for this pass.
void appendRestNearSelfBounds(const Topology&,const Soa3&,const Bvh&,const Bvh&,ContactBatch&,const ContactExecutor& = {},CandidateCache* = nullptr);
double contactEnergy(const Contact&, const Soa3&, const Soa3& previous, double dt, double stiffness);
} // namespace SansarClothFit
