// SPDX-License-Identifier: Apache-2.0
// Changed for DesignBlender: see native/README.md.
#pragma once
#include "FabricModel.h"
#include <string>
namespace SansarClothFit {
struct Topology;
class Bvh;
// Both sides run in corresponding authored direction. Reverse B explicitly
// when importing opposite boundary winding; no nearest-position matching.
struct SeamChain {
    std::string name;
    std::vector<uint32_t> a, b;
    double gap = 0, stiffness = 100000, compliance = 0, bending = .0002;
    double restAngle = 0; // signed dihedral radians along a, with a's opposite corner before b's
    bool distributed = false; // stiffness N/m^2 times dual boundary length m; otherwise N/m
    // Legacy v1 explicitly authored each sample pair. Retain that piecewise
    // arclength correspondence even when the two rest edge lengths differ.
    bool pairedSamples = false;
    bool closed = false; // periodic boundary; no repeated endpoint particle
    bool closedByWeld = false; // its ends met at another seam, so measure within each panel
    bool endsSewn = false; // open, but ordinary seams join its two ends on both sides
    bool permanent = false; // interior joins remain separate sheets
    bool joinsLayers = false;
    unsigned surfaceSide = 2; // supporting side, chosen from interior edges
    double side = 0; // sign of a-b along the supporting front; zero chooses the starting side
};
struct Stitch {
    std::array<uint32_t,4> vertices{invalidId,invalidId,invalidId,invalidId};
    std::array<double,4> weights{};
    uint32_t chain = 0;
    double closingRate = 1;
    double gap = 0, initialGap = 0, stiffness = 0;
    Vec3 initialDifference{};
    std::array<uint32_t,4> surface{invalidId,invalidId,invalidId,invalidId};
    double side = 0, surfaceSign = 1;
    // Keep open edges distinct until welding. Checks use the authored gap.
    double targetGap(double progress) const {
        double target=std::max(gap,.0002);
        if(initialGap>target)progress=std::min(1.,closingRate*progress);
        return initialGap*(1-progress)+target*progress;
    }
};
struct SurfaceStitchRow {
    std::array<uint32_t,8> vertices;
    std::array<Vec3,8> gradient;
    double residual = 0;
};
std::array<SurfaceStitchRow,3> surfaceStitchRows(const Stitch&, const Soa3&, double progress,
                                               uint32_t moved = invalidId, Vec3 target = {});
Vec3 surfaceStitchNormal(const Stitch&, const Soa3&);
struct HingeSide {
    uint32_t face, corner; // edge from corner to the following corner
};
struct SeamHinge {
    // Four virtual corners, up to ten physical DoFs (barycentric N:M edges).
    std::array<uint32_t,10> vertices{};
    std::array<std::array<double,10>,4> weights{};
    std::array<HingeSide,2> sides{};
    std::array<double,2> fractions{}; // part of each boundary edge in this interval
    BendMaterial material;
    BendWeight bend;
    double designedGap = 0;
    uint32_t chain = 0;
    void reweight(const Soa3& rest,double angle,const std::vector<std::array<Vec3,3>>& panels = {});
};
struct SeamGap {
    std::string name;
    double designed = 0, actualP95 = 0, actualMax = 0, errorP95 = 0, errorMax = 0;
    uint32_t stitches = 0;
};
bool seamHingeGeometry(const SeamHinge&, const Soa3&, std::array<Vec3,4>&);
double stitchEnergy(const Stitch&, const Soa3&, double restGap, double stiffness);
void stitchBlock(const Stitch&, uint32_t, const Soa3&, double restGap, double stiffness, Vec3&, Mat3&);
class SeamModel {
  public:
    // Temporary targets for sewing underneath a return fold. Rebuilt
    // with the topology, so snapshots retain the same construction path.
    struct FoldGuide {
        uint32_t anchor=invalidId;
        Vec3 along,radius,tangent,slide;
        double travel=0;
        bool retract=false;
        double bandStiffness=0;
    };
    std::vector<FoldGuide> folds;
    Csr lifted;
    std::vector<uint8_t> guidedChains;
    std::vector<uint32_t> guidedJunctions;
    bool watchFolds=false, balanceLift=false;
    bool guideFolds(const Topology&,const Soa3&,const Bvh&);
    std::vector<uint32_t> straightStitches;
    struct LiningGuide {
        uint32_t vertex, anchor, chain;
        Vec3 start, direction;
        double travel;
    };
    std::vector<LiningGuide> liningGuides;
    void findStraightStitches(const Soa3& arrangement);
    void balanceGuess(const std::vector<double>& pins,Soa3& guess) const;
    void guideGuess(const Soa3& seed,const Soa3& x,const std::vector<double>& pins,Soa3& guess) const;
    void guideBlock(uint32_t,const Soa3& seed,const Soa3& previous,Vec3 point,Vec3&,Mat3&) const;
    std::vector<SeamChain> chains;
    std::vector<Stitch> stitches;
    std::vector<SeamHinge> bends;
    Csr participation, bendParticipation;
    double progress = 0, duration = 1.5, stiffnessScale = 1;
    void cook(Topology&, const Soa3& rest, const Soa3& arrangement, bool preclosedFit = false,
              const std::vector<std::array<Vec3,3>>& panels = {});
    void reweightStitches(const Topology&, const Soa3& rest, const std::vector<std::array<Vec3,3>>& panels = {});
    void block(uint32_t, const Soa3&, Vec3&, Mat3&) const;
    double energy(const Soa3&) const;
    double surfaceEnergy(uint32_t, const Soa3&, Vec3) const;
    std::vector<SeamGap> gaps(const Soa3&) const;
    Soa3 normals(const Topology&, const Soa3&) const;
};
} // namespace SansarClothFit
