// SPDX-License-Identifier: Apache-2.0
// Changed for DesignBlender: see native/README.md.
// Gaia c229692 VBDTriMeshStVK.cpp StVK membrane equations, Apache-2.0.
#pragma once
#include "Numeric.h"
#include <string>
namespace SansarClothFit {
// Added angular stiffness per metre of authored crease (N); see native/FOLDS.md.
constexpr double creaseStiffness = .075;
// Plane-stress membrane resultants (N/m), not 3D moduli (Pa).
// nuWeftWarp is transverse warp contraction under weft loading;
// reciprocity derives nuWarpWeft = nuWeftWarp * warp / weft.
struct FabricParameters {
    double weft = 30000, warp = 50000, shear = 120, nuWeftWarp = .2;
    double bendWeft = 2e-5; // physical flexural rigidity per unit width, N m
    double density = .2, friction = .3; // kg/m^2, dimensionless
    double bodySkinOffset = .0025; // m; particle/body clearance floor and OGC body-contact target inset
    double bendWarp = bendWeft, buckling = 0;
    double rigidityAcross(Vec3 edge) const;
    void validate() const;
};
// Two half-width supports bend in series; equal fabrics retain their rigidity.
inline double joinedRigidity(double a,double b) {
    return a==b?a:(a==0||b==0?0:2*a*b/(a+b));
}
FabricParameters fabricPreset(const std::string&);
struct BendMaterial {
    double rigidity = 0, buckling = 0;
};
inline BendMaterial joinedBend(BendMaterial a,BendMaterial b) {
    return {joinedRigidity(a.rigidity,b.rigidity),.5*(a.buckling+b.buckling)};
}
// A hinge yields past a fixed rest curvature. The moment is continuous
// and keeps a positive slope, even at maximum buckling.
struct BendWeight {
    double stiffness = 0, reduction = 0, limit = 0;
    static BendWeight fromRest(double stiffness,double span,double buckling,double crease);
    BendWeight scaled(double scale) const { return {stiffness*scale,reduction,limit}; }
    // The secant gives the moment divided by angle, a positive weight
    // for both the local solve and the coupled settling step.
    double effective(double delta) const {
        if(reduction==0||std::abs(delta)<=limit)return stiffness;
        return stiffness*(1-reduction*(1-limit/std::abs(delta)));
    }
    double energy(double delta) const {
        double e=.5*stiffness*delta*delta;
        if(reduction==0||std::abs(delta)<=limit)return e;
        double extra=std::abs(delta)-limit;
        return e-.5*stiffness*reduction*extra*extra;
    }
};
struct TriangleChart {
    std::array<Vec3,3> metric{}; // meters; x=weft, y=warp, z=0
    Vec3 weft{1,0,0}, warp{0,1,0}; // stored world frame for rest-metric resize
    bool operator==(const TriangleChart& c) const { return metric==c.metric && weft==c.weft && warp==c.warp; }
};
struct RestTriangle {
    double area = 0;
    std::array<double, 3> g0{}, g1{};
    double mu = 0, lambda = 0;
    double c00 = 0, c01 = 0, c11 = 0, shear = 0;
    double collapseStiffness = 0; // experimental guard; zero retains StVK
};
RestTriangle restTriangle(Vec3, Vec3, Vec3, double young, double poisson = .3);
RestTriangle restTriangle(const TriangleChart&, const FabricParameters&);
// C2 area-collapse barrier, inactive above J=0.25. Derivatives are with
// respect to dimensionless current/rest area J; gradient is dJ/dx.
struct MembraneAreaBarrier {
    double ratio=0, energy=0, first=0, second=0;
    std::array<Vec3,3> gradient{};
};
MembraneAreaBarrier membraneAreaBarrier(const RestTriangle&, const std::array<Vec3,3>&);
double membraneEnergy(const RestTriangle&, const std::array<Vec3, 3>&);
double maximumStretch(const RestTriangle&, const std::array<Vec3,3>&);
// The largest eigenvalue of F^T F is half its trace plus half the
// discriminant's square root. Leave near-limit cases to the full test.
inline bool withinStretch(Vec3 u,Vec3 v,double limit) {
    const double a=dot(u,u),b=dot(u,v),c=dot(v,v),room=2*limit*limit*(1-1e-9)-a-c;
    return room>=0&&(a-c)*(a-c)+4*b*b<=room*room;
}
// Active over-extension energy, with a positive Gauss-Newton block.
void stretchRecoveryBlock(const RestTriangle&, const std::array<Vec3,3>&, unsigned corner,
                          double limit, Vec3& force, Mat3& hessian);
// Spectral-norm sublevel along a single-corner chord; convex, no projection.
double stretchPathFraction(const RestTriangle&, const std::array<Vec3,3>&, unsigned corner,
                          Vec3 displacement, double limit);
void membraneBlock(const RestTriangle&, const std::array<Vec3, 3>&, unsigned corner, Vec3& force,
                   Mat3& hessian);
// Aggregate guide budget: 1% of the weakest local rest-membrane stiffness,
// with force limited to its response over 2% of a local material length.
struct RecoveryGuideBudget { double stiffness = 0, force = 0; };
RecoveryGuideBudget recoveryGuideBudget(const RestTriangle&, unsigned corner, double loading,
                                      double progress);
double spendRecoveryGuideBudget(std::vector<RecoveryGuideBudget>&, std::array<uint32_t,4> ids,
                               std::array<double,4> weights, double distance, double requested);
struct RecoveryGuideSpring { double energy = 0, stiffness = 0; };
RecoveryGuideSpring recoveryGuideSpring(double stiffness, double forceCap, double distance);
double dihedral(const std::array<Vec3,4>&, std::array<Vec3,4>* gradient = nullptr, unsigned gradientCorner = 4);
void bendingBlock(const std::array<Vec3,4>&, double restAngle, BendWeight,
                  unsigned corner, Vec3& force, Mat3& hessian, bool exactHessian = false,
                  double* energy = nullptr);
double bendingEnergy(const std::array<Vec3,4>&, double restAngle, BendWeight);
double bendingWeight(const std::array<Vec3,4>& rest, double rigidity, double& span);
} // namespace SansarClothFit
