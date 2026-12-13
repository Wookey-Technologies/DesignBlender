// SPDX-License-Identifier: Apache-2.0
// Adapted from Gaia Modules/VBDCloth/VBDTriMeshStVK.cpp::greenStrain,
// accumlateStVKForceAndHessian (c229692045465a76233f9fba9197fb22bbfb3694).
// Copyright AnkaChan/Gaia contributors; Apache-2.0. Own compact derivative
// evaluation; active rest-dihedral bending uses a positive Gauss-Newton block.
#include "FabricModel.h"
#include "SpeedProfile.h"
namespace SansarClothFit {
namespace {
// Three-variable second-order jets give the exact local angle curvature.
// Flat POD arithmetic; no numerical differentiation or per-element allocation.
struct Jet { double v=0;Vec3 g{};Mat3 h{};Jet()=default;Jet(double value):v(value){} };
Jet operator+(Jet a,const Jet& b){a.v+=b.v;a.g+=b.g;for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)a.h.a[i][j]+=b.h.a[i][j];return a;}
Jet operator-(Jet a,const Jet& b){a.v-=b.v;a.g=a.g-b.g;for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)a.h.a[i][j]-=b.h.a[i][j];return a;}
Jet operator*(const Jet& a,const Jet& b){Jet r(a.v*b.v);r.g=a.g*b.v+b.g*a.v;
    for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)r.h.a[i][j]=a.h.a[i][j]*b.v+b.h.a[i][j]*a.v+a.g[i]*b.g[j]+b.g[i]*a.g[j];return r;}
Jet unary(const Jet& a,double v,double d,double dd){Jet r(v);r.g=a.g*d;
    for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)r.h.a[i][j]=d*a.h.a[i][j]+dd*a.g[i]*a.g[j];return r;}
Jet inverse(const Jet& a){return unary(a,1/a.v,-1/(a.v*a.v),2/(a.v*a.v*a.v));}
Jet squareRoot(const Jet& a){double v=std::sqrt(a.v);return unary(a,v,.5/v,-.25/(a.v*v));}
using JVec=std::array<Jet,3>;
JVec sub(const JVec& a,const JVec& b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
Jet jdot(const JVec& a,const JVec& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
JVec jcross(const JVec& a,const JVec& b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
JVec normalized(const JVec& a){auto scale=inverse(squareRoot(jdot(a,a)));return {a[0]*scale,a[1]*scale,a[2]*scale};}
Mat3 angleCurvature(const std::array<Vec3,4>& x,unsigned corner){std::array<JVec,4> p;
    for(unsigned c=0;c<4;++c)for(unsigned i=0;i<3;++i){p[c][i]=Jet(x[c][i]);if(c==corner)p[c][i].g[i]=1;}
    auto e=sub(p[1],p[0]),a=sub(p[2],p[0]),b=sub(p[3],p[0]);auto n=normalized(jcross(e,a)),m=normalized(jcross(b,e));
    Jet s=jdot(normalized(e),jcross(n,m)),c=jdot(n,m);double r2=s.v*s.v+c.v*c.v,r4=r2*r2;
    double ds=c.v/r2,dc=-s.v/r2,dss=-2*s.v*c.v/r4,dcc=-dss,dsc=(s.v*s.v-c.v*c.v)/r4;Mat3 h;
    for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)h.a[i][j]=ds*s.h.a[i][j]+dc*c.h.a[i][j]+
        dss*s.g[i]*s.g[j]+dcc*c.g[i]*c.g[j]+dsc*(s.g[i]*c.g[j]+c.g[i]*s.g[j]);return h;
}
}
void FabricParameters::validate() const {
    if(!std::isfinite(bodySkinOffset)||bodySkinOffset<0||bodySkinOffset>.01)
        throw std::runtime_error("body skin offset outside [0,10] mm");
    for(auto v:{weft,warp,shear})if(!std::isfinite(v)||v<=0||v>1e12)
        throw std::runtime_error("invalid SI membrane resultant");
    double reciprocal=nuWeftWarp*warp/weft;
    if(!std::isfinite(nuWeftWarp)||!std::isfinite(reciprocal)||1-nuWeftWarp*reciprocal<1e-6)
        throw std::runtime_error("non-positive orthotropic compliance domain");
    for(double rigidity:{bendWarp,bendWeft})if(!std::isfinite(rigidity)||rigidity<0||rigidity>1e9)
        throw std::runtime_error("invalid bending stiffness");
    if(!std::isfinite(buckling)||buckling<0||buckling>1)throw std::runtime_error("buckling outside [0,1]");
    if(!std::isfinite(density)||density<=0||density>10000||
       !std::isfinite(friction)||friction<0||friction>2)throw std::runtime_error("invalid SI fabric parameters");
}
double FabricParameters::rigidityAcross(Vec3 edge) const {
    if(bendWarp==bendWeft)return bendWeft;
    // Curvature runs across the hinge. In (weft, warp), its normal is (-y, x).
    double x2=edge.x*edge.x,y2=edge.y*edge.y;
    if(!(x2+y2>0))throw std::runtime_error("missing grain direction at bending hinge");
    return (bendWarp*x2+bendWeft*y2)/(x2+y2);
}
BendWeight BendWeight::fromRest(double cloth,double span,double buckling,double crease) {
    // Span is the two rest areas divided by edge length. Only the cloth
    // yields. A pressed fold keeps all of its extra angular stiffness.
    constexpr double yieldCurvature=32; // inverse meters
    double stiffness=cloth+crease;
    double reduction=stiffness>0?.98*buckling*(cloth/stiffness):0;
    return {stiffness,reduction,yieldCurvature*span};
}
FabricParameters fabricPreset(const std::string& name) {
    if(name=="COTTON")return {30000,50000,120,.2,2e-5,.2,.3};
    if(name=="SILK")return {18000,25000,40,.2,2e-6,.08,.15};
    if(name=="JERSEY")return {1200,1800,80,.25,8e-6,.18,.35};
    if(name=="DENIM")return {80000,120000,450,.2,3e-4,.4,.4};
    if(name=="LEATHER")return {100000,100000,20000,.3,1e-3,.6,.5};
    throw std::runtime_error("unknown SI fabric preset");
}
RestTriangle restTriangle(const TriangleChart& chart,const FabricParameters& p) {
    p.validate();const auto& x=chart.metric;
    for(auto v:x)if(!finite(v)||std::abs(v.z)>1e-12||std::max(std::abs(v.x),std::abs(v.y))>10000)
        throw std::runtime_error("unsupported metric chart");
    Vec3 a=x[1]-x[0],b=x[2]-x[0];double det=a.x*b.y-a.y*b.x;
    if(!std::isfinite(det)||std::abs(det)<1e-16)throw std::runtime_error("degenerate metric chart");
    RestTriangle r;r.area=std::abs(det)*.5;
    r.g0={(a.y-b.y)/det,b.y/det,-a.y/det};r.g1={(b.x-a.x)/det,-b.x/det,a.x/det};
    double denominator=1-p.nuWeftWarp*p.nuWeftWarp*p.warp/p.weft;
    r.c00=p.weft/denominator;r.c11=p.warp/denominator;r.c01=p.nuWeftWarp*p.warp/denominator;r.shear=p.shear;
    for(auto g:r.g0)if(!std::isfinite(g))throw std::runtime_error("nonfinite chart gradient");
    for(auto g:r.g1)if(!std::isfinite(g))throw std::runtime_error("nonfinite chart gradient");
    return r;
}
double dihedral(const std::array<Vec3,4>& x,std::array<Vec3,4>* gradient,unsigned gradientCorner) {
    if(gradientCorner>4)throw std::runtime_error("invalid dihedral gradient corner");
    Vec3 e=x[1]-x[0],a=x[2]-x[0],b=x[3]-x[0];
    Vec3 u=cross(e,a),v=cross(b,e);double le=length(e),lu=length(u),lv=length(v);
    if(std::min({le,lu,lv})<1e-14)throw std::runtime_error("degenerate bending hinge");
    Vec3 n=u/lu,m=v/lv,t=e/le;double s=dot(t,cross(n,m)),c=dot(n,m);
    // A block updates one corner. Its other nine derivatives are unused;
    // retain the same arithmetic for the requested three components.
    if(gradient)for(unsigned corner=gradientCorner<4?gradientCorner:0;corner<(gradientCorner<4?gradientCorner+1:4);++corner)for(unsigned axis=0;axis<3;++axis) {
        Vec3 basis{};basis[axis]=1;
        Vec3 de=basis*((corner==1?1.:0)-(corner==0?1.:0));
        Vec3 da=basis*((corner==2?1.:0)-(corner==0?1.:0));
        Vec3 db=basis*((corner==3?1.:0)-(corner==0?1.:0));
        Vec3 du=cross(de,a)+cross(e,da),dv=cross(db,e)+cross(b,de);
        Vec3 dn=(du-n*dot(n,du))/lu,dm=(dv-m*dot(m,dv))/lv,dt=(de-t*dot(t,de))/le;
        double ds=dot(dt,cross(n,m))+dot(t,cross(dn,m)+cross(n,dm));
        double dc=dot(dn,m)+dot(n,dm);
        (*gradient)[corner][axis]=(c*ds-s*dc)/(s*s+c*c);
    }
    return std::atan2(s,c);
}
// Most hinge angles are already on the shortest arc.
static double angleDifference(double angle,double rest) {
    constexpr double pi=3.14159265358979323846;const double d=angle-rest;
    return std::abs(d)<=pi?d:std::remainder(d,2*pi);
}
void bendingBlock(const std::array<Vec3,4>& x,double restAngle,BendWeight bend,unsigned corner,
                  Vec3& force,Mat3& h,bool exactHessian,double* energy) {
    SpeedScope profile(SpeedKernel::Bending);
    std::array<Vec3,4> gradient{};double angle=dihedral(x,&gradient,corner);
    double delta=angleDifference(angle,restAngle);
    if(energy)*energy=bend.energy(delta);
    double stiffness=bend.effective(delta);
    force+=gradient[corner]*(-stiffness*delta);
    double tangent=exactHessian&&std::abs(delta)>bend.limit?bend.stiffness*(1-bend.reduction):stiffness;
    h.addOuter(gradient[corner],gradient[corner],tangent);
    if(exactHessian&&std::abs(delta)>1e-14) {
        Mat3 curvature=angleCurvature(x,corner);
        for(unsigned j=0;j<3;++j)for(unsigned k=0;k<3;++k)
            h.a[j][k]+=stiffness*delta*.5*(curvature.a[j][k]+curvature.a[k][j]);
    }
}
double bendingEnergy(const std::array<Vec3,4>& x,double rest,BendWeight bend) {
    return bend.energy(angleDifference(dihedral(x),rest));
}
double bendingWeight(const std::array<Vec3,4>& x,double rigidity,double& span) {
    double area2=length(cross(x[1]-x[0],x[2]-x[0]))+length(cross(x[3]-x[0],x[1]-x[0]));
    if(!std::isfinite(area2)||area2<1e-16||!std::isfinite(rigidity)||rigidity<0)
        throw std::runtime_error("invalid physical bending weight");
    span=.5*area2/length(x[1]-x[0]);
    return rigidity*2*dot(x[1]-x[0],x[1]-x[0])/area2;
}
RestTriangle restTriangle(Vec3 a, Vec3 b, Vec3 c, double young, double nu) {
    if (!(young > 0 && std::isfinite(young) && nu >= 0 && nu < .49))
        throw std::runtime_error("invalid membrane material");
    Vec3 ab = b - a, ac = c - a;
    double u = length(ab), area2=length(cross(ab,ac));
    if(!std::isfinite(u)||!std::isfinite(area2)||u<1e-8||area2<1e-16)
        throw std::runtime_error("nonfinite/degenerate rest intermediates");
    double v = dot(ac, ab) / u, w = area2 / u;
    if (!std::isfinite(v)||!std::isfinite(w)||w < 1e-8)
        throw std::runtime_error("degenerate rest chart");
    RestTriangle r;
    r.area = u * w / 2;
    r.g0 = {-1 / u, 1 / u, 0};
    r.g1 = {v / (u * w) - 1 / w, -v / (u * w), 1 / w};
    r.mu = young / (2 * (1 + nu));
    r.lambda = young * nu / (1 - nu * nu);
    r.c00=r.c11=2*r.mu+r.lambda;r.c01=r.lambda;r.shear=r.mu;
    if(!std::isfinite(r.area)||!std::isfinite(r.mu)||!std::isfinite(r.lambda)||
       !std::all_of(r.g0.begin(),r.g0.end(),[](double g){return std::isfinite(g);})||
       !std::all_of(r.g1.begin(),r.g1.end(),[](double g){return std::isfinite(g);}))
        throw std::runtime_error("nonfinite rest material");
    return r;
}
RecoveryGuideBudget recoveryGuideBudget(const RestTriangle& r,unsigned corner,double loading,double progress) {
    double gradient2=r.g0[corner]*r.g0[corner]+r.g1[corner]*r.g1[corner];
    if(gradient2<=0)return {};
    double weak=std::min(r.shear,.5*(r.c00+r.c11-std::hypot(r.c00-r.c11,2*r.c01)));
    double k=.01*std::max(0.,weak)*r.area*gradient2*loading*std::clamp(1-progress,0.,1.);
    return {k,k*.02/std::sqrt(gradient2)};
}
double spendRecoveryGuideBudget(std::vector<RecoveryGuideBudget>& budgets,std::array<uint32_t,4> ids,
                               std::array<double,4> weights,double distance,double requested) {
    if(distance<=1e-12)return 0;
    double k=requested;
    for(unsigned i=0;i<4;++i)if(weights[i]!=0){for(unsigned j=i+1;j<4;++j)if(ids[i]==ids[j]){weights[i]+=weights[j];weights[j]=0;}
        double w=std::abs(weights[i]);if(w==0)continue;
        k=std::min({k,budgets[ids[i]].stiffness/w,budgets[ids[i]].force/(w*distance)});}
    if(k<=0)return 0;
    for(unsigned i=0;i<4;++i)if(weights[i]!=0){auto& budget=budgets[ids[i]];double used=k*std::abs(weights[i]);
        budget.stiffness=std::max(0.,budget.stiffness-used);budget.force=std::max(0.,budget.force-used*distance);}
    return k;
}
RecoveryGuideSpring recoveryGuideSpring(double stiffness,double forceCap,double distance) {
    if(stiffness<=0||forceCap<=0)return {};
    double limit=forceCap/stiffness;
    if(distance<=limit)return {.5*stiffness*distance*distance,stiffness};
    return {forceCap*(distance-.5*limit),forceCap/distance};
}
struct State {
    Vec3 f0, f1;
    double s00, s01, s11, e00, e01, e11;
};
static State state(const RestTriangle& r, const std::array<Vec3, 3>& x) {
    State s{};
    for (int i = 0; i < 3; ++i) {
        s.f0 += x[i] * r.g0[i];
        s.f1 += x[i] * r.g1[i];
    }
    s.e00 = .5 * (dot(s.f0, s.f0) - 1);
    s.e01 = .5 * dot(s.f0, s.f1);
    s.e11 = .5 * (dot(s.f1, s.f1) - 1);
    s.s00 = r.c00*s.e00+r.c01*s.e11;
    s.s01 = 2*r.shear*s.e01;
    s.s11 = r.c01*s.e00+r.c11*s.e11;
    return s;
}
MembraneAreaBarrier membraneAreaBarrier(const RestTriangle& r,const std::array<Vec3,3>& x) {
    Vec3 f0{},f1{};for(unsigned c=0;c<3;++c){f0+=x[c]*r.g0[c];f1+=x[c]*r.g1[c];}
    Vec3 area=cross(f0,f1);MembraneAreaBarrier b;b.ratio=length(area);
    constexpr double threshold=.25;
    if(b.ratio>=threshold||r.collapseStiffness==0)return b;
    if(!(b.ratio>0)){b.energy=std::numeric_limits<double>::infinity();return b;}
    double t=b.ratio-threshold,logRatio=std::log(b.ratio/threshold);
    double k=r.collapseStiffness;
    b.energy=-k*t*t*logRatio;
    b.first=-k*(2*t*logRatio+t*t/b.ratio);
    b.second=-k*(2*logRatio+4*t/b.ratio-t*t/(b.ratio*b.ratio));
    Vec3 normal=area/b.ratio;
    for(unsigned c=0;c<3;++c)b.gradient[c]=cross(f1,normal)*r.g0[c]+cross(normal,f0)*r.g1[c];
    return b;
}
double membraneEnergy(const RestTriangle& r, const std::array<Vec3, 3>& x) {
    auto s = state(r, x);
    return r.area * (.5*r.c00*s.e00*s.e00+r.c01*s.e00*s.e11+.5*r.c11*s.e11*s.e11+2*r.shear*s.e01*s.e01+membraneAreaBarrier(r,x).energy);
}
double maximumStretch(const RestTriangle& r,const std::array<Vec3,3>& x) {
    Vec3 u{},v{};for(unsigned i=0;i<3;++i){u+=x[i]*r.g0[i];v+=x[i]*r.g1[i];}
    double a=dot(u,u),b=dot(u,v),c=dot(v,v);
    return std::sqrt(std::max(0.,.5*(a+c+std::hypot(a-c,2*b))));
}
void stretchRecoveryBlock(const RestTriangle& r,const std::array<Vec3,3>& x,unsigned corner,double limit,Vec3& force,Mat3& hessian) {
    Vec3 u{},v{};for(unsigned k=0;k<3;++k){u+=x[k]*r.g0[k];v+=x[k]*r.g1[k];}
    if(withinStretch(u,v,limit))return;
    double angle=.5*std::atan2(2*dot(u,v),dot(u,u)-dot(v,v));
    double stiffness=10*r.area*std::max(r.c00,r.c11);
    for(unsigned mode=0;mode<2;++mode){double q0=mode?-std::sin(angle):std::cos(angle),q1=mode?std::cos(angle):std::sin(angle);
        Vec3 direction=u*q0+v*q1;double sigma=length(direction);if(sigma<=limit)continue;
        Vec3 gradient=direction*((r.g0[corner]*q0+r.g1[corner]*q1)/sigma);
        force+=gradient*(-stiffness*(sigma-limit));hessian.addOuter(gradient,gradient,stiffness);}
}
double stretchPathFraction(const RestTriangle& r,const std::array<Vec3,3>& x,unsigned corner,Vec3 d,double limit) {
    Vec3 u{},v{};for(unsigned i=0;i<3;++i){u+=x[i]*r.g0[i];v+=x[i]*r.g1[i];}
    double g=r.g0[corner],h=r.g1[corner],d2=dot(d,d),ud=dot(u,d),vd=dot(v,d);
    double l2=limit*limit*(1+1e-12);
    double a0=l2-dot(u,u),b0=-dot(u,v),c0=l2-dot(v,v);
    double a1=-2*g*ud,b1=-g*vd-h*ud,c1=-2*h*vd;
    double a2=-g*g*d2,b2=-g*h*d2,c2=-h*h*d2;
    double ae=a0+a1+a2,be=b0+b1+b2,ce=c0+c1+c2;
    if(ae>=0&&ce>=0&&ae*ce-be*be>=0)return 1;
    double fraction=1;
    auto bound=[&](double c,double b,double a){c=std::max(0.,c);
        if(std::abs(a)<1e-20){if(b<0)fraction=std::min(fraction,-c/b);return;}
        double disc=b*b-4*a*c;if(disc<0)return;
        double q=-.5*(b+std::copysign(std::sqrt(disc),b));
        for(double root:{q/a,q!=0?c/q:0.})if(root>=0&&b+2*a*root<0)fraction=std::min(fraction,root);
    };
    bound(a0,a1,a2);bound(c0,c1,c2);
    // Rank-one corner update cancels cubic and quartic determinant terms.
    bound(a0*c0-b0*b0,a0*c1+a1*c0-2*b0*b1,
          a0*c2+a1*c1+a2*c0-b1*b1-2*b0*b2);
    return std::clamp(fraction*(1-1e-8),0.,1.);
}
void membraneBlock(const RestTriangle& r, const std::array<Vec3, 3>& x, unsigned corner, Vec3& f, Mat3& h) {
    SpeedScope profile(SpeedKernel::Membrane);
    auto s = state(r, x);
    double g0 = r.g0[corner], g1 = r.g1[corner];
    f += (s.f0 * (s.s00 * g0 + s.s01 * g1) + s.f1 * (s.s01 * g0 + s.s11 * g1)) * (-r.area);
    for (int k = 0; k < 3; ++k) {
        double dc00 = 2 * g0 * s.f0[k], dc01 = g0 * s.f1[k] + g1 * s.f0[k], dc11 = 2 * g1 * s.f1[k];
        double ds00 = .5*(r.c00*dc00+r.c01*dc11), ds01 = r.shear*dc01, ds11 = .5*(r.c01*dc00+r.c11*dc11);
        Vec3 col = s.f0 * (ds00 * g0 + ds01 * g1) + s.f1 * (ds01 * g0 + ds11 * g1);
        col[k] += g0 * g0 * s.s00 + 2 * g0 * g1 * s.s01 + g1 * g1 * s.s11;
        for (int j = 0; j < 3; ++j)
            h.a[j][k] += r.area * col[j];
    }
    auto b=membraneAreaBarrier(r,x);
    if(r.collapseStiffness>0&&!(b.ratio>0))throw std::runtime_error("collapsed membrane triangle");
    if(b.second>0){
        f+=b.gradient[corner]*(-r.area*b.first);
        h.addOuter(b.gradient[corner],b.gradient[corner],r.area*b.second);
        Vec3 normal=cross(s.f0,s.f1)/b.ratio;std::array<Vec3,3> d;
        // cross(F0,F1) is affine in a single corner: its same-corner
        // second derivative cancels. d^T (I-n*n^T) d / J is exact d2J.
        for(unsigned a=0;a<3;++a){Vec3 axis{};axis[a]=1;d[a]=cross(axis,s.f1)*g0+cross(s.f0,axis)*g1;}
        for(unsigned a=0;a<3;++a)for(unsigned c=0;c<3;++c)
            h.a[a][c]+=r.area*b.first*(dot(d[a],d[c])-dot(d[a],normal)*dot(d[c],normal))/b.ratio;
    }
}
} // namespace SansarClothFit
