// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Bvh.h"
#include "BodyContactField.h"
#include "BodyTrajectory.h"
#include "Geometry.h"
namespace SansarClothFit {
// A frozen open layer is oriented by the solid body's exit side. Authored
// winding and other frozen layers are not inside/outside authorities.
inline bool wornOutwardNormal(const Topology& t,const Soa3& x,const Bvh& tree,
    const BodyWinding& winding,uint32_t f,Vec3& n,const BodyWinding* insideWinding=nullptr) {
    auto a=t.face(f);Vec3 center=(x.get(a[0])+x.get(a[1])+x.get(a[2]))/3.;
    n=unit(cross(x.get(a[1])-x.get(a[0]),x.get(a[2])-x.get(a[0])));
    if(const auto* field=winding.contactField()) {
        const auto sample=field->query(center,invalidId,true);
        if(sample.sign!=BodyContactSign::Outside||sample.unsignedDistance>=.5)return false;
        const auto away=unit(center-sample.point);
        const double alignment=dot(n,away);
        if(dot(sample.normal,away)<.1||std::abs(alignment)<.1)return false;
        if(alignment<0)n=-n;
        return true;
    }
    double best=.5;Vec3 foot{};
    tree.nearest(center,best,[&](uint32_t g){auto m=t.meshes[t.faceMesh[g]];if(m.active||!m.solid)return;
        auto b=t.face(g);auto q=closestTriangle(center,x.get(b[0]),x.get(b[1]),x.get(b[2])).point;
        double d=length(q-center);if(d<best){best=d;foot=q;}},2);
    Vec3 away=center-foot;
    if(best<.5&&(insideWinding?*insideWinding:winding).insideAny(center)){Vec3 gradient{};constexpr double h=.002;
        for(unsigned axis=0;axis<3;++axis){auto p=center,q=center;p[axis]+=h;q[axis]-=h;
            for(uint32_t m=0;m<t.meshes.size();++m)if(!t.meshes[m].active&&t.meshes[m].solid)
                gradient[axis]-=(winding.number(p,m)-winding.number(q,m))/(2*h);}
        away=length(gradient)>1e-4?gradient:foot-center;
    }
    double alignment=dot(n,unit(away));if(best>=.5||std::abs(alignment)<.1)return false;
    if(alignment<0)n=-n;return true;
}
inline bool wornProjectedSide(Vec3 p,Vec3 foot,Vec3 n,double& side) {
    side=dot(p-foot,n);return length((p-foot)-n*side)<1e-6;
}
} // namespace SansarClothFit
