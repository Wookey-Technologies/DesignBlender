// SPDX-License-Identifier: Apache-2.0
#include "SansarClothFit/SeamModel.h"

namespace SansarClothFit {
struct SurfaceFrame {
    Vec3 edge, arm0, arm1, n0, n1, normal;
    double area0=0, area1=0, sum=0;
};
static SurfaceFrame frame(const Stitch& s,const Soa3& x,uint32_t moved=invalidId,Vec3 target={}) {
    auto point=[&](uint32_t v){return v==moved?target:x.get(v);};
    SurfaceFrame f;f.edge=point(s.surface[1])-point(s.surface[0]);f.arm0=point(s.surface[2])-point(s.surface[0]);
    Vec3 a=cross(f.edge,f.arm0)*s.surfaceSign;f.area0=length(a);f.n0=unit(a);
    if(s.surface[3]!=invalidId){f.arm1=point(s.surface[3])-point(s.surface[0]);
        Vec3 b=cross(f.arm1,f.edge)*s.surfaceSign;f.area1=length(b);f.n1=unit(b);}
    Vec3 sum=f.n0+f.n1;f.sum=length(sum);f.normal=unit(sum);
    if(f.sum<1e-8){f.normal=f.n0;f.sum=1;f.area1=0;}
    return f;
}
Vec3 surfaceStitchNormal(const Stitch& s,const Soa3& x) {return frame(s,x).normal;}
std::array<SurfaceStitchRow,3> surfaceStitchRows(const Stitch& s,const Soa3& x,double progress,uint32_t moved,Vec3 target) {
    auto point=[&](uint32_t v){return v==moved?target:x.get(v);};
    auto f=frame(s,x,moved,target);
    Vec3 d{};for(unsigned i=0;i<4;++i)if(s.weights[i]!=0)d+=point(s.vertices[i])*s.weights[i];
    Vec3 residual=d-s.initialDifference*(1-progress)-f.normal*(s.side*s.gap*progress);
    std::array<SurfaceStitchRow,3> rows{};
    for(unsigned axis=0;axis<3;++axis){auto& row=rows[axis];row.residual=residual[axis];
        Vec3 direction{};direction[axis]=1;
        for(unsigned i=0;i<4;++i){row.vertices[i]=s.weights[i]!=0?s.vertices[i]:s.vertices[0];row.gradient[i]=direction*s.weights[i];}
        Vec3 v=(direction-f.normal*f.normal[axis])*(-s.side*s.gap*progress/f.sum);
        Vec3 v0=f.area0>1e-16?(v-f.n0*dot(f.n0,v))*(s.surfaceSign/f.area0):Vec3{};
        row.gradient[5]=cross(f.arm0,v0);row.gradient[6]=cross(v0,f.edge);
        if(f.area1>1e-16){Vec3 v1=(v-f.n1*dot(f.n1,v))*(s.surfaceSign/f.area1);
            row.gradient[5]+=cross(v1,f.arm1);row.gradient[7]=cross(f.edge,v1);}
        row.gradient[4]=-row.gradient[5]-row.gradient[6]-row.gradient[7];
        for(unsigned i=0;i<4;++i)row.vertices[4+i]=s.surface[i]!=invalidId?s.surface[i]:s.surface[0];
    }
    return rows;
}
} // namespace SansarClothFit
