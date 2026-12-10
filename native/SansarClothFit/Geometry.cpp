// SPDX-License-Identifier: Apache-2.0
// Own scalar closest-simplex routines, no Gaia IO/framework code.
#include "Geometry.h"
#include "Topology.h"
namespace SansarClothFit {
ClosestTriangle closestTriangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    Vec3 ab = b - a, ac = c - a, ap = p - a;
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0)
        return {a, {1, 0, 0}};
    Vec3 bp = p - b;
    double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3)
        return {b, {0, 1, 0}};
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        double v = d1 / (d1 - d3);
        return {a + ab * v, {1 - v, v, 0}};
    }
    Vec3 cp = p - c;
    double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6)
        return {c, {0, 0, 1}};
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        double w = d2 / (d2 - d6);
        return {a + ac * w, {1 - w, 0, w}};
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return {b + (c - b) * w, {0, 1 - w, w}};
    }
    double den = va + vb + vc;
    if (std::abs(den) < 1e-28)
        throw std::runtime_error("collapsed triangle in narrow phase");
    double v = vb / den, w = vc / den;
    return {a + ab * v + ac * w, {1 - v - w, v, w}};
}
ClosestTriangle closestArbitraryTriangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    const auto ab=b-a, ac=c-a, ap=p-a;
    const auto n=cross(ab,ac);
    const double magnitude=std::hypot(n.x,n.y,n.z);
    if(magnitude==0)throw std::runtime_error("collapsed triangle in narrow phase");
    // Project before testing the edges so a long sliver cannot take a
    // rounded Voronoi-region branch from the registered routine.
    const auto normal=n/magnitude;
    const double v=dot(cross(ap,ac),normal)/magnitude;
    const double w=dot(cross(ab,ap),normal)/magnitude;
    if(v>=0 && w>=0 && v+w<=1)return {a+ab*v+ac*w,{1-v-w,v,w}};

    const std::array<Vec3,3> points{a,b,c};
    ClosestTriangle best;
    double distance=std::numeric_limits<double>::infinity();
    for(unsigned k=0;k<3;++k) {
        const unsigned j=(k+1)%3;
        const auto edge=points[j]-points[k];
        const double span=std::hypot(edge.x,edge.y,edge.z);
        if(span==0)continue;
        const double s=std::clamp(dot(p-points[k],edge/span)/span,0.,1.);
        const auto q=points[k]+edge*s;
        const double d=dot(p-q,p-q);
        if(d<distance) {
            distance=d;
            best={q,{}};
            best.bary[k]=1-s;best.bary[j]=s;
        }
    }
    return best;
}
ClosestTriangle closestSurfaceTriangle(const Topology& t, const Soa3& x, uint32_t f, Vec3 p) {
    const auto tri=t.face(f);
    auto closest=t.arbitraryCollider(t.faceMesh[f])?closestArbitraryTriangle:closestTriangle;
    return closest(p,x.get(tri[0]),x.get(tri[1]),x.get(tri[2]));
}
static ClosestEdges closestEdgesWithThreshold(Vec3 p, Vec3 q, Vec3 r, Vec3 z, bool arbitrary) {
    Vec3 u = q - p, v = z - r, w = p - r;
    double a = dot(u, u), b = dot(u, v), c = dot(v, v), d = dot(u, w), e = dot(v, w);
    double s = 0, t = 0;
    if (arbitrary ? (a == 0 || c == 0) : (a < 1e-24 || c < 1e-24))
        throw std::runtime_error("collapsed edge in narrow phase");
    double den = a * c - b * b;
    if (den > 1e-14 * a * c)
        s = std::clamp((b * e - c * d) / den, 0., 1.);
    t = (b * s + e) / c;
    if (t < 0) {
        t = 0;
        s = std::clamp(-d / a, 0., 1.);
    } else if (t > 1) {
        t = 1;
        s = std::clamp((b - d) / a, 0., 1.);
    }
    return {p + u * s, r + v * t, s, t};
}
ClosestEdges closestEdges(Vec3 p, Vec3 q, Vec3 r, Vec3 z) {
    return closestEdgesWithThreshold(p,q,r,z,false);
}
ClosestEdges closestSurfaceEdges(Vec3 p, Vec3 q, Vec3 r, Vec3 z, bool arbitrary) {
    return closestEdgesWithThreshold(p,q,r,z,arbitrary);
}
} // namespace SansarClothFit
