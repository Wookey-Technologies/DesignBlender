// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ExactOrientation.h"
#include <optional>

namespace quality {
enum class Intersection { Disjoint, Touch, Proper, Coplanar };

template<class Point>
struct Projection {
    int x=0, y=0, winding=0;
    explicit Projection(const std::array<Point,3>& face) {
        for(int i=0;i<3;++i) {
            x=(i+1)%3; y=(i+2)%3;
            winding=orientation::projected(face[0],face[1],face[2],x,y);
            if(winding) break;
        }
    }
    int side(const Point& a,const Point& b,const Point& p) const {
        return winding*orientation::projected(a,b,p,x,y);
    }
};

template<class Point>
inline std::array<int,3> planeSides(const std::array<Point,3>& plane,const std::array<Point,3>& points) {
    return {orientation::spatial(plane[0],plane[1],plane[2],points[0]),
            orientation::spatial(plane[0],plane[1],plane[2],points[1]),
            orientation::spatial(plane[0],plane[1],plane[2],points[2])};
}

template<class Point>
inline Intersection coplanarIntersection(const std::array<Point,3>& a,const std::array<Point,3>& b) {
    bool touches=false;
    for(const std::array<Point,3>* source:{&a,&b}) {
        const auto& other=source==&a?b:a;
        const Projection projection(*source);
        for(int i=0;i<3;++i) {
            int maximum=-1;
            for(const auto& point:other)
                maximum=std::max(maximum,projection.side((*source)[i],(*source)[(i+1)%3],point));
            if(maximum<0)return Intersection::Disjoint;
            touches|=maximum==0;
        }
    }
    return touches?Intersection::Touch:Intersection::Coplanar;
}

struct Section {
    unsigned endpoints=0, closed=0;
    bool strictlyInside=false;
};

// Test the endpoints of the source triangle's plane section against the
// destination's three edge halfspaces. An edge/plane endpoint is tested
// with orient3d directly, without rounding its constructed coordinates.
template<class Point>
inline Section section(const std::array<Point,3>& source,const std::array<Point,3>& destination,const std::array<int,3>& sides) {
    Section result;
    std::optional<Projection<Point>> projection;
    for(int i=0;i<3;++i) {
        const int j=(i+1)%3;
        const bool vertex=sides[i]==0;
        if(!vertex && sides[i]*sides[j]>=0)continue;
        ++result.endpoints;
        if(vertex && !projection)projection.emplace(destination);
        int minimum=1;
        for(int k=0;k<3;++k) {
            const auto& a=destination[k];
            const auto& b=destination[(k+1)%3];
            const int side=vertex?projection->side(a,b,source[i]):
                sides[j]*orientation::spatial(source[i],source[j],a,b);
            minimum=std::min(minimum,side);
            if(minimum<0)break;
        }
        result.closed+=minimum>=0;
        result.strictlyInside|=minimum>0;
    }
    return result;
}

template<class Point>
inline Intersection intersection(const std::array<Point,3>& a,const std::array<Point,3>& b) {
    const auto aSides=planeSides(b,a);
    const auto [aLow,aHigh]=std::minmax_element(aSides.begin(),aSides.end());
    if(*aLow>0 || *aHigh<0)return Intersection::Disjoint;
    if(*aLow==0 && *aHigh==0)return coplanarIntersection(a,b);
    const auto bSides=planeSides(a,b);
    const auto [bLow,bHigh]=std::minmax_element(bSides.begin(),bSides.end());
    if(*bLow>0 || *bHigh<0)return Intersection::Disjoint;
    const auto aSection=section(a,b,aSides), bSection=section(b,a,bSides);
    if(*aLow<0 && *aHigh>0 && *bLow<0 && *bHigh>0 &&
        (aSection.strictlyInside || bSection.strictlyInside || aSection.closed==2 || bSection.closed==2))
        return Intersection::Proper;
    return aSection.closed || bSection.closed?Intersection::Touch:Intersection::Disjoint;
}

} // namespace quality
