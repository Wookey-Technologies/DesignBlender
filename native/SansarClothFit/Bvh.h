// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Topology.h"
#include <functional>
namespace SansarClothFit {
struct Aabb {
    Vec3 lo{1e100, 1e100, 1e100}, hi{-1e100, -1e100, -1e100};
    void add(Vec3);
    void add(const Aabb&);
    Aabb expanded(double) const;
    bool overlaps(const Aabb& b) const {
        return !(hi.x<b.lo.x||b.hi.x<lo.x||hi.y<b.lo.y||b.hi.y<lo.y||hi.z<b.lo.z||b.hi.z<lo.z);
    }
};
// Flat, balanced, preorder binary tree. All children and leaves are indices.
// Query is allocation-free; preprocessing uses deterministic median partitioning.
class Bvh {
  public:
    struct Node {
        Aabb box;
        uint32_t left = invalidId, right = invalidId, primitive = invalidId;
        bool active = false;
        uint8_t kinds = 0; // 1 active, 2 solid, 4 fixed non-solid
    };
    std::vector<Node> nodes;
    std::vector<uint32_t> order;
    bool edges = false;
    // Optional primitive-kind filter retains original topology IDs.
    void build(const Topology&, const Soa3&, bool edgeTree, uint8_t kinds = 7);
    std::vector<uint8_t> meshMask(const Topology&, uint32_t mesh) const;
    // Active-only refits leave frozen boxes untouched. Queries must also be
    // active-only until the next complete refit (e.g. exact-body handoff).
    void refit(const Topology&, const Soa3&, bool activeOnly = false,
        const std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>& executor = {});
    // A separate fixed-feature box keeps the same traversal/primitive order.
    template <class F> void query(const Aabb& q, F visit, bool activeOnly = false, uint64_t* visits = nullptr,
                                 const Aabb* fixedQuery = nullptr) const {
        if (nodes.empty())
            return;
        if(escape.size()!=nodes.size()){
            // Also supports explicitly assembled diagnostic/reference trees.
            queryStack(q,visit,activeOnly,visits,fixedQuery);return;
        }
        // Preorder escape links preserve the original left-first leaf order.
        // Accepted interiors fall through; rejected subtrees need one index load.
        for(uint32_t id=0;id<nodes.size();) {
            if(visits)++*visits;
            const auto& v = nodes[id];
            if(activeOnly&&!v.active){id=escape[id];continue;}
            const auto& activeBox=activeBoxes[id];
            bool overlaps=fixedQuery?((v.kinds&1)&&q.overlaps(activeBox))||((v.kinds&6)&&fixedQuery->overlaps(v.box)):
                q.overlaps(activeOnly?activeBox:v.box);
            if (!overlaps){id=escape[id];continue;}
            if (v.primitive != invalidId)visit(v.primitive);
            ++id;
        }
    }
    template <class F> void queryStack(const Aabb& q,F visit,bool activeOnly=false,uint64_t* visits=nullptr,
                                       const Aabb* fixedQuery=nullptr) const {
        if(nodes.empty())return;
        std::array<uint32_t,128> stack;size_t n=1;stack[0]=0;
        while(n){if(visits)++*visits;const auto& v=nodes[stack[--n]];
            if(activeOnly&&!v.active)continue;
            bool overlap=fixedQuery?((v.kinds&1)&&q.overlaps(v.box))||((v.kinds&6)&&fixedQuery->overlaps(v.box)):q.overlaps(v.box);
            if(!overlap)continue;
            if(v.primitive!=invalidId)visit(v.primitive);
            else {if(n+2>stack.size())throw std::runtime_error("BVH stack capacity");stack[n++]=v.right;stack[n++]=v.left;}
        }
    }
    template <class F> void ray(Vec3 origin, Vec3 direction, F visit, double margin = 0) const {
        if (nodes.empty())
            return;
        std::array<uint32_t, 128> stack{};
        size_t size = 1;
        while (size) {
            const auto& node = nodes[stack[--size]];
            double near = 0, far = 1e100;
            for (int k = 0; k < 3; ++k) {
                double a = (node.box.lo[k] - margin - origin[k]) / direction[k],
                       b = (node.box.hi[k] + margin - origin[k]) / direction[k];
                if (a > b)
                    std::swap(a, b);
                near = std::max(near, a);
                far = std::min(far, b);
            }
            if (far < near)
                continue;
            if (node.primitive != invalidId)
                visit(node.primitive);
            else {
                if (size + 2 > stack.size())
                    throw std::runtime_error("BVH ray stack capacity");
                stack[size++] = node.right;
                stack[size++] = node.left;
            }
        }
    }
    // Closest-feature query with a caller-owned shrinking radius. The callback
    // filters mesh/type and lowers radius only for an admitted primitive.
    template <class F> void nearest(Vec3 point,double& radius,F visit,uint8_t kinds = 7,
                                   const std::vector<uint8_t>* enabledNodes = nullptr) const {
        if(nodes.empty())return;
        auto distance2=[&](const Aabb& b){double d=0;for(unsigned a=0;a<3;++a){
            double x=std::max({b.lo[a]-point[a],0.,point[a]-b.hi[a]});d+=x*x;}return d;};
        std::array<uint32_t,128> stack{};size_t size=1;stack[0]=0;
        while(size){auto id=stack[--size];const auto& node=nodes[id];
            if(enabledNodes&&!(*enabledNodes)[id])continue;
            if(!(node.kinds&kinds))continue;
            if(distance2(node.box)>radius*radius)continue;
            if(node.primitive!=invalidId)visit(node.primitive);
            else {if(size+2>stack.size())throw std::runtime_error("BVH nearest stack capacity");
                auto near=node.left,far=node.right;
                if(distance2(nodes[near].box)>distance2(nodes[far].box))std::swap(near,far);
                stack[size++]=far;stack[size++]=near;}
        }
    }

  private:
    std::vector<uint32_t> escape;
    // Tight active bounds prevent fixed geometry from inflating cloth queries.
    std::vector<Aabb> activeBoxes;
    Soa3 frozenReference;
    std::vector<uint8_t> activePrimitives;
    std::vector<uint8_t> primitiveKinds;
    std::vector<std::pair<uint32_t,uint32_t>> refitRanges;
    std::vector<uint32_t> refitUpper;
    uint32_t split(uint32_t, uint32_t, const std::vector<Aabb>&);
};
// Generalized winding number (Jacobson, Kavan, Sorkine-Hornung, 2013).
// Reuses a face BVH for exact near-field solid angles and a first-order
// far-field expansion. Classification falls back to exact evaluation whenever
// the conservative expansion error could change the signed 0.5 threshold.
// The referenced positions/tree must remain unchanged during this query's life.
class BodyContactField;
class BodyWinding {
  public:
    BodyWinding(const Topology&, const Soa3&, const Bvh&);
    ~BodyWinding();
    void refit(bool activeOnly = false);
    const BodyContactField* contactField() const { return arbitrary.get(); }
    double number(Vec3, uint32_t mesh, bool exact = false) const;
    bool inside(Vec3, uint32_t mesh) const;
    // Diagnostic/reference path; the same certified intervals and exact fallback.
    bool insideSolidAngle(Vec3, uint32_t mesh, double opening = 8) const;
    bool insideAny(Vec3) const;
  private:
    struct Moment {
        Vec3 center, normal;
        Mat3 first;
        double area = 0, radius = 0;
        uint32_t mesh = invalidId;
    };
    struct Value { double angle = 0, error = 0; bool boundary = false; };
    const Topology& topology;
    const Soa3& positions;
    const Bvh& tree;
    std::vector<Moment> moments;
    std::unique_ptr<BodyContactField> arbitrary;
    friend class BodyContactField;
    bool closedInside(Vec3, uint32_t mesh, bool&) const;
    Value evaluate(Vec3, uint32_t, bool exact, double opening = 4, double boundaryTolerance = 1e-10) const;
};
} // namespace SansarClothFit
