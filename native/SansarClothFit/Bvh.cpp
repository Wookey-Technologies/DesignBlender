// SPDX-License-Identifier: Apache-2.0
#include "Bvh.h"
#include "FitWorkCheckpoint.h"
#include "BodyContactField.h"
#include "SpeedProfile.h"
#include <numeric>
namespace SansarClothFit {
void Aabb::add(Vec3 p) {
    for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], p[k]);
        hi[k] = std::max(hi[k], p[k]);
    }
}
void Aabb::add(const Aabb& b) {
    add(b.lo);
    add(b.hi);
}
Aabb Aabb::expanded(double r) const {
    Aabb b = *this;
    for (int k = 0; k < 3; ++k) {
        b.lo[k] -= r;
        b.hi[k] += r;
    }
    return b;
}
static Aabb box(const Topology& t, const Soa3& x, bool edges, uint32_t i) {
    Aabb b;
    if (edges) {
        b.add(x.get(t.edgeA[i]));
        b.add(x.get(t.edgeB[i]));
    } else
        for (auto v : t.face(i))
            b.add(x.get(v));
    return b;
}
uint32_t Bvh::split(uint32_t begin, uint32_t end, const std::vector<Aabb>& boxes) {
    fitScanCheckpoint(nodes.size());
    uint32_t id = checkedIndex(nodes.size());
    nodes.emplace_back();
    Aabb b;
    for (uint32_t k = begin; k < end; ++k)
        b.add(boxes[order[k]]);
    nodes[id].box = b;
    if (end - begin == 1) {
        nodes[id].primitive = order[begin];
        nodes[id].active = activePrimitives[order[begin]] != 0;
        nodes[id].kinds = primitiveKinds[order[begin]];
        return id;
    }
    Vec3 span = b.hi - b.lo;
    unsigned axis = span.y > span.x ? 1 : 0;
    if (span.z > span[axis])
        axis = 2;
    // The primitive-ID tie break defines a total order. Median partitioning
    // therefore gives exactly the same child sets and final leaves as sorting
    // every level, without the extra log factor or stable-sort allocations.
    uint32_t mid = begin + (end - begin) / 2;
    std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end, [&](uint32_t a, uint32_t c) {
        double av = boxes[a].lo[axis] + boxes[a].hi[axis], cv = boxes[c].lo[axis] + boxes[c].hi[axis];
        return av < cv || (av == cv && a < c);
    });
    uint32_t left = split(begin, mid, boxes), right = split(mid, end, boxes);
    nodes[id].left = left;
    nodes[id].right = right;
    nodes[id].active = nodes[left].active || nodes[right].active;
    nodes[id].kinds = nodes[left].kinds | nodes[right].kinds;
    return id;
}
std::vector<uint8_t> Bvh::meshMask(const Topology& t,uint32_t mesh) const {
    std::vector<uint8_t> mask(nodes.size());
    for(size_t i=nodes.size();i-->0;){const auto& node=nodes[i];
        mask[i]=node.primitive!=invalidId?(edges?t.edgeMesh[node.primitive]:t.faceMesh[node.primitive])==mesh:
            mask[node.left]||mask[node.right];}
    return mask;
}
void Bvh::build(const Topology& t, const Soa3& x, bool e, uint8_t kinds) {
    SpeedScope profile(SpeedKernel::BvhBuild);
    edges = e;
    frozenReference=x;
    nodes.clear();
    auto count=checkedBudget(e ? t.edgeA.size() : t.faceA.size(),e ? sceneEdgeBudget:sceneFaceBudget);
    checkedIndex(size_t(count)*2);
    nodes.reserve(size_t(count)*2);
    order.resize(count);
    std::iota(order.begin(), order.end(), 0);
    std::vector<Aabb> boxes;
    boxes.reserve(count);
    activePrimitives.clear();
    activePrimitives.reserve(count);
    primitiveKinds.clear();primitiveKinds.reserve(count);
    for (auto i : order) {
        fitScanCheckpoint(i);
        boxes.push_back(box(t, x, e, i));
        activePrimitives.push_back(t.meshes[e ? t.edgeMesh[i] : t.faceMesh[i]].active ? 1 : 0);
        auto mesh=t.meshes[e ? t.edgeMesh[i] : t.faceMesh[i]];
        primitiveKinds.push_back((mesh.active?1:0)|(mesh.solid?2:0)|(!mesh.active&&!mesh.solid?4:0));
    }
    order.erase(std::remove_if(order.begin(),order.end(),[&](uint32_t i){return !(primitiveKinds[i]&kinds);}),order.end());
    if (!order.empty())
        split(0, uint32_t(order.size()), boxes);
    escape.resize(nodes.size());
    // Every subtree is contiguous in preorder. The right child's escape is
    // the parent's escape; the left child's escape is the right child.
    if(!nodes.empty())escape[0]=checkedIndex(nodes.size());
    for(uint32_t i=0;i<nodes.size();++i)if(nodes[i].primitive==invalidId){
        escape[nodes[i].left]=nodes[i].right;escape[nodes[i].right]=escape[i];}
    activeBoxes.resize(nodes.size());
    for(size_t i=nodes.size();i-->0;)if(nodes[i].active){const auto& n=nodes[i];
        if(n.primitive!=invalidId)activeBoxes[i]=n.box;
        else {activeBoxes[i]=nodes[n.left].active?activeBoxes[n.left]:activeBoxes[n.right];
            if(nodes[n.left].active&&nodes[n.right].active)activeBoxes[i].add(activeBoxes[n.right]);}}
    refitRanges.clear();refitUpper.clear();
    auto partition=[&](auto&& self,uint32_t id,unsigned depth)->void {
        if(depth==5||nodes[id].primitive!=invalidId){
            auto last=id;while(nodes[last].primitive==invalidId)last=nodes[last].right;
            refitRanges.emplace_back(id,last+1);return;
        }
        refitUpper.push_back(id);self(self,nodes[id].left,depth+1);self(self,nodes[id].right,depth+1);
    };
    if(!nodes.empty())partition(partition,0,0);
}
void Bvh::refit(const Topology& t, const Soa3& x, bool activeOnly,
               const std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>& executor) {
    SpeedScope profile(SpeedKernel::BvhRefit);
    // Frozen primitives retain their already-built boxes while their geometry
    // is unchanged. Moving prescribed bodies still receive a complete refit.
    if(!activeOnly&&frozenReference.size()==x.size()) {
        bool same=true;
        for(const auto& mesh:t.meshes)if(!mesh.active)
            for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
                if(x.x[v]!=frozenReference.x[v]||x.y[v]!=frozenReference.y[v]||x.z[v]!=frozenReference.z[v]){same=false;break;}
        if(same)activeOnly=true;
    }
    auto update=[&](size_t i){
        if (activeOnly && !nodes[i].active)
            return;
        else if (nodes[i].primitive != invalidId)
            nodes[i].box = box(t, x, edges, nodes[i].primitive);
        else {
            nodes[i].box = nodes[nodes[i].left].box;
            nodes[i].box.add(nodes[nodes[i].right].box);
        }
        if(activeBoxes.size()==nodes.size()&&nodes[i].active){const auto& n=nodes[i];
            if(n.primitive!=invalidId)activeBoxes[i]=n.box;
            else {activeBoxes[i]=nodes[n.left].active?activeBoxes[n.left]:activeBoxes[n.right];
                if(nodes[n.left].active&&nodes[n.right].active)activeBoxes[i].add(activeBoxes[n.right]);}}
    };
    if(executor&&nodes.size()>=512&&!refitRanges.empty()) {
        auto range=[&](uint32_t p){auto [begin,end]=refitRanges[p];for(size_t i=end;i-->begin;)update(i);};
        executor(0,checkedIndex(refitRanges.size()),range);
        for(size_t k=refitUpper.size();k--;)update(refitUpper[k]);
    } else for(size_t i=nodes.size();i--;)update(i);
    if(!activeOnly)frozenReference=x;
}
BodyWinding::BodyWinding(const Topology& t, const Soa3& x, const Bvh& b)
    : topology(t), positions(x), tree(b), moments(b.nodes.size()) {
    SpeedScope profile(SpeedKernel::WindingBuild);
    if(b.edges)throw std::runtime_error("winding requires face BVH");
    refit();
}
BodyWinding::~BodyWinding() = default;
void BodyWinding::refit(bool activeOnly) {
    if(!activeOnly&&!topology.arbitraryColliders.empty())
        arbitrary=std::make_unique<BodyContactField>(topology,positions,tree);
    SpeedScope profile(SpeedKernel::WindingRefit);
    const auto& b=tree;const auto& t=topology;const auto& x=positions;
    for(size_t i=b.nodes.size();i--;) {
        fitScanCheckpoint(i);
        const auto& node=b.nodes[i];if(activeOnly&&!node.active)continue;
        auto& m=moments[i];m=Moment{};
        m.center=(node.box.lo+node.box.hi)*.5;
        m.radius=length(node.box.hi-node.box.lo)*.5;
        if(node.primitive!=invalidId) {
            auto ids=t.face(node.primitive);Vec3 a=x.get(ids[0]),c=x.get(ids[1]),d=x.get(ids[2]);
            m.mesh=t.faceMesh[node.primitive];m.normal=cross(c-a,d-a)*.5;m.area=length(m.normal);
            m.first.addOuter(m.normal,(a+c+d)/3.-m.center,1);
        } else {
            const auto& l=moments[node.left];const auto& r=moments[node.right];
            m.mesh=l.mesh==r.mesh?l.mesh:invalidId;m.normal=l.normal+r.normal;m.area=l.area+r.area;
            for(unsigned u=0;u<3;++u)for(unsigned v=0;v<3;++v)
                m.first.a[u][v]=l.first.a[u][v]+r.first.a[u][v];
            m.first.addOuter(l.normal,l.center-m.center,1);
            m.first.addOuter(r.normal,r.center-m.center,1);
        }
    }
}
BodyWinding::Value BodyWinding::evaluate(Vec3 p,uint32_t mesh,bool exact,double opening,double boundaryTolerance) const {
    if(mesh>=topology.meshes.size()||!topology.meshes[mesh].solid||!finite(p))
        throw std::runtime_error("invalid body winding query");
    Value value;if(tree.nodes.empty())return value;
    std::array<uint32_t,128> stack{};size_t size=1;
    while(size) {
        uint32_t id=stack[--size];const auto& node=tree.nodes[id];const auto& m=moments[id];
        if(!(node.kinds&2))continue;
        if(m.mesh!=invalidId&&m.mesh!=mesh)continue;
        Vec3 d=m.center-p;double distance=length(d);
        if(!exact&&node.primitive==invalidId&&m.mesh==mesh&&distance>opening*m.radius) {
            double inv=1/distance,inv3=inv*inv*inv;
            double angle=dot(m.normal,d)*inv3;
            for(unsigned u=0;u<3;++u)for(unsigned v=0;v<3;++v)
                angle+=m.first.a[u][v]*((u==v?inv3:0)-3*d[u]*d[v]*inv3*inv*inv);
            value.angle+=angle;
            // For F(y)=y/|y|^3, the Hessian norm is bounded by 24/|y|^4.
            // The surface-integral Taylor remainder is <= 12 A r^2/(d-r)^4.
            double near=distance-m.radius;
            value.error+=12*m.area*m.radius*m.radius/(near*near*near*near);
        } else if(node.primitive!=invalidId) {
            auto ids=topology.face(node.primitive);
            Vec3 a=positions.get(ids[0])-p,b=positions.get(ids[1])-p,c=positions.get(ids[2])-p;
            double la=length(a),lb=length(b),lc=length(c);
            if(std::min({la,lb,lc})<boundaryTolerance){value.boundary=true;continue;}
            value.angle+=2*std::atan2(dot(a,cross(b,c)),
                la*lb*lc+dot(a,b)*lc+dot(b,c)*la+dot(c,a)*lb);
        } else {
            if(size+2>stack.size())throw std::runtime_error("winding BVH stack capacity");
            stack[size++]=node.right;stack[size++]=node.left;
        }
    }
    return value;
}
double BodyWinding::number(Vec3 p,uint32_t mesh,bool exact) const {
    return evaluate(p,mesh,exact).angle/12.56637061435917295385;
}
bool BodyWinding::closedInside(Vec3 p,uint32_t mesh,bool& result) const {
    const auto& diagnostic=topology.meshDiagnostics[mesh];
    if(diagnostic.boundaryEdges||diagnostic.nonmanifoldEdges||diagnostic.orientationConflicts)return false;
    // On a closed oriented surface, winding is the integer oriented ray
    // degree, including overlapping components (parity would be incorrect).
    // Edge/vertex, nearly parallel and origin-on-surface cases use winding.
    const Vec3 direction{.7548776662466927,.5698402909980532,1};
    const double margin=1e-10*(1+length(p));bool ambiguous=false;int32_t degree=0;
    tree.ray(p,direction,[&](uint32_t face){
        if(ambiguous||topology.faceMesh[face]!=mesh)return;auto ids=topology.face(face);
        Vec3 a=positions.get(ids[0]),e=positions.get(ids[1])-a,f=positions.get(ids[2])-a;
        Vec3 h=cross(direction,f);double determinant=dot(e,h);
        double le=length(e),lf=length(f),scale=le*lf*length(direction);
        if(std::abs(determinant)<=1e-12*scale){ambiguous=true;return;}
        Vec3 offset=p-a,q=cross(offset,e);double u=dot(offset,h)/determinant,v=dot(direction,q)/determinant,t=dot(f,q)/determinant;
        double baryMargin=std::max(1e-9,1e-12*(1+length(offset)/std::min(le,lf))*scale/std::abs(determinant));
        if(baryMargin>1e-4){ambiguous=true;return;}
        if(u< -baryMargin||v< -baryMargin||u+v>1+baryMargin||t< -margin)return;
        if(u<=baryMargin||v<=baryMargin||u+v>=1-baryMargin||t<=margin+baryMargin*std::max(le,lf)){ambiguous=true;return;}
        degree+=determinant<0?1:-1;
    },margin);
    if(ambiguous)return false;result=degree>0;return true;
}
bool BodyWinding::inside(Vec3 p,uint32_t mesh) const {
    SpeedScope profile(SpeedKernel::WindingInside);
    if(mesh>=topology.meshes.size()||!topology.meshes[mesh].solid||!finite(p))throw std::runtime_error("invalid body winding query");
    if(topology.arbitraryCollider(mesh))return arbitrary->inside(p,mesh);
    bool result=false;if(closedInside(p,mesh,result))return result;
    return insideSolidAngle(p,mesh);
}
bool BodyWinding::insideSolidAngle(Vec3 p,uint32_t mesh,double opening) const {
    if(!(opening>=2&&std::isfinite(opening)))throw std::runtime_error("invalid winding opening");
    auto value=evaluate(p,mesh,false,opening);constexpr double halfAngle=6.28318530717958647693;
    if(value.boundary)return true; // unchanged core vertices may lie on the target
    if(value.angle-value.error>halfAngle)return true;
    if(value.angle+value.error<halfAngle)return false;
    // Refine an inconclusive certified interval before traversing every facet.
    // Keep the same error bound and exact fallback at the threshold.
    value=evaluate(p,mesh,false,opening*2);
    if(value.boundary||value.angle-value.error>halfAngle)return true;
    if(value.angle+value.error<halfAngle)return false;
    value=evaluate(p,mesh,true);return value.boundary||value.angle>halfAngle;
}
bool BodyWinding::insideAny(Vec3 p) const {
    for(uint32_t m=0;m<topology.meshes.size();++m)
        if(topology.meshes[m].solid&&inside(p,m))return true;
    return false;
}
} // namespace SansarClothFit
