// SPDX-License-Identifier: Apache-2.0
#include "Topology.h"
#include "FitWorkCheckpoint.h"
#include "Geometry.h"
#include "Bvh.h"
#include <map>
#include <numeric>
namespace SansarClothFit {
uint32_t Topology::add(const MeshInput& m, bool active, Soa3& p, Soa3& r) {
    Topology next=*this;Soa3 positions=p,rest=r;
    auto id=next.addInPlace(m,active,positions,rest);
    *this=std::move(next);p=std::move(positions);r=std::move(rest);return id;
}
uint32_t Topology::addInPlace(const MeshInput& m, bool active, Soa3& p, Soa3& r) {
    p.validate(vertexMesh.size());r.validate(vertexMesh.size());
    checkedBudget(meshes.size()+1,1024);checkedBudget(p.size()+m.positions.size(),sceneVertexBudget);
    checkedBudget(faceA.size()+m.triangles.size(),sceneFaceBudget);
    checkedBudget(edgeA.size()+3*m.triangles.size(),sceneEdgeBudget);
    if (m.positions.empty() || m.triangles.empty() || m.positions.size() > 1000000)
        throw std::runtime_error("empty or oversized mesh");
    if (!m.rest.empty() && m.rest.size() != m.positions.size())
        throw std::runtime_error("rest/position count mismatch");
    if(m.calibratedFabric)m.fabric.validate();
    if(!m.charts.empty()&&m.charts.size()!=m.triangles.size())throw std::runtime_error("chart/face count mismatch");
    for(const auto& chart:m.charts){restTriangle(chart,m.fabric);
        if(!finite(chart.weft)||!finite(chart.warp)||std::abs(dot(chart.weft,chart.weft)-1)>1e-6||
           std::abs(dot(chart.warp,chart.warp)-1)>1e-6||std::abs(dot(chart.weft,chart.warp))>1e-6)
            throw std::runtime_error("invalid chart frame");}
    for(auto a:m.foldAngles)if(!std::isfinite(a)||std::abs(a)>3.14159265358979323846)throw std::runtime_error("invalid authored fold angle");
    if (!std::isfinite(m.density) || m.density <= 0 || m.density>10000 || !std::isfinite(m.young) || m.young <= 0 || m.young>1e12)
        throw std::runtime_error("invalid density/membrane material");
    if(!std::isfinite(m.bending)||m.bending<0||m.bending>1e9)throw std::runtime_error("invalid bending stiffness");
    if (!m.pins.empty() && m.pins.size() != m.positions.size())
        throw std::runtime_error("pin/position count mismatch");
    if (!m.locked.empty() && m.locked.size() != m.positions.size())
        throw std::runtime_error("locked/position count mismatch");
    for (auto p : m.pins)
        if (!std::isfinite(p) || p < 0 || p > 1)
            throw std::runtime_error("pin weight outside [0,1]");
    if (!std::isfinite(m.halfThickness) || m.halfThickness < 0 || !std::isfinite(m.friction) ||
        m.friction < 0 || m.friction > 2)
        throw std::runtime_error("invalid collision material");
    if(!std::isfinite(m.bodySkinOffset)||m.bodySkinOffset<0||m.bodySkinOffset>.01)
        throw std::runtime_error("body skin offset outside [0,10] mm");
    uint32_t id = uint32_t(meshes.size()), base = uint32_t(p.size());
    MeshRange range;
    range.vertexBegin = base;
    range.vertexEnd = base + uint32_t(m.positions.size());
    range.faceBegin = uint32_t(faceA.size());
    range.edgeBegin = uint32_t(edgeA.size());
    range.active = active;
    range.solid = m.solid;
    if(m.wornLayerSide!=1&&m.wornLayerSide!=-1)throw std::runtime_error("invalid worn layer side");
    range.wornLayerSide = m.wornLayerSide;
    meshNames.push_back(m.name);
    range.halfThickness = m.halfThickness;
    range.bodySkinOffset = m.bodySkinOffset;
    range.friction = m.friction;
    for (uint32_t i = 0; i < m.positions.size(); ++i) {
        fitScanCheckpoint(i);
        auto supported=[](Vec3 v){return finite(v)&&std::max({std::abs(v.x),std::abs(v.y),std::abs(v.z)})<=10000;};
        if (!supported(m.positions[i]) || (!m.rest.empty() && !supported(m.rest[i])))
            throw std::runtime_error("nonfinite/unsupported position/rest");
    }
    auto appendVertex=[&](uint32_t i) {
        p.push(m.positions[i]);
        r.push(m.rest.empty() ? m.positions[i] : m.rest[i]);
        contactRest.push(m.rest.empty() ? m.positions[i] : m.rest[i]);
        vertexMesh.push_back(id);
        vertexLocked.push_back(!m.locked.empty() && m.locked[i]);
    };
    std::shared_ptr<ArbitraryCollider> arbitrary;
    std::vector<uint32_t> compact;
    if(m.collider.policy==ColliderPolicy::ArbitrarySurface) {
        if(active || !m.solid || (!m.collider.faces.empty() && m.collider.faces.size()!=m.triangles.size()))
            throw std::runtime_error("invalid arbitrary collider descriptor");
        checkedBudget(m.collider.seams.size(),sceneVertexBudget);
        arbitrary=std::make_shared<ArbitraryCollider>();
        arbitrary->input=m.collider;
        arbitrary->faceOrdinals.reserve(m.triangles.size());
        compact.assign(m.positions.size(),invalidId);
        for(uint32_t f=0;f<m.triangles.size();++f) {
            fitScanCheckpoint(f);
            const auto tri=m.triangles[f];
            for(auto v:tri)if(v>=m.positions.size())throw std::runtime_error("triangle outside vertex range");
            const auto n=cross(m.positions[tri[1]]-m.positions[tri[0]],m.positions[tri[2]]-m.positions[tri[0]]);
            if(n.x==0 && n.y==0 && n.z==0) {
                ++arbitrary->ignoredZeroArea;
                continue;
            }
            arbitrary->faceOrdinals.push_back(f);
            for(auto v:tri)compact[v]=0;
        }
        if(arbitrary->faceOrdinals.empty())throw std::runtime_error("arbitrary collider has no usable facets");
        for(uint32_t v=0;v<compact.size();++v)if(compact[v]!=invalidId) {
            compact[v]=checkedIndex(arbitrary->vertexOrdinals.size());
            arbitrary->vertexOrdinals.push_back(v);
            appendVertex(v);
        }
        range.vertexEnd=checkedIndex(p.size());

        // A dropped render vertex can be the hub of an authored seam group.
        // Preserve its identity links between surviving vertices.
        std::vector<uint32_t> seamParent(m.positions.size());
        std::iota(seamParent.begin(),seamParent.end(),0u);
        auto seamRoot=[&](uint32_t v) {
            while(seamParent[v]!=v){seamParent[v]=seamParent[seamParent[v]];v=seamParent[v];}
            return v;
        };
        auto& seams=arbitrary->input.seams;
        seams.clear();
        for(auto seam:m.collider.seams) {
            if(seam.first>=compact.size() || seam.second>=compact.size())
                throw std::runtime_error("collider seam outside vertex range");
            const auto a=seamRoot(seam.first), b=seamRoot(seam.second);
            seamParent[std::max(a,b)]=std::min(a,b);
        }
        std::vector<uint32_t> first(m.positions.size(),invalidId);
        for(auto v:arbitrary->vertexOrdinals) {
            auto& representative=first[seamRoot(v)];
            if(representative==invalidId)representative=compact[v];
            else seams.push_back({representative,compact[v]});
        }
    } else {
        for(uint32_t v=0;v<m.positions.size();++v)appendVertex(v);
    }
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edges;
    std::map<std::pair<uint32_t, uint32_t>, int> orientation;
    const auto faceCount=arbitrary?arbitrary->faceOrdinals.size():m.triangles.size();
    for(size_t f=0;f<faceCount;++f) {
        fitScanCheckpoint(f);
        auto t=m.triangles[arbitrary?arbitrary->faceOrdinals[f]:f];
        for (auto v : t)
            if (v >= m.positions.size())
                throw std::runtime_error("triangle outside vertex range");
        if(!arbitrary) {
            double area=length(cross(m.positions[t[1]] - m.positions[t[0]], m.positions[t[2]] - m.positions[t[0]]));
            if (!std::isfinite(area)||area < 1e-10)
                throw std::runtime_error("degenerate triangle");
        }
        for (auto& v : t)
            v = base+(arbitrary?compact[v]:v);
        faceA.push_back(t[0]);
        faceB.push_back(t[1]);
        faceC.push_back(t[2]);
        faceMesh.push_back(id);
        for (int k = 0; k < 3; ++k) {
            edges[std::minmax(t[k], t[(k + 1) % 3])].push_back(t[(k + 2) % 3]);
            orientation[std::minmax(t[k], t[(k + 1) % 3])]+=t[k]<t[(k+1)%3]?1:-1;
        }
    }
    MeshTopologyDiagnostic diagnostic;
    std::vector<uint32_t> parent(range.vertexEnd-base);std::vector<bool> used(parent.size(),false);
    for(uint32_t v=0;v<parent.size();++v)parent[v]=v;
    auto root=[&](uint32_t v){while(parent[v]!=v){parent[v]=parent[parent[v]];v=parent[v];}return v;};
    for (const auto& e : edges) {
        fitScanCheckpoint(edgeA.size()-range.edgeBegin);
        if (e.second.size() > 2 && (active || !m.solid))
            throw std::runtime_error("nonmanifold edge");
        diagnostic.boundaryEdges+=e.second.size()==1;
        diagnostic.nonmanifoldEdges+=e.second.size()>2;
        diagnostic.orientationConflicts+=e.second.size()==2&&orientation[e.first]!=0;
        auto a=e.first.first-base,b=e.first.second-base;used[a]=used[b]=true;
        auto ra=root(a),rb=root(b);parent[std::max(ra,rb)]=std::min(ra,rb);
        edgeA.push_back(e.first.first);
        edgeB.push_back(e.first.second);
        edgeMesh.push_back(id);
        edgeOpp0.push_back(e.second[0]);
        edgeOpp1.push_back(e.second.size() == 2 ? e.second[1] : invalidId);
    }
    range.faceEnd = uint32_t(faceA.size());
    range.edgeEnd = uint32_t(edgeA.size());
    if(arbitrary) {
        arbitraryColliders.resize(id+1);
        arbitraryColliders[id]=std::move(arbitrary);
    }
    for(uint32_t v=0;v<parent.size();++v)if(used[v]&&root(v)==v)++diagnostic.components;
    for(uint32_t f=range.faceBegin;f<range.faceEnd;++f)faceComponent.push_back(base+root(faceA[f]-base));
    meshDiagnostics.push_back(diagnostic);
    meshes.push_back(range);
    return id;
}
static double pointSegmentDistance(Vec3 p,Vec3 a,Vec3 b) {
    Vec3 edge=b-a;double den=dot(edge,edge);
    return length(p-a-edge*(den>1e-24?std::clamp(dot(p-a,edge)/den,0.,1.):0));
}
void Topology::cookRestContacts() {
    restStitchRadius=0;
    for(auto m:meshes)if(!m.solid)
        restStitchRadius=std::max(restStitchRadius,(2*m.halfThickness+.0005)/sewnRestContactScale);
    std::vector<std::pair<uint32_t,uint32_t>> local;
    if(!stitched.empty()) {
        Bvh tree;tree.build(*this,contactRest,false);
        for(uint32_t i=0;i<stitched.size();++i) {
            auto [a,b]=stitched[i];auto mesh=vertexMesh[a];
            if(mesh!=vertexMesh[b]||meshes[mesh].solid)continue;
            Vec3 p=contactRest.get(a);Aabb box;box.add(p);
            tree.query(box.expanded(restStitchRadius),[&](uint32_t f) {
                if(faceMesh[f]!=mesh)return;
                auto tri=face(f);
                for(unsigned k=0;k<3;++k) {
                    auto u=tri[k],v=tri[(k+1)%3];
                    if(pointSegmentDistance(p,contactRest.get(u),contactRest.get(v))<=restStitchRadius) {
                        local.emplace_back(u,i);local.emplace_back(v,i);
                    }
                }
            });
        }
    }
    restStitches=makeCsr(checkedIndex(vertexMesh.size()),std::move(local));
}
double Topology::vertexFaceContactGap(uint32_t v, Triangle f, double gap) const {
    auto mesh=vertexMesh[v];
    if(mesh!=vertexMesh[f[0]]||meshes[mesh].solid)return gap;
    Vec3 p=contactRest.get(v),a=contactRest.get(f[0]),b=contactRest.get(f[1]),c=contactRest.get(f[2]);
    if(!scaledSewnRestGap)for(unsigned axis=0;axis<3;++axis)
        if(p[axis]<std::min({a[axis],b[axis],c[axis]})-1.1*gap-1e-12 ||
           p[axis]>std::max({a[axis],b[axis],c[axis]})+1.1*gap+1e-12)return gap;
    double distance=length(p-closestTriangle(p,a,b,c).point);
    if(!scaledSewnRestGap)return distance<1.1*gap?0:gap;
    auto path=[&](uint32_t i) {
        auto [sa,sb]=stitched[i];if(vertexMesh[sa]!=mesh||vertexMesh[sb]!=mesh)return;
        double first=length(p-contactRest.get(sa));
        if(first>=std::min(distance,gap/sewnRestContactScale))return;
        Vec3 q=contactRest.get(sb);
        distance=std::min(distance,first+length(q-closestTriangle(q,a,b,c).point));
    };
    if(gap/sewnRestContactScale>restStitchRadius||restStitches.offsets.size()!=vertexMesh.size()+1)
        for(uint32_t i=0;i<stitched.size();++i)path(i);
    else for(uint32_t k=restStitches.offsets[v];k<restStitches.offsets[v+1];++k)path(restStitches.ids[k]);
    return distance<=1e-12?0:std::min(gap,sewnRestContactScale*distance);
}
double Topology::edgeContactGap(uint32_t a,uint32_t b,uint32_t c,uint32_t d,double gap) const {
    auto mesh=vertexMesh[a];
    if(mesh!=vertexMesh[c]||meshes[mesh].solid)return gap;
    Vec3 pa=contactRest.get(a),pb=contactRest.get(b),pc=contactRest.get(c),pd=contactRest.get(d);
    if(!scaledSewnRestGap)for(unsigned axis=0;axis<3;++axis)
        if(std::max(pa[axis],pb[axis])<std::min(pc[axis],pd[axis])-1.1*gap-1e-12 ||
           std::max(pc[axis],pd[axis])<std::min(pa[axis],pb[axis])-1.1*gap-1e-12)return gap;
    auto cp=closestEdges(pa,pb,pc,pd);double distance=length(cp.a-cp.b);
    if(!scaledSewnRestGap)return distance<1.1*gap?0:gap;
    auto path=[&](uint32_t i) {
        auto [sa,sb]=stitched[i];if(vertexMesh[sa]!=mesh||vertexMesh[sb]!=mesh)return;
        Vec3 p=contactRest.get(sa),q=contactRest.get(sb);
        double left=pointSegmentDistance(p,pa,pb);
        if(left>=std::min(distance,gap/sewnRestContactScale))return;
        distance=std::min(distance,left+pointSegmentDistance(q,pc,pd));
    };
    if(gap/sewnRestContactScale>restStitchRadius||restStitches.offsets.size()!=vertexMesh.size()+1)
        for(uint32_t i=0;i<stitched.size();++i)path(i);
    else for(uint32_t k=restStitches.offsets[a];k<restStitches.offsets[a+1];++k)path(restStitches.ids[k]);
    return distance<=1e-12?0:std::min(gap,sewnRestContactScale*distance);
}
void Topology::cook() {
    std::vector<std::pair<uint32_t, uint32_t>> n, f, ve;
    for (uint32_t e = 0; e < edgeA.size(); ++e) {
        fitScanCheckpoint(e);
        n.emplace_back(edgeA[e], edgeB[e]);
        n.emplace_back(edgeB[e], edgeA[e]);
        ve.emplace_back(edgeA[e], e);
        ve.emplace_back(edgeB[e], e);
    }
    for (uint32_t i = 0; i < faceA.size(); ++i) {
        fitScanCheckpoint(i);
        for (auto v : face(i))
            f.emplace_back(v, i);
    }
    uint32_t count = uint32_t(vertexMesh.size());
    neighbors = makeCsr(count, std::move(n));
    fitCheckpoint();
    faces = makeCsr(count, std::move(f));
    fitCheckpoint();
    vertexEdges = makeCsr(count, std::move(ve));
    fitCheckpoint();
    std::vector<uint32_t> color(count, invalidId);
    std::vector<std::pair<uint32_t, uint32_t>> groups;
    uint32_t maxColor = 0;
    for (uint32_t v = 0; v < count; ++v)
        if (meshes[vertexMesh[v]].active) {
            std::vector<bool> used(maxColor + 2, false);
            if(seamNeighbors.offsets.size()==count+1)
                for(uint32_t k=seamNeighbors.offsets[v];k<seamNeighbors.offsets[v+1];++k){
                    auto c=color[seamNeighbors.ids[k]];if(c!=invalidId)used[c]=true;}
            for (uint32_t k = neighbors.offsets[v]; k < neighbors.offsets[v + 1]; ++k) {
                uint32_t c = color[neighbors.ids[k]];
                if (c != invalidId)
                    used[c] = true;
            }
            // The opposite hinge corners also share a bending energy. Keep
            // this coloring adjacency separate from OGC's actual mesh one-ring.
            for(uint32_t k=faces.offsets[v];k<faces.offsets[v+1];++k) {
                auto tri=face(faces.ids[k]);
                for(auto u:tri)for(uint32_t j=vertexEdges.offsets[u];j<vertexEdges.offsets[u+1];++j) {
                    auto e=vertexEdges.ids[j];auto a=edgeOpp0[e],b=edgeOpp1[e];
                    uint32_t other=a==v?b:b==v?a:invalidId;
                    if(other!=invalidId&&color[other]!=invalidId)used[color[other]]=true;
                }
            }
            uint32_t c = 0;
            while (used[c])
                ++c;
            color[v] = c;
            maxColor = std::max(maxColor, c);
            groups.emplace_back(c, v);
        }
    colors = makeCsr(maxColor + 1, std::move(groups));
}
} // namespace SansarClothFit
