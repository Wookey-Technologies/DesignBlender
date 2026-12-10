// SPDX-License-Identifier: Apache-2.0
#include "BodyContactField.h"
#include "FitWorkCheckpoint.h"
#include "Geometry.h"
#include <map>
#include <numeric>
#include <unordered_map>

namespace SansarClothFit {
namespace {
struct Incidence {
    uint32_t face, corner;
    bool forward;
};
struct Link {
    uint32_t face = invalidId, corner = 0;
    bool reverse = false;
    bool geometric = false;
};
class Roots {
    std::vector<uint32_t> parent;
  public:
    explicit Roots(size_t count) : parent(count) { std::iota(parent.begin(),parent.end(),0u); }
    uint32_t root(uint32_t i) {
        while(parent[i]!=i) {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    }
    void join(uint32_t a,uint32_t b) {
        a=root(a);b=root(b);
        parent[std::max(a,b)]=std::min(a,b);
    }
};
bool contains(const Aabb& box,Vec3 p) {
    return p.x>=box.lo.x && p.x<=box.hi.x && p.y>=box.lo.y &&
           p.y<=box.hi.y && p.z>=box.lo.z && p.z<=box.hi.z;
}
Vec3 faceUnit(Vec3 n) {
    // Scaling keeps the authored direction for very small triangles.
    const double scale=std::max({std::abs(n.x),std::abs(n.y),std::abs(n.z)});
    return scale>0?unit(n/scale):Vec3{};
}
} // namespace

namespace {
constexpr size_t seamIncidenceBudget = 1200000, seamProbeBudget = 32000000;
using Cell = std::array<int, 3>;
struct SeamKey {
    Cell first, second;
    uint32_t element;
    bool operator==(const SeamKey& other) const {
        return element == other.element && first == other.first && second == other.second;
    }
};
struct SeamHash {
    size_t operator()(const SeamKey& key) const {
        size_t hash = key.element;
        for (const auto& cell : {key.first, key.second})
            for (const auto coordinate : cell)
                hash ^= size_t(coordinate) + 0x9e3779b9u + (hash << 6) + (hash >> 2);
        return hash;
    }
};
SeamKey seamKey(Cell a, Cell b, uint32_t element) {
    if (b < a) std::swap(a, b);
    return {a, b, element};
}
struct SeamBucket {
    uint32_t first = invalidId;
    bool boundary = false;
};
} // namespace

double colliderSeamTolerance(const Aabb& bodyBounds) {
    const auto span = bodyBounds.hi - bodyBounds.lo;
    return 1e-6 * std::hypot(span.x, span.y, span.z);
}

ColliderSeamResult matchColliderSeams(const std::vector<ColliderSeamEdge>& edges, const Aabb& bodyBounds) {
    ColliderSeamResult result;
    const double tolerance = colliderSeamTolerance(bodyBounds);
    if (!(tolerance > 0) || !std::isfinite(tolerance)) return result;

    // Bound incidence storage and the total work of probing cells and testing
    // their occupants. A partial census cannot certify a seam.
    if (edges.size() > seamIncidenceBudget) {
        result.capped = true;
        return result;
    }
    const auto scaled = [&](Vec3 p) { return (p - bodyBounds.lo) / (2 * tolerance); };
    const auto cellOf = [](Vec3 p) {
        return Cell{int(std::floor(p.x)), int(std::floor(p.y)), int(std::floor(p.z))};
    };
    struct Neighborhood { Cell low, high; };
    const Vec3 halfCell{.5, .5, .5};
    const auto neighborhood = [&](Vec3 point) {
        const auto p = scaled(point);
        // Round outwards to cover exact matches on the tolerance boundary.
        constexpr double pad = 1e-9;
        const Vec3 margin = halfCell + Vec3{pad, pad, pad};
        return Neighborhood{cellOf(p - margin), cellOf(p + margin)};
    };

    std::unordered_map<SeamKey, SeamBucket, SeamHash> buckets;
    buckets.reserve(edges.size());
    std::vector<uint32_t> next(edges.size());
    for (uint32_t i = 0; i < edges.size(); ++i) {
        fitScanCheckpoint(i);
        const auto& e = edges[i];
        auto& bucket = buckets[seamKey(cellOf(scaled(e.start)), cellOf(scaled(e.end)), e.element)];
        next[i] = bucket.first;
        bucket.first = i;
        bucket.boundary |= e.boundary;
    }

    size_t probes = 0, bucketsVisited = 0;
    std::vector<uint32_t> partner(edges.size(), invalidId);
    const double toleranceSquared = tolerance * tolerance;
    const auto close = [=](Vec3 a, Vec3 b) {
        const auto delta = a - b;
        // Compare in scaled units if squaring would overflow or underflow.
        if (!std::isfinite(toleranceSquared) || toleranceSquared == 0)
            return std::hypot(delta.x, delta.y, delta.z) <= tolerance;
        return dot(delta, delta) <= toleranceSquared;
    };
    for (const auto& entry : buckets) {
        fitScanCheckpoint(bucketsVisited++);
        const auto& key = entry.first;
        const auto& bucket = entry.second;
        if (!bucket.boundary) continue;
        for (uint32_t i = bucket.first; i != invalidId; i = next[i]) {
            const auto& edge = edges[i];
            if (!edge.boundary) continue;

            uint32_t candidate = invalidId;
            bool ambiguous = false;
            bool opposite = false;
            const auto countIncidences = [&](const SeamBucket& otherBucket) {
                for (uint32_t j = otherBucket.first; j != invalidId; j = next[j]) {
                    if (i == j || candidate == j) continue;
                    if (++probes > seamProbeBudget) {
                        ambiguous = true;
                        return;
                    }
                    fitScanCheckpoint(probes);
                    const auto& other = edges[j];
                    const bool reversed = close(edge.start, other.end) && close(edge.end, other.start);
                    if (!reversed && !(close(edge.start, other.start) && close(edge.end, other.end))) continue;
                    if (candidate != invalidId) {
                        ambiguous = true;
                        return;
                    }
                    candidate = j;
                    opposite = reversed && other.boundary && edge.face != other.face &&
                        !(edge.hasSourceVertexIds && other.hasSourceVertexIds) &&
                        dot(edge.end - edge.start, other.end - other.start) < 0;
                }
            };

            // Check the current key first so dense coincident edges can prove
            // ambiguity without walking the neighboring cells.
            countIncidences(bucket);
            const auto start = neighborhood(edge.start), end = neighborhood(edge.end);
            for (int x = start.low[0]; x <= start.high[0] && !ambiguous; ++x)
            for (int y = start.low[1]; y <= start.high[1] && !ambiguous; ++y)
            for (int z = start.low[2]; z <= start.high[2] && !ambiguous; ++z)
            for (int u = end.low[0]; u <= end.high[0] && !ambiguous; ++u)
            for (int v = end.low[1]; v <= end.high[1] && !ambiguous; ++v)
            for (int w = end.low[2]; w <= end.high[2] && !ambiguous; ++w) {
                const auto neighbor = seamKey({x, y, z}, {u, v, w}, edge.element);
                if (neighbor == key) continue;
                if (++probes > seamProbeBudget) {
                    ambiguous = true;
                    break;
                }
                fitScanCheckpoint(probes);
                const auto found = buckets.find(neighbor);
                if (found != buckets.end()) countIncidences(found->second);
            }
            if (probes > seamProbeBudget) {
                result.capped = true;
                return result;
            }
            if (!ambiguous && opposite) partner[i] = candidate;
        }
    }
    for (uint32_t i = 0; i < edges.size(); ++i) {
        fitScanCheckpoint(i);
        const auto j = partner[i];
        if (j < i && partner[j] == i) result.matches.push_back({j, i});
    }
    for (const auto& entry : buckets) {
        fitScanCheckpoint(bucketsVisited++);
        const auto& bucket = entry.second;
        if (!bucket.boundary) continue;
        bool open = false;
        for (uint32_t i = bucket.first; !open && i != invalidId; i = next[i]) {
            const auto j = partner[i];
            open = edges[i].boundary && (j == invalidId || partner[j] != i);
        }
        result.openKeys += open;
    }
    return result;
}

BodyContactField::BodyContactField(const Topology& t,const Soa3& x,const Bvh& b)
    : topology(t),positions(x),tree(b),faces(t.faceA.size()),
      componentsByMesh(t.meshes.size()) {
    build();
}
void BodyContactField::build() {
    // Use source incidence and posed seam links to orient the contact field.
    for(uint32_t mesh=0;mesh<topology.meshes.size();++mesh) {
        size_t visited=0;
        const auto* descriptor=topology.arbitraryCollider(mesh);
        if(!descriptor)continue;
        const auto range=topology.meshes[mesh];
        const auto faceCount=range.faceEnd-range.faceBegin;
        diagnostic.ignoredZeroArea+=descriptor->ignoredZeroArea;
        const auto vertexCount=range.vertexEnd-range.vertexBegin;
        Roots vertices(vertexCount);
        if(!descriptor->input.seams.empty()) {
            Roots source(vertexCount);
            for(auto seam:descriptor->input.seams)source.join(seam.first,seam.second);
            std::map<std::pair<uint32_t,std::array<double,3>>,uint32_t> atPose;
            for(auto seam:descriptor->input.seams)for(auto v:{seam.first,seam.second}) {
                const auto p=positions.get(range.vertexBegin+v);
                const auto existing=atPose.emplace(std::make_pair(source.root(v),std::array<double,3>{p.x,p.y,p.z}),v);
                vertices.join(v,existing.first->second);
            }
        }
        std::unordered_map<uint64_t, std::vector<Incidence>> edges;
        edges.reserve(3ull * faceCount);
        for(uint32_t i=0;i<faceCount;++i) {
            fitScanCheckpoint(i);
            auto tri=topology.face(range.faceBegin+i);
            auto& face=faces[range.faceBegin+i];
            auto ordinal=descriptor->faceOrdinals[i];
            face.source=descriptor->input.faceSource(mesh,ordinal);
            std::array<uint32_t,3> corners{};
            for(unsigned k=0;k<3;++k)corners[k]=vertices.root(tri[k]-range.vertexBegin);
            for(unsigned k=0;k<3;++k) {
                auto a=corners[k],b=corners[(k+1)%3];
                const auto key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
                edges[key].push_back({i,k,a<b});
            }
        }
        std::vector<std::array<Link,3>> links(faceCount);
        auto linkPair=[&](Incidence a,Incidence b) {
            const bool reverse=a.forward==b.forward;
            links[a.face][a.corner]={b.face,b.corner,reverse};
            links[b.face][b.corner]={a.face,a.corner,reverse};
            diagnostic.windingRepairs+=reverse;
        };
        bool hasUnauthoredBoundary = false;
        for (const auto& entry : edges) {
            fitScanCheckpoint(visited++);
            const auto& fan = entry.second;
            if (fan.size() == 1) {
                ++diagnostic.openEdges;
                hasUnauthoredBoundary |= !faces[range.faceBegin + fan.front().face].source.hasSourceVertexIds;
            } else if (fan.size() > 2) ++diagnostic.nonmanifoldEdges;
            else linkPair(fan[0], fan[1]);
        }
        Aabb bodyBounds;
        if (hasUnauthoredBoundary && 3ull * faceCount > seamIncidenceBudget) {
            ++diagnostic.seamWorkCapHits;
        } else if (hasUnauthoredBoundary) {
            for (uint32_t v = range.vertexBegin; v < range.vertexEnd; ++v) bodyBounds.add(positions.get(v));
            std::vector<ColliderSeamEdge> geometricEdges;
            geometricEdges.reserve(3ull * faceCount);
            for (const auto& entry : edges) {
                const auto& fan = entry.second;
                for (const auto use : fan) {
                    fitScanCheckpoint(visited++);
                    const auto global = range.faceBegin + use.face;
                    const auto tri = topology.face(global);
                    const auto& source = faces[global].source;
                    geometricEdges.push_back({positions.get(tri[use.corner]), positions.get(tri[(use.corner + 1) % 3]),
                        use.face, use.corner, source.element, fan.size() == 1, source.hasSourceVertexIds});
                }
            }
            const auto seams = matchColliderSeams(geometricEdges, bodyBounds);
            diagnostic.openSeamKeys += seams.openKeys;
            diagnostic.seamWorkCapHits += seams.capped;
            for (const auto& match : seams.matches) {
                const auto& a = geometricEdges[match.first];
                const auto& b = geometricEdges[match.second];
                links[a.face][a.corner] = {b.face, b.corner, false, true};
                links[b.face][b.corner] = {a.face, a.corner, false, true};
                ++diagnostic.stitchedPairs;
                diagnostic.openEdges -= 2;
            }
        }
        const double seamTolerance = hasUnauthoredBoundary ? colliderSeamTolerance(bodyBounds) : 0;
        // Split each nonmanifold fan first. A path through ordinary edges can
        // independently establish both sheet membership and relative winding.
        std::vector<uint32_t> sheet(faceCount,invalidId), pending;
        std::vector<int8_t> direction(faceCount,0);
        std::vector<bool> orientable(faceCount,true);
        for(uint32_t seed=0;seed<faceCount;++seed) {
            fitScanCheckpoint(seed);
            if(direction[seed])continue;
            pending.assign(1,seed);
            sheet[seed]=seed;
            direction[seed]=1;
            for(size_t i=0;i<pending.size();++i) {
                fitScanCheckpoint(visited++);
                const auto f=pending[i];
                for(const auto& link:links[f]) {
                    if(link.face==invalidId)continue;
                    const auto expected=int8_t(direction[f]*(link.reverse?-1:1));
                    if(!direction[link.face]) {
                        sheet[link.face]=seed;
                        direction[link.face]=expected;
                        pending.push_back(link.face);
                    } else if(direction[link.face]!=expected)orientable[seed]=false;
                }
            }
        }
        for(const auto& entry:edges) {
            fitScanCheckpoint(visited++);
            const auto& fan=entry.second;
            if(fan.size()<=2)continue;
            std::map<uint32_t,std::vector<Incidence>> bySheet;
            for(auto incidence:fan)bySheet[sheet[incidence.face]].push_back(incidence);
            for(const auto& item:bySheet) {
                const auto& pair=item.second;
                if(pair.size()!=2||!orientable[item.first])continue;
                const auto a=pair[0],b=pair[1];
                if(a.face!=b.face && a.forward!=(b.forward^(direction[a.face]!=direction[b.face])))
                    linkPair(a,b);
            }
        }
        std::vector<int8_t> orientation(faceCount,0);
        std::vector<uint32_t> patch;
        for(uint32_t seed=0;seed<faceCount;++seed) {
            fitScanCheckpoint(seed);
            if(orientation[seed])continue;
            patch.clear();
            patch.push_back(seed);
            orientation[seed]=1;
            bool closed=true;
            size_t openHalfEdges=0;
            const auto component=checkedIndex(components.size());
            Component record;
            record.bodyMesh=mesh;
            double volume=0, absoluteTerms=0, area=0;
            bool geometricallyClosed=false;
            auto origin=positions.get(topology.faceA[range.faceBegin+seed]);
            for(size_t i=0;i<patch.size();++i) {
                fitScanCheckpoint(visited++);
                auto f=patch[i],global=range.faceBegin+f;
                faces[global].component=component;
                auto tri=topology.face(global);
                auto a=positions.get(tri[0]),b=positions.get(tri[1]),c=positions.get(tri[2]);
                record.bounds.add(a);record.bounds.add(b);record.bounds.add(c);
                auto term=orientation[f]*dot(a-origin,cross(b-origin,c-origin));
                volume+=term;
                if (hasUnauthoredBoundary) area += .5 * length(cross(b-a,c-a));
                absoluteTerms+=std::abs(term);
                for(auto& link:links[f]) {
                    if(link.face==invalidId) {
                        closed=false;
                        ++openHalfEdges;
                        continue;
                    }
                    geometricallyClosed |= link.geometric;
                    auto expected=orientation[f]*(link.reverse?-1:1);
                    if(!orientation[link.face]) {
                        orientation[link.face]=int8_t(expected);
                        patch.push_back(link.face);
                    } else if(orientation[link.face]!=expected) {
                        links[link.face][link.corner]={};
                        link={};
                        ++diagnostic.contradictoryEdges;
                        closed=false;
                        ++openHalfEdges;
                    }
                }
            }
            double span=length(record.bounds.hi-record.bounds.lo);
            record.boundaryTolerance=std::max(span*1e-12,
                8*std::numeric_limits<double>::epsilon()*(1+length(origin)));
            double volumeFloor=64*std::numeric_limits<double>::epsilon()*absoluteTerms;
            // V / area measures effective thickness. Require geometrically
            // sealed sheets to enclose more than two stitch tolerances.
            if(geometricallyClosed)volumeFloor=std::max(volumeFloor,12*seamTolerance*area);
            bool volumeKind=closed && std::isfinite(volume) && std::abs(volume)>volumeFloor;
            if(volumeKind) {
                record.windingMesh=checkedIndex(oriented.meshes.size());
                MeshRange windingRange;
                windingRange.solid=1;
                windingRange.faceBegin=checkedIndex(oriented.faceA.size());
                for(auto f:patch) {
                    fitScanCheckpoint(visited++);
                    if(volume<0)orientation[f]=-orientation[f];
                    auto global=range.faceBegin+f;
                    auto tri=topology.face(global);
                    if(orientation[f]<0)std::swap(tri[1],tri[2]);
                    oriented.faceA.push_back(tri[0]);
                    oriented.faceB.push_back(tri[1]);
                    oriented.faceC.push_back(tri[2]);
                    oriented.faceMesh.push_back(record.windingMesh);
                }
                windingRange.faceEnd=checkedIndex(oriented.faceA.size());
                oriented.meshes.push_back(windingRange);
                ++diagnostic.volumes;
            } else {
                ++diagnostic.shells;
                if(std::isfinite(volume) && span>0 &&
                   std::abs(volume)>std::max(volumeFloor,1e-3*span*span*span) &&
                   openHalfEdges*20<3*patch.size()) {
                    record.orientedShell=true;
                    if(volume<0)for(auto f:patch)orientation[f]=-orientation[f];
                }
            }
            components.push_back(record);
            componentsByMesh[mesh].push_back(component);
        }
        // Retain separate vertex fans at point-only contacts and split edges.
        // Corner links are the same cut incidence graph used for orientation.
        Roots fans(3ull*faceCount);
        for(uint32_t f=0;f<faceCount;++f) {
            fitScanCheckpoint(f);
            auto tri=topology.face(range.faceBegin+f);
            auto a=positions.get(tri[0]),b=positions.get(tri[1]),c=positions.get(tri[2]);
            faces[range.faceBegin+f].normal=faceUnit(cross(b-a,c-a))*orientation[f];
            for(unsigned k=0;k<3;++k) {
                const auto link=links[f][k];
                if(link.face==invalidId)continue;
                const auto end=(k+1)%3,otherEnd=(link.corner+1)%3;
                const bool sameStart=link.reverse;
                fans.join(3*f+k,3*link.face+(sameStart?link.corner:otherEnd));
                fans.join(3*f+end,3*link.face+(sameStart?otherEnd:link.corner));
            }
        }
        std::vector<Vec3> angleNormal(3ull*faceCount);
        for(uint32_t f=0;f<faceCount;++f) {
            fitScanCheckpoint(f);
            auto tri=topology.face(range.faceBegin+f);
            auto& face=faces[range.faceBegin+f];
            for(unsigned k=0;k<3;++k) {
                const auto link=links[f][k];
                face.edgeNormals[k]=link.face==invalidId?face.normal:
                    unit(face.normal+faces[range.faceBegin+link.face].normal);
                auto a=positions.get(tri[(k+1)%3])-positions.get(tri[k]);
                auto b=positions.get(tri[(k+2)%3])-positions.get(tri[k]);
                const double angle=std::atan2(length(cross(a,b)),dot(a,b));
                angleNormal[fans.root(3*f+k)]+=face.normal*angle;
            }
        }
        for(uint32_t f=0;f<faceCount;++f)
            for(unsigned k=0;k<3;++k)
                faces[range.faceBegin+f].vertexNormals[k]=unit(angleNormal[fans.root(3*f+k)]);
    }
    if(!oriented.faceA.empty()) {
        volumeTree.build(oriented,positions,false,2);
        winding=std::make_unique<BodyWinding>(oriented,positions,volumeTree);
    }
    findCrossing();
}
void BodyContactField::findCrossing() {
    // A bounded diagnostic witness scan. Frozen/frozen intersections do not
    // participate in the cloth constraint set or reject the pose.
    constexpr uint64_t visitBudget=2000000;
    uint64_t visits=0;
    auto pierces=[&](Vec3 a,Vec3 b,Triangle tri,Vec3 n) {
        auto p=positions.get(tri[0]);
        double da=dot(a-p,n),db=dot(b-p,n);
        if(da*db>=0 || std::min(std::abs(da),std::abs(db))<1e-12)return false;
        auto q=a+(b-a)*(da/(da-db));
        return length(closestArbitraryTriangle(q,p,positions.get(tri[1]),positions.get(tri[2])).point-q)<1e-10;
    };
    for(uint32_t f=0;f<faces.size();++f) {
        if(faces[f].component==invalidId)continue;
        auto a=topology.face(f);
        Aabb box;
        for(auto v:a)box.add(positions.get(v));
        tree.query(box,[&](uint32_t g) {
            if(g==f || (g<f && faces[g].component!=invalidId) || topology.meshes[topology.faceMesh[g]].active ||
               !topology.meshes[topology.faceMesh[g]].solid || diagnostic.crossing.first!=invalidId)return;
            auto b=topology.face(g);
            Vec3 n=faceUnit(cross(positions.get(b[1])-positions.get(b[0]),positions.get(b[2])-positions.get(b[0])));
            for(unsigned k=0;k<3;++k)
                if(pierces(positions.get(a[k]),positions.get(a[(k+1)%3]),b,n) ||
                   pierces(positions.get(b[k]),positions.get(b[(k+1)%3]),a,faces[f].normal)) {
                    diagnostic.crossing={f,g};
                    return;
                }
        },false,&visits);
        if(diagnostic.crossing.first!=invalidId)return;
        if(visits>=visitBudget) {
            diagnostic.crossingScanComplete=false;
            return;
        }
    }
}

BodyContactSign BodyContactField::classifyVolume(Vec3 p,const Component& component) const {
    const auto mesh=component.windingMesh;
    if(mesh==invalidId || !contains(component.bounds.expanded(component.boundaryTolerance),p))
        return BodyContactSign::Outside;
    Aabb box;box.add(p);
    bool boundary=false;
    // atan2 on a surface can see either limiting value. Detect the boundary
    // independently of the sign bit of the solid-angle numerator.
    volumeTree.query(box.expanded(component.boundaryTolerance),[&](uint32_t f) {
        if(boundary || oriented.faceMesh[f]!=mesh)return;
        const auto tri=oriented.face(f);
        const auto q=closestArbitraryTriangle(p,positions.get(tri[0]),positions.get(tri[1]),positions.get(tri[2])).point;
        boundary=length(q-p)<=component.boundaryTolerance;
    });
    if(boundary)return BodyContactSign::Uncertain;
    constexpr double sphere=12.56637061435917295385;
    constexpr double threshold=.5, uncertainty=.1;
    const auto decide=[&](const BodyWinding::Value& value) {
        if(value.boundary)return BodyContactSign::Uncertain;
        const double magnitude=std::abs(value.angle);
        if(magnitude-value.error>(threshold+uncertainty)*sphere)return BodyContactSign::Inside;
        if(magnitude+value.error<(threshold-uncertainty)*sphere)return BodyContactSign::Outside;
        return BodyContactSign::Uncertain;
    };
    auto sign=decide(winding->evaluate(p,mesh,false,4,component.boundaryTolerance));
    if(sign!=BodyContactSign::Uncertain)return sign;
    return decide(winding->evaluate(p,mesh,true,4,component.boundaryTolerance));
}
bool BodyContactField::inside(Vec3 p,uint32_t mesh) const {
    if(mesh>=componentsByMesh.size()||!finite(p))throw std::runtime_error("invalid body contact query");
    for(auto id:componentsByMesh[mesh])
        if(classifyVolume(p,components[id])==BodyContactSign::Inside)return true;
    return false;
}
BodyContactSample BodyContactField::sampleFace(uint32_t f,Vec3 p,Vec3 shellSide) const {
    if(f>=faces.size()||faces[f].component==invalidId||!finite(p)||!finite(shellSide))
        throw std::runtime_error("invalid body contact face query");
    const auto& face=faces[f];
    const auto& component=components[face.component];
    auto tri=topology.face(f);
    auto cp=closestArbitraryTriangle(p,positions.get(tri[0]),positions.get(tri[1]),positions.get(tri[2]));
    BodyContactSample result;
    result.face=f;result.bary=cp.bary;result.point=cp.point;
    result.source=face.source;result.component=face.component;
    result.unsignedDistance=length(p-cp.point);
    result.kind=component.windingMesh==invalidId?BodyContactKind::Shell:BodyContactKind::Volume;
    result.normal=face.normal;
    for(unsigned k=0;k<3;++k) {
        if(cp.bary[k]>=1-1e-10) {
            result.normal=face.vertexNormals[k];
            break;
        }
        if(cp.bary[(k+2)%3]<=1e-10)result.normal=face.edgeNormals[k];
    }
    if(length(result.normal)<.5)result.normal=face.normal;
    if(result.kind==BodyContactKind::Shell) {
        const Vec3 side=length(shellSide)>0?shellSide:p-cp.point;
        const double alignment=dot(result.normal,side);
        if(alignment<0)result.normal=-result.normal;
        if(alignment==0) {
            unsigned axis=0;
            for(unsigned k=1;k<3;++k)
                if(std::abs(result.normal[k])>std::abs(result.normal[axis]))axis=k;
            if(result.normal[axis]<0)result.normal=-result.normal;
        }
    }
    return result;
}
BodyContactSample BodyContactField::sampleFaceOriented(uint32_t f,Vec3 p,Vec3 shellSide) const {
    if(f>=faces.size()||faces[f].component==invalidId||!finite(p)||!finite(shellSide))
        throw std::runtime_error("invalid body contact face query");
    const auto& face=faces[f];
    const auto& component=components[face.component];
    if(!component.orientedShell)return sampleFace(f,p,shellSide);
    auto tri=topology.face(f);
    auto cp=closestArbitraryTriangle(p,positions.get(tri[0]),positions.get(tri[1]),positions.get(tri[2]));
    BodyContactSample result;
    result.face=f;result.bary=cp.bary;result.point=cp.point;
    result.source=face.source;result.component=face.component;
    result.unsignedDistance=length(p-cp.point);
    result.kind=BodyContactKind::Shell;
    result.normal=face.normal;
    for(unsigned k=0;k<3;++k) {
        if(cp.bary[k]>=1-1e-10) {
            result.normal=face.vertexNormals[k];
            break;
        }
        if(cp.bary[(k+2)%3]<=1e-10)result.normal=face.edgeNormals[k];
    }
    if(length(result.normal)<.5)result.normal=face.normal;
    return result;
}
BodyContactSample BodyContactField::query(Vec3 p,uint32_t mesh,bool volumesOnly) const {
    if((mesh!=invalidId&&mesh>=componentsByMesh.size())||!finite(p))
        throw std::runtime_error("invalid body contact query");
    std::vector<uint32_t> insideComponents;
    auto collect=[&](uint32_t owner) {
        for(auto id:componentsByMesh[owner])
            if(classifyVolume(p,components[id])==BodyContactSign::Inside)insideComponents.push_back(id);
    };
    if(mesh==invalidId) {
        for(uint32_t m=0;m<componentsByMesh.size();++m)collect(m);
    } else collect(mesh);

    // An inside witness is taken from a containing volume, even when an
    // unrelated floating sheet happens to be closer to the query point.
    BodyContactSample result;
    double radius=result.unsignedDistance;
    tree.nearest(p,radius,[&](uint32_t f) {
        auto id=faces[f].component;
        if(id==invalidId || (mesh!=invalidId && components[id].bodyMesh!=mesh) ||
           (volumesOnly && components[id].windingMesh==invalidId))return;
        if(!insideComponents.empty() && !std::binary_search(insideComponents.begin(),insideComponents.end(),id))return;
        auto sample=sampleFace(f,p);
        if(sample.unsignedDistance>radius || (sample.unsignedDistance==radius && f>=result.face))return;
        radius=sample.unsignedDistance;
        result=sample;
    },2);
    if(result.kind==BodyContactKind::Volume) {
        result.sign=insideComponents.empty()?classifyVolume(p,components[result.component]):BodyContactSign::Inside;
        if(result.sign!=BodyContactSign::Uncertain)result.confidence=BodyContactConfidence::Confident;
    }
    return result;
}
} // namespace SansarClothFit
