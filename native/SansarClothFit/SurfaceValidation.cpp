// SPDX-License-Identifier: Apache-2.0
#include "SurfaceValidation.h"
#include "SpeedProfile.h"
#include "Bvh.h"
#include "Geometry.h"
#include "FitWorkCheckpoint.h"
#include "OgcContact.h"
#include "WornLayer.h"
#include "ExactTriangleIntersection.h"
#include "VbdScene.h"
#include <numeric>
namespace SansarClothFit {
void SurfaceWorkspace::update(const Topology& t,const Soa3& x) {
    if(anchor!=&t){moments.reset();solidTree={};insideKnown.clear();insideResult.clear();insidePoints={};positions=x;tree.build(t,positions,false);anchor=&t;dirty=true;layerDirty=true;activeOnly=false;return;}
    if(positions.x==x.x&&positions.y==x.y&&positions.z==x.z)return;
    bool solidSame=true;
    for(const auto& mesh:t.meshes)if(!mesh.active)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
        if(positions.x[v]!=x.x[v]||positions.y[v]!=x.y[v]||positions.z[v]!=x.z[v]){layerDirty=true;break;}
    for(const auto& mesh:t.meshes)if(mesh.solid)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
        if(positions.x[v]!=x.x[v]||positions.y[v]!=x.y[v]||positions.z[v]!=x.z[v]){solidSame=false;break;}
    positions=x;tree.refit(t,positions);
    if(!solidSame){insideKnown.clear();if(moments)solidTree.refit(t,positions);dirty=true;activeOnly=false;}
}
const BodyWinding& SurfaceWorkspace::winding(const Topology& t) {
    if(!moments){solidTree.build(t,positions,false,2);moments=std::make_unique<BodyWinding>(t,positions,solidTree);}
    else if(dirty)moments->refit(activeOnly);
    dirty=false;activeOnly=true;return *moments;
}
bool validateCoreContainment(const Topology& t,const Soa3& target,const Soa3& core,std::string& reason) {
    target.validate(t.vertexMesh.size());core.validate(t.vertexMesh.size());
    // Kinematic cores use winding containment. Their intersections with other
    // facets of the same render body are not cloth collision failures.
    Bvh tree;tree.build(t,target,false);
    BodyWinding winding(t,target,tree);
    for(uint32_t m=0;m<t.meshes.size();++m)if(t.meshes[m].solid){auto r=t.meshes[m];
        for(uint32_t v=r.vertexBegin;v<r.vertexEnd;++v)if(!winding.inside(core.get(v),m)){
            reason="core outside requested solid";return false;}
        if(!r.active) {
            for(uint32_t f=r.faceBegin;f<r.faceEnd;++f) {
                auto ids=t.face(f);bool unchanged=true;Vec3 center{};
                for(auto v:ids){unchanged&=length(core.get(v)-target.get(v))<1e-10;center+=core.get(v)/3.;}
                if(unchanged)continue; // coincident target boundary is contained
                if(!winding.inside(center,m)){reason="core facet outside requested solid";return false;}
                for(unsigned k=0;k<3;++k)if(!winding.inside((core.get(ids[k])+core.get(ids[(k+1)%3]))*.5,m)){
                    reason="core edge outside requested solid";return false;}
            }
            continue;
        }
        for(uint32_t f=r.faceBegin;f<r.faceEnd;++f){auto ids=t.face(f);Aabb box;for(auto v:ids)box.add(core.get(v));bool hit=false;
            tree.query(box,[&](uint32_t other){if(t.faceMesh[other]!=m)return;auto tri=t.face(other);
                for(unsigned direction=0;direction<2;++direction)for(unsigned k=0;k<3;++k){
                    const auto& surface=direction?core:target;const auto& edge=direction?target:core;
                    const auto& face=direction?ids:tri;const auto& line=direction?tri:ids;
                    Vec3 a=surface.get(face[0]),e=surface.get(face[1])-a,g=surface.get(face[2])-a;
                    Vec3 p=edge.get(line[k]),d=edge.get(line[(k+1)%3])-p,h=cross(d,g);double det=dot(e,h);
                    if(std::abs(det)<1e-18)continue;Vec3 s=p-a,q=cross(s,e);
                    double u=dot(s,h)/det,w=dot(d,q)/det,z=dot(g,q)/det;
                    if(u>=0&&w>=0&&u+w<=1&&z>0&&z<1)hit=true;}});
            if(hit){reason="core facet leaves requested solid";return false;}
        }
    }return true;
}
bool exactBodyCrossing(const std::array<Vec3,3>& a,const std::array<Vec3,3>& b) {
    const auto kind=quality::intersection(a,b);
    return kind==quality::Intersection::Proper || kind==quality::Intersection::Coplanar;
}

static bool validateSurface(const Topology& t,const Soa3& x,std::string& reason,unsigned scope,double clearanceFloor,const SurfaceExecutor& executor,SurfaceWorkspace* workspace=nullptr,bool checkOrder=true,
                            const ResidualBodyMask* residual=nullptr,uint32_t* crossings=nullptr) {
    SpeedScope profile(SpeedKernel::Surface);
    validateElements(t,x,scope==1,executor);
    if(scope!=1)for(uint32_t m=0;m<t.meshes.size();++m)if(t.meshes[m].solid&&!t.arbitraryCollider(m)){
        double volume=0;auto r=t.meshes[m];const auto& diagnostic=t.meshDiagnostics[m];
        // Signed volume is a sanity check only for a closed, coherently oriented
        // surface. Render-body holes/incidence defects remain diagnostics.
        bool regular=!diagnostic.boundaryEdges&&!diagnostic.nonmanifoldEdges&&!diagnostic.orientationConflicts;
        if(!regular&&!r.active)continue;
        if(!regular){reason="invalid solid topology/orientation";return false;}
        for(uint32_t f=r.faceBegin;f<r.faceEnd;++f){auto tri=t.face(f);
            Vec3 origin=x.get(r.vertexBegin);volume+=dot(x.get(tri[0])-origin,cross(x.get(tri[1])-origin,x.get(tri[2])-origin));
        }
        if(!std::isfinite(volume)||volume<=0){reason="invalid solid signed volume";return false;}
    }
    // Collider-only admission has no mutable pairs, inside or layer queries.
    // Its complete element/solid-volume checks above need no acceleration tree.
    if(scope==2)return true;
    SurfaceWorkspace local;
    auto& stage=workspace?*workspace:local;stage.update(t,x);
    const auto& tree=stage.tree;
    bool valid=true;
    double query=0;for(auto m:t.meshes)query=std::max(query,m.halfThickness);
    query=clearanceFloor>=0?clearanceFloor:2*query+.0005;
    // Initialization uses owned predicates. The independent oracle remains an
    // observer. Test complete triangle edges, not just cloth vertices.
    auto pierces=[&](Vec3 a,Vec3 b,Triangle tri) {
        Vec3 p=x.get(tri[0]),e=x.get(tri[1])-p,f=x.get(tri[2])-p,n=unit(cross(e,f));
        double da=dot(a-p,n),db=dot(b-p,n);
        if(da*db>=0||std::abs(da)<1e-10||std::abs(db)<1e-10)return false;
        Vec3 h=a+(b-a)*(da/(da-db));
        for(int k=0;k<3;++k)if(dot(cross(x.get(tri[(k+1)%3])-x.get(tri[k]),h-x.get(tri[k])),n)<-1e-12)return false;
        return true;
    };
    auto coplanarOverlap=[&](Triangle a,Triangle b) {
        Vec3 normal=unit(cross(x.get(a[1])-x.get(a[0]),x.get(a[2])-x.get(a[0])));
        for(auto v:b)if(std::abs(dot(x.get(v)-x.get(a[0]),normal))>1e-11)return false;
        unsigned drop=0;for(unsigned k=1;k<3;++k)if(std::abs(normal[k])>std::abs(normal[drop]))drop=k;
        unsigned u=(drop+1)%3,v=(drop+2)%3;
        struct Point {double x,y;};
        auto point=[&](uint32_t id){Vec3 p=x.get(id)-x.get(a[0]);return Point{p[u],p[v]};};
        auto side=[](Point p,Point q,Point r){return (q.x-p.x)*(r.y-p.y)-(q.y-p.y)*(r.x-p.x);};
        std::vector<Point> polygon{point(a[0]),point(a[1]),point(a[2])};
        Point clip[3]{point(b[0]),point(b[1]),point(b[2])};double orientation=side(clip[0],clip[1],clip[2])>=0?1:-1;
        for(unsigned edge=0;edge<3&&!polygon.empty();++edge){auto previous=polygon.back();
            double before=orientation*side(clip[edge],clip[(edge+1)%3],previous);std::vector<Point> next;
            for(auto current:polygon){double after=orientation*side(clip[edge],clip[(edge+1)%3],current);
                if((before<0)!=(after<0)){double fraction=before/(before-after);
                    next.push_back({previous.x+(current.x-previous.x)*fraction,previous.y+(current.y-previous.y)*fraction});}
                if(after>=0)next.push_back(current);previous=current;before=after;}
            polygon=std::move(next);
        }
        double area2=0;for(unsigned k=0;k<polygon.size();++k){auto p=polygon[k],q=polygon[(k+1)%polygon.size()];area2+=p.x*q.y-p.y*q.x;}
        return std::abs(area2)>1e-16;
    };
    SpeedScope queriesProfile(SpeedKernel::SurfaceQueries);
    std::vector<uint8_t> needsQuery(t.meshes.size(),1);
    for(uint32_t m=0;m<t.meshes.size();++m)if(!t.meshes[m].active) {
        needsQuery[m]=0;
        for(uint32_t other=0;other<t.meshes.size();++other) {
            if(!t.meshes[other].active||scope==2)continue;
            // Only cloth-involving pairs need separation. Collider crossings
            // cannot receive a cloth force and are immutable target geometry.
            if(t.meshes[other].faceEnd>t.meshes[m].faceBegin)needsQuery[m]=1;
        }
    }
    const uint32_t queryPartitions=executor?64:1;
    std::array<uint32_t,64> refusedFace;refusedFace.fill(invalidId);
    std::array<std::string,64> refusal;
    std::array<uint32_t,64> residualCrossings{};
    uint64_t windowBegin=0,windowEnd=t.faceA.size();
    auto queryFaces=[&](uint32_t partition) {
    if(refusedFace[partition]!=invalidId)return;
    bool valid=true;auto& reason=refusal[partition];
    for(uint64_t face=windowBegin+partition;face<windowEnd&&valid;face+=queryPartitions) {
        const auto i=uint32_t(face);
        bool active=t.meshes[t.faceMesh[i]].active!=0;
        if((scope==1&&!active)||(scope==2&&active))continue;
        if(!needsQuery[t.faceMesh[i]])continue;
        auto a=t.face(i); Aabb box;for(auto v:a)box.add(x.get(v));
        tree.query(box.expanded(query),[&](uint32_t j) {
            if(!valid||i>=j)return;auto b=t.face(j);
            bool otherActive=t.meshes[t.faceMesh[j]].active!=0;
            if((scope==1&&!otherActive)||(scope==2&&otherActive))return;
            if(!active&&!otherActive)return;
            if(!t.movingFace(i)&&!t.movingFace(j))return;
            if(residual && active!=otherActive) {
                if(!t.meshes[t.faceMesh[active?j:i]].solid)return;
                const auto points=[&](Triangle f) { return std::array<Vec3,3>{x.get(f[0]),x.get(f[1]),x.get(f[2])}; };
                if(exactBodyCrossing(points(a),points(b))) {
                    if(residual->allows(active?i:j,active?j:i))++residualCrossings[partition];
                    else {
                        valid=false;
                        reason="unregistered residual body crossing faces "+std::to_string(i)+" / "+std::to_string(j);
                    }
                }
                return;
            }
            if(scope==3&&(active==otherActive||t.meshes[t.faceMesh[active?j:i]].solid))return;
            if(coplanarOverlap(a,b)){valid=false;reason="seed coplanar overlap faces "+std::to_string(i)+" / "+std::to_string(j);return;}
            for(int k=0;k<3;++k)if(pierces(x.get(a[k]),x.get(a[(k+1)%3]),b)||pierces(x.get(b[k]),x.get(b[(k+1)%3]),a)) {
                valid=false;reason="seed crossing faces "+std::to_string(i)+" / "+std::to_string(j);return;
            }
            if((scope==0||scope==3)&&(clearanceFloor>=0||t.faceMesh[i]!=t.faceMesh[j])) {
                double nominal=t.meshes[t.faceMesh[i]].halfThickness+t.meshes[t.faceMesh[j]].halfThickness+.0005;
                auto floor=[&](double gap){return clearanceFloor>=0?std::min(gap,clearanceFloor):gap;};
                for(int k=0;k<3;++k) {
                    double ab=floor(t.vertexFaceContactGap(a[k],b,nominal)),ba=floor(t.vertexFaceContactGap(b[k],a,nominal));
                    if(length(x.get(a[k])-closestSurfaceTriangle(t,x,j,x.get(a[k])).point)<ab||
                       length(x.get(b[k])-closestSurfaceTriangle(t,x,i,x.get(b[k])).point)<ba)valid=false;
                    for(int l=0;l<3;++l){auto cp=closestSurfaceEdges(x.get(a[k]),x.get(a[(k+1)%3]),x.get(b[l]),x.get(b[(l+1)%3]),
                        t.arbitraryCollider(t.faceMesh[i])||t.arbitraryCollider(t.faceMesh[j]));
                        double gap=floor(t.edgeContactGap(a[k],a[(k+1)%3],b[l],b[(l+1)%3],nominal));
                        if(length(cp.a-cp.b)<gap)valid=false;}
                }
                if(!valid)reason="seed clearance faces "+std::to_string(i)+" / "+std::to_string(j);
            }
        },!t.movingFace(i));
        if(!valid)refusedFace[partition]=i;
    }
    };
    // Join each window before the worker can suspend. Each partition still
    // visits the same stride and remembers its first refusal across windows.
    const uint64_t windowSize=fitWork?128*queryPartitions:std::max<uint64_t>(1,t.faceA.size());
    for(;windowBegin<t.faceA.size();windowBegin+=windowSize) {
        windowEnd=std::min<uint64_t>(windowBegin+windowSize,t.faceA.size());
        fitCheckpoint();
        if(executor)executor(0,queryPartitions,queryFaces);else queryFaces(0);
    }
    auto refused=std::min_element(refusedFace.begin(),refusedFace.end());
    if(*refused!=invalidId){valid=false;reason=refusal[size_t(refused-refusedFace.begin())];}
    if(crossings)*crossings=std::accumulate(residualCrossings.begin(),residualCrossings.end(),0u);
    queriesProfile.stop();
    SpeedScope insideProfile(SpeedKernel::SurfaceInside);
    if(valid&&!residual&&scope!=1&&scope!=2&&scope!=3) {
        const auto& winding=stage.winding(t);
        if(stage.insideKnown.size()!=x.size()){stage.insideKnown.assign(x.size(),0);stage.insideResult.resize(x.size());stage.insidePoints.resize(x.size());}
        uint32_t partitions=executor?64:1;std::array<uint32_t,64> firstInside;firstInside.fill(invalidId);
        auto classify=[&](uint32_t partition) {
            for(uint32_t v=partition;v<x.size();v+=partitions)if(scope!=2&&t.meshes[t.vertexMesh[v]].active&&!t.meshes[t.vertexMesh[v]].solid){
                auto p=x.get(v);bool inside=false;
                if(stage.insideKnown[v]&&stage.insidePoints.x[v]==p.x&&stage.insidePoints.y[v]==p.y&&stage.insidePoints.z[v]==p.z)inside=stage.insideResult[v]!=0;
                else {for(uint32_t solid=0;solid<t.meshes.size();++solid)if(t.meshes[solid].solid&&winding.inside(p,solid)){inside=true;break;}
                    stage.insidePoints.set(v,p);stage.insideResult[v]=inside;stage.insideKnown[v]=1;}
                if(inside){firstInside[partition]=v;return;}
            }
        };
        if(executor)executor(0,partitions,classify);else classify(0);
        auto vertex=*std::min_element(firstInside.begin(),firstInside.end());
        if(vertex!=invalidId){valid=false;reason="seed inside body at cloth vertex "+std::to_string(vertex);}
    }
    if(valid&&checkOrder&&clearanceFloor!=0&&t.requireWornLayerOrder&&(scope==0||scope==3))valid=stage.outsideWornLayers(t,x,reason,executor);
    return valid;
}
bool SurfaceWorkspace::outsideWornLayers(const Topology& t,const Soa3& x,std::string& reason,const SurfaceExecutor& executor) {
    bool worn=false;for(auto m:t.meshes)worn|=!m.active&&!m.solid;if(!worn)return true;
    update(t,x);auto& stage=*this;const auto& tree=stage.tree;
    // Wear order chooses the side of each frozen item. Finite projected
    // domains, without a distance cutoff, define applicability.
        if(stage.layerDirty){stage.wornNormals.resize(t.faceA.size());stage.wornDecidable.assign(t.faceA.size(),0);
            stage.wornNodes.resize(t.meshes.size());
            for(uint32_t m=0;m<t.meshes.size();++m)if(!t.meshes[m].active&&!t.meshes[m].solid)
                stage.wornNodes[m]=tree.meshMask(t,m);
            BodyWinding gradient(t,x,tree);
            const auto& inside=stage.winding(t); // P9 solid-only certified classifier
            auto orient=[&](uint32_t f){auto m=t.meshes[t.faceMesh[f]];if(!m.active&&!m.solid){
                stage.wornDecidable[f]=wornOutwardNormal(t,x,tree,gradient,f,stage.wornNormals[f],&inside);
                stage.wornNormals[f]=stage.wornNormals[f]*m.wornLayerSide;}};
            if(executor)executor(0,uint32_t(t.faceA.size()),orient);else for(uint32_t f=0;f<t.faceA.size();++f)orient(f);
            stage.layerDirty=false;
        }
        std::vector<uint8_t> wrong(x.size());
        auto classify=[&](uint32_t v){if(!t.meshes[t.vertexMesh[v]].active)return;auto p=x.get(v);
            for(uint32_t lower=0;lower<t.meshes.size();++lower)if(!t.meshes[lower].active&&!t.meshes[lower].solid){
                double best=1e100;uint32_t face=invalidId;Vec3 foot{};
                tree.nearest(p,best,[&](uint32_t f){auto a=t.face(f);
                    auto q=closestTriangle(p,x.get(a[0]),x.get(a[1]),x.get(a[2])).point;double d=length(q-p);
                    if(d<best){best=d;face=f;foot=q;}},4,&stage.wornNodes[lower]);
                double side=0;if(face!=invalidId&&stage.wornDecidable[face]&&wornProjectedSide(p,foot,stage.wornNormals[face],side)&&side< -1e-7){wrong[v]=1;return;}
            }
        };
        if(executor)executor(0,uint32_t(x.size()),classify);else for(uint32_t v=0;v<x.size();++v)classify(v);
        for(auto value:wrong)if(value){reason="selected surface on wrong wear-order side of frozen shell";return false;}
    return true;
}
bool validateSeed(const Topology& t,const Soa3& x,std::string& reason,unsigned scope,const SurfaceExecutor& executor,SurfaceWorkspace* workspace) {
    return validateSurface(t,x,reason,scope,-1,executor,workspace);
}
bool validateTargetExclusion(const Topology& t,const Soa3& x,std::string& reason,const SurfaceExecutor& executor,SurfaceWorkspace* workspace) {
    return validateSurface(t,x,reason,0,1e-6,executor,workspace);
}
bool validatePushOutExclusion(const Topology& t,const Soa3& x,std::string& reason,const SurfaceExecutor& executor,SurfaceWorkspace* workspace) {
    return validateSurface(t,x,reason,0,1e-6,executor,workspace,false);
}
bool validateWornExclusion(const Topology& t,const Soa3& x,std::string& reason,const SurfaceExecutor& executor) {
    return validateSurface(t,x,reason,3,1e-6,executor,nullptr);
}
bool validateResidualSurface(const Topology& t,const Soa3& x,const ResidualBodyMask& mask,uint32_t& crossings,
                             std::string& reason,const SurfaceExecutor& executor,SurfaceWorkspace* workspace) {
    // A retained crossing can enclose a locked cloth point. Every body pair
    // still needs exact classification and its own exemption in this mask.
    return validateSurface(t,x,reason,0,0,executor,workspace,false,&mask,&crossings);
}
bool validateRuntimeSurface(const Topology& t,const Soa3& x,std::string& reason,bool activeOnly,const SurfaceExecutor& executor,SurfaceWorkspace* workspace) {
    // Runtime crossings/inside are hard; order and thickness are warnings.
    // Private admission additionally retains positive separation.
    return validateSurface(t,x,reason,activeOnly?1:0,0,executor,workspace);
}
std::string approximateRegion(Vec3 p) {
    if (p.z < .45)
        return "lower leg/hem";
    if (p.z < .85)
        return "thigh/crotch";
    if (p.z < 1.15)
        return "hip/waist";
    if (std::abs(p.x) > .3)
        return "arm/sleeve";
    if (p.z < 1.5)
        return "torso/armpit";
    return "shoulder/neck";
}
void validateElements(const Topology& t, const Soa3& x,bool activeOnly,const ContactExecutor& executor) {
    SpeedScope profile(SpeedKernel::Elements);
    x.validate(t.vertexMesh.size());
    uint32_t partitions=executor?32:1;
    auto check=[&](uint32_t partition) {
    for (uint32_t i = partition; i < x.size(); i+=partitions)
        if (!finite(x.get(i))||std::max({std::abs(x.x[i]),std::abs(x.y[i]),std::abs(x.z[i])})>10000)
            throw std::runtime_error("nonfinite/unsupported surface coordinate");
    for (uint32_t f = partition; f < t.faceA.size(); f+=partitions) {
        if(activeOnly&&!t.meshes[t.faceMesh[f]].active)continue;
        auto v = t.face(f);
        Vec3 a = x.get(v[1]) - x.get(v[0]), b = x.get(v[2]) - x.get(v[0]);
        if(t.arbitraryCollider(t.faceMesh[f])) {
            auto n=cross(a,b);
            if(n.x==0&&n.y==0&&n.z==0)
                throw std::runtime_error("posed arbitrary body facet collapsed");
            continue;
        }
        double longest = std::max({length(a), length(b), length(b - a)}), area2 = length(cross(a, b));
        // A centimetre core retains the high resolution body triangulation.
        // Its absolute area floor matches the binary64 oracle; cloth's authored
        // minimum and the relative conditioning floor stay unchanged.
        double minimumArea=t.meshes[t.faceMesh[f]].active?1e-10:1e-14;
        if (!std::isfinite(area2)||!std::isfinite(longest*longest)||area2 < minimumArea || area2 < 1e-6 * longest * longest)
            throw std::runtime_error("collapsed/ill-conditioned triangle in " +
                                     approximateRegion(x.get(v[0]))+" face="+std::to_string(f)+
                                     " area2="+std::to_string(area2)+" ratio="+std::to_string(area2/(longest*longest)));
    }};
    if(executor)executor(0,partitions,check);else check(0);
}
bool validElementPath(const Topology& t,const Soa3& from,const Soa3& to,bool activeOnly,const ContactExecutor& executor) {
    SpeedScope profile(SpeedKernel::ElementPath);
    from.validate(t.vertexMesh.size());to.validate(t.vertexMesh.size());
    uint32_t partitions=executor?32:1;std::array<uint8_t,32> valid{};valid.fill(1);
    auto check=[&](uint32_t partition) {
    for(uint32_t f=partition;f<t.faceA.size();f+=partitions){bool active=t.meshes[t.faceMesh[f]].active;if(activeOnly&&!active)continue;
        auto ids=t.face(f);Vec3 a=from.get(ids[1])-from.get(ids[0]),b=from.get(ids[2])-from.get(ids[0]);
        Vec3 da=(to.get(ids[1])-to.get(ids[0]))-a,db=(to.get(ids[2])-to.get(ids[0]))-b;
        Vec3 n=unit(cross(a,b));double c=dot(n,cross(a,b)),l=dot(n,cross(da,b)+cross(a,db)),q=dot(n,cross(da,db));
        double minimum=std::min(c,c+l+q);if(q>0){double u=-l/(2*q);if(u>0&&u<1)minimum=std::min(minimum,c+l*u+q*u*u);}
        if(t.arbitraryCollider(t.faceMesh[f])) {
            if(length(da)==0&&length(db)==0)continue;
            if(!std::isfinite(minimum)||minimum<=0){valid[partition]=0;return;}
            continue;
        }
        double edge=std::max({length(a),length(b),length(a-b),length(a+da),length(b+db),length(a+da-b-db)});
        if(!std::isfinite(minimum)||minimum<(active?1e-10:1e-14)||minimum<1e-6*edge*edge){valid[partition]=0;return;}
    }};
    if(executor)executor(0,partitions,check);else check(0);
    return std::all_of(valid.begin(),valid.end(),[](uint8_t value){return value!=0;});
}
double elementPathFraction(const Topology& t,const Soa3& from,const Soa3& current,uint32_t vertex,Vec3 proposal) {
    // A color owns at most one vertex of each incident triangle. Preserve the
    // existing whole-outer-step quadratic orientation predicate locally; joined
    // color updates therefore preserve it without a global scan per color.
    auto valid=[&](double fraction){
        for(uint32_t k=t.faces.offsets[vertex];k<t.faces.offsets[vertex+1];++k){auto ids=t.face(t.faces.ids[k]);
            auto endpoint=[&](uint32_t v){return current.get(v)+(v==vertex?proposal*fraction:Vec3{});};
            Vec3 a=from.get(ids[1])-from.get(ids[0]),b=from.get(ids[2])-from.get(ids[0]);
            Vec3 da=endpoint(ids[1])-endpoint(ids[0])-a,db=endpoint(ids[2])-endpoint(ids[0])-b;
            Vec3 n=unit(cross(a,b));double c=dot(n,cross(a,b)),l=dot(n,cross(da,b)+cross(a,db)),q=dot(n,cross(da,db));
            double minimum=std::min(c,c+l+q);if(q>0){double u=-l/(2*q);if(u>0&&u<1)minimum=std::min(minimum,c+l*u+q*u*u);}
            double edge=std::max({length(a),length(b),length(a-b),length(a+da),length(b+db),length(a+da-b-db)});
            if(!std::isfinite(minimum)||minimum<1e-10||minimum<1e-6*edge*edge)return false;
        }return true;};
    double fraction=1;
    for(unsigned retry=0;retry<24;++retry){if(valid(fraction))return fraction;fraction*=.5;}
    return 0;
}
bool validPrescribedSelfPath(const Topology& t,const Soa3& from,const Soa3& to,std::string* reason) {
    SpeedScope profile(SpeedKernel::PrescribedPath);
    from.validate(t.vertexMesh.size());to.validate(t.vertexMesh.size());
    // A linear triangle chord lies in the convex hull of its six endpoints.
    // A strict separating plane between endpoint hulls proves the entire path.
    // Solid body self-motion has no shell pairs in this certificate. Likewise
    // an unchanged prescribed shell needs no swept BVH. Preserve the same
    // support tests for every moving inactive nonsolid surface.
    bool shell=false;for(const auto& mesh:t.meshes)shell|=!mesh.active&&!mesh.solid;
    if(!shell)return true;
    double motion=0;
    for(uint32_t v=0;v<from.size();++v)if(!t.meshes[t.vertexMesh[v]].active)
        motion=std::max(motion,length(to.get(v)-from.get(v)));
    if(motion==0)return true;bool valid=true;
    Bvh tree;tree.build(t,from,false);
    for(uint32_t f=0;f<t.faceA.size()&&valid;++f)if(!t.meshes[t.faceMesh[f]].active&&!t.meshes[t.faceMesh[f]].solid){auto a=t.face(f);Aabb box;
        for(auto v:a){box.add(from.get(v));box.add(to.get(v));}
        tree.query(box.expanded(motion),[&](uint32_t g){if(!valid||g<=f||t.faceMesh[g]!=t.faceMesh[f])return;auto b=t.face(g);
            std::vector<uint32_t> shared;for(auto v:a)for(auto w:b)if(v==w)shared.push_back(v);
            auto certify=[&](auto&& self,double lo,double hi,unsigned depth)->bool {
            auto at=[&](uint32_t v,double s){return from.get(v)+(to.get(v)-from.get(v))*s;};
            auto split=[&](){if(depth==12)return false;double mid=lo+(hi-lo)*.5;return self(self,lo,mid,depth+1)&&self(self,mid,hi,depth+1);};
            if(shared.size()==2){
                auto normalBound=[&](Triangle ids){Vec3 u=at(ids[1],lo)-at(ids[0],lo),v=at(ids[2],lo)-at(ids[0],lo);
                    Vec3 du=at(ids[1],hi)-at(ids[0],hi)-u,dv=at(ids[2],hi)-at(ids[0],hi)-v;
                    return std::make_pair(cross(u,v),length(cross(du,v)+cross(u,dv))+length(cross(du,dv)));};
                auto na=normalBound(a),nb=normalBound(b);
                if(dot(na.first,nb.first)>length(na.first)*nb.second+length(nb.first)*na.second+na.second*nb.second)return true;
                uint32_t av=invalidId,bv=invalidId;for(auto v:a)if(v!=shared[0]&&v!=shared[1])av=v;
                for(auto v:b)if(v!=shared[0]&&v!=shared[1])bv=v;
                Vec3 o=at(shared[0],lo),e=at(shared[1],lo)-o,u=at(av,lo)-o,v=at(bv,lo)-o;
                Vec3 end=at(shared[0],hi),de=at(shared[1],hi)-end-e,du=at(av,hi)-end-u,dv=at(bv,hi)-end-v;
                double c=dot(e,cross(u,v));
                double l=dot(de,cross(u,v))+dot(e,cross(du,v)+cross(u,dv));
                double q=dot(de,cross(du,v)+cross(u,dv))+dot(e,cross(du,dv)),r=dot(de,cross(du,dv));
                if(std::abs(c)>std::abs(l)+std::abs(q)+std::abs(r)+1e-24)return true;
                return split();
            }
            std::array<Vec3,6> p,q;
            // Shared-vertex translation is linear and preserves relative hulls.
            Vec3 origin=shared.empty()?at(a[0],lo):at(shared[0],lo);
            Vec3 endOrigin=shared.empty()?origin:at(shared[0],hi);
            for(unsigned k=0;k<3;++k){p[k]=at(a[k],lo)-origin;p[k+3]=at(a[k],hi)-endOrigin;
                q[k]=at(b[k],lo)-origin;q[k+3]=at(b[k],hi)-endOrigin;}
            Vec3 coneAxis{};
            auto separates=[&](Vec3 n){double len=length(n);if(len<1e-20)return false;n=n/len;
                double loP=1e100,hiP=-1e100,loQ=1e100,hiQ=-1e100;
                for(auto v:p){double s=dot(n,v);loP=std::min(loP,s);hiP=std::max(hiP,s);}
                for(auto v:q){double s=dot(n,v);loQ=std::min(loQ,s);hiQ=std::max(hiQ,s);}
                if(shared.empty())return hiP<loQ-1e-14||hiQ<loP-1e-14;
                // Incidence permits only the common simplex on the plane.
                for(unsigned sign=0;sign<2;++sign){Vec3 axis=sign?-n:n;bool good=true,possible=true,strictP=true,strictQ=true;
                    for(unsigned k=0;k<6;++k){bool ap=std::find(shared.begin(),shared.end(),a[k%3])!=shared.end();
                        bool bp=std::find(shared.begin(),shared.end(),b[k%3])!=shared.end();double sp=dot(axis,p[k]),sq=dot(axis,q[k]);
                        if(sp < 0||sq > 0)good=false;
                        if(sp < -1e-14||sq > 1e-14)possible=false;
                        if(!ap&&sp<=1e-14)strictP=false;
                        if(!bp&&sq>=-1e-14)strictQ=false;}
                    if(good&&(strictP||strictQ))return true;
                    // Near-boundary axes are proposals only. An interior sum
                    // must pass the strict support test before certification.
                    if(possible)coneAxis+=axis;
                }return false;};
            bool separated=false;
            for(unsigned k=0;k<2&&!separated;++k){unsigned i=3*k;
                Vec3 np=cross(p[i+1]-p[i],p[i+2]-p[i]),nq=cross(q[i+1]-q[i],q[i+2]-q[i]);
                separated=separates(np)||separates(nq);
                if(shared.size()==1)separated=separated||separates(unit(np)+unit(nq))||separates(unit(np)-unit(nq));
                for(unsigned j=0;j<3&&!separated;++j){
                    separated=separates(cross(np,p[i+(j+1)%3]-p[i+j]))||separates(cross(nq,q[i+(j+1)%3]-q[i+j]));}
                if(shared.size()==1)for(auto pp:p)for(auto qq:q)if(!separated)
                    separated=separates(cross(np,unit(pp)+unit(qq)))||separates(cross(nq,unit(pp)+unit(qq)));
            }
            for(unsigned i=0;i<6&&!separated;++i)for(unsigned j=i+1;j<6&&!separated;++j)
                for(unsigned k=0;k<6&&!separated;++k)for(unsigned l=k+1;l<6&&!separated;++l)
                    separated=separates(cross(p[j]-p[i],q[l]-q[k]));
            if(!separated&&shared.size()==1)separated=separates(coneAxis);
            return separated||split();
            };
            if(!certify(certify,0,1,0)){valid=false;if(reason)*reason="hull faces "+std::to_string(f)+" / "+std::to_string(g)+" shared="+std::to_string(shared.size());}
        });
    }return valid;
}
} // namespace SansarClothFit
