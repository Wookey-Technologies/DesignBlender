// SPDX-License-Identifier: Apache-2.0
// Numerical adaptation: Gaia Modules/CollisionDetector/{ClothContactDetector,
// TriMeshCollisionGeometry}.cpp and VBDCloth/VBDClothPhysics.cpp, pinned
// c229692045465a76233f9fba9197fb22bbfb3694 (AnkaChan/Gaia, Apache-2.0).
// Own storage/BVH/keying/immutable snapshots. No vendor framework includes.
#include "OgcContact.h"
#include "FitWorkCheckpoint.h"
#include "SpeedProfile.h"
#include "DetectionCost.h"
#include <tuple>
#include <map>
#include <numeric>
namespace SansarClothFit {
bool vertexFeasible(Vec3 p, const Topology& t, const Soa3& x, uint32_t v) {
    Vec3 delta = p - x.get(v);
    for (uint32_t k = t.neighbors.offsets[v]; k < t.neighbors.offsets[v + 1]; ++k)
        if (dot(delta, x.get(t.neighbors.ids[k]) - x.get(v)) > 1e-12)
            return false;
    return true;
}
bool edgeFeasible(Vec3 p, const Topology& t, const Soa3& x, uint32_t e) {
    Vec3 a = x.get(t.edgeA[e]), b = x.get(t.edgeB[e]), ab = b - a;
    double den = dot(ab, ab);
    if (den < 1e-24 || dot(p - a, ab) < -1e-12 || dot(p - b, ab) > 1e-12)
        return false;
    for (auto v : {t.edgeOpp0[e], t.edgeOpp1[e]})
        if (v != invalidId) {
            Vec3 o = x.get(v), foot = a + ab * (dot(o - a, ab) / den);
            if (dot(o - foot, p - foot) > 1e-12)
                return false;
        }
    return true;
}
static bool relevant(const Topology& t, uint32_t a, uint32_t b, bool) {
    // Only a cloth-involving pair owns contact forces or DAT limits,
    // including during recovery of prescribed colliders.
    return t.meshes[a].active || t.meshes[b].active;
}
ContactBatch detectContacts(const Topology& t, const Soa3& x, Bvh& fb, Bvh& eb, double q, double clearance,
                            bool animatedColliderPairs,const ContactExecutor& executor,bool activeOnly,CandidateCache* cache,ContactBatch* recycle,
                            double preparedGamma,double reserve,const ContactBandPolicy* policy,bool restNear) {
    SpeedScope profile(SpeedKernel::ContactGather);
    ContactBatch out;
    if(recycle)out=std::move(*recycle);
    out.candidates.clear();out.datPlanes.clear();out.contacts.clear();
    out.sewingSupports.clear();out.capsulePairs.clear();out.capsuleGrowth.clear();
    out.separationReserve=reserve;
    if(!std::isfinite(preparedGamma)||preparedGamma<0||preparedGamma>=1||!std::isfinite(reserve)||reserve<=0)
        throw std::runtime_error("invalid prepared ball pruning profile");
    // Only the exact-target caller selects this proof: one movable side,
    // immutable collider side, no contact force, and every movable half-space
    // wholly outside the retained query-band ball. Cached broad pairs remain.
    auto ballRedundant=[&](const ContactBatch::DatPlane& p,const std::array<uint32_t,4>& ids,unsigned positive,double distance,double activation) {
        if(preparedGamma==0||animatedColliderPairs||distance<activation||distance<q*.45)return false;
        bool plusMoving=false,minusMoving=false;
        for(unsigned k=0;k<4;++k)(k<positive?plusMoving:minusMoving)|=t.movingVertex(ids[k]);
        if(plusMoving==minusMoving)return false;
        double plus=1e100,minus=-1e100;
        for(unsigned k=0;k<4;++k)if(k<positive)plus=std::min(plus,p.supports[k]);else minus=std::max(minus,p.supports[k]);
        const double normalLength=length(p.normal);
        if(!(plus>minus)||normalLength<.5)return false;
        const double plane=plusMoving?minus:plus;
        const double radius=.5*preparedGamma*q;
        const double proofMargin=radius*normalLength+1e-10;
        for(unsigned k=0;k<4;++k)if(t.movingVertex(ids[k])){double sign=k<positive?1:-1;
            double skin=t.skinOffset(t.vertexMesh[ids[0]],t.vertexMesh[ids[positive]]);
            if(!(preparedGamma*(sign*(p.supports[k]-plane)-std::max(reserve,skin))>proofMargin))return false;}
        return true;
    };
    out.queryRadius = q;
    out.clearance = clearance;
    out.bodySkinCoverage = !animatedColliderPairs&&!activeOnly;
    uint32_t frozenMeshes = 0;
    uint32_t activeEdgeEnd = 0;
    bool lockedCloth=false;
    Aabb activeBox;
    for (const auto& mesh : t.meshes)
        if(mesh.active){activeEdgeEnd=std::max(activeEdgeEnd,mesh.edgeEnd);
            for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v){
                if(t.movingVertex(v)){activeBox.add(x.get(v));continue;}
                lockedCloth=true;
                // A moving face extends all the way to its locked corners.
                for(auto k=t.neighbors.offsets[v];k<t.neighbors.offsets[v+1];++k)
                    if(t.movingVertex(t.neighbors.ids[k])){activeBox.add(x.get(v));break;}
            }
        }else ++frozenMeshes;
    bool sameProfile=cache&&cache->clearance==clearance&&
        cache->source==&t&&cache->meshes.size()==t.meshes.size()&&cache->scaledRestGap==t.scaledSewnRestGap&&
        cache->stitches==t.stitched&&cache->materialReference.x==t.contactRest.x&&
        cache->materialReference.y==t.contactRest.y&&cache->materialReference.z==t.contactRest.z;
    if(sameProfile)for(size_t m=0;m<t.meshes.size();++m){const auto& a=cache->meshes[m];const auto& b=t.meshes[m];
        if(a.active!=b.active||a.solid!=b.solid||a.halfThickness!=b.halfThickness||a.bodySkinOffset!=b.bodySkinOffset||a.vertexEnd!=b.vertexEnd||
            a.faceEnd!=b.faceEnd||a.edgeEnd!=b.edgeEnd){sameProfile=false;break;}}
    bool reuse=sameProfile&&cache->valid&&cache->radius==q&&cache->animated==animatedColliderPairs&&
        cache->activeOnly==activeOnly&&cache->restNear==restNear&&cache->anchor.size()==x.size();
    bool shareFixed=cache&&cache->shareFixedQueries&&preparedGamma>0&&!animatedColliderPairs&&!activeOnly;
    if(shareFixed){
        bool same=sameProfile&&cache->source==&t&&cache->fixedReference.size()==x.size()&&cache->stitches==t.stitched&&
            cache->fixedVertexRepresentative.size()==x.size()&&cache->meshes.size()==t.meshes.size();
        if(same)for(size_t m=0;m<t.meshes.size();++m)if(cache->meshes[m].active!=t.meshes[m].active){same=false;break;}
        if(same)for(const auto& mesh:t.meshes)if(!mesh.active)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
            if(x.x[v]!=cache->fixedReference.x[v]||x.y[v]!=cache->fixedReference.y[v]||x.z[v]!=cache->fixedReference.z[v]){same=false;break;}
        if(!same){
            reuse=false;cache->fixedReference=x;cache->fixedVertexRepresentative.resize(x.size());
            std::vector<uint8_t> stitched(x.size());for(auto pair:t.stitched){stitched[pair.first]=stitched[pair.second]=1;}
            std::map<std::tuple<uint32_t,double,double,double>,uint32_t> points;
            cache->fixedQueryDuplicateCount=0;
            for(uint32_t v=0;v<x.size();++v){uint32_t representative=v;
                if(!t.meshes[t.vertexMesh[v]].active&&!stitched[v]){
                    auto key=std::make_tuple(t.vertexMesh[v],x.x[v],x.y[v],x.z[v]);
                    representative=points.emplace(key,v).first->second;}
                cache->fixedVertexRepresentative[v]=representative;cache->fixedQueryDuplicateCount+=representative!=v;}
        }
    }
    shareFixed=shareFixed&&cache->fixedQueryDuplicateCount!=0;
    if(cache&&cache->fixedQueriesShared!=shareFixed)reuse=false;
    const bool pruneFixed=cache&&cache->pruneFixedBroadphase&&preparedGamma>0&&!animatedColliderPairs&&!activeOnly;
    // A closing stitch can spend nearly half the radius in one move.
    // Once joined, keep the smaller list for single garments.
    if(cache&&(!sameProfile||cache->radius!=q))cache->narrowSewing=false;
    const bool wide=t.outfit||(pruneFixed&&!t.stitched.empty()&&!cache->narrowSewing);
    const double narrowMargin=q*.125;
    const double margin=wide?q*.5:narrowMargin;
    const double broadRadius=q+2*margin;
    if(cache&&cache->fixedBroadphasePruned!=pruneFixed)reuse=false;
    if(pruneFixed&&reuse)for(uint32_t v=0;v<x.size();++v)if(!t.movingVertex(v))
        if(x.x[v]!=cache->anchor.x[v]||x.y[v]!=cache->anchor.y[v]||x.z[v]!=cache->anchor.z[v]){reuse=false;break;}
    double fixedRadius=q;
    // The separate rest pass needs the full radius even on locked cloth.
    // Those pairs also mark which vertices may travel beyond the query ball.
    if(pruneFixed&&(restNear||!lockedCloth)){double activeThickness=0,fixedThickness=0,scale=0,skin=0;
        for(const auto& mesh:t.meshes)if(mesh.active)skin=std::max(skin,mesh.bodySkinOffset);
        for(const auto& mesh:t.meshes)(mesh.active?activeThickness:fixedThickness)=std::max(mesh.active?activeThickness:fixedThickness,mesh.halfThickness+(mesh.active?mesh.bodySkinOffset:0));
        for(uint32_t v=0;v<x.size();++v)scale=std::max({scale,std::abs(x.x[v]),std::abs(x.y[v]),std::abs(x.z[v])});
        const double rounding=std::max(1e-9,1024*std::numeric_limits<double>::epsilon()*scale);
        // Closest convex features have support separation equal to distance.
        // Beyond .55q+reserve their one-moving-side planes are strictly outside
        // the .5*gamma*q ball; .05q plus rounding guards the existing proof.
        // The entire activation band remains queried. Missing fixed pairs stay
        // outside this radius while the sole moving side travels at most q/2.
        fixedRadius=std::min(q,std::max(.55*q+reserve+skin+rounding,activeThickness+fixedThickness+clearance+rounding));
    }
    // Missing pairs cannot enter the query band before a refresh.
    if(reuse)for(uint32_t v=0;v<x.size();++v)if((!activeOnly||t.meshes[t.vertexMesh[v]].active)&&
        length(x.get(v)-cache->anchor.get(v))>margin){reuse=false;break;}
    uint32_t partitions=executor?64:1;
    if(reuse&&cache->buckets.size()!=partitions)reuse=false;
    const bool checkBody=wide&&!t.outfit&&!reuse&&frozenMeshes;
    const double farDistance=std::max(q,fixedRadius+narrowMargin);
    std::array<size_t,64> farBodyPairs{};
    speedCount(reuse?SpeedCounter::CacheReuse:SpeedCounter::CacheRefresh);
    std::vector<uint8_t> temporaryChanged;
    auto& changed=cache?cache->changed:temporaryChanged;
    if(reuse){changed.resize(x.size());for(uint32_t v=0;v<x.size();++v)
        changed[v]=x.x[v]!=cache->narrowReference.x[v]||x.y[v]!=cache->narrowReference.y[v]||x.z[v]!=cache->narrowReference.z[v];}
    if(!reuse){
        fb.refit(t, x, activeOnly,executor);eb.refit(t, x, activeOnly,executor);
        if(cache){cache->valid=false;cache->anchor=x;cache->radius=q;cache->clearance=clearance;
            cache->fixedQueriesShared=shareFixed;
            cache->fixedBroadphasePruned=pruneFixed;
            cache->source=&t;cache->meshes=t.meshes;cache->stitches=t.stitched;
            cache->materialReference=t.contactRest;cache->scaledRestGap=t.scaledSewnRestGap;
            cache->animated=animatedColliderPairs;cache->activeOnly=activeOnly;cache->restNear=restNear;cache->buckets.resize(partitions);
            for(auto& bucket:cache->buckets){bucket.faces.clear();bucket.edges.clear();}}
    }
    std::vector<ContactBatch> buckets(cache?0:partitions);
    std::vector<CandidateCache::QueryRow> temporaryRows;
    auto& queryRows=cache?cache->queryRows:temporaryRows;
    queryRows.assign(shareFixed?x.size():0,{});
    std::vector<uint32_t> temporaryCandidateBegin,temporaryContactBegin;
    auto& edgeCandidateBegin=cache?cache->edgeCandidateBegin:temporaryCandidateBegin;
    auto& edgeContactBegin=cache?cache->edgeContactBegin:temporaryContactBegin;
    edgeCandidateBegin.resize(partitions);edgeContactBegin.resize(partitions);
    static const bool spatialQueries=[](){auto value=std::getenv("SANSAR_CLOTH_SPATIAL_QUERIES");return !value||std::atoi(value)!=0;}();
    const bool spatial=shareFixed&&spatialQueries;
    auto morton=[&](Vec3 point){uint32_t code=0;for(unsigned axis=0;axis<3;++axis){
        double span=activeBox.hi[axis]-activeBox.lo[axis];
        auto coordinate=uint32_t(std::clamp(span>0?(point[axis]-activeBox.lo[axis])/span:0.,0.,1.)*1023);
        for(unsigned bit=0;bit<10;++bit)code|=((coordinate>>bit)&1u)<<(3*bit+axis);}
        return code;};
    std::vector<std::vector<std::pair<Candidate,ContactBatch::DatPlane>>> temporaryRest;
    std::vector<uint32_t> vertexBase(t.meshes.size()),edgeBase(t.meshes.size());
    auto& restRows=cache?cache->restPlanes:temporaryRest;
    uint32_t restVertices=0,restEdges=0;
    if(restNear){
        for(uint32_t m=0;m<t.meshes.size();++m)if(t.meshes[m].active){vertexBase[m]=restVertices;edgeBase[m]=restEdges;
            restVertices+=t.meshes[m].vertexEnd-t.meshes[m].vertexBegin;restEdges+=t.meshes[m].edgeEnd-t.meshes[m].edgeBegin;}
        restRows.resize(size_t(restVertices)+restEdges);for(auto& row:restRows)row.clear();
    }
    auto bucket=[&](uint32_t partition)->ContactBatch& {return cache?cache->buckets[partition].scratch:buckets[partition];};
    // Bind the submitting thread's diagnostic rows before dispatch. Independent
    // scenes on different submitting threads must never share writable rows.
    auto& costRows=detectionCosts;
    auto work=[&](uint32_t partition){
    SpeedScope workerProfile(SpeedKernel::GatherWorkers);
    auto& cost=costRows[partition];cost={};
    if(detectionCostEnabled())cost.worker=std::hash<std::thread::id>{}(std::this_thread::get_id());
    DetectionCostScope costWall(cost.wall);
    auto& local=bucket(partition);local.candidates.clear();local.contacts.clear();local.datPlanes.clear();
    auto capacity=[&](){return local.candidates.capacity()*sizeof(Candidate)+local.contacts.capacity()*sizeof(Contact)+local.datPlanes.capacity()*sizeof(ContactBatch::DatPlane);};
    const auto initialCapacity=capacity();
    uint64_t visits=0,broadPairs=0,restQueries=0,faceQueries=0,edgeQueries=0;
    uint64_t geometryRefresh=0,geometryReuse=0,farFaces=0,farEdges=0,sharedQueries=0;
    auto makePlane=[&](Vec3 cp,Vec3 cn,std::array<uint32_t,4> ids) {
        DetectionCostScope costPlane(cost.plane);
        ContactBatch::DatPlane plane;plane.normal=unit(cp-cn);
        for(unsigned k=0;k<4;++k)plane.supports[k]=dot(plane.normal,x.get(ids[k])-cp);
        return plane;
    };
    auto* faceCache=cache?&cache->buckets[partition].faces:nullptr;
    const auto vertexRows=uint32_t((x.size()+partitions-1-partition)/partitions);
    if(faceCache&&!reuse){faceCache->offsets.assign(vertexRows+1,0);faceCache->ends.assign(vertexRows,0);}
    if(spatial){auto& queries=cache->buckets[partition].queries;queries.clear();
        for(uint32_t v=partition;v<x.size();v+=partitions){
            if(cache->fixedVertexRepresentative[v]!=v)continue;
            Aabb b;b.add(x.get(v));b=b.expanded(pruneFixed&&!t.movingVertex(v)?fixedRadius+margin:broadRadius);
            if(!reuse&&!t.movingVertex(v)&&!b.overlaps(activeBox))continue;
            queries.push_back({morton(x.get(v)),v});}
        std::sort(queries.begin(),queries.end());}
    // Spatial execution is independent of canonical output/plane order. Rows
    // address their own broad ranges, including across cache reuse.
    auto vertexQueries=spatial?uint32_t(cache->buckets[partition].queries.size()):vertexRows;
    for (uint32_t query=0;query<vertexQueries;++query) {
        uint32_t v=spatial?cache->buckets[partition].queries[query].vertex:partition+query*partitions;
        auto* cached=cache?&cache->buckets[partition].faces:nullptr;
        if(cached&&!reuse)cached->offsets[v/partitions]=cached->ends[v/partitions]=checkedIndex(cached->ids.size());
        if(shareFixed&&cache->fixedVertexRepresentative[v]!=v){++sharedQueries;continue;}
        if(reuse&&cached->offsets[v/partitions]==cached->ends[v/partitions])continue;
        Aabb b;
        b.add(x.get(v));
        Aabb fixedBox=b.expanded(fixedRadius+(cache?margin:0));
        b = b.expanded(cache?broadRadius:q);
        uint32_t vm = t.vertexMesh[v];
        if(pruneFixed&&!t.movingVertex(v))b=fixedBox;
        if(activeOnly&&!t.meshes[vm].active)continue;
        // A static vertex outside the cloth's expanded bounding box cannot
        // own a vertex/cloth-face pair. Broad-cache offsets still get a row.
        if(!reuse&&!animatedColliderPairs&&!t.movingVertex(v)&&!b.overlaps(activeBox))continue;
        if(shareFixed){queryRows[v].candidateBegin=checkedIndex(local.candidates.size());queryRows[v].contactBegin=checkedIndex(local.contacts.size());}
        auto testFace=[&](uint32_t f,double cachedGap=-1,bool cachedSewn=false,uint32_t cachedIndex=invalidId) {
                ++broadPairs;
                uint32_t fm = t.faceMesh[f];
                if(activeOnly&&!t.meshes[fm].active)return;
                if (!relevant(t, vm, fm, animatedColliderPairs))
                    return;
                if (!t.movingVertex(v) && !t.movingFace(f)) return;
                auto tri = t.face(f);
                for (auto a : tri)
                    if (a == v)
                        return;
                bool refresh=!reuse||changed[v]||changed[tri[0]]||changed[tri[1]]||changed[tri[2]];
                if(refresh)++geometryRefresh;else ++geometryReuse;
                ClosestTriangle c;double d;
                if(refresh){DetectionCostScope costClosest(cost.closest);c=closestSurfaceTriangle(t,x,f,x.get(v));d=length(x.get(v)-c.point);
                    if(reuse)cached->distances[cachedIndex]=d;}
                else d=cached->distances[cachedIndex];
                if (d > (cache&&!reuse?broadRadius:q)){++farFaces;return;}
                double gap=cachedGap;bool sewn=cachedSewn;
                if(gap<0){DetectionCostScope costRest(cost.rest);++restQueries;gap=t.vertexFaceContactGap(v,tri,
                    t.contactBand(vm,fm,clearance));
                    for(auto a:tri)sewn|=t.isStitched(v,a);}
                const bool restPair=gap==0&&vm==fm&&!t.meshes[vm].solid&&!sewn;
                if(checkBody&&d>farDistance&&(!t.meshes[vm].active||!t.meshes[fm].active))
                    ++farBodyPairs[partition];
                if(cached&&!reuse){cachedIndex=checkedIndex(cached->ids.size());cached->ids.push_back(f);cached->gaps.push_back(gap);
                    cached->sewn.push_back(sewn);cached->distances.push_back(d);cached->planes.emplace_back();}
                if(d>q||(restPair&&!restNear))return;
                auto plane=refresh?makePlane(x.get(v),c.point,{v,tri[0],tri[1],tri[2]}):cached->planes[cachedIndex];
                if(cached&&refresh)cached->planes[cachedIndex]=plane;
                if(restPair){
                    if(t.meshes[vm].active)restRows[vertexBase[vm]+v-t.meshes[vm].vertexBegin].push_back(
                        {{PairType::VertexFace,v,f,d,0},plane});
                    return;
                }
                if(policy) {
                    gap=(*policy)(PairType::VertexFace,v,f,d,gap,plane);
                    if(gap<0)return;
                }
                if(ballRedundant(plane,{v,tri[0],tri[1],tri[2]},1,d,gap))return;
                if(local.candidates.size()>=2000000/partitions)throw std::runtime_error("candidate budget exceeded");
                local.candidates.push_back({PairType::VertexFace,v,f,d,gap});local.datPlanes.push_back(plane);
                // Stitch correspondence is virtual incidence: zero thickness
                // loses repulsion, but retains its geometric DAT certificate.
                if(sewn)return;
                if(!t.meshes[vm].active&&!t.meshes[fm].active)return;
                if (d >= gap || d < 1e-15)
                    return;
                if(!refresh)c=closestSurfaceTriangle(t,x,f,x.get(v));
                SpeedScope ogcProfile(SpeedKernel::OgcEval);
                DetectionCostScope costOgc(cost.ogc);
                uint32_t feature = 2, prim = f;
                int zeros = 0, last = 0;
                for (int i = 0; i < 3; ++i)
                    if (c.bary[i] < 1e-10)
                        ++zeros;
                    else
                        last = i;
                if (zeros >= 2) {
                    feature = 0;
                    prim = tri[last];
                    if (!vertexFeasible(x.get(v), t, x, prim))
                        return;
                } else if (zeros == 1) {
                    feature = 1;
                    uint32_t a = invalidId, bv = invalidId;
                    for (int i = 0; i < 3; ++i)
                        if (c.bary[i] >= 1e-10) {
                            if (a == invalidId)
                                a = tri[i];
                            else
                                bv = tri[i];
                        }
                    prim = invalidId;
                    for (uint32_t k = t.vertexEdges.offsets[a]; k < t.vertexEdges.offsets[a + 1]; ++k) {
                        auto e = t.vertexEdges.ids[k];
                        if (t.edgeA[e] == bv || t.edgeB[e] == bv) {
                            prim = e;
                            break;
                        }
                    }
                    if (prim == invalidId || !edgeFeasible(x.get(v), t, x, prim))
                        return;
                }
                Contact ct;
                ct.type = PairType::VertexFace;
                ct.meshA = vm;
                ct.meshB = fm;
                ct.primitiveA = v;
                ct.primitiveB = prim;
                ct.feature = feature;
                ct.vertices = {v, tri[0], tri[1], tri[2]};
                ct.weights = {1, -c.bary[0], -c.bary[1], -c.bary[2]};
                ct.normal = (x.get(v) - c.point) / d;
                ct.gap = gap;
                // Promote already touching starts without a singular force on
                // the wrong side of the new offset. Each fresh epoch advances
                // the barrier; once clear it stays at the requested skin offset.
                double inset=std::min(t.skinOffset(vm,fm),d*.5);
                ct.offset=ct.normal*inset;ct.gap-=inset;
                ct.friction = std::sqrt(t.meshes[vm].friction * t.meshes[fm].friction);
                if(local.contacts.size()>=1000000/partitions)throw std::runtime_error("contact budget exceeded");
                local.contacts.push_back(ct);
            };
        if(reuse){auto row=v/partitions;for(auto k=cached->offsets[row];k<cached->ends[row];++k)
            testFace(cached->ids[k],cached->gaps[k],cached->sewn[k]!=0,k);}
        else {DetectionCostScope costQuery(cost.query);++faceQueries;fb.query(b,[&](uint32_t f){testFace(f);},
            activeOnly || !t.movingVertex(v),speedProfileEnabled()?&visits:nullptr,
            pruneFixed&&t.movingVertex(v)?&fixedBox:nullptr);}
        if(shareFixed){queryRows[v].candidateEnd=checkedIndex(local.candidates.size());queryRows[v].contactEnd=checkedIndex(local.contacts.size());}
        if(cached&&!reuse)cached->ends[v/partitions]=checkedIndex(cached->ids.size());
    }
    if(faceCache&&!reuse)faceCache->offsets[vertexRows]=checkedIndex(faceCache->ids.size());
    edgeCandidateBegin[partition]=checkedIndex(local.candidates.size());edgeContactBegin[partition]=checkedIndex(local.contacts.size());
    for (uint32_t e = partition; e < t.edgeA.size(); e+=partitions) {
        auto* cached=cache?&cache->buckets[partition].edges:nullptr;
        if(cached&&!reuse)cached->offsets.push_back(checkedIndex(cached->ids.size()));
        if(reuse&&cached->offsets[e/partitions]==cached->offsets[e/partitions+1])continue;
        if(activeOnly&&!t.meshes[t.edgeMesh[e]].active)continue;
        // Inactive queries prune to active leaves in this mode. If all such
        // leaves have smaller IDs, j>e can never hold: every pair was already
        // owned by the earlier active edge. Avoid the entire reverse query.
        if(!t.meshes[t.edgeMesh[e]].active&&(!animatedColliderPairs||frozenMeshes<=1)&&e>=activeEdgeEnd)continue;
        Aabb b;
        b.add(x.get(t.edgeA[e]));
        b.add(x.get(t.edgeB[e]));
        Aabb fixedBox=b.expanded(fixedRadius+(cache?margin:0));
        b = b.expanded(cache?broadRadius:q);
        if(pruneFixed&&!t.movingEdge(e))b=fixedBox;
        auto testEdge=[&](uint32_t j,double cachedGap=-1,bool cachedSewn=false,uint32_t cachedIndex=invalidId) {
                ++broadPairs;
                if(activeOnly&&!t.meshes[t.edgeMesh[j]].active)return;
                if (j <= e || !relevant(t, t.edgeMesh[e], t.edgeMesh[j], animatedColliderPairs))
                    return;
                if (!t.movingEdge(e) && !t.movingEdge(j)) return;
                uint32_t a = t.edgeA[e], bv = t.edgeB[e], c = t.edgeA[j], d = t.edgeB[j];
                if (a == c || a == d || bv == c || bv == d)
                    return;
                bool refresh=!reuse||changed[a]||changed[bv]||changed[c]||changed[d];
                if(refresh)++geometryRefresh;else ++geometryReuse;
                ClosestEdges cp;double dis;
                if(refresh){DetectionCostScope costClosest(cost.closest);cp=closestSurfaceEdges(x.get(a),x.get(bv),x.get(c),x.get(d),t.arbitraryCollider(t.edgeMesh[e])||t.arbitraryCollider(t.edgeMesh[j]));dis=length(cp.a-cp.b);
                    if(reuse)cached->distances[cachedIndex]=dis;}
                else dis=cached->distances[cachedIndex];
                if (dis > (cache&&!reuse?broadRadius:q)){++farEdges;return;}
                double gap=cachedGap;bool sewn=cachedSewn;
                if(gap<0){DetectionCostScope costRest(cost.rest);++restQueries;gap=t.edgeContactGap(a,bv,c,d,
                    t.contactBand(t.edgeMesh[e],t.edgeMesh[j],clearance));
                    for(auto u:{a,bv})for(auto v:{c,d})sewn|=t.isStitched(u,v);}
                const bool restPair=gap==0&&t.edgeMesh[e]==t.edgeMesh[j]&&!t.meshes[t.edgeMesh[e]].solid&&!sewn;
                if(checkBody&&dis>farDistance&&(!t.meshes[t.edgeMesh[e]].active||!t.meshes[t.edgeMesh[j]].active))
                    ++farBodyPairs[partition];
                if(cached&&!reuse){cachedIndex=checkedIndex(cached->ids.size());cached->ids.push_back(j);cached->gaps.push_back(gap);
                    cached->sewn.push_back(sewn);cached->distances.push_back(dis);cached->planes.emplace_back();}
                if(dis>q||(restPair&&!restNear))return;
                auto plane=refresh?makePlane(cp.a,cp.b,{a,bv,c,d}):cached->planes[cachedIndex];
                if(cached&&refresh)cached->planes[cachedIndex]=plane;
                if(restPair){
                    const auto m=t.edgeMesh[e];
                    if(t.meshes[m].active)restRows[restVertices+edgeBase[m]+e-t.meshes[m].edgeBegin].push_back(
                        {{PairType::EdgeEdge,e,j,dis,0},plane});
                    return;
                }
                if(policy) {
                    gap=(*policy)(PairType::EdgeEdge,e,j,dis,gap,plane);
                    if(gap<0)return;
                }
                if(ballRedundant(plane,{a,bv,c,d},2,dis,gap))return;
                if(local.candidates.size()>=2000000/partitions)throw std::runtime_error("candidate budget exceeded");
                local.candidates.push_back({PairType::EdgeEdge, e, j, dis,gap});
                local.datPlanes.push_back(plane);
                if(!t.meshes[t.edgeMesh[e]].active&&!t.meshes[t.edgeMesh[j]].active)return;
                if(sewn)return;
                if (dis >= gap || dis < 1e-15)
                    return;
                if(!refresh)cp=closestSurfaceEdges(x.get(a),x.get(bv),x.get(c),x.get(d),t.arbitraryCollider(t.edgeMesh[e])||t.arbitraryCollider(t.edgeMesh[j]));
                SpeedScope ogcProfile(SpeedKernel::OgcEval);
                DetectionCostScope costOgc(cost.ogc);
                // Wireframe offset block endpoint regions (OGC sec 3.5): each
                // endpoint sphere is cut by its edge end plane, not face wedges.
                Vec3 u = x.get(bv) - x.get(a), w = x.get(d) - x.get(c), n = (cp.a - cp.b) / dis;
                bool first = dot(cp.b - x.get(a), u) >= -1e-12 && dot(x.get(bv) - cp.b, u) >= -1e-12;
                bool second = dot(cp.a - x.get(c), w) >= -1e-12 && dot(x.get(d) - cp.a, w) >= -1e-12;
                if (!first && !second)
                    return; // Gaia's mutual wireframe feasible-region OR.
                double angle = dot(cross(u, w), cross(u, w)) / (dot(u, u) * dot(w, w));
                double mollifier = std::min(1., angle / 1e-3);
                if (mollifier == 0)
                    return;
                Contact ct;
                ct.type = PairType::EdgeEdge;
                ct.meshA = t.edgeMesh[e];
                ct.meshB = t.edgeMesh[j];
                ct.primitiveA = e;
                ct.primitiveB = j;
                ct.feature = 3;
                ct.vertices = {a, bv, c, d};
                ct.weights = {1 - cp.s, cp.s, -1 + cp.t, -cp.t};
                ct.normal = n;
                ct.gap = gap;
                double inset=std::min(t.skinOffset(t.edgeMesh[e],t.edgeMesh[j]),dis*.5);
                ct.offset=ct.normal*inset;ct.gap-=inset;
                ct.friction = std::sqrt(t.meshes[ct.meshA].friction * t.meshes[ct.meshB].friction);
                ct.mollifier = mollifier;
                if(local.contacts.size()>=1000000/partitions)throw std::runtime_error("contact budget exceeded");
                local.contacts.push_back(ct);
            };
        if(reuse){auto row=e/partitions;for(auto k=cached->offsets[row];k<cached->offsets[row+1];++k)
            testEdge(cached->ids[k],cached->gaps[k],cached->sewn[k]!=0,k);}
        else {DetectionCostScope costQuery(cost.query);++edgeQueries;eb.query(b,[&](uint32_t j){testEdge(j);},
            activeOnly || !t.movingEdge(e),speedProfileEnabled()?&visits:nullptr,
            pruneFixed&&t.movingEdge(e)?&fixedBox:nullptr);}
    }
    if(cache&&!reuse)cache->buckets[partition].edges.offsets.push_back(checkedIndex(cache->buckets[partition].edges.ids.size()));
    speedCount(SpeedCounter::FaceQueries,faceQueries);speedCount(SpeedCounter::EdgeQueries,edgeQueries);
    speedCount(SpeedCounter::NodeVisits,visits);speedCount(SpeedCounter::BroadPairs,broadPairs);
    speedCount(SpeedCounter::RestGapQueries,restQueries);
    speedCount(SpeedCounter::GeometryRefresh,geometryRefresh);speedCount(SpeedCounter::GeometryReuse,geometryReuse);
    speedCount(SpeedCounter::FarFaces,farFaces);speedCount(SpeedCounter::FarEdges,farEdges);
    speedCount(SpeedCounter::SharedFixedQueries,sharedQueries);
    cost.queries=faceQueries+edgeQueries;cost.nodes=visits;
    cost.capacityGrowth=capacity()>initialCapacity;cost.capacityBytes=capacity()-initialCapacity;
    };
    if(executor && policy) {
        // Yield only between joined worker batches. The bucket and merge
        // order stay identical to ordinary contact gathering.
        constexpr uint32_t batch=8;
        for(uint32_t first=0;first<partitions;first+=batch) {
            fitCheckpoint();
            executor(first,std::min(partitions,first+batch),work);
        }
        fitCheckpoint();
    } else if(executor)executor(0,partitions,work);else work(0);
    if(cache){cache->valid=true;cache->narrowReference=x;}
    if(checkBody){
        // Narrowing the margin can quadruple the number of searches. Switch
        // only if distant body pairs make the list over four times as large.
        size_t pairs=0;
        for(const auto& b:cache->buckets)pairs+=b.faces.ids.size()+b.edges.ids.size();
        const size_t far=std::accumulate(farBodyPairs.begin(),farBodyPairs.end(),size_t(0));
        if(pairs>4*(pairs-far)){
            cache->narrowSewing=true;
            cache->valid=false; // rebuild both the list and its travel limit
        }
    }
    SpeedScope mergeProfile(SpeedKernel::ContactMerge);
    std::array<size_t,65> candidateOffsets{},contactOffsets{};
    for(uint32_t p=0;p<partitions;++p){size_t nc=0,nt=0;
        if(shareFixed){for(uint32_t v=p;v<x.size();v+=partitions){const auto& row=queryRows[cache->fixedVertexRepresentative[v]];
                nc+=row.candidateEnd-row.candidateBegin;nt+=row.contactEnd-row.contactBegin;}
            nc+=bucket(p).candidates.size()-edgeCandidateBegin[p];nt+=bucket(p).contacts.size()-edgeContactBegin[p];
        }else {nc=bucket(p).candidates.size();nt=bucket(p).contacts.size();}
        candidateOffsets[p+1]=candidateOffsets[p]+nc;contactOffsets[p+1]=contactOffsets[p]+nt;
    }
    const auto candidates=candidateOffsets[partitions],contacts=contactOffsets[partitions];
    if(candidates>2000000||contacts>1000000)throw std::runtime_error("contact/candidate budget exceeded");
    out.candidates.resize(candidates);out.datPlanes.resize(candidates);out.contacts.resize(contacts);
    auto merge=[&](uint32_t p){const auto& local=bucket(p);
        size_t candidateCursor=candidateOffsets[p],contactCursor=contactOffsets[p];
        uint32_t candidateBegin=0,contactBegin=0;
        if(shareFixed){
            // Expand in the ORIGINAL partition/query/BVH visitation order.
            // PreparedDat::project is order-sensitive; stable contact keys alone
            // cannot preserve the trajectory when its half-spaces are reordered.
            for(uint32_t v=p;v<x.size();v+=partitions){auto representative=cache->fixedVertexRepresentative[v];
                const auto& source=bucket(representative%partitions);const auto& row=queryRows[representative];
                if(row.candidateBegin!=row.candidateEnd){auto count=row.candidateEnd-row.candidateBegin;
                    std::copy_n(source.candidates.begin()+row.candidateBegin,count,out.candidates.begin()+candidateCursor);
                    std::copy_n(source.datPlanes.begin()+row.candidateBegin,count,out.datPlanes.begin()+candidateCursor);
                    if(v!=representative)for(size_t k=candidateCursor;k<candidateCursor+count;++k)out.candidates[k].a=v;
                    candidateCursor+=count;}
                if(row.contactBegin!=row.contactEnd){auto count=row.contactEnd-row.contactBegin;
                    std::copy_n(source.contacts.begin()+row.contactBegin,count,out.contacts.begin()+contactCursor);
                    if(v!=representative)for(size_t k=contactCursor;k<contactCursor+count;++k)out.contacts[k].vertices[0]=out.contacts[k].primitiveA=v;
                    contactCursor+=count;}}
            candidateBegin=edgeCandidateBegin[p];contactBegin=edgeContactBegin[p];
        }
        std::copy(local.candidates.begin()+candidateBegin,local.candidates.end(),out.candidates.begin()+candidateCursor);
        std::copy(local.datPlanes.begin()+candidateBegin,local.datPlanes.end(),out.datPlanes.begin()+candidateCursor);
        std::copy(local.contacts.begin()+contactBegin,local.contacts.end(),out.contacts.begin()+contactCursor);
    };
    if(executor)executor(0,partitions,merge);else merge(0);
    // Rest-near self pairs use the same broad and closest-feature work.
    // Retain their original vertex-then-edge order after ordinary candidates.
    if(restNear)for(const auto& row:restRows)for(const auto& pair:row){
        out.candidates.push_back(pair.first);out.datPlanes.push_back(pair.second);}
    out.datReference=x;
    // Every fixed-body vertex/face separating plane is already gathered above,
    // before OGC feature feasibility/deduplication. Its shifted DAT reserve owns
    // the particle floor; ball pruning uses that same full skin reserve.
    checkedBudget(out.candidates.size(),2000000);
    speedCount(SpeedCounter::CandidatePairs,out.candidates.size());
    mergeProfile.stop();
    auto key = [](const Contact& c) {
        return std::make_tuple(uint32_t(c.type), c.meshA, c.primitiveA, c.meshB, c.feature, c.primitiveB);
    };
    SpeedScope sortProfile(SpeedKernel::ContactSort);
    speedCount(SpeedCounter::RawContacts,out.contacts.size());
    auto rawContacts=out.contacts.size();
    if(cache){
        // Pack the complete lexicographic key losslessly. Unlike indirect
        // stencil comparisons, comparisons touch only these compact records.
        auto fields=[](const Contact& c){return std::array<uint32_t,6>{uint32_t(c.type),c.meshA,c.primitiveA,c.meshB,c.feature,c.primitiveB};};
        std::array<uint32_t,6> maxima{},bits{};unsigned totalBits=0;
        for(const auto& c:out.contacts){auto f=fields(c);for(unsigned k=0;k<6;++k)maxima[k]=std::max(maxima[k],f[k]);}
        for(unsigned k=0;k<6;++k){for(auto value=maxima[k];value;value>>=1)++bits[k];totalBits+=bits[k];}
        if(totalBits<=64){auto& order=cache->contactOrder;order.resize(out.contacts.size());
            for(uint32_t i=0;i<order.size();++i){uint64_t packed=0;auto f=fields(out.contacts[i]);
                for(unsigned k=0;k<6;++k)if(bits[k])packed=(packed<<bits[k])|f[k];order[i]={packed,i};}
            auto& radix=cache->radixScratch;radix.resize(order.size());
            // Stable byte passes preserve original-index order for equal keys.
            // All buffers retain capacity; counts fit the existing contact cap.
            for(unsigned shift=0;shift<totalBits;shift+=8){std::array<uint32_t,256> counts{};
                for(const auto& entry:order)++counts[(entry.key>>shift)&255u];
                uint32_t sum=0;for(auto& n:counts){auto count=n;n=sum;sum+=count;}
                for(const auto& entry:order)radix[counts[(entry.key>>shift)&255u]++]=entry;
                order.swap(radix);}
            auto& sorted=cache->sortedContacts;sorted.clear();sorted.reserve(order.size());
            for(auto entry:order)sorted.push_back(out.contacts[entry.index]);
            out.contacts.swap(sorted);
        }else std::stable_sort(out.contacts.begin(),out.contacts.end(),[&](const Contact& a,const Contact& b){return key(a)<key(b);});
    }else std::stable_sort(out.contacts.begin(),out.contacts.end(),[&](const Contact& a,const Contact& b){return key(a)<key(b);});
    out.contacts.erase(std::unique(out.contacts.begin(),out.contacts.end(),[&](const Contact& a,const Contact& b){return key(a)==key(b);}),out.contacts.end());
    speedCount(SpeedCounter::DuplicateContacts,rawContacts-out.contacts.size());
    sortProfile.stop();SpeedScope csrProfile(SpeedKernel::ContactCsr);
    checkedIndex(out.contacts.size()*4);checkedIndex(out.candidates.size());
    // Contact IDs are already in canonical order and each contact's four
    // vertices are distinct. Count/scatter yields the same CSR as pair sorting.
    out.participation.offsets.assign(x.size()+1,0);
    for (uint32_t i = 0; i < out.contacts.size(); ++i)
        for (int k = 0; k < 4; ++k)
            if (out.contacts[i].weights[k] != 0)
                ++out.participation.offsets[out.contacts[i].vertices[k]+1];
    for(size_t v=1;v<out.participation.offsets.size();++v)out.participation.offsets[v]+=out.participation.offsets[v-1];
    std::vector<uint32_t> temporaryCursor;
    auto& cursor=cache?cache->cursor:temporaryCursor;
    cursor=out.participation.offsets;out.participation.ids.resize(cursor.back());
    for(uint32_t i=0;i<out.contacts.size();++i)for(unsigned k=0;k<4;++k)if(out.contacts[i].weights[k]!=0)
        out.participation.ids[cursor[out.contacts[i].vertices[k]]++]=i;
    return out;
}
void appendRestNearSelfBounds(const Topology& t,const Soa3& x,const Bvh& faces,const Bvh& edges,ContactBatch& batch,const ContactExecutor& executor,CandidateCache* cache) {
    SpeedScope profile(SpeedKernel::RestNearBounds);
    uint32_t vertexCount=0,edgeCount=0;double radius=batch.queryRadius;
    std::vector<uint32_t> temporaryVertexBase,temporaryEdgeBase;
    auto& vertexBase=cache?cache->restVertexBase:temporaryVertexBase;
    auto& edgeBase=cache?cache->restEdgeBase:temporaryEdgeBase;
    vertexBase.assign(t.meshes.size(),0);edgeBase.assign(t.meshes.size(),0);
    for(uint32_t m=0;m<t.meshes.size();++m)if(t.meshes[m].active){vertexBase[m]=vertexCount;edgeBase[m]=edgeCount;
        vertexCount+=t.meshes[m].vertexEnd-t.meshes[m].vertexBegin;edgeCount+=t.meshes[m].edgeEnd-t.meshes[m].edgeBegin;}
    // Keep original global vertex/edge order, without allocating one empty
    // vector for every frozen body and worn feature.
    std::vector<std::vector<std::pair<Candidate,ContactBatch::DatPlane>>> temporaryPlanes;
    auto& planes=cache?cache->restPlanes:temporaryPlanes;
    planes.resize(size_t(vertexCount)+edgeCount);for(auto& row:planes)row.clear();
    auto add=[&](uint32_t owner,Candidate candidate,std::array<uint32_t,4> ids,Vec3 a,Vec3 b){
        ContactBatch::DatPlane plane;plane.normal=unit(a-b);
        for(unsigned k=0;k<4;++k)plane.supports[k]=dot(plane.normal,x.get(ids[k])-a);
        planes[owner].push_back({candidate,plane});};
    // The ordinary search already found every pair within the query radius.
    // Search its zero-gap entries in tree order, keeping stitched neighbors out.
    // Recovery without a pair list still queries the two trees directly.
    auto query=[&](uint32_t id,const Bvh& tree,Aabb box,bool moving,const auto& visit) {
        if(!cache||!cache->valid){tree.query(box.expanded(radius),visit,!moving);return;}
        const auto partitions=cache->buckets.size();
        const auto& bucket=cache->buckets[id%partitions];
        const auto& pairs=tree.edges?bucket.edges:bucket.faces;
        const auto row=id/partitions;
        const auto end=tree.edges?pairs.offsets[row+1]:pairs.ends[row];
        for(auto k=pairs.offsets[row];k<end;++k)
            if(pairs.gaps[k]==0&&!pairs.sewn[k])visit(pairs.ids[k]);
    };
    auto vertices=[&](uint32_t v){if(!t.meshes[t.vertexMesh[v]].active)return;Aabb box;box.add(x.get(v));
        query(v,faces,box,t.movingVertex(v),[&](uint32_t f){if(!t.meshes[t.faceMesh[f]].active||(!t.movingVertex(v)&&!t.movingFace(f)))return;auto a=t.face(f);
            for(auto u:a)if(u==v||t.isStitched(v,u))return;
            double band=t.meshes[t.vertexMesh[v]].halfThickness+t.meshes[t.faceMesh[f]].halfThickness+.0005;
            if(t.vertexFaceContactGap(v,a,band)!=0)return;
            auto q=closestTriangle(x.get(v),x.get(a[0]),x.get(a[1]),x.get(a[2])).point;double d=length(x.get(v)-q);
            auto m=t.vertexMesh[v];auto owner=vertexBase[m]+v-t.meshes[m].vertexBegin;
            if(d<=radius)add(owner,{PairType::VertexFace,v,f,d,0},{v,a[0],a[1],a[2]},x.get(v),q);
        });};
    auto edgePairs=[&](uint32_t e){if(!t.meshes[t.edgeMesh[e]].active)return;auto a=t.edgeA[e],b=t.edgeB[e];Aabb box;box.add(x.get(a));box.add(x.get(b));
        query(e,edges,box,t.movingEdge(e),[&](uint32_t f){if(f<=e||!t.meshes[t.edgeMesh[f]].active||(!t.movingEdge(e)&&!t.movingEdge(f)))return;auto c=t.edgeA[f],d=t.edgeB[f];
            for(auto u:{a,b})for(auto v:{c,d})if(u==v||t.isStitched(u,v))return;
            double band=t.meshes[t.edgeMesh[e]].halfThickness+t.meshes[t.edgeMesh[f]].halfThickness+.0005;
            if(t.edgeContactGap(a,b,c,d,band)!=0)return;auto q=closestEdges(x.get(a),x.get(b),x.get(c),x.get(d));double distance=length(q.a-q.b);
            auto m=t.edgeMesh[e];auto owner=vertexCount+edgeBase[m]+e-t.meshes[m].edgeBegin;
            if(distance<=radius)add(owner,{PairType::EdgeEdge,e,f,distance,0},{a,b,c,d},q.a,q.b);
        });};
    for(const auto& mesh:t.meshes)if(mesh.active){
        if(executor){executor(mesh.vertexBegin,mesh.vertexEnd,vertices);executor(mesh.edgeBegin,mesh.edgeEnd,edgePairs);}
        else {for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)vertices(v);for(uint32_t e=mesh.edgeBegin;e<mesh.edgeEnd;++e)edgePairs(e);}}
    for(const auto& list:planes)for(const auto& pair:list){batch.candidates.push_back(pair.first);batch.datPlanes.push_back(pair.second);}
}
void lagFriction(ContactBatch& batch,const Soa3& x,double k) {
    for(auto& c:batch.contacts){Vec3 diff=-c.offset;for(unsigned i=0;i<4;++i)diff+=x.get(c.vertices[i])*c.weights[i];
        double d=std::max(dot(diff,c.normal),separationEpsilon),tau=c.gap*.5;
        c.laggedNormalLoad=c.supportArea*c.mollifier*(d>=c.gap?0:d>=tau?k*(c.gap-d):k*tau*tau/d);}
}
double contactEnergy(const Contact& c,const Soa3& x,const Soa3& previous,double dt,double k) {
    k*=c.supportArea;
    Vec3 d=-c.offset,relative{};for(unsigned i=0;i<4;++i){d+=x.get(c.vertices[i])*c.weights[i];relative+=(x.get(c.vertices[i])-previous.get(c.vertices[i]))*c.weights[i];}
    double gap=std::max(dot(d,c.normal),separationEpsilon),tau=c.gap*.5,normal=0,load=c.laggedNormalLoad;
    if(gap<c.gap){normal=c.mollifier*k*(gap>=tau?.5*(c.gap-gap)*(c.gap-gap):tau*tau*(.5-std::log(gap/tau)));
        if(load<0)load=c.mollifier*k*(gap>=tau?c.gap-gap:tau*tau/gap);}
    if(load<0)load=0;
    auto tangent=relative-c.normal*dot(relative,c.normal);double eps=std::max(dt*.0001,1e-9);
    return normal+c.friction*load*(std::sqrt(dot(tangent,tangent)+eps*eps)-eps);
}
void contactBlock(const Contact& c, uint32_t v, const Soa3& x, const Soa3& prev, double dt, double k,
                  Vec3& force, Mat3& h) {
    SpeedScope profile(SpeedKernel::ContactBlock);
    k*=c.supportArea;
    Vec3 diff=-c.offset, relative{};
    double weight = 0;
    for (int i = 0; i < 4; ++i) {
        diff += x.get(c.vertices[i]) * c.weights[i];
        relative += (x.get(c.vertices[i]) - prev.get(c.vertices[i])) * c.weights[i];
        if (c.vertices[i] == v)
            weight += c.weights[i];
    }
    // Lagged normal/barycentrics are immutable throughout this batch. Both
    // sides differentiate precisely the same signed point-plane energy.
    double d = std::max(dot(diff, c.normal), separationEpsilon), r = c.gap, tau = r * .5;
    double repulsion=0, curvature=0;
    if(d>=r) {
        // Frozen tangential load survives a trial leaving the normal band.
    } else if (d >= tau) {
        repulsion = k * (r - d);
        curvature = k;
    } else {
        repulsion = k * tau * tau / d;
        curvature = k * tau * tau / (d * d);
    }
    repulsion *= c.mollifier;
    curvature *= c.mollifier;
    force += c.normal * (weight * repulsion);
    h.addOuter(c.normal, c.normal, weight * weight * curvature);
    Vec3 tangent = relative - c.normal * dot(relative, c.normal);
    double eps = std::max(dt * .0001, 1e-9), den = std::sqrt(dot(tangent, tangent) + eps * eps),
           scale = c.friction * (c.laggedNormalLoad>=0?c.laggedNormalLoad:repulsion) / den;
    force += tangent * (-weight * scale);
    // Exact Hessian of the smooth tangential potential for this lagged load.
    for (int i = 0; i < 3; ++i)
        h.a[i][i] += weight * weight * scale;
    h.addOuter(c.normal, c.normal, -weight * weight * scale);
    h.addOuter(tangent,tangent,-weight*weight*scale/(den*den));
}
} // namespace SansarClothFit
