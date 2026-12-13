// SPDX-License-Identifier: Apache-2.0
// P4 fixed-solid physical recovery. Every color consumes owned DAT and element bounds.
#include "VbdScene.h"
#include "FitWorkCheckpoint.h"
#include "IntersectionRecovery.h"
#include <tuple>
#include "BodyContactField.h"
#include "Geometry.h"
#include "WornLayer.h"
#include <chrono>
#include <cstring>
#include <mutex>
namespace SansarClothFit {
namespace {
struct PushOutTimer {
    double& total;
    std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
    ~PushOutTimer(){total+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();}
};
bool pushHit(Vec3 a,Vec3 b,Vec3 p,Vec3 q,Vec3 r,Vec3& point,bool arbitrary=false) {
    const auto raw=cross(q-p,r-p);
    Vec3 n=arbitrary?raw/std::hypot(raw.x,raw.y,raw.z):unit(raw);double da=dot(n,a-p),db=dot(n,b-p);
    if(!((da>1e-9&&db< -1e-9)||(da< -1e-9&&db>1e-9)))return false;
    point=a+(b-a)*(da/(da-db));const auto closest=arbitrary?closestArbitraryTriangle:closestTriangle;
    return length(closest(point,p,q,r).point-point)<1e-8;
}
bool pushCoplanar(const std::array<Vec3,3>& a,const std::array<Vec3,3>& b) {
    Vec3 n=unit(cross(a[1]-a[0],a[2]-a[0]));
    for(auto p:b)if(std::abs(dot(n,p-a[0]))>1e-8)return false;
    for(const auto* f:{&a,&b})for(unsigned i=0;i<3;++i){Vec3 axis=unit(cross(n,(*f)[(i+1)%3]-(*f)[i]));
        double amin=1e100,amax=-1e100,bmin=1e100,bmax=-1e100;
        for(unsigned k=0;k<3;++k){double aa=dot(a[k],axis),bb=dot(b[k],axis);
            amin=std::min(amin,aa);amax=std::max(amax,aa);bmin=std::min(bmin,bb);bmax=std::max(bmax,bb);}
        if(std::min(amax,bmax)-std::max(amin,bmin)<=1e-8)return false;}
    return true;
}
}
struct VbdScene::PushOutStaticCache {
    bool ready = false;
    Topology fixedTopology; // winding references survive the originating scene
    Soa3 fixed;
    Bvh mixed, solid;
    std::vector<std::vector<uint8_t>> wornNodes; // preserve original nearest ties
    std::unique_ptr<BodyWinding> winding, gradientWinding;
    std::vector<uint8_t> roles, undecidable;
    std::vector<Vec3> wornNormal;
};
bool VbdScene::pushOutRecovery() {
    if(pushOutRecoveryAttempt(false))return true;
    const auto first=pushOutMetrics;
    const auto cap=std::min(150u,pushOutSubstepCap);const auto seconds=std::min(120.,pushOutWorkSeconds);
    const auto substeps=pushOutSubstepCap;
    bool freeSheet=true;for(const auto& mesh:topology.meshes)if(!mesh.active&&!mesh.solid)freeSheet=false;
    for(uint32_t v=0;v<pinStrength.size();++v)if(pinStrength[v]>=.999&&pinFrames[v]==PinFrame::WorldLocked)freeSheet=false;
    const bool stalled=first.reason=="12-substep residual stall";
    const bool stretched=first.reason=="relative push-out stretch growth cap or 20x safety ceiling";
    const bool surfaceOnly=capsules.empty()&&freeSheet&&!constructionPending();
    const bool exhausted=surfaceOnly&&first.reason.find("push-out substep cap")==0;
    if((!constructionPending()&&!freeSheet)||(!stalled&&!stretched&&!exhausted)||first.substeps>=(surfaceOnly?substeps:cap)||first.seconds>=seconds)return false;
    // Every retry starts at the authored checkpoint. Registered cores retain
    // the legacy coherent-sheet retry and caps. Curved surface-only garments
    // instead keep their full membrane and share local exact-surface drives.
    Vec3 normalSum{};double normalArea=0;
    for(uint32_t f=0;f<topology.faceA.size();++f)if(topology.meshes[topology.faceMesh[f]].active){auto a=topology.face(f);
        auto n=cross(positions.get(a[1])-positions.get(a[0]),positions.get(a[2])-positions.get(a[0]));normalSum+=n;normalArea+=length(n);}
    const bool surfaceRetry=surfaceOnly&&(length(normalSum)<=.1*normalArea||first.substeps>=cap);
    struct RestoreRetry {
        VbdScene& scene;
        uint32_t substeps;
        double seconds;
        decltype(VbdScene::pushOutObserver) observer;
        explicit RestoreRetry(VbdScene& scene)
            : scene(scene),substeps(scene.pushOutSubstepCap),seconds(scene.pushOutWorkSeconds),
              observer(std::move(scene.pushOutObserver)) {}
        ~RestoreRetry() {
            scene.pushOutSubstepCap=substeps;
            scene.pushOutWorkSeconds=seconds;
            scene.pushOutObserver=std::move(observer);
        }
    };
    auto retry=[&](uint32_t remainingSubsteps,double remainingSeconds,uint32_t previousSubsteps,
                   bool panels,bool surface) {
        RestoreRetry restore{*this};
        pushOutSubstepCap=remainingSubsteps;
        pushOutWorkSeconds=remainingSeconds;
        if(restore.observer)pushOutObserver=[&restore,previousSubsteps](uint32_t step,const Soa3& x){restore.observer(previousSubsteps+step,x);};
        return pushOutRecoveryAttempt(panels,surface);
    };
    bool recovered=retry((surfaceRetry?substeps:cap)-first.substeps,seconds-first.seconds,
                         first.substeps,!surfaceRetry,surfaceRetry);
    pushOutMetrics.attempts=2;pushOutMetrics.firstSubsteps=first.substeps;pushOutMetrics.firstSeconds=first.seconds;pushOutMetrics.firstReason=first.reason;
    for(auto& p:pushOutMetrics.progress)p.step+=first.substeps;
    pushOutMetrics.progress.insert(pushOutMetrics.progress.begin(),first.progress.begin(),first.progress.end());
    pushOutMetrics.substeps+=first.substeps;pushOutMetrics.seconds+=first.seconds;pushOutMetrics.peakStretch=std::max(first.peakStretch,pushOutMetrics.peakStretch);
    if(!recovered&&!surfaceRetry&&capsules.empty()&&freeSheet&&pushOutMetrics.substeps<substeps&&pushOutMetrics.seconds<seconds&&
       (pushOutMetrics.reason=="12-substep residual stall"||pushOutMetrics.reason=="relative push-out stretch growth cap or 20x safety ceiling")) {
        const auto prior=pushOutMetrics;
        recovered=retry(substeps-prior.substeps,seconds-prior.seconds,prior.substeps,false,true);
        pushOutMetrics.attempts=3;pushOutMetrics.firstSubsteps=prior.substeps;pushOutMetrics.firstSeconds=prior.seconds;pushOutMetrics.firstReason=prior.reason;
        for(auto& p:pushOutMetrics.progress)p.step+=prior.substeps;
        pushOutMetrics.progress.insert(pushOutMetrics.progress.begin(),prior.progress.begin(),prior.progress.end());
        pushOutMetrics.substeps+=prior.substeps;pushOutMetrics.seconds+=prior.seconds;
        pushOutMetrics.peakStretch=std::max(prior.peakStretch,pushOutMetrics.peakStretch);
    }
    return recovered;
}
bool VbdScene::pushOutRecoveryAttempt(bool coherentPanels, bool surfaceRelaxation) {
    pushOutMetrics={};pushOutMetrics.attempted=true;pushOutMetrics.attempts=1;
    if(!cooked||!validator){pushOutMetrics.reason="cook and independent validator required";return false;}
    const auto started=recoveryWorkTime();const auto original=snapshot();const auto originalDiagnostic=diagnostic;
    const auto& t=topology;const uint32_t count=uint32_t(positions.size());
    const bool originalOrderPolicy=t.requireWornLayerOrder;
    struct RestoreOrderPolicy {
        Topology& topology;
        bool original;
        ~RestoreOrderPolicy() {topology.requireWornLayerOrder=original;}
    } orderPolicy{topology,originalOrderPolicy};
    auto elapsed=[&](){return std::chrono::duration<double>(recoveryWorkTime()-started).count();};
    Soa3 bestCandidate, completedCandidate;
    uint32_t candidateResidual=invalidId;
    double candidateDepth=1e100;
    auto refuse=[&](const std::string& why){
        if(pushOutCandidate) {
            if(bestCandidate.size())pushOutCandidate(bestCandidate);
            if(completedCandidate.size())pushOutCandidate(completedCandidate);
        }
        restore(original);diagnostic=originalDiagnostic;topology.requireWornLayerOrder=originalOrderPolicy;
        if(pushOutPreview)pushOutPreview(0,positions);
        pushOutMetrics.reason=why;pushOutMetrics.seconds=elapsed();return false;};
    auto active=[&](uint32_t v){return t.meshes[t.vertexMesh[v]].active!=0;};
    auto solidFace=[&](uint32_t f){auto m=t.meshes[t.faceMesh[f]];return !m.active&&m.solid;};
    auto wornFace=[&](uint32_t f){auto m=t.meshes[t.faceMesh[f]];return !m.active&&!m.solid;};
    auto parallel=[&](uint32_t n,const auto& f){if(parallelFor)parallelFor(0,n,f);else for(uint32_t i=0;i<n;++i)f(i);};
    auto phaseStarted=std::chrono::steady_clock::now();
    auto phase=[&](double& total){
        auto now=std::chrono::steady_clock::now();
        total+=std::chrono::duration<double,std::milli>(now-phaseStarted).count();
        fitCheckpoint();
        phaseStarted=std::chrono::steady_clock::now();
    };
    auto sampleStretch=[&](bool seed=false){double maximum=1;
        for(uint32_t f=0;f<material.size();++f)if(t.meshes[t.faceMesh[f]].active){auto a=t.face(f);Vec3 u{},v{};
            for(unsigned k=0;k<3;++k){u+=positions.get(a[k])*material[f].g0[k];v+=positions.get(a[k])*material[f].g1[k];}
            double aa=dot(u,u),b=dot(u,v),c=dot(v,v);
            double stretch=std::sqrt(std::max(0.,.5*(aa+c+std::sqrt((aa-c)*(aa-c)+4*b*b))));
            if(!std::isfinite(stretch))stretch=std::numeric_limits<double>::infinity();
            if(seed&&stretch>4)++pushOutMetrics.seedFacesAbove4;
            if(seed&&stretch>maximum){pushOutMetrics.seedStretchFace=f;pushOutMetrics.seedStretchPoint=(positions.get(a[0])+positions.get(a[1])+positions.get(a[2]))/3.;}
            maximum=std::max(maximum,stretch);}
        pushOutMetrics.peakStretch=std::max(pushOutMetrics.peakStretch,maximum);return maximum;};
    try {
        if(!std::isfinite(pushOutWorkSeconds)||pushOutWorkSeconds<=0)return refuse("invalid push-out work cap");
        bool hasSolid=false,hasCloth=false;for(auto m:t.meshes){hasSolid|=!m.active&&m.solid;hasCloth|=m.active!=0;if(m.active&&m.solid)return refuse("active solid deferred");}
        if(!hasSolid||!hasCloth)return refuse("selected cloth and fixed solid body required");
        // Use the requested exact collider, even when the current scene holds a recovery core.
        if(original.trajectory.target.size()==count)for(uint32_t v=0;v<count;++v)if(!active(v))positions.set(v,original.trajectory.target.get(v));
        const auto fixed=positions;std::string reason;
        if(!surfaceWorkspace)surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
        auto exclusion=[&](){if(!surfaceWorkspace)surfaceWorkspace=std::make_unique<SurfaceWorkspace>();return validatePushOutExclusion(t,positions,reason,parallelFor,surfaceWorkspace.get());};
        if(!validateSeed(t,positions,reason,2,parallelFor,surfaceWorkspace.get()))return refuse("invalid exact collider: "+reason);
        if(!validateSeed(t,positions,reason,1,parallelFor,surfaceWorkspace.get()))return refuse("original self surface invalid: "+reason);
        if(!seams.stitches.empty()&&seams.progress!=1&&!constructionPending())return refuse("unfinished seams");
        std::vector<uint32_t> wornMeshes;for(uint32_t m=0;m<t.meshes.size();++m)if(!t.meshes[m].active&&!t.meshes[m].solid)wornMeshes.push_back(m);
        bool worn=!wornMeshes.empty();
        if(worn)topology.requireWornLayerOrder=false;
        // Ordinary dynamics may already stretch the seed. Bound private growth,
        // while retaining an independent high ceiling for actual blow-ups.
        pushOutMetrics.seedStretch=sampleStretch(true);
        pushOutMetrics.stretchLimit=PushOutMetrics::growthLimit(pushOutMetrics.seedStretch);
        const double endpointStretchLimit=pushOutMetrics.stretchLimit;
        // Temporary admission growth only. The 20x safety ceiling, exact-body,
        // self, element, pin, seam and production final gates are unchanged.
        if(surfaceRelaxation)pushOutMetrics.stretchLimit=std::min(20.,endpointStretchLimit*2.);
        if(pushOutMetrics.seedStretch>20&&!exclusion())
            return refuse("absolute 20x push-out safety ceiling at seed");
        phaseStarted=std::chrono::steady_clock::now();
        std::vector<uint8_t> roles;for(auto m:t.meshes)roles.push_back((m.active?1:0)|(m.solid?2:0)|(m.wornLayerSide<0?4:0));
        auto matches=[&](const std::shared_ptr<PushOutStaticCache>& cached){
            if(!cached||!cached->ready||cached->roles!=roles||cached->fixed.size()!=count)return false;
            const auto& oldTopology=cached->fixedTopology;
            if(oldTopology.vertexMesh!=t.vertexMesh||oldTopology.faceMesh!=t.faceMesh||oldTopology.faceA!=t.faceA||oldTopology.faceB!=t.faceB||oldTopology.faceC!=t.faceC)return false;
            for(uint32_t m=0;m<t.meshes.size();++m) {
                const auto* current=t.arbitraryCollider(m);
                const auto* prior=oldTopology.arbitraryCollider(m);
                if(current!=prior && (!current||!prior||!current->sameSource(*prior)))return false;
            }
            const auto& old=cached->fixed;
            for(const auto& mesh:t.meshes)if(!mesh.active){auto begin=mesh.vertexBegin;auto bytes=size_t(mesh.vertexEnd-begin)*sizeof(double);
                if(std::memcmp(old.x.data()+begin,fixed.x.data()+begin,bytes)||std::memcmp(old.y.data()+begin,fixed.y.data()+begin,bytes)||std::memcmp(old.z.data()+begin,fixed.z.data()+begin,bytes))return false;}
            return true;
        };
        // Two immutable collider versions bound process retention. Own all
        // referenced data; reopening must not retain a destroyed scene pointer.
        static std::mutex colliderCacheMutex;
        static std::vector<std::shared_ptr<PushOutStaticCache>> colliderCaches;
        bool same=matches(pushOutStaticCache);
        if(worn&&!same){std::lock_guard<std::mutex> lock(colliderCacheMutex);
            for(const auto& candidate:colliderCaches)if(matches(candidate)){pushOutStaticCache=candidate;same=true;break;}}
        if(!same){
            auto cache=std::make_shared<PushOutStaticCache>();cache->fixedTopology=t;cache->fixed=fixed;cache->roles=roles;
            cache->mixed.build(t,cache->fixed,false);
            if(worn){cache->solid.build(t,cache->fixed,false,2);
                cache->wornNodes.resize(t.meshes.size());
                for(auto m:wornMeshes)cache->wornNodes[m]=cache->mixed.meshMask(t,m);
                cache->gradientWinding=std::make_unique<BodyWinding>(cache->fixedTopology,cache->fixed,cache->mixed);}
            cache->winding=std::make_unique<BodyWinding>(cache->fixedTopology,cache->fixed,worn?cache->solid:cache->mixed);
            pushOutStaticCache=std::move(cache);++pushOutMetrics.staticBuilds;
        }else ++pushOutMetrics.staticReuses;
        auto& cache=*pushOutStaticCache;
        // Keep original nearest-feature traversal/ties and gradient arithmetic.
        // The filtered solid tree only answers certified inside/outside queries.
        const auto& bodyTree=cache.mixed;const auto& solidTree=cache.mixed;const auto& wornTree=cache.mixed;
        const auto& winding=*cache.winding;
        const auto* bodyField=winding.contactField();
        std::vector<uint32_t> legacySolids;
        if(bodyField)for(uint32_t m=0;m<t.meshes.size();++m)
            if(t.meshes[m].solid&&!t.arbitraryCollider(m))legacySolids.push_back(m);
        const auto& gradientWinding=worn?*cache.gradientWinding:winding;
        auto pointBuried=[&](Vec3 p) {
            if(bodyField) {
                if(bodyField->query(p).sign==BodyContactSign::Inside)return true;
                for(auto m:legacySolids)if(winding.inside(p,m))return true;
                return false;
            }
            return winding.insideAny(p);
        };
        std::vector<uint8_t> rebaseBuyerPin(count,0);
        for(uint32_t v=0;v<count;++v)
            if(active(v)&&pinBuyerHard[v]&&pinFrames[v]==PinFrame::Garment&&pinStrength[v]>=.999&&
               (pointBuried(original.positions.get(v))||pointBuried(original.pinTargets.get(v))))
                rebaseBuyerPin[v]=1;
        phase(pushOutMetrics.treeMs);
        std::vector<Vec3> wornNormal=cache.wornNormal;std::vector<uint8_t> undecidable=cache.undecidable;
        if(!same){wornNormal.resize(t.faceA.size());undecidable.resize(t.faceA.size());}
        std::vector<int> fallbackSide(t.faceA.size());std::vector<uint32_t> fallbackCloth(t.faceA.size(),invalidId);
        if(worn&&!same)parallel(uint32_t(t.faceA.size()),[&](uint32_t f){if(!wornFace(f))return;
            undecidable[f]=!wornOutwardNormal(t,fixed,solidTree,gradientWinding,f,wornNormal[f],&winding);
        });
        if(!same){cache.wornNormal=wornNormal;cache.undecidable=undecidable;cache.ready=true;}
        // Cache body-derived outward normals; apply this look's requested side
        // per attempt. OVER items require the mirror, toward their body side.
        for(uint32_t f=0;f<wornNormal.size();++f)if(wornFace(f)&&!undecidable[f])
            wornNormal[f]=wornNormal[f]*t.meshes[t.faceMesh[f]].wornLayerSide;
        if(worn&&!same){std::lock_guard<std::mutex> lock(colliderCacheMutex);
            colliderCaches.insert(colliderCaches.begin(),pushOutStaticCache);if(colliderCaches.size()>2)colliderCaches.pop_back();}
        phase(pushOutMetrics.orientationMs);
        std::vector<std::vector<uint32_t>> nearestWorn(t.meshes.size());
        for(auto m:wornMeshes)nearestWorn[m].assign(count,invalidId);
        auto nearestLayer=[&](uint32_t v,uint32_t m,Vec3 p,double& best,uint32_t& nearest,Vec3& foot){
            auto previous=nearestWorn[m][v];
            if(previous!=invalidId){auto a=t.face(previous);auto q=closestTriangle(p,fixed.get(a[0]),fixed.get(a[1]),fixed.get(a[2])).point;
                best=length(q-p)+1e-12;} // exact upper bound only; original traversal still chooses all feature ties
            wornTree.nearest(p,best,[&](uint32_t f){auto a=t.face(f);
                auto q=closestTriangle(p,fixed.get(a[0]),fixed.get(a[1]),fixed.get(a[2])).point;double d=length(q-p);
                if(d<best){best=d;nearest=f;foot=q;}},4,&cache.wornNodes[m]);
            nearestWorn[m][v]=nearest;
        };
        auto underLayerCount=[&](const std::vector<uint8_t>&){auto start=std::chrono::steady_clock::now();uint32_t result=0;
            if(!worn)return result;
            std::vector<uint8_t> under(count);
            parallel(count,[&](uint32_t v){if(active(v)&&!winding.insideAny(positions.get(v))){
                auto p=positions.get(v);for(auto lower:wornMeshes){double best=1e100;uint32_t nearest=invalidId;Vec3 foot{};
                nearestLayer(v,lower,p,best,nearest,foot);
                if(nearest!=invalidId&&!undecidable[nearest]){auto n=wornNormal[nearest];double side=dot(p-foot,n);
                    if(side< -1e-7&&length((p-foot)-n*side)<1e-6){under[v]=1;break;}}
                }
            }});for(auto value:under)result+=value;
            pushOutMetrics.underLayerMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return result;};
        bool countedInitialUnderLayer=false;
        auto initialUnderLayer=[&](){if(!countedInitialUnderLayer){pushOutMetrics.clothUnderLayerStart=underLayerCount(std::vector<uint8_t>(count));countedInitialUnderLayer=true;}};
        auto handoff=[&](bool exclusionCertified=false){
            PushOutTimer timer{pushOutMetrics.handoffMs};
            topology.requireWornLayerOrder=originalOrderPolicy;
            if(recoveryEndpointPreview && pushOutMetrics.substeps)
                recoveryEndpointPreview(pushOutMetrics.substeps,positions,false);
            if(worn){
                // Reuse body-derived static orientation, never witness fallback
                // votes or private admission masks. The cache key certifies the
                // exact frozen geometry/topology and this look's layer sides.
                surfaceWorkspace->update(t,positions);surfaceWorkspace->wornNormals=cache.wornNormal;
                surfaceWorkspace->wornDecidable.assign(t.faceA.size(),0);surfaceWorkspace->wornNodes.resize(t.meshes.size());
                for(auto m:wornMeshes){surfaceWorkspace->wornNodes[m]=surfaceWorkspace->tree.meshMask(t,m);
                    for(uint32_t f=t.meshes[m].faceBegin;f<t.meshes[m].faceEnd;++f){surfaceWorkspace->wornDecidable[f]=!cache.undecidable[f];
                        surfaceWorkspace->wornNormals[f]=surfaceWorkspace->wornNormals[f]*t.meshes[m].wornLayerSide;}}
                surfaceWorkspace->layerDirty=false;
            }
            {PushOutTimer timer{pushOutMetrics.handoffOwnedMs};
                if((worn||!exclusionCertified)&&!exclusion())return false;}
            pushOutMetrics.clothUnderLayerEnd=underLayerCount(std::vector<uint8_t>(count));
            pushOutMetrics.wornWitnessesEnd=0;
            const bool budgeted=fitRecoveryDeadline().check!=nullptr;
            SurfaceCheck check;{PushOutTimer timer{pushOutMetrics.handoffOracleMs};
                check=validator(t,positions,positions,budgeted?CheckPhase::StrictFinal:CheckPhase::Final);}
            ++metrics.checks;observations.push_back(check);
            if(budgeted&&!check.certifiesStrictEndpoint()){
                reason="incomplete or refused independent exact endpoint certificate: "+check.reason;return false;}
            if(!check.acceptable()){reason="independent exact endpoint refused: "+check.reason;return false;}
            auto candidate=original;candidate.positions=positions;candidate.trajectory={};candidate.requireWornLayerOrder=topology.requireWornLayerOrder;
            for(uint32_t v=0;v<count;++v) {
                candidate.velocity.set(v,{});
                if(rebaseBuyerPin[v])candidate.pinTargets.set(v,positions.get(v));
            }
            // Candidate changes velocity/intent, never the just-certified geometry.
            // Retain immutable surface trees, winding and layer orientation.
            auto retainedSurface=std::move(surfaceWorkspace);
            restore(candidate);surfaceWorkspace=std::move(retainedSurface);trajectory.capture(t,positions,staticNonSolidColliders);
            pushOutMetrics.pinsRestored=pinStrength==original.pinStrength&&pinFrames==original.pinFrames&&
                pinTargets.x==original.pinTargets.x&&pinTargets.y==original.pinTargets.y&&pinTargets.z==original.pinTargets.z;
            auto resetCheckpoint=prePass;const bool resetCaptured=captured;
            {PushOutTimer timer{pushOutMetrics.handoffResumeMs};
                if(!resumeAtTarget()){reason=diagnostic.message;return false;}}
            prePass=std::move(resetCheckpoint);captured=resetCaptured;
            recoveryBackup={};candidateCache.valid=false;
            fitCheckRecoveryDeadline();
            finalCheck=std::move(check);
            pushOutMetrics.admitted=true;pushOutMetrics.reason="physical push-out exact-target handoff";pushOutMetrics.seconds=elapsed();return true;
        };
        sampleStretch();
        initialUnderLayer();
        bool needsSkinOffset=false;for(auto m:t.meshes)if(m.active&&m.bodySkinOffset>0)needsSkinOffset=true;
        if(!needsSkinOffset&&!pushOutMetrics.clothUnderLayerStart&&exclusion()){pushOutMetrics.clean=true;
            if(handoff(true))return true;return refuse("clean handoff refused: "+reason);}
        phaseStarted=std::chrono::steady_clock::now();
        Bvh faceTree,edgeTree;faceTree.build(t,positions,false);edgeTree.build(t,positions,true);PreparedDat bounds;ContactBatch batch;
        phase(pushOutMetrics.treeMs);
        std::vector<Vec3> field(count),previousField(count),goals(count),directions(count),classifiedAt(count),pinTarget(count),facePush(material.size());
        std::vector<Vec3> authoredNormal(count);
        std::vector<Vec3> selectedExit(count);std::vector<uint8_t> hasSelectedExit(count);
        std::vector<Vec3> smoothDrive(count),nextDrive(count);
        if(surfaceRelaxation){
            for(uint32_t f=0;f<t.faceA.size();++f)if(t.meshes[t.faceMesh[f]].active){auto a=t.face(f);
                auto n=cross(original.positions.get(a[1])-original.positions.get(a[0]),original.positions.get(a[2])-original.positions.get(a[0]));
                for(auto v:a)authoredNormal[v]+=n;}
            double orientation=0;
            for(uint32_t v=0;v<count;++v)if(active(v)){authoredNormal[v]=unit(authoredNormal[v]);double best=1e100;Vec3 normal{};
                if(bodyField)normal=bodyField->query(original.positions.get(v)).normal;
                else solidTree.nearest(original.positions.get(v),best,[&](uint32_t f){if(!solidFace(f))return;auto a=t.face(f);
                    double d=length(closestTriangle(original.positions.get(v),fixed.get(a[0]),fixed.get(a[1]),fixed.get(a[2])).point-original.positions.get(v));
                    if(d<best){best=d;normal=unit(cross(fixed.get(a[1])-fixed.get(a[0]),fixed.get(a[2])-fixed.get(a[0])));}},2);
                orientation+=dot(authoredNormal[v],normal);}
            if(orientation<0)for(auto& n:authoredNormal)n=-n;
        }
        std::vector<double> depth(count),classifiedDepth(count),faceExitDepth(material.size());
        std::vector<uint8_t> inside(count),tie(count),unsafe(count),pushed(count),targetInside(count),crossFace(material.size()),admittedMask(count),lastAdmittedMask,classifications(count);
        std::vector<uint8_t> skinNear(count);
        std::vector<uint8_t> crossingEdges(t.edgeA.size());std::vector<std::array<uint8_t,3>> crossingLocalEdges(material.size());
        std::vector<uint8_t> wornCrossFace(material.size()),wornUnsafe(count),lastWornMask,wornMask(count);
        std::vector<uint32_t> wornWitnesses(material.size());
        struct WornStencil { Triangle ids; std::array<double,3> beta; Vec3 normal; double target, stiffness=0; };
        struct WornPlane { Vec3 normal; double target; };
        std::vector<std::array<std::vector<WornPlane>,3>> coarseFacePlanes(material.size());
        std::vector<std::vector<WornPlane>> coarsePlanes(count);
        std::vector<std::vector<WornStencil>> wornFaceStencils(material.size());
        std::vector<std::vector<WornStencil>> solidFaceStencils(material.size());
        std::vector<WornStencil> solidStencils;
        std::vector<std::vector<std::pair<uint32_t,double>>> solidParticipation(count);
        std::vector<std::vector<uint32_t>> wornFaceColliders(material.size());
        std::vector<WornStencil> wornStencils;
        std::vector<std::vector<std::pair<uint32_t,double>>> wornParticipation(count);
        std::vector<uint8_t> wornTouched(count);
        std::vector<uint8_t> witnessedWornFace(t.faceA.size());
        std::vector<Vec3> wornGoals(count),wornDirections(count);
        std::vector<Vec3> underGoals(count),underDirections(count);
        std::vector<double> underDepth(count);
        std::vector<uint8_t> underLayer(count);
        std::vector<uint8_t> underDriven(count);
        std::vector<double> wornExitDepth(material.size());
        std::vector<double> proposal(count),datFraction(count),elementFraction(count);
        // A nearly planar connected sheet has a coherent local exit normal. Keep
        // its orientation fixed during private exit so armpit nearest-feature
        // changes cannot fold neighboring vertices toward opposite body sides.
        std::vector<uint32_t> panel(count);std::vector<Vec3> panelNormal(count),panelExit(count);
        std::vector<double> panelArea(count);
        if(constructionPending()||coherentPanels) {
            for(uint32_t v=0;v<count;++v)panel[v]=v;
            auto root=[&](uint32_t v){while(panel[v]!=v){panel[v]=panel[panel[v]];v=panel[v];}return v;};
            for(uint32_t e=0;e<t.edgeA.size();++e)if(active(t.edgeA[e])){auto a=root(t.edgeA[e]),b=root(t.edgeB[e]);panel[std::max(a,b)]=std::min(a,b);}
            for(uint32_t v=0;v<count;++v)panel[v]=root(v);
            for(uint32_t f=0;f<t.faceA.size();++f)if(t.meshes[t.faceMesh[f]].active){auto a=t.face(f);
                auto n=cross(positions.get(a[1])-positions.get(a[0]),positions.get(a[2])-positions.get(a[0]));panelNormal[panel[a[0]]]+=n;panelArea[panel[a[0]]]+=length(n);}
        }
        for(uint32_t v=0;v<count;++v)if(active(v)){pinTarget[v]=original.pinTargets.get(v);
            for(const auto& attachment:attachments)if(attachment.vertex==v){
                pinTarget[v]=bodyAttachmentTarget(attachment,t,fixed);break;}
            targetInside[v]=pinStrength[v]>0&&pointBuried(pinTarget[v]);
            if(pinStrength[v]>=.999&&pinFrames[v]==PinFrame::WorldLocked&&(targetInside[v]||pointBuried(positions.get(v))))++pushOutMetrics.infeasiblePins;}
        if(pushOutMetrics.infeasiblePins){initialUnderLayer();return refuse("infeasible WorldLocked intent inside fixed solid");}
        constexpr double dt=1./120;
        const double stepBound=.004;
        const double pushStiffness=surfaceRelaxation?1000000.:100000.;
        auto pinnedFixed=[&](uint32_t v){
            return pinStrength[v]>=.999&&(pinFrames[v]==PinFrame::WorldLocked||(pinBuyerHard[v]&&pinFrames[v]==PinFrame::Garment&&!rebaseBuyerPin[v]&&!inside[v]&&!targetInside[v]));
        };
        uint32_t epochAge=4,bestResidual=invalidId,lastProgress=0;double bestExitDepth=1e100,previousExitDepth=1e100;bool fineWorn=false,coherentTail=coherentPanels;
        uint32_t bestOrder=invalidId,lastOrderProgress=0;
        double margin=0;for(auto a:t.meshes)if(a.active)for(auto b:t.meshes)if(!b.active&&b.solid)margin=std::max(margin,a.halfThickness+b.halfThickness+a.bodySkinOffset+.0015);
        pushOutMetrics.preSubstepMs=elapsed()*1000;
        for(uint32_t step=0;step<std::min(surfaceRelaxation?900u:worn?450u:150u,pushOutSubstepCap);++step){
            if(elapsed()>std::min(120.,pushOutWorkSeconds)) {
                if(!step)initialUnderLayer();
                pushOutMetrics.clothUnderLayerEnd=underLayerCount(wornUnsafe);
                return refuse("push-out work cap");
            }
            phaseStarted=std::chrono::steady_clock::now();
            // An undecidable worn face gets one stable witness-side orientation.
            // Adjacent cloth witnesses must not fight or flip it on later steps.
            if(worn){faceTree.refit(t,positions,true,parallelFor);
                parallel(uint32_t(t.faceA.size()),[&](uint32_t g){if(!wornFace(g)||!undecidable[g]||fallbackSide[g])return;
                    auto b=t.face(g);Aabb box;for(auto v:b)box.add(fixed.get(v));uint32_t chosen=invalidId;int side=1;
                    faceTree.query(box.expanded(1e-8),[&](uint32_t f){if(!t.meshes[t.faceMesh[f]].active||f>=chosen)return;auto a=t.face(f);bool crossing=false;Vec3 witness{};
                        for(unsigned k=0;k<3;++k){Vec3 q;
                            if(pushHit(positions.get(a[k]),positions.get(a[(k+1)%3]),fixed.get(b[0]),fixed.get(b[1]),fixed.get(b[2]),q)){crossing=true;witness=q;}
                            if(pushHit(fixed.get(b[k]),fixed.get(b[(k+1)%3]),positions.get(a[0]),positions.get(a[1]),positions.get(a[2]),q)){crossing=true;witness=q;}}
                        if(pushCoplanar({positions.get(a[0]),positions.get(a[1]),positions.get(a[2])},{fixed.get(b[0]),fixed.get(b[1]),fixed.get(b[2])})){crossing=true;witness=positions.get(a[0]);}
                        if(!crossing)return;int votes=0;double sum=0;for(auto v:a){double d=dot(positions.get(v)-witness,wornNormal[g]);votes+=d>1e-9?1:d< -1e-9?-1:0;sum+=d;}
                        if(bodyField && (!votes && std::abs(sum)<=1e-9))return;
                        chosen=f;side=votes?votes>0?1:-1:sum>=0?1:-1;
                    },true);
                    if(chosen!=invalidId){fallbackSide[g]=side;fallbackCloth[g]=chosen;wornNormal[g]=wornNormal[g]*side;}
                });
                for(uint32_t g=0;g<fallbackCloth.size();++g)if(fallbackCloth[g]!=invalidId){
                    pushOutMetrics.wornSideFallbacks.push_back({step,fallbackCloth[g],g,fallbackSide[g]});fallbackCloth[g]=invalidId;}
            }
            phase(pushOutMetrics.witnessMs);
            if(surfaceRelaxation)faceTree.refit(t,positions,true,parallelFor);
            parallel(count,[&](uint32_t v){if(!active(v))return;Vec3 p=positions.get(v);tie[v]=0;
                classifications[v]=0;
                double lower=classifiedDepth[v]-length(p-classifiedAt[v]);
                if(step&&!inside[v]&&!unsafe[v]&&lower>.012){depth[v]=lower;return;}
                classifications[v]=1;
                double best=1e100;Vec3 foot{},normal{};uint32_t nearest=invalidId;
                bool arbitraryInside=false,legacyInside=false;
                if(bodyField) {
                    const auto sample=bodyField->query(p);
                    arbitraryInside=sample.sign==BodyContactSign::Inside;
                    for(auto m:legacySolids)if(winding.inside(p,m))legacyInside=true;
                    inside[v]=arbitraryInside||legacyInside;
                    if(!legacyInside||arbitraryInside) {
                        best=sample.unsignedDistance;foot=sample.point;normal=sample.normal;nearest=sample.face;
                    }
                } else inside[v]=winding.insideAny(p);
                if(!bodyField||(!arbitraryInside&&!legacySolids.empty()))solidTree.nearest(p,best,[&](uint32_t f){
                    if(!solidFace(f)||t.arbitraryCollider(t.faceMesh[f]))return;auto a=t.face(f);
                    auto q=closestTriangle(p,fixed.get(a[0]),fixed.get(a[1]),fixed.get(a[2])).point;double d=length(q-p);
                    if(d<best){best=d;foot=q;nearest=f;normal=unit(cross(fixed.get(a[1])-fixed.get(a[0]),fixed.get(a[2])-fixed.get(a[0])));}},2);
                depth[v]=best;classifiedAt[v]=p;classifiedDepth[v]=best;field[v]=inside[v]?unit(foot-p):normal;
                auto clearExit=[&](Vec3 q){Aabb box;box.add(p);box.add(q);bool clear=true;
                    faceTree.query(box.expanded(.0005),[&](uint32_t f){if(!clear||!t.meshes[t.faceMesh[f]].active)return;auto a=t.face(f);
                        if(a[0]==v||a[1]==v||a[2]==v)return;Vec3 witness;
                        if(pushHit(p,q,positions.get(a[0]),positions.get(a[1]),positions.get(a[2]),witness)){clear=false;return;}
                        for(unsigned k=0;k<3;++k){auto closest=closestEdges(p,q,positions.get(a[k]),positions.get(a[(k+1)%3]));
                            if(closest.s>1e-5&&length(closest.a-closest.b)<.0005){clear=false;return;}}},true);
                    return clear;};
                const bool refreshExit=surfaceRelaxation&&inside[v]&&(!hasSelectedExit[v]||step%8==0||!clearExit(selectedExit[v]));
                if(refreshExit){
                    double orientedBest=1e100;Vec3 orientedFoot{};
                    solidTree.nearest(p,orientedBest,[&](uint32_t f){if(!solidFace(f))return;auto a=t.face(f);
                        Vec3 n,q;
                        if(t.arbitraryCollider(t.faceMesh[f])) {
                            auto sample=bodyField->sampleFace(f,p);
                            if(sample.kind!=BodyContactKind::Volume)return;
                            n=sample.normal;q=sample.point;
                            if(dot(n,authoredNormal[v])<-.25)return;
                        } else {
                            n=unit(cross(fixed.get(a[1])-fixed.get(a[0]),fixed.get(a[2])-fixed.get(a[0])));
                            if(dot(n,authoredNormal[v])<-.25)return;
                            q=closestTriangle(p,fixed.get(a[0]),fixed.get(a[1]),fixed.get(a[2])).point;
                        }
                        auto goal=q+n*margin;double d=length(goal-p),cost=d;
                        if(bounds.reference.size()==count&&bounds.offsets.size()>v+1){auto direction=unit(goal-p);
                            auto move=bounds.project(v,p,direction*stepBound);
                            cost/=std::max(.05,dot(move,direction)/stepBound);}
                        if(cost<orientedBest&&dot(q-p,n)>0&&clearExit(goal)&&!winding.insideAny(goal)){orientedBest=cost;orientedFoot=goal;}},2);
                    foot=orientedBest<1e99?orientedFoot:foot+normal*margin;
                }
                if(surfaceRelaxation&&inside[v]){if(refreshExit){selectedExit[v]=foot;hasSelectedExit[v]=1;}
                    depth[v]=length(selectedExit[v]-p);field[v]=unit(selectedExit[v]-p);}
                skinNear[v]=!inside[v]&&!pinnedFixed(v)&&t.meshes[t.vertexMesh[v]].bodySkinOffset>0&&best<t.meshes[t.vertexMesh[v]].bodySkinOffset+.00002;
                if(skinNear[v]&&best>1e-12)field[v]=unit(p-foot);
                if(!bodyField&&!surfaceRelaxation&&nearest!=invalidId&&inside[v]){double radius=best+.00025;solidTree.nearest(p,radius,[&](uint32_t f){if(!solidFace(f))return;auto a=t.face(f);
                    auto q=closestTriangle(p,fixed.get(a[0]),fixed.get(a[1]),fixed.get(a[2])).point;
                    if(length(q-p)<=best+.00025&&dot(unit(q-p),field[v])<.5)tie[v]=1;},2);}
                if(length(field[v])<.5)field[v]=length(previousField[v])>.5?previousField[v]:normal;
            });
            uint32_t insideCount=0,skinCount=0;auto unsmoothed=field;
            parallel(count,[&](uint32_t v){if(active(v)){
                if(tie[v]){Vec3 gradient{};double h=.002;
                    for(unsigned axis=0;axis<3;++axis){auto a=positions.get(v),b=a;a[axis]+=h;b[axis]-=h;
                        for(uint32_t m=0;m<t.meshes.size();++m)if(!t.meshes[m].active&&t.meshes[m].solid)gradient[axis]-=(gradientWinding.number(a,m)-gradientWinding.number(b,m))/(2*h);}
                    if(length(gradient)>1e-4)field[v]=unit(gradient);
                    else {Vec3 sum=previousField[v];for(uint32_t k=t.neighbors.offsets[v];k<t.neighbors.offsets[v+1];++k){auto n=t.neighbors.ids[k];if(active(n)&&inside[n]&&!tie[n])sum+=unsmoothed[n];}
                        if(length(sum)>.1)field[v]=unit(sum);}}
                previousField[v]=field[v];}});
            for(uint32_t v=0;v<count;++v)if(active(v)){insideCount+=inside[v];skinCount+=skinNear[v];pushOutMetrics.classifications+=classifications[v];}
            if(constructionPending()||coherentPanels) {
                if(!step){std::vector<double> orientation(count);
                    for(uint32_t v=0;v<count;++v)if(active(v))orientation[panel[v]]+=dot(panelNormal[panel[v]],field[v]);
                    for(uint32_t v=0;v<count;++v)if(active(v)&&length(panelNormal[panel[v]])>.1*panelArea[panel[v]])
                        panelExit[v]=unit(panelNormal[panel[v]])*(orientation[panel[v]]>=0?1:-1);
                }
                if(coherentTail)for(uint32_t v=0;v<count;++v)if(active(v)&&inside[v]&&length(panelExit[v])>.5)field[v]=panelExit[v];
            }
            phase(pushOutMetrics.classifyMs);
            parallel(uint32_t(material.size()),[&](uint32_t f){if(!t.meshes[t.faceMesh[f]].active)return;
                crossFace[f]=0;crossingLocalEdges[f]={};facePush[f]={};faceExitDepth[f]=0;solidFaceStencils[f].clear();
                wornCrossFace[f]=0;wornWitnesses[f]=0;wornFaceStencils[f].clear();wornFaceColliders[f].clear();for(auto& planes:coarseFacePlanes[f])planes.clear();wornExitDepth[f]=0;auto a=t.face(f);Aabb box;
                for(auto v:a)box.add(positions.get(v));double bestAlignment=-1;Vec3 chosen{};
                Vec3 clothNormal=unit(cross(positions.get(a[1])-positions.get(a[0]),positions.get(a[2])-positions.get(a[0])));
                bodyTree.query(box.expanded(1e-8),[&](uint32_t g){if(!solidFace(g)&&!wornFace(g))return;bool isWorn=wornFace(g);auto b=t.face(g);bool crossing=false;Vec3 witness{};std::vector<Vec3> witnessPoints;
                    for(unsigned k=0;k<3;++k){Vec3 q;
                        if(pushHit(positions.get(a[k]),positions.get(a[(k+1)%3]),fixed.get(b[0]),fixed.get(b[1]),fixed.get(b[2]),q,t.arbitraryCollider(t.faceMesh[g])!=nullptr)){crossing=true;if(!isWorn)crossingLocalEdges[f][k]=1;else witnessPoints.push_back(q);witness=q;}
                        if(pushHit(fixed.get(b[k]),fixed.get(b[(k+1)%3]),positions.get(a[0]),positions.get(a[1]),positions.get(a[2]),q)){crossing=true;if(isWorn)witnessPoints.push_back(q);witness=q;}}
                    if(pushCoplanar({positions.get(a[0]),positions.get(a[1]),positions.get(a[2])},{fixed.get(b[0]),fixed.get(b[1]),fixed.get(b[2])})){
                        crossing=true;if(!isWorn)crossingLocalEdges[f]={1,1,1};witness=(positions.get(a[0])+positions.get(a[1])+positions.get(a[2]))/3.;if(isWorn)witnessPoints.push_back(witness);}
                    if(!crossing)return;
                    if(isWorn){
                        if(bodyField && undecidable[g] && !fallbackSide[g])return;
                        wornCrossFace[f]=1;++wornWitnesses[f];wornFaceColliders[f].push_back(g);Vec3 n=wornNormal[g];
                        double band=t.meshes[t.faceMesh[f]].halfThickness+t.meshes[t.faceMesh[g]].halfThickness+.0015;
                        double low=1e100;for(auto v:a)low=std::min(low,dot(positions.get(v)-witness,n));wornExitDepth[f]+=std::max(0.,band-low);
                        for(unsigned k=0;k<3;++k){double deficit=band-dot(positions.get(a[k])-witness,n);if(deficit>0)
                            coarseFacePlanes[f][k].push_back({n,dot(n,positions.get(a[k]))+std::min(stepBound,deficit)});}
                        if(!inside[a[0]]&&!inside[a[1]]&&!inside[a[2]])for(auto q:witnessPoints){auto closest=closestTriangle(q,positions.get(a[0]),positions.get(a[1]),positions.get(a[2]));
                            wornFaceStencils[f].push_back({a,closest.bary,n,dot(n,q)+std::min(.001,band)});}
                        return;}
                    crossFace[f]=1;
                    Vec3 n;
                    if(t.arbitraryCollider(t.faceMesh[g])) {
                        Vec3 side=(positions.get(a[0])+positions.get(a[1])+positions.get(a[2]))/3.-witness;
                        if(length(side)<1e-10)side=clothNormal;
                        n=bodyField->sampleFace(g,witness,side).normal;
                    } else n=unit(cross(fixed.get(b[1])-fixed.get(b[0]),fixed.get(b[2])-fixed.get(b[0])));
                    if(surfaceRelaxation){
                        auto closest=closestTriangle(witness,positions.get(a[0]),positions.get(a[1]),positions.get(a[2]));
                        solidFaceStencils[f].push_back({a,closest.bary,n,dot(n,witness)+margin});
                    }
                    double low=1e100,high=-1e100;for(auto v:a){double d=dot(positions.get(v)-witness,n);low=std::min(low,d);high=std::max(high,d);}
                    double positive=margin-low,negative=margin+high;
                    if(length(n)<.5||std::abs(positive-negative)<1e-8)return;
                    // This is a solid-body witness (worn shells returned above).
                    // A shorter negative-plane exit can put an all-outside
                    // triangle inside the solid, alternating edge crossings and
                    // inside vertices forever. Drive its whole face outward;
                    // existing self DAT, element, strain and endpoint gates own
                    // the move, including in concave body regions.
                    Vec3 direction=n;
                    double distance=positive,alignment=std::abs(dot(n,clothNormal));
                    if(alignment>bestAlignment){bestAlignment=alignment;faceExitDepth[f]=std::max(0.,distance);chosen=direction*std::min(stepBound,std::max(margin,distance));}
                });if(crossFace[f]&&coherentTail&&length(panelExit[a[0]])>.5)chosen=panelExit[a[0]]*stepBound;
                facePush[f]=chosen;});
            phase(pushOutMetrics.witnessMs);
            // Recover the entire body-facing patch, including noncrossing
            // neighbors. Until outside, frozen-layer contacts must not lock it
            // onto the inner side. Body admission and its exit drive are unchanged.
            parallel(count,[&](uint32_t v){underLayer[v]=underDriven[v]=0;underDirections[v]={};underDepth[v]=0;if(!worn||!active(v)||inside[v])return;
                auto p=positions.get(v);for(auto lower:wornMeshes){double best=1e100;uint32_t nearest=invalidId;Vec3 foot{};
                nearestLayer(v,lower,p,best,nearest,foot);
                if(nearest==invalidId||undecidable[nearest])continue;auto n=wornNormal[nearest];double side=0;
                double band=t.meshes[t.vertexMesh[v]].halfThickness+t.meshes[t.faceMesh[nearest]].halfThickness+.0015;
                if(!wornProjectedSide(p,foot,n,side)||side>=band)continue;
                underDriven[v]=1;underLayer[v]|=side<1e-6;
                if(band-side>underDepth[v]){underDepth[v]=band-side;Vec3 d=n*std::min(stepBound,underDepth[v]);underDirections[v]=n;underGoals[v]=p+d;}
                }
            });
            std::fill(wornUnsafe.begin(),wornUnsafe.end(),0);std::fill(witnessedWornFace.begin(),witnessedWornFace.end(),0);wornStencils.clear();for(auto& entries:wornParticipation)entries.clear();for(auto& planes:coarsePlanes)planes.clear();uint32_t wornCrossings=0;
            for(uint32_t f=0;f<wornCrossFace.size();++f)if(wornCrossFace[f]){wornCrossings+=wornWitnesses[f];
                auto a=t.face(f);for(unsigned k=0;k<3;++k){auto v=a[k];wornUnsafe[v]=1;
                    wornTouched[v]=1;coarsePlanes[v].insert(coarsePlanes[v].end(),coarseFacePlanes[f][k].begin(),coarseFacePlanes[f][k].end());}
                for(auto g:wornFaceColliders[f])witnessedWornFace[g]=1;
                for(const auto& stencil:wornFaceStencils[f]){auto index=uint32_t(wornStencils.size());wornStencils.push_back(stencil);
                    for(unsigned k=0;k<3;++k)if(stencil.beta[k]>1e-10)wornParticipation[stencil.ids[k]].push_back({index,stencil.beta[k]});}
            }
            for(auto& stencil:wornStencils){size_t degree=1;for(unsigned k=0;k<3;++k)if(stencil.beta[k]>1e-10)degree=std::max(degree,wornParticipation[stencil.ids[k]].size());stencil.stiffness=pushStiffness/degree;}
            uint32_t underCount=0;for(uint32_t v=0;v<count;++v){if(underDriven[v])wornUnsafe[v]=wornTouched[v]=1;if(underLayer[v])++underCount;}
            // P10 adds noncrossing driven neighbors. A nearest query filtered
            // only at leaves otherwise scans the entire worn tree for each one.
            std::vector<uint8_t> witnessedNodes(wornTree.nodes.size());
            for(size_t i=wornTree.nodes.size();i-->0;){const auto& node=wornTree.nodes[i];
                witnessedNodes[i]=node.primitive!=invalidId?witnessedWornFace[node.primitive]:
                    witnessedNodes[node.left]||witnessedNodes[node.right];}
            parallel(count,[&](uint32_t v){wornDirections[v]={};wornGoals[v]=positions.get(v);if(!active(v)||!wornUnsafe[v]||inside[v])return;
                auto p=positions.get(v);double best=1e100;uint32_t nearest=invalidId;Vec3 foot{};
                wornTree.nearest(p,best,[&](uint32_t g){if(!witnessedWornFace[g])return;auto b=t.face(g);
                    auto q=closestTriangle(p,fixed.get(b[0]),fixed.get(b[1]),fixed.get(b[2])).point;double d=length(q-p);
                    if(d<best){best=d;nearest=g;foot=q;}},4,&witnessedNodes);
                if(nearest==invalidId)return;auto n=wornNormal[nearest];double band=t.meshes[t.vertexMesh[v]].halfThickness+t.meshes[t.faceMesh[nearest]].halfThickness+.0015;
                if(dot(p-foot,n)>=band)return;Vec3 d=foot+n*band-p;double size=length(d);if(size>stepBound)d=d*(stepBound/size);
                wornDirections[v]=unit(d);wornGoals[v]=p+d;
            });
            phase(pushOutMetrics.featureMs);
            if(!step)pushOutMetrics.wornWitnessesStart=wornCrossings;
            pushOutMetrics.wornWitnessesEnd=wornCrossings;
            unsafe=inside;for(uint32_t v=0;v<count;++v)unsafe[v]|=skinNear[v];
            std::fill(crossingEdges.begin(),crossingEdges.end(),0);std::vector<Vec3> crossingForce(count);std::vector<uint32_t> crossingDegree(count);
            uint32_t crossings=0;
            solidStencils.clear();for(auto& entries:solidParticipation)entries.clear();
            for(uint32_t f=0;f<crossFace.size();++f)if(crossFace[f]){++crossings;auto a=t.face(f);
                for(const auto& stencil:solidFaceStencils[f]){auto index=uint32_t(solidStencils.size());solidStencils.push_back(stencil);
                    for(unsigned k=0;k<3;++k)if(stencil.beta[k]>1e-10)solidParticipation[stencil.ids[k]].push_back({index,stencil.beta[k]});}
                for(unsigned k=0;k<3;++k)if(crossingLocalEdges[f][k])for(uint32_t j=t.vertexEdges.offsets[a[k]];j<t.vertexEdges.offsets[a[k]+1];++j){auto e=t.vertexEdges.ids[j];
                    if(t.edgeA[e]==a[(k+1)%3]||t.edgeB[e]==a[(k+1)%3])crossingEdges[e]=1;}
                bool allOutside=!inside[a[0]]&&!inside[a[1]]&&!inside[a[2]];
                for(auto v:a){unsafe[v]=1;if((allOutside||surfaceRelaxation)&&length(facePush[f])>0){crossingForce[v]+=facePush[f];++crossingDegree[v];}}}
            for(auto& stencil:solidStencils){size_t degree=1;for(unsigned k=0;k<3;++k)if(stencil.beta[k]>1e-10)degree=std::max(degree,solidParticipation[stencil.ids[k]].size());stencil.stiffness=pushStiffness/degree;}
            if(!insideCount&&!skinCount&&!crossings&&!wornCrossings&&!underCount&&exclusion()){
                if(handoff(true))return true;return refuse("exact handoff refused: "+reason);}
            // Keep driving order-only cloth, but a stable count must not spend
            // the full private crossing budget. Both owned and independent
            // handoff still certify every hard safety predicate before admission.
            if(!insideCount&&!skinCount&&!crossings&&!wornCrossings&&underCount){
                if(underCount<bestOrder){bestOrder=underCount;lastOrderProgress=step;}
                else if(step-lastOrderProgress>=12&&exclusion()){
                    if(handoff(true))return true;return refuse("order-warning handoff refused: "+reason);}
            }else {bestOrder=invalidId;lastOrderProgress=step;}
            uint32_t residual=insideCount+skinCount+crossings+wornCrossings+underCount;double exitDepth=0;
            for(uint32_t v=0;v<count;++v)if(underLayer[v])exitDepth+=underDepth[v];
            for(uint32_t v=0;v<count;++v)if(inside[v])exitDepth+=depth[v];
            for(uint32_t v=0;v<count;++v)if(skinNear[v])exitDepth+=t.meshes[t.vertexMesh[v]].bodySkinOffset+.00002-depth[v];
            for(uint32_t f=0;f<crossFace.size();++f){if(crossFace[f])exitDepth+=faceExitDepth[f];exitDepth+=wornExitDepth[f];}exitDepth/=std::max(1u,residual);
            pushOutMetrics.progress.push_back({step,insideCount,crossings,wornCrossings,exitDepth});
            // These counts use the immutable requested surface. Nominate one
            // measured candidate per failed attempt, plus the last bounded step.
            if(pushOutCandidate && step &&
               std::tie(residual,exitDepth)<std::tie(candidateResidual,candidateDepth)) {
                bestCandidate=positions;candidateResidual=residual;candidateDepth=exitDepth;
            }
            if(residual<bestResidual){bestResidual=residual;bestExitDepth=exitDepth;lastProgress=step;}
            else if(residual==bestResidual&&exitDepth<bestExitDepth-.00001){bestExitDepth=exitDepth;lastProgress=step;}
            else if(worn&&exitDepth<previousExitDepth-.00001)lastProgress=step;
            else if(step-lastProgress>=(surfaceRelaxation?256u:12u)){
                if(worn&&!fineWorn&&!insideCount&&!crossings&&wornCrossings){fineWorn=true;bestResidual=invalidId;bestExitDepth=previousExitDepth=1e100;lastProgress=step;}
                else {if(!insideCount&&!skinCount&&!crossings&&!wornCrossings&&exclusion()){
                        if(handoff(true))return true;return refuse("order-warning stall handoff refused: "+reason);}
                    pushOutMetrics.clothUnderLayerEnd=underLayerCount(wornUnsafe);return refuse(surfaceRelaxation?"256-substep local residual stall":"12-substep residual stall");}}
            previousExitDepth=exitDepth;
            for(uint32_t v=0;v<count;++v)if(active(v)){Vec3 d{};if(inside[v])d=field[v]*std::min(stepBound,depth[v]+(surfaceRelaxation?0:margin));
                else if(crossingDegree[v])d=crossingForce[v]/crossingDegree[v];else if(depth[v]<margin)d=field[v]*std::min(stepBound,margin-depth[v]);
                pushed[v]=length(d)>1e-12||wornTouched[v];directions[v]=unit(d);goals[v]=positions.get(v)+d;}
            if(surfaceRelaxation){
                // Diffuse only the local penetration drive through cloth
                // adjacency. Opposing exits at a narrow body gap must move
                // their shared patch instead of pinching individual corners.
                for(uint32_t v=0;v<count;++v)if(active(v))smoothDrive[v]=goals[v]-positions.get(v);
                for(unsigned pass=0;pass<12;++pass){
                    parallel(count,[&](uint32_t v){if(!active(v))return;Vec3 sum{};uint32_t degree=0;
                        for(uint32_t k=t.neighbors.offsets[v];k<t.neighbors.offsets[v+1];++k){auto n=t.neighbors.ids[k];if(active(n)){sum+=smoothDrive[n];++degree;}}
                        nextDrive[v]=degree?(smoothDrive[v]+sum/double(degree))*.5:smoothDrive[v];});
                    smoothDrive.swap(nextDrive);
                }
                for(uint32_t v=0;v<count;++v)if(active(v)){auto d=(goals[v]-positions.get(v))*.25+smoothDrive[v]*1.5;
                    double size=length(d);if(size>stepBound)d=d*(stepBound/size);
                    goals[v]=positions.get(v)+d;directions[v]=unit(d);pushed[v]=length(d)>1e-12;}
            }
            auto safeVertex=[&](uint32_t v){return !active(v)||(!unsafe[v]&&!inside[v]&&!skinNear[v]&&depth[v]>separationEpsilon);};
            auto safeFace=[&](uint32_t f){return !t.meshes[t.faceMesh[f]].active||(!crossFace[f]&&safeVertex(t.faceA[f])&&safeVertex(t.faceB[f])&&safeVertex(t.faceC[f]));};
            auto safeEdge=[&](uint32_t e){return !crossingEdges[e]&&safeVertex(t.edgeA[e])&&safeVertex(t.edgeB[e]);};
            auto safeWornVertex=[&](uint32_t v){return !active(v)||!wornUnsafe[v];};
            auto safeWornFace=[&](uint32_t f){auto a=t.face(f);return !t.meshes[t.faceMesh[f]].active||(!wornCrossFace[f]&&safeWornVertex(a[0])&&safeWornVertex(a[1])&&safeWornVertex(a[2]));};
            auto safeWornEdge=[&](uint32_t e){return safeWornVertex(t.edgeA[e])&&safeWornVertex(t.edgeB[e]);};
            for(uint32_t v=0;v<count;++v)admittedMask[v]=safeVertex(v);
            for(uint32_t v=0;v<count;++v)wornMask[v]=safeWornVertex(v);
            double consumed=0;if(epochAge<4)for(uint32_t v=0;v<count;++v)if(active(v))consumed=std::max(consumed,length(positions.get(v)-bounds.reference.get(v)));
            if(epochAge>=4||admittedMask!=lastAdmittedMask||wornMask!=lastWornMask||consumed>bounds.radius*.7){
                phaseStarted=std::chrono::steady_clock::now();
                batch=detectContacts(t,positions,faceTree,edgeTree,.012,.0005,false,parallelFor,false,nullptr,nullptr,.85);
                // Same zero-gap geometric self bounds as worn runtime; parallel
                // queries gather in the original vertex/edge ordering.
                appendRestNearSelfBounds(t,positions,faceTree,edgeTree,batch,parallelFor);
                // A numerical self gap prevents a new epoch from acquiring
                // coincident supports and permanently freezing both sides.
                if(surfaceRelaxation){batch.separationReserve=1e-6;batch.keepZeroGapReserve=true;}
                size_t keep=0;
                for(size_t p=0;p<batch.candidates.size();++p){
                    fitScanCheckpoint(p);
                    auto c=batch.candidates[p];
                    bool body=c.type==PairType::VertexFace?t.meshes[t.vertexMesh[c.a]].solid||t.meshes[t.faceMesh[c.b]].solid:
                        t.meshes[t.edgeMesh[c.a]].solid||t.meshes[t.edgeMesh[c.b]].solid;
                    bool admit=!body||(c.type==PairType::VertexFace?safeVertex(c.a)&&safeFace(c.b):safeEdge(c.a)&&safeEdge(c.b));
                    bool wornPair=c.type==PairType::VertexFace?wornFace(c.b)||(!active(c.a)&&!t.meshes[t.vertexMesh[c.a]].solid):
                        (!t.meshes[t.edgeMesh[c.a]].active&&!t.meshes[t.edgeMesh[c.a]].solid)||(!t.meshes[t.edgeMesh[c.b]].active&&!t.meshes[t.edgeMesh[c.b]].solid);
                    if(wornPair)admit&=c.type==PairType::VertexFace?safeWornVertex(c.a)&&safeWornFace(c.b):safeWornEdge(c.a)&&safeWornEdge(c.b);
                    if(admit){batch.candidates[keep]=c;batch.datPlanes[keep++]=batch.datPlanes[p];}}
                batch.candidates.resize(keep);batch.datPlanes.resize(keep);
                std::vector<Contact> contacts;std::vector<std::pair<uint32_t,uint32_t>> entries;
                for(size_t i=0;i<batch.contacts.size();++i){
                    fitScanCheckpoint(i);
                    const auto& c=batch.contacts[i];
                    bool body=t.meshes[c.meshA].solid||t.meshes[c.meshB].solid,admit=true;
                    if(body)for(auto v:c.vertices)admit&=safeVertex(v);
                    if((!t.meshes[c.meshA].active&&!t.meshes[c.meshA].solid)||(!t.meshes[c.meshB].active&&!t.meshes[c.meshB].solid))for(auto v:c.vertices)admit&=safeWornVertex(v);
                    if(admit){auto index=uint32_t(contacts.size());contacts.push_back(c);for(unsigned k=0;k<4;++k)if(c.weights[k]!=0)entries.push_back({c.vertices[k],index});}}
                fitCheckpoint();
                batch.contacts=std::move(contacts);batch.participation=makeCsr(count,entries);
                phase(pushOutMetrics.detectionMs);
                bounds.prepare(t,positions,batch,.85,{},nullptr,parallelFor);epochAge=0;lastAdmittedMask=admittedMask;lastWornMask=wornMask;++pushOutMetrics.epochs;
                phase(pushOutMetrics.datMs);
            }else ++pushOutMetrics.reuses;
            phaseStarted=std::chrono::steady_clock::now();
            ++epochAge;lagFriction(batch,positions,contactStiffness);
            auto previous=positions,guess=previous;for(uint32_t v=0;v<count;++v)if(active(v))guess.set(v,previous.get(v)+velocity.get(v)*(dt*.1));
            Soa3 moves;moves.resize(count);
            std::fill(proposal.begin(),proposal.end(),0);std::fill(datFraction.begin(),datFraction.end(),1);std::fill(elementFraction.begin(),elementFraction.end(),1);
            for(unsigned iteration=0;iteration<4;++iteration)for(uint32_t color=0;color+1<t.colors.offsets.size();++color){
                fitCheckpoint();
                auto kernel=[&](uint32_t k){auto v=t.colors.ids[k];if(!active(v))return;moves.set(v,{});
                    if(pinnedFixed(v))return;
                    double inertia=masses[v]/(dt*dt);Vec3 force=(guess.get(v)-positions.get(v))*inertia;Mat3 h=Mat3::identity(inertia);
                    // Unsewn panels exit independently; construction starts
                    // only after this private exact-body handoff succeeds.
                    if(!constructionPending())seams.block(v,positions,force,h);
                    for(uint32_t j=t.faces.offsets[v];j<t.faces.offsets[v+1];++j){auto f=t.faces.ids[j];auto a=t.face(f);
                        double scale=surfaceRelaxation?1.:pushed[a[0]]||pushed[a[1]]||pushed[a[2]]?.02:1;Vec3 ff{};Mat3 hh;
                        membraneBlock(material[f],{positions.get(a[0]),positions.get(a[1]),positions.get(a[2])},a[0]==v?0:a[1]==v?1:2,ff,hh);
                        if(surfaceRelaxation)stretchRecoveryBlock(material[f],{positions.get(a[0]),positions.get(a[1]),positions.get(a[2])},a[0]==v?0:a[1]==v?1:2,1.5,ff,hh);
                        force+=ff*scale;for(unsigned x=0;x<3;++x)for(unsigned y=0;y<3;++y)h.a[x][y]+=hh.a[x][y]*scale;}
                    for(uint32_t j=hinges.offsets[v];j<hinges.offsets[v+1];++j){auto e=hinges.ids[j];std::array<uint32_t,4> a{t.edgeA[e],t.edgeB[e],t.edgeOpp0[e],t.edgeOpp1[e]};unsigned corner=0;while(a[corner]!=v)++corner;
                        bendingBlock({positions.get(a[0]),positions.get(a[1]),positions.get(a[2]),positions.get(a[3])},restAngles[e],bendWeights[e],corner,force,h);}
                    for(uint32_t j=batch.participation.offsets[v];j<batch.participation.offsets[v+1];++j)contactBlock(batch.contacts[batch.participation.ids[j]],v,positions,previous,dt,contactStiffness,force,h);
                    if(pushed[v]){auto n=directions[v];force+=n*(dot(goals[v]-positions.get(v),n)*pushStiffness);h.addOuter(n,n,pushStiffness);}
                    for(const auto& entry:solidParticipation[v]){const auto& stencil=solidStencils[entry.first];Vec3 point{};
                        for(unsigned k=0;k<3;++k)point+=positions.get(stencil.ids[k])*stencil.beta[k];
                        double deficit=stencil.target-dot(stencil.normal,point);if(deficit<=0)continue;
                        force+=stencil.normal*(deficit*stencil.stiffness*entry.second);h.addOuter(stencil.normal,stencil.normal,stencil.stiffness*entry.second*entry.second);}
                    if(underDriven[v]){auto n=underDirections[v];force+=n*(dot(underGoals[v]-positions.get(v),n)*pushStiffness);h.addOuter(n,n,pushStiffness);}
                    if(!fineWorn)for(const auto& plane:coarsePlanes[v]){double stiffness=pushStiffness/std::max(size_t(1),coarsePlanes[v].size());
                        force+=plane.normal*((plane.target-dot(plane.normal,positions.get(v)))*stiffness);h.addOuter(plane.normal,plane.normal,stiffness);}
                    if(fineWorn&&length(wornDirections[v])>.5){auto n=wornDirections[v];force+=n*(dot(wornGoals[v]-positions.get(v),n)*pushStiffness);h.addOuter(n,n,pushStiffness);}
                    // Bidirectional EF witnesses give VF/EE barycentric cloth
                    // stencils. Never extend a finite worn face's half-space
                    // to unrelated cloth corners on the other side of a gap.
                    if(fineWorn)for(const auto& entry:wornParticipation[v]){const auto& stencil=wornStencils[entry.first];Vec3 point{};
                        for(unsigned k=0;k<3;++k)point+=positions.get(stencil.ids[k])*stencil.beta[k];
                        double deficit=stencil.target-dot(stencil.normal,point);if(deficit<=0)continue;
                        double stiffness=stencil.stiffness*.1;
                        force+=stencil.normal*(deficit*stiffness*entry.second);h.addOuter(stencil.normal,stencil.normal,stiffness*entry.second*entry.second);}
                    // A registered shoulder target may be outside on another
                    // body side. During a coherent retry it must not tear the
                    // connected sheet away from its shared exit direction.
                    if(pinStrength[v]>0&&!(coherentPanels&&pinFrames[v]==PinFrame::BodyAttached)&&
                       (pinStrength[v]<.999||pinFrames[v]!=PinFrame::WorldLocked)&&!rebaseBuyerPin[v]&&(!unsafe[v]||(!targetInside[v]&&!constructionPending()))){
                        double stiffness=adjustableAnchorStiffness*std::min(pinStrength[v],.95);if(pinFrames[v]==PinFrame::BodyAttached)stiffness*=10;
                        force+=(pinTarget[v]-positions.get(v))*stiffness;for(unsigned a=0;a<3;++a)h.a[a][a]+=stiffness;}
                    Vec3 d=solvePositive(h,force);
                    if(surfaceRelaxation&&pushed[v])d+=goals[v]-positions.get(v);
                    double len=length(d),vertexBound=!fineWorn||wornParticipation[v].empty()?stepBound:.002;if(len>vertexBound)d=d*(vertexBound/len);
                    if(surfaceRelaxation)d=bounds.project(v,positions.get(v),d,nullptr,&h);
                    double fraction=bounds.fraction(v,positions.get(v),d);double element=elementPathFraction(t,previous,positions,v,d*fraction);
                    if(surfaceRelaxation)for(uint32_t j=t.faces.offsets[v];j<t.faces.offsets[v+1];++j){auto f=t.faces.ids[j];auto a=t.face(f);
                        const std::array<Vec3,3> x{positions.get(a[0]),positions.get(a[1]),positions.get(a[2])};
                        element=std::min(element,stretchPathFraction(material[f],x,a[0]==v?0:a[1]==v?1:2,d*fraction,pushOutMetrics.stretchLimit*(1-1e-9)));}
                    if(pushOutObserver){proposal[v]=std::max(proposal[v],length(d));datFraction[v]=std::min(datFraction[v],fraction);elementFraction[v]=std::min(elementFraction[v],element);}
                    fraction*=element;moves.set(v,d*fraction);
                };
                auto begin=t.colors.offsets[color],end=t.colors.offsets[color+1];if(parallelFor)parallelFor(begin,end,kernel);else for(auto k=begin;k<end;++k)kernel(k);
                for(auto k=begin;k<end;++k){auto v=t.colors.ids[k];if(active(v))positions.set(v,positions.get(v)+moves.get(v));}
            }
            for(uint32_t v=0;v<count;++v)if(active(v))velocity.set(v,(positions.get(v)-previous.get(v))/dt);
            if(pushOutObserver){pushOutMetrics.vertices.clear();for(uint32_t v=0;v<count;++v)if(active(v)&&(unsafe[v]||wornUnsafe[v]))
                pushOutMetrics.vertices.push_back({v,unsafe[v],wornUnsafe[v],bounds.frozen[v],positions.get(v),goals[v]-previous.get(v),proposal[v],length(positions.get(v)-previous.get(v)),datFraction[v],elementFraction[v],pinStrength[v]});}
            phase(pushOutMetrics.solveMs);
            ++pushOutMetrics.substeps;sampleStretch();if(pushOutObserver)pushOutObserver(pushOutMetrics.substeps,positions);
            if(pushOutPreview)pushOutPreview(pushOutMetrics.substeps,positions);
            fitCheckpoint(true);
            if(pushOutMetrics.stretchExceeded(pushOutMetrics.peakStretch))return refuse("relative push-out stretch growth cap or 20x safety ceiling");
            if(pushOutCandidate)completedCandidate=positions;
        }
        if(!countedInitialUnderLayer)initialUnderLayer();
        if(handoff())return true;pushOutMetrics.clothUnderLayerEnd=underLayerCount(wornUnsafe);return refuse("push-out substep cap: "+reason);
    }catch(const IntersectionRecoveryExpired&){return refuse("push-out work cap");}
    catch(const std::exception& e){return refuse(std::string("push-out refused: ")+e.what());}
}
} // namespace SansarClothFit
