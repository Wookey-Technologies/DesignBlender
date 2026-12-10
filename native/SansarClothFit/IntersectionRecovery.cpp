// SPDX-License-Identifier: Apache-2.0
#include "IntersectionRecovery.h"
#include "BodyContactField.h"
#include "Geometry.h"
#include <tuple>

namespace SansarClothFit {
namespace {
using Points = std::array<Vec3,3>;
constexpr double quadrature[3][3] = {{4./6,1./6,1./6}, {1./6,4./6,1./6}, {1./6,1./6,4./6}};

Points corners(const Soa3& x, Triangle ids) {
    return {x.get(ids[0]),x.get(ids[1]),x.get(ids[2])};
}

Vec3 normal(const Points& x) {
    const auto n = cross(x[1]-x[0],x[2]-x[0]);
    const double size = std::hypot(n.x,n.y,n.z);
    return size>0 ? n/size : Vec3{};
}

bool rayHit(Vec3 p, Vec3 d, const Points& face, double& travel) {
    const auto n=normal(face);
    const double alignment=dot(n,d);
    if (std::abs(alignment)<1e-10) return false;
    travel=dot(n,face[0]-p)/alignment;
    const auto q=p+d*travel;
    return length(q-closestArbitraryTriangle(q,face[0],face[1],face[2]).point)<1e-9;
}

// Keep body-edge/cloth-face hits as well as cloth-edge hits. The former
// include an all-vertices-outside triangle cut by a thin body feature.
bool crossing(const Points& a, const Points& b, Vec3& q) {
    unsigned hits=0;
    q={};
    auto edges=[&](const Points& from,const Points& to) {
        for (unsigned k=0;k<3;++k) {
            double u;
            const auto d=from[(k+1)%3]-from[k];
            if (rayHit(from[k],d,to,u) && u>1e-9 && u<1-1e-9) {
                q+=from[k]+d*u;
                ++hits;
            }
        }
    };
    edges(a,b);
    edges(b,a);
    if (hits) {
        q=q/double(hits);
        return true;
    }
    const auto n=normal(a);
    for (auto p:b) if (std::abs(dot(n,p-a[0]))>1e-10) return false;
    for (const auto* face:{&a,&b}) for (unsigned k=0;k<3;++k) {
        const auto axis=unit(cross(n,(*face)[(k+1)%3]-(*face)[k]));
        const auto interval=[&](const Points& points) {
            const double x=dot(axis,points[0]-a[0]), y=dot(axis,points[1]-a[0]), z=dot(axis,points[2]-a[0]);
            return std::pair{std::min({x,y,z}),std::max({x,y,z})};
        };
        const auto [al,ah]=interval(a);
        const auto [bl,bh]=interval(b);
        if (std::min(ah,bh)-std::max(al,bl)<=1e-10) return false;
    }
    q=closestArbitraryTriangle((b[0]+b[1]+b[2])/3.,a[0],a[1],a[2]).point;
    return true;
}

struct Witness {
    uint32_t cloth, body;
    Vec3 point;
};
struct Stencil {
    uint32_t face;
    std::array<double,3> bary;
    Vec3 exit;
    double plane, weight;
};
struct Score {
    uint32_t pairs=0;
    double burial=0, shell=0, stretch=0, peak=0;
    auto key() const { return std::tie(pairs,burial,shell,stretch); }
};

Vec3 site(const Points& x,const double* bary) {
    return x[0]*bary[0]+x[1]*bary[1]+x[2]*bary[2];
}

bool same(const Soa3& a,const Soa3& b) {
    return a.x==b.x && a.y==b.y && a.z==b.z;
}

template<class Visit>
void incidentFaces(const Topology& topology, uint32_t vertex, uint32_t other, const Visit& visit) {
    for (auto i=topology.faces.offsets[vertex];i<topology.faces.offsets[vertex+1];++i) {
        const auto f=topology.faces.ids[i];
        const auto face=topology.face(f);
        if(other==invalidId || std::find(face.begin(),face.end(),other)!=face.end())visit(f);
    }
}

std::vector<Witness> bodyWitnesses(const Topology& topology,const Soa3& x,const Bvh& body) {
    std::vector<Witness> result;
    uint64_t visited=0;
    for (const auto& mesh:topology.meshes) if (mesh.active) {
        for (auto f=mesh.faceBegin;f<mesh.faceEnd;++f) {
            fitScanCheckpoint(visited++);
            const auto cloth=corners(x,topology.face(f));
            Aabb box;
            for(const auto p:cloth)box.add(p);
            body.query(box.expanded(1e-9),[&](uint32_t g) {
                fitScanCheckpoint(visited++);
                if(exactBodyCrossing(cloth,corners(x,topology.face(g)))) {
                    if(result.size()>=reverseEntryBudget)throw std::runtime_error("body witness budget exceeded");
                    result.push_back({f,g,{}});
                }
            });
        }
    }
    return result;
}
}

bool ResidualCheckpoint::matches(ResidualEpochKey current, const SceneSnapshot& s) const {
    if(!(key==current))return false;
    const auto& a=scene;
    const auto& t=a.trajectory;
    const auto& u=s.trajectory;
    return a.topologyState==s.topologyState &&
        t.requestedRevision==u.requestedRevision && t.enabled==u.enabled &&
        t.acceptedProgress==u.acceptedProgress && t.desiredProgress==u.desiredProgress &&
        t.progress==u.progress && t.desired==u.desired && t.vertices==u.vertices &&
        same(t.seed,u.seed) && same(t.target,u.target) && same(t.nearestCore,u.nearestCore) &&
        t.owner==u.owner && t.secondary==u.secondary && t.blend==u.blend && t.regionNames==u.regionNames &&
        t.capsuleSeed==u.capsuleSeed && t.capsuleTargetRadius==u.capsuleTargetRadius &&
        t.targetContainedCapsules==u.targetContainedCapsules && t.handoffCapsules==u.handoffCapsules &&
        t.handoffFromProgress==u.handoffFromProgress && t.cageHandoff==u.cageHandoff &&
        t.cageRetainedFraction==u.cageRetainedFraction && t.cageProgressFromCore==u.cageProgressFromCore &&
        t.handoffByExclusion==u.handoffByExclusion && same(t.handoffPositions,u.handoffPositions) &&
        same(a.positions,s.positions) && same(a.velocity,s.velocity) && same(a.rest,s.rest) &&
        same(a.pinTargets,s.pinTargets) && a.pinStrength==s.pinStrength && a.pinFrames==s.pinFrames &&
        a.pinBuyerHard==s.pinBuyerHard &&
        a.pinIssues==s.pinIssues && a.attachments==s.attachments && a.capsules==s.capsules &&
        a.seamProgress==s.seamProgress && a.seamDifferences==s.seamDifferences &&
        a.charts==s.charts && a.panelRest==s.panelRest && a.quasiStatic==s.quasiStatic &&
        same(a.frictionReference,s.frictionReference) && a.recoveryIncrement==s.recoveryIncrement &&
        a.requireWornLayerOrder==s.requireWornLayerOrder && a.status==s.status &&
        a.constructionPending==s.constructionPending && a.constructionSeconds==s.constructionSeconds &&
        a.constructionSteps==s.constructionSteps;
}

bool ResidualBodyMask::allows(uint32_t cloth,uint32_t solid) const {
    const auto& row=pairs[cloth];
    return std::binary_search(row.begin(),row.end(),solid);
}

void VbdScene::retireResidualEpoch() {
    residualCheckpoint.reset();
    residualMask.reset();
    residualSurface.reset();
    residualBounds={};
    residualBatch={};
    residualDetectionSteps=0;
    residualRequested=residualCapped=residualEpochMismatch=false;
    residualCompletedSteps=residualRejectedSweeps=residualBodyPairs=residualCleanSteps=0;
}

void VbdScene::restoreUnpublishedResidual(const SceneSnapshot& origin,bool stepped) {
    restore(origin);
    retireResidualEpoch();
    residualFit=true;
    if(stepped)--completedSteps;
}

ResidualEpochKey VbdScene::currentResidualKey() const {
    return {residualSerial,residualMask?residualMask->generation:0,metrics.epochs};
}

void VbdScene::beginResidualEpoch() {
    auto mask=std::make_shared<ResidualBodyMask>();
    mask->body.build(topology,positions,false,2);
    mask->pairs.resize(topology.faceA.size());
    const auto hits=bodyWitnesses(topology,positions,mask->body);
    if(hits.empty())throw std::runtime_error("retained body crossing could not be reproduced");
    // A witness may cross a body edge. Register the local swept neighborhood
    // on its cloth face, without growing across an initially protected cloth face.
    size_t registered=0;
    for(const auto& hit:hits) {
        auto& row=mask->pairs[hit.cloth];
        if(!row.empty())continue;
        Aabb swept;
        for(auto p:corners(positions,topology.face(hit.cloth)))swept.add(p);
        mask->body.query(swept.expanded(.01),[&](uint32_t body) {
            if(++registered>reverseEntryBudget)throw std::runtime_error("residual body mask budget exceeded");
            row.push_back(body);
        });
        std::sort(row.begin(),row.end());
    }
    std::string reason;
    const bool frozen=std::any_of(topology.meshes.begin(),topology.meshes.end(),
        [](const auto& mesh) { return !mesh.active && !mesh.solid; });
    auto surface=std::make_unique<SurfaceWorkspace>();
    if(!validateResidualSurface(topology,positions,*mask,residualBodyPairs,reason,parallelFor,surface.get()) ||
       (frozen && !validateWornExclusion(topology,positions,reason,parallelFor)))
        throw std::runtime_error("uncertified residual opening: "+reason);
    mask->generation=++residualSerial;
    residualMask=std::move(mask);
    residualSurface=std::move(surface);
    residualCheckpoint=std::make_shared<const ResidualCheckpoint>(ResidualCheckpoint{currentResidualKey(),snapshot(false)});
}

bool VbdScene::stepResidual(double dt,uint32_t iterations) {
    if(residualCapped || residualEpochMismatch || (residualPublicationPermit && !residualPublicationPermit()))return false;
    const auto cap=[&](const std::string& reason) {
        if(residualPublicationPermit && !residualPublicationPermit())return false;
        residualCapped=retainedWorkCap=true;
        finalCheck.quality.workCapped();
        diagnostic.message="residual dynamics capped: "+reason;
        return false;
    };
    auto& check=fitWork?fitWork->recovery:fitRecoveryCheckpoint;
    const auto previousCheck=check;
    WorkClock::time_point deadline;
    struct RestoreDeadline {
        FitRecoveryCheckpoint& slot;
        FitRecoveryCheckpoint previous;
        ~RestoreDeadline() { slot=previous; }
    } restoreDeadline{check,previousCheck};
    try {
        if(!(dt>0 && dt<=.05) || !iterations || iterations>100 || !trajectory.exact() || quasiStatic)
            throw std::runtime_error("invalid residual step configuration");
        if(!residualCheckpoint)beginResidualEpoch();
        deadline=fitWorkTime()+std::chrono::seconds(2);
        check={&deadline,[](void* context) {
            if(fitWorkTime()>=*static_cast<const WorkClock::time_point*>(context))throw IntersectionRecoveryExpired{};
        }};
        const auto mask=residualMask;
        const bool frozen=std::any_of(topology.meshes.begin(),topology.meshes.end(),
            [](const auto& mesh) { return !mesh.active && !mesh.solid; });
        std::string reason;
        const auto detectionLimit=frozen ? std::min(dynamicDetectionSteps,wornDetectionSteps) : dynamicDetectionSteps;
        const auto policyPhase=std::min(residualCleanSteps,2u);
        for(unsigned attempt=0;attempt<4;++attempt) {
            const auto issued=residualCheckpoint;
            auto trialKey=currentResidualKey();
            if(!issued->matches(trialKey,snapshot(false))) {
                residualEpochMismatch=true;
                return false;
            }
            const auto& origin=issued->scene.positions;
            // Position edits are private until the checked trial comes back.
            // Rest, pins, posed colliders and velocities stay read-only.
            struct Rollback {
                Soa3& live;
                Soa3 prior;
                bool armed=true;
                ~Rollback() { if(armed)live=std::move(prior); }
            } rollback{positions,origin};
            const ContactBandPolicy policy=[&](PairType type,uint32_t a,uint32_t b,double gap,double band,const auto&) {
                const bool vf=type==PairType::VertexFace;
                const auto& ma=topology.meshes[vf?topology.vertexMesh[a]:topology.edgeMesh[a]];
                const auto& mb=topology.meshes[vf?topology.faceMesh[b]:topology.edgeMesh[b]];
                if(!(ma.active && mb.solid) && !(mb.active && ma.solid))return band;
                bool allowed=true, found=false;
                const auto test=[&](uint32_t f,uint32_t g) {
                    found=true;
                    allowed &= mask->allows(f,g);
                };
                if(vf && ma.active)incidentFaces(topology,a,invalidId,[&](uint32_t f){test(f,b);});
                else if(vf)incidentFaces(topology,a,invalidId,[&](uint32_t g){test(b,g);});
                else {
                    const auto cloth=ma.active?a:b, body=ma.active?b:a;
                    incidentFaces(topology,topology.edgeA[cloth],topology.edgeB[cloth],[&](uint32_t f) {
                        incidentFaces(topology,topology.edgeA[body],topology.edgeB[body],[&](uint32_t g){test(f,g);});
                    });
                }
                if(!found || !allowed || residualCleanSteps>=2)return band;
                return residualCleanSteps ? std::min(band,gap*.5) : -1.;
            };
            // The body and registered pair mask are fixed for this opening.
            // Reuse the original query ball and planes only while the cloth
            // remains inside them and the contact policy is the same.
            bool reuse=residualDetectionSteps && residualDetectionSteps<detectionLimit &&
                residualDetectionPolicy==policyPhase && policyPhase!=1;
            if(reuse)for(const auto& mesh:topology.meshes)if(mesh.active && reuse)
                for(auto v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
                    if(!residualBounds.contains(v,origin.get(v)) ||
                       length(origin.get(v)-residualBounds.reference.get(v))>=residualBounds.radius*.5) {
                        reuse=false;
                        break;
                    }
            if(reuse) {
                ++metrics.detectionReuses;
                lagFriction(residualBatch,origin,contactStiffness);
            } else {
                residualDetectionSteps=0;
                residualBatch=epoch(&residualBatch,&policy);
                ++trialKey.contactEpoch;
                residualBounds.prepare(topology,positions,residualBatch,.85,{},nullptr,parallelFor);
                if(std::isfinite(floorZ))residualBounds.floorZ=floorZ;
                residualDetectionPolicy=policyPhase;
            }
            const double maxMove=.003/std::pow(2.,attempt);
            const double inertia=1/(dt*dt);
            auto predicted=positions;
            for(const auto& mesh:topology.meshes)if(mesh.active)for(auto v=mesh.vertexBegin;v<mesh.vertexEnd;++v) {
                fitScanCheckpoint(v);
                if(pinStrength[v]>=.999) {
                    auto target=pinTargets.get(v);
                    if(pinFrames[v]==PinFrame::BodyAttached)
                        for(const auto& a:attachments)if(a.vertex==v)target=bodyAttachmentTarget(a,topology,positions);
                    if(length(target-origin.get(v))>1e-12)throw std::runtime_error("unresolved hard target");
                }
                predicted.set(v,origin.get(v)+velocity.get(v)*dt);
            }
            auto next=positions;
            bool valid=true;
            for(unsigned iteration=0;iteration<iterations && valid;++iteration) {
                for(uint32_t color=0;color+1<topology.colors.offsets.size() && valid;++color) {
                    fitCheckpoint();
                    const auto first=topology.colors.offsets[color], last=topology.colors.offsets[color+1];
                    const auto block=[&](uint32_t index) {
                        const auto v=topology.colors.ids[index];
                        if(!topology.meshes[topology.vertexMesh[v]].active || pinStrength[v]>=.999)return;
                        const auto current=positions.get(v);
                        const double mass=masses[v]*inertia;
                        Vec3 force=(predicted.get(v)-current)*mass;
                        Mat3 hessian{};
                        for(unsigned axis=0;axis<3;++axis)hessian.a[axis][axis]=mass;
                        physicalBlock(v,residualBatch,origin,dt,force,hessian);
                        auto move=solvePositive(hessian,force);
                        const double lengthM=length(move);
                        if(lengthM>maxMove)move=move*(maxMove/lengthM);
                        move=residualBounds.project(v,current,move);
                        next.set(v,current+move*elementPathFraction(topology,origin,positions,v,move));
                    };
                    if(parallelFor)parallelFor(first,last,block);
                    else for(auto i=first;i<last;++i)block(i);
                    valid=validElementPath(topology,positions,next,true,parallelFor);
                    if(valid)for(auto i=first;i<last;++i) {
                        const auto v=topology.colors.ids[i];
                        positions.set(v,next.get(v));
                    }
                }
            }
            if(!valid)reason="uncertified residual element path";
            uint32_t crossings=0;
            if(valid)valid=validateResidualSurface(topology,positions,*mask,crossings,reason,parallelFor,residualSurface.get()) &&
                (!frozen || validateWornExclusion(topology,positions,reason,parallelFor));
            bool handoff=false;
            SurfaceCheck certificate;
            if(valid && !crossings && residualCleanSteps>=3 && validator) {
                certificate=validator(topology,positions,positions,CheckPhase::StrictFinal);
                std::string strictReason;
                handoff=certificate.certifiesStrictEndpoint() &&
                    validateTargetExclusion(topology,positions,strictReason,parallelFor);
            }
            fitCheckpoint();
            auto candidate=std::move(positions);
            positions=std::move(rollback.prior);
            rollback.armed=false;
            if(residualPublicationPermit && !residualPublicationPermit())return false;
            if(residualPublicationForTesting && !residualPublicationForTesting()) {
                valid=false;
                reason="injected residual sweep refusal";
            }
            const auto liveKey=currentResidualKey();
            if(residualCheckpoint!=issued || !(trialKey==liveKey) ||
               !issued->matches(issued->key,snapshot(false))) {
                residualEpochMismatch=true;
                return false;
            }
            ++residualSerial;
            const auto nextKey=currentResidualKey();
            if(!valid) {
                residualDetectionSteps=0;
                ++residualRejectedSweeps;
                residualCheckpoint=std::make_shared<const ResidualCheckpoint>(ResidualCheckpoint{nextKey,snapshot(false)});
                continue;
            }
            auto committed=snapshot(false);
            committed.positions=std::move(candidate);
            committed.status=FitStatus::TargetReached;
            for(const auto& mesh:topology.meshes)if(mesh.active)for(auto v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
                committed.velocity.set(v,(committed.positions.get(v)-origin.get(v))*(velocityRetention/dt));
            auto published=std::make_shared<const ResidualCheckpoint>(ResidualCheckpoint{nextKey,std::move(committed)});
            positions=published->scene.positions;
            velocity=published->scene.velocity;
            residualCheckpoint=std::move(published);
            ++completedSteps;
            ++residualCompletedSteps;
            ++residualDetectionSteps;
            residualBodyPairs=crossings;
            residualCleanSteps=!crossings?residualCleanSteps+1:0;
            diagnostic={FitStatus::TargetReached,"","running with registered body residual"};
            if(handoff) {
                residualRequested=residualFit=retainedWorkCap=false;
                residualCheckpoint.reset();
                residualMask.reset();
                residualSurface.reset();
                residualBounds={};
                residualBatch={};
                residualDetectionSteps=0;
                finalCheck=std::move(certificate);
                dynamicEpochValid=hasValidatedSnapshot=false;
                candidateCache.valid=false;
                dynamicEndpoint={};
                diagnostic.message="residual cleared; strict dynamics resumed";
            }
            return true;
        }
        return cap(reason);
    } catch(const IntersectionRecoveryExpired&) {
        return cap("step deadline");
    } catch(const std::exception& e) {
        return cap(e.what());
    }
}

bool VbdScene::repairBodyIntersections(const Soa3& seed, IntersectionRecoveryBudget& budget) {
    auto& receipt=intersectionRecoveryMetrics;
    const auto start=budget.now();
    const auto& t=topology;
    const auto original=snapshot(false);
    const auto originalDiagnostic=diagnostic;
    if (!surfaceWorkspace) surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
    surfaceWorkspace->update(t,seed);
    const auto* field=surfaceWorkspace->winding(t).contactField();
    const bool hasFrozen=std::any_of(t.meshes.begin(),t.meshes.end(),[](const auto& m) { return !m.active&&!m.solid; });
    std::vector<uint32_t> faces;
    std::vector<double> lengths;
    std::vector<Vec3> referenceNormal(t.faceA.size());
    double area=0;
    Aabb restBox;
    for (const auto& mesh:t.meshes) if (mesh.active) {
        for (auto f=mesh.faceBegin; f<mesh.faceEnd; ++f) {
            fitScanCheckpoint(f);
            const auto ids=t.face(f);
            faces.push_back(f);
            referenceNormal[f]=normal(corners(seed,ids));
            area+=material[f].area;
            for (unsigned k=0;k<3;++k) {
                restBox.add(rest.get(ids[k]));
                lengths.push_back(length(rest.get(ids[k])-rest.get(ids[(k+1)%3])));
            }
        }
    }
    const auto median=lengths.begin()+lengths.size()/2;
    std::nth_element(lengths.begin(),median,lengths.end());
    const double radius=.1*(*median), scale=length(restBox.hi-restBox.lo);
    const double epsilon=std::max(1e-8,1e-7*scale);
    const double normalization=area*scale*scale;
    const double reach=.25*scale;
    Bvh bodyTree;
    bodyTree.build(t,seed,false,2);

    auto witnesses=[&](const Soa3& x) {
        std::vector<std::vector<Witness>> perFace(faces.size());
        auto visitFace=[&](uint32_t i) {
            const auto f=faces[i];
            const auto a=corners(x,t.face(f));
            Aabb box;
            for (auto p:a) box.add(p);
            bodyTree.query(box.expanded(epsilon),[&](uint32_t g) {
                Vec3 q;
                if (crossing(a,corners(seed,t.face(g)),q))
                    perFace[i].push_back({f,g,q});
            });
        };
        for (uint32_t first=0;first<faces.size();first+=256) {
            fitCheckpoint();
            const uint32_t last=std::min<uint32_t>(first+256,uint32_t(faces.size()));
            if (parallelFor&&last-first>=64) parallelFor(first,last,visitFace);
            else for (uint32_t i=first;i<last;++i) visitFace(i);
        }
        std::vector<Witness> result;
        for (auto& bucket:perFace) {
            if (result.size()+bucket.size()>=reverseEntryBudget)
                throw std::runtime_error("body witness budget exceeded");
            result.insert(result.end(),bucket.begin(),bucket.end());
        }
        return result;
    };
    auto isBuriedAt=[&](const BodyContactSample& sample,Vec3 p,Vec3& outNormal) -> bool {
        if (!field || sample.face==invalidId) return false;
        if (sample.kind==BodyContactKind::Volume) {
            if (sample.sign==BodyContactSign::Inside && length(sample.normal)>=.5) {
                outNormal=sample.normal;
                return true;
            }
            return false;
        }
        if (field->isOrientedShell(sample.component) && sample.unsignedDistance<reach) {
            const auto oriented=field->sampleFaceOriented(sample.face,p);
            if (length(oriented.normal)>=.5 && dot(p-oriented.point,oriented.normal)<-epsilon) {
                outNormal=oriented.normal;
                return true;
            }
        }
        return false;
    };
    auto score=[&](const Soa3& x,uint32_t pairs) {
        struct FaceScore { double burial=0, shell=0, stretch=0, peak=1; };
        std::vector<FaceScore> perFace(faces.size());
        auto visitFace=[&](uint32_t i) {
            const auto f=faces[i];
            auto& out=perFace[i];
            const auto q=corners(x,t.face(f));
            const double stretch=maximumStretch(material[f],q);
            const double excess=std::max(0.,stretch-1);
            out.stretch=excess*excess*material[f].area/area;
            out.peak=stretch;
            if (!field) return;
            for (const auto& bary:quadrature) {
                const auto p=site(q,bary);
                const auto sample=field->query(p);
                if (sample.face==invalidId) continue;
                const double weight=(material[f].area/3)/normalization;
                Vec3 outNormal;
                if (isBuriedAt(sample,p,outNormal)) {
                    out.burial+=weight*sample.unsignedDistance*sample.unsignedDistance;
                } else if (sample.kind==BodyContactKind::Shell) {
                    const double band=t.contactBand(t.faceMesh[f],t.faceMesh[sample.face]);
                    const double deficit=std::max(0.,band-sample.unsignedDistance);
                    out.shell+=weight*deficit*deficit;
                }
            }
        };
        for (uint32_t first=0;first<faces.size();first+=256) {
            fitCheckpoint();
            const uint32_t last=std::min<uint32_t>(first+256,uint32_t(faces.size()));
            if (parallelFor&&last-first>=64) parallelFor(first,last,visitFace);
            else for (uint32_t i=first;i<last;++i) visitFace(i);
        }
        Score result;
        result.pairs=pairs;
        for (const auto& fs:perFace) {
            result.burial+=fs.burial;
            result.shell+=fs.shell;
            result.stretch+=fs.stretch;
            result.peak=std::max(result.peak,fs.peak);
        }
        return result;
    };

    auto vertexBuried=[&](Vec3 p) {
        if (!field) return false;
        const auto sample=field->query(p);
        if (sample.face==invalidId) return false;
        Vec3 outNormal;
        return isBuriedAt(sample,p,outNormal);
    };
    std::vector<uint8_t> holdPin(seed.size(),0);
    std::vector<uint8_t> rebaseBuyerPin(seed.size(),0);
    for (uint32_t v=0;v<seed.size();++v)
        if (t.meshes[t.vertexMesh[v]].active && pinStrength[v]>=.999) {
            if (pinFrames[v]==PinFrame::WorldLocked) holdPin[v]=1;
            else if (pinBuyerHard[v] && pinFrames[v]==PinFrame::Garment) {
                if (vertexBuried(seed.get(v)) || vertexBuried(pinTargets.get(v))) rebaseBuyerPin[v]=1;
                else holdPin[v]=1;
            }
        }

    Soa3 best=seed;
    const bool savedOrder=t.requireWornLayerOrder;
    try {
        const auto initial=witnesses(seed);
        const auto baseline=score(seed,uint32_t(initial.size()));
        auto bestScore=baseline;
        receipt.startPairs=receipt.bestPairs=baseline.pairs;
        std::string why;
        if (hasFrozen&&!validateWornExclusion(t,seed,why,parallelFor)) {
            receipt.reason="protected frozen layer at opening: "+why;
            return false;
        }
        for (unsigned alternate=0; alternate<2; ++alternate) {
            if (!budget.canRepair()) break;
            if (alternate && bestScore.pairs*2<baseline.pairs) break;
            ++receipt.attempts;
            Soa3 current=seed;
            auto crossingPairs=initial;
            std::vector<uint8_t> roots(t.faceA.size()), patch(t.faceA.size()), released(t.faceA.size());
            std::vector<std::vector<Stencil>> support(t.faceA.size());
            std::vector<Vec3> exit=referenceNormal;
            for (auto f:faces) exit[f]=exit[f]*(alternate?-1.:1.);
            for (const auto& hit:initial) roots[hit.cloth]=1;
            // Build fixed rest-area supports in a directional extrusion of
            // the opening. Flood only through adjoining driven cloth faces.
            auto buildSupport=[&](uint32_t i) {
                const auto f=faces[i];
                const auto q=corners(seed,t.face(f));
                const auto direction=exit[f];
                for (const auto& row:quadrature) {
                    const auto p=site(q,row);
                    const std::array<double,3> bary{row[0],row[1],row[2]};
                    const auto closest=field->query(p);
                    Vec3 outNormal;
                    const bool buried=isBuriedAt(closest,p,outNormal);
                    if (buried) {
                        roots[f]=1;
                        continue;
                    }
                    if (closest.kind==BodyContactKind::Volume || field->isOrientedShell(closest.component)) continue;
                    Aabb sweep;
                    sweep.add(p-direction*.01);
                    sweep.add(p+direction*reach);
                    double farthest=-.01;
                    uint32_t found=invalidId;
                    bodyTree.query(sweep.expanded(epsilon),[&](uint32_t g) {
                        const auto tri=corners(seed,t.face(g));
                        if (std::abs(dot(normal(tri),direction))<.3) return;
                        double distance;
                        if (rayHit(p,direction,tri,distance)&&distance>farthest&&distance<reach) {
                            const auto sample=field->sampleFace(g,p+direction*distance,direction);
                            if (sample.kind==BodyContactKind::Volume&&dot(sample.normal,direction)<.3) return;
                            farthest=distance;
                            found=g;
                        }
                    });
                    if (found!=invalidId) {
                        const double band=t.contactBand(t.faceMesh[f],t.faceMesh[found]);
                        if (farthest+band>0)
                            support[f].push_back({f,bary,direction,dot(direction,p)+farthest+1.5*band,material[f].area/3});
                    }
                }
            };
            for (uint32_t first=0;first<faces.size();first+=256) {
                fitCheckpoint();
                const uint32_t last=std::min<uint32_t>(first+256,uint32_t(faces.size()));
                if (parallelFor&&last-first>=64) parallelFor(first,last,buildSupport);
                else for (uint32_t i=first;i<last;++i) buildSupport(i);
            }
            for (auto root:faces) if (roots[root]&&!patch[root]) {
                ++receipt.patches;
                std::vector<uint32_t> pending{root};
                patch[root]=1;
                for (size_t i=0;i<pending.size();++i) {
                    fitScanCheckpoint(i);
                    for (auto v:t.face(pending[i]))
                        for (auto k=t.faces.offsets[v];k<t.faces.offsets[v+1];++k) {
                            const auto f=t.faces.ids[k];
                            if (!patch[f]&&(roots[f]||!support[f].empty())) {
                                patch[f]=1;
                                pending.push_back(f);
                            }
                        }
                }
            }
            Bvh faceTree,edgeTree;
            faceTree.build(t,current,false);
            edgeTree.build(t,current,true);
            uint32_t clean=0, fullBandSweeps=0, stagnant=0, lowProgress=0;
            double incumbentBurial=baseline.burial;
            uint32_t incumbentPairs=baseline.pairs;
            double penalty=1;
            double lastMotion=0;
            bool cleared=crossingPairs.empty()&&baseline.burial==0;
            while (budget.spendRepairStep()) {
                ++receipt.substeps;
                std::vector<std::vector<uint32_t>> corridor(t.faceA.size());
                std::vector<Stencil> stencils;
                std::vector<uint8_t> needsExit(t.faceA.size());
                for (const auto& hit:crossingPairs) {
                    needsExit[hit.cloth]=1;
                    released[hit.cloth]=0;
                    if (!patch[hit.cloth]) {
                        patch[hit.cloth]=1;
                        ++receipt.migrations;
                    }
                    const auto q=corners(current,t.face(hit.cloth));
                    const auto sample=field->sampleFaceOriented(hit.body,hit.point,exit[hit.cloth]);
                    const bool hasOutward=sample.kind==BodyContactKind::Volume || field->isOrientedShell(sample.component);
                    const auto dir=(hasOutward&&alternate)?exit[hit.cloth]:sample.normal;
                    if (length(dir)<.5) continue;
                    const double gap=t.contactBand(t.faceMesh[hit.cloth],t.faceMesh[hit.body]);
                    const double plane=dot(dir,hit.point)+gap;
                    bool pushedCorner=false;
                    for (unsigned k=0;k<3;++k) {
                        if (dot(dir,q[k])<plane) {
                            stencils.push_back({hit.cloth,{k==0?1.:0.,k==1?1.:0.,k==2?1.:0.},dir,plane,material[hit.cloth].area/3});
                            pushedCorner=true;
                        }
                    }
                    if (!pushedCorner) {
                        const auto bary=closestArbitraryTriangle(hit.point,q[0],q[1],q[2]).bary;
                        stencils.push_back({hit.cloth,bary,dir,plane,material[hit.cloth].area/3});
                    }
                }
                bool driving=false, fullBand=true;
                std::vector<uint8_t> corridorFace(t.faceA.size());
                if (field && !cleared) {
                    std::vector<uint32_t> patchFaces;
                    patchFaces.reserve(faces.size());
                    for (auto f:faces) if (patch[f]) patchFaces.push_back(f);
                    std::vector<std::vector<Stencil>> buriedStencils(patchFaces.size());
                    auto queryBuried=[&](uint32_t idx) {
                        const auto f=patchFaces[idx];
                        const auto q=corners(current,t.face(f));
                        for (const auto& row:quadrature) {
                            const auto p=site(q,row);
                            const auto closest=field->query(p);
                            Vec3 outNormal;
                            if (isBuriedAt(closest,p,outNormal)) {
                                Vec3 pushDir=outNormal;
                                Vec3 pushPoint=closest.point;
                                uint32_t pushFace=closest.face;
                                // If an aggressive shrink pushed a limb/sleeve surface past the limb's
                                // medial axis, closest surface points out the opposite side of the limb.
                                // Prefer the nearest outward body exit along the cloth's own outward normal
                                // within a bounded local distance so sleeves exit the right side of the arm.
                                const Vec3 refDir=exit[f];
                                if (!alternate && length(refDir)>=.5 && dot(outNormal,refDir)<-.25) {
                                    const double maxRay=std::min(reach,.12);
                                    Aabb sweep;
                                    sweep.add(p);
                                    sweep.add(p+refDir*maxRay);
                                    double nearest=maxRay;
                                    uint32_t exitFace=invalidId;
                                    bodyTree.query(sweep.expanded(epsilon),[&](uint32_t g) {
                                        const auto tri=corners(seed,t.face(g));
                                        double distance;
                                        if (rayHit(p,refDir,tri,distance) && distance>epsilon && distance<nearest) {
                                            const auto s=field->sampleFaceOriented(g,p+refDir*distance,refDir);
                                            if (length(s.normal)>=.5 && dot(s.normal,refDir)>.25) {
                                                nearest=distance;
                                                exitFace=g;
                                            }
                                        }
                                    });
                                    if (exitFace!=invalidId) {
                                        pushDir=refDir;
                                        pushPoint=p+refDir*nearest;
                                        pushFace=exitFace;
                                    }
                                }
                                const double band=t.contactBand(t.faceMesh[f],t.faceMesh[pushFace]);
                                buriedStencils[idx].push_back({f,{row[0],row[1],row[2]},pushDir,
                                    dot(pushDir,pushPoint)+band,material[f].area/3});
                            }
                        }
                    };
                    for (uint32_t first=0;first<patchFaces.size();first+=256) {
                        fitCheckpoint();
                        const uint32_t last=std::min<uint32_t>(first+256,uint32_t(patchFaces.size()));
                        if (parallelFor&&last-first>=64) parallelFor(first,last,queryBuried);
                        else for (uint32_t i=first;i<last;++i) queryBuried(i);
                    }
                    for (uint32_t idx=0;idx<patchFaces.size();++idx) {
                        if (buriedStencils[idx].empty()) continue;
                        const auto f=patchFaces[idx];
                        needsExit[f]=1;
                        released[f]=0;
                        stencils.insert(stencils.end(),buriedStencils[idx].begin(),buriedStencils[idx].end());
                    }
                }
                for (auto f:faces) if (patch[f]) {
                    fitScanCheckpoint(f);
                    const auto q=corners(current,t.face(f));
                    if (!cleared) for (const auto& s:support[f]) {
                        if (s.plane-dot(s.exit,site(q,s.bary.data()))>epsilon) needsExit[f]=1;
                        stencils.push_back(s);
                    }
                    if (needsExit[f]&&released[f]<6) {
                        driving=true;
                        corridorFace[f]=1;
                        for (auto v:t.face(f))
                            for (auto k=t.faces.offsets[v];k<t.faces.offsets[v+1];++k) {
                                const auto g=t.faces.ids[k];
                                if (t.meshes[t.faceMesh[g]].active) corridorFace[g]=1;
                            }
                    } else if (!needsExit[f]&&released[f]<6) {
                        ++released[f];
                    }
                    fullBand &= released[f]>=4;
                }
                const double corridorExpand=std::max(6*radius,.01)+epsilon;
                for (auto f:faces) if (corridorFace[f]) {
                    fitScanCheckpoint(f);
                    const auto q=corners(current,t.face(f));
                    Aabb swept;
                    for (auto p:q) swept.add(p);
                    // Every one of the four bounded color sweeps stays
                    // inside this box. Register before contact preparation.
                    uint64_t scanned=0;
                    bodyTree.query(swept.expanded(corridorExpand),[&](uint32_t g) {
                        fitScanCheckpoint(scanned++);
                        corridor[f].push_back(g);
                    });
                    std::sort(corridor[f].begin(),corridor[f].end());
                }
                if (crossingPairs.empty()&&!driving && lastMotion<.25*radius) ++clean;
                else clean=0;
                if (clean>=3 && fullBandSweeps>=2) {
                    std::string reason;
                    const auto began=budget.now();
                    budget.beginCertification();
                    auto check=validator(t,current,current,CheckPhase::StrictFinal);
                    fitCheckpoint();
                    ++metrics.checks;
                    if (check.certifiesStrictEndpoint()) {
                        // The corridor is already independently certified, so
                        // do not pay for a duplicate Pareto preview audit (or
                        // discard a valid exit because of a clearance warning).
                        // Publish the moved repair frame before binding the
                        // certificate to the final handoff publication.
                        if(recoveryEndpointPreview) {
                            recoveryEndpointPreview(receipt.substeps,current,true);
                            fitCheckpoint(true);
                        }
                        auto candidate=original;
                        candidate.positions=current;
                        candidate.trajectory={};
                        candidate.requireWornLayerOrder=savedOrder;
                        for (uint32_t v=0;v<current.size();++v) {
                            candidate.velocity.set(v,{});
                            if (rebaseBuyerPin[v]) candidate.pinTargets.set(v,current.get(v));
                        }
                        restore(candidate);
                        trajectory.capture(t,seed,staticNonSolidColliders);
                        const auto resetCheckpoint=prePass;
                        const bool resetCaptured=captured;
                        const bool resumed=resumeAtTarget();
                        if (resumed) {
                            prePass=resetCheckpoint;
                            captured=resetCaptured;
                        }
                        budget.check();
                        if (resumed) {
                            finalCheck=std::move(check);
                            receipt.certificationSeconds+=budget.elapsed(began);
                            receipt.repairSeconds=budget.elapsed(start)-receipt.certificationSeconds;
                            receipt.admitted=true;
                            receipt.endPairs=0;
                            receipt.reason="strict body corridor handoff";
                            return true;
                        }
                        reason=diagnostic.message;
                    } else reason="incomplete or refused independent exact endpoint certificate: "+check.reason;
                    receipt.certificationSeconds+=budget.elapsed(began);
                    budget.endCertification();
                    receipt.reason="corridor endpoint refused: "+reason;
                    // The certificate may have changed the scene workspace.
                    // Keep the scored endpoint over the exact body on refusal.
                    alternate=1;
                    break;
                }

                const ContactBandPolicy policy=[&](PairType type,uint32_t a,uint32_t b,double dist,double band,const auto&) {
                    const bool vf=type==PairType::VertexFace;
                    const auto meshA=vf?t.vertexMesh[a]:t.edgeMesh[a], meshB=vf?t.faceMesh[b]:t.edgeMesh[b];
                    const bool clothFirst=t.meshes[meshA].active;
                    if (clothFirst?!t.meshes[meshB].solid:!t.meshes[meshA].solid) return band;
                    unsigned age=6;
                    bool masked=false, protectedByFace=false;
                    auto examine=[&](uint32_t f,uint32_t g) {
                        if (!patch[f]) return;
                        const auto& row=corridor[f];
                        const bool registered=std::binary_search(row.begin(),row.end(),g);
                        age=std::min(age,unsigned(released[f]));
                        if (needsExit[f] && registered) masked=true;
                        if (!registered&&released[f]>=6) protectedByFace=true;
                    };
                    auto incident=[&](uint32_t v,uint32_t u,const auto& visit) {
                        for (auto k=t.faces.offsets[v];k<t.faces.offsets[v+1];++k) {
                            const auto f=t.faces.ids[k];
                            const auto ids=t.face(f);
                            if (u==invalidId||std::find(ids.begin(),ids.end(),u)!=ids.end()) visit(f);
                        }
                    };
                    if (vf&&clothFirst) incident(a,invalidId,[&](uint32_t f) { examine(f,b); });
                    else if (vf) incident(a,invalidId,[&](uint32_t g) { examine(b,g); });
                    else {
                        const auto clothEdge=clothFirst?a:b, bodyEdge=clothFirst?b:a;
                        incident(t.edgeA[clothEdge],t.edgeB[clothEdge],[&](uint32_t f) {
                            incident(t.edgeA[bodyEdge],t.edgeB[bodyEdge],[&](uint32_t g) { examine(f,g); });
                        });
                    }
                    if (masked&&!protectedByFace) return -1.;
                    const double low=std::min(band,dist*.5);
                    return low+(band-low)*std::min(age,4u)/4;
                };
                faceTree.refit(t,current,true,parallelFor);
                edgeTree.refit(t,current,true,parallelFor);
                auto batch=detectContacts(t,current,faceTree,edgeTree,queryRadius,.0005,false,
                    parallelFor,false,nullptr,nullptr,0,separationEpsilon,&policy);
                appendRestNearSelfBounds(t,current,faceTree,edgeTree,batch,parallelFor);
                batch.separationReserve=1e-6;
                batch.keepZeroGapReserve=true;
                fitCheckpoint();
                PreparedDat bounds;
                bounds.prepare(t,current,batch,.85,{},nullptr,parallelFor);
                auto previous=current;
                std::vector<std::vector<std::pair<uint32_t,unsigned>>> incidence(current.size());
                for (uint32_t i=0;i<stencils.size();++i) {
                    fitScanCheckpoint(i);
                    const auto ids=t.face(stencils[i].face);
                    for (unsigned k=0;k<3;++k) if (stencils[i].bary[k]>0) incidence[ids[k]].push_back({i,k});
                }
                Soa3 moves;
                moves.resize(current.size());
                constexpr double dt=1./120;
                const double stiffness=std::max(100000.,contactStiffness)*penalty;
                decltype(crossingPairs) next;
                bool accepted=false;
                for (unsigned retry=0;retry<4;++retry) {
                    const double sweepScale=1./double(1u<<retry);
                    for (unsigned sweep=0;sweep<4;++sweep) {
                        for (uint32_t color=0;color+1<t.colors.offsets.size();++color) {
                            auto block=[&](uint32_t i) {
                                const auto v=t.colors.ids[i];
                                moves.set(v,{});
                                if (!t.meshes[t.vertexMesh[v]].active || holdPin[v]) return;
                                const auto p=current.get(v);
                                const double inertia=masses[v]/(dt*dt);
                                auto h=Mat3::identity(inertia);
                                Vec3 force=(previous.get(v)-p)*inertia;
                                seams.block(v,current,force,h);
                                for (auto k=t.faces.offsets[v];k<t.faces.offsets[v+1];++k) {
                                    const auto f=t.faces.ids[k];
                                    const auto ids=t.face(f);
                                    const auto x=corners(current,ids);
                                    const unsigned corner=ids[0]==v?0:ids[1]==v?1:2;
                                    membraneBlock(material[f],x,corner,force,h);
                                    stretchRecoveryBlock(material[f],x,corner,1.5,force,h);
                                }
                                for (auto k=hinges.offsets[v];k<hinges.offsets[v+1];++k) {
                                    const auto e=hinges.ids[k];
                                    const std::array<uint32_t,4> ids{t.edgeA[e],t.edgeB[e],t.edgeOpp0[e],t.edgeOpp1[e]};
                                    const unsigned corner=unsigned(std::find(ids.begin(),ids.end(),v)-ids.begin());
                                    bendingBlock({current.get(ids[0]),current.get(ids[1]),current.get(ids[2]),current.get(ids[3])},
                                        restAngles[e],bendWeights[e],corner,force,h);
                                }
                                for (auto k=batch.participation.offsets[v];k<batch.participation.offsets[v+1];++k)
                                    contactBlock(batch.contacts[batch.participation.ids[k]],v,current,previous,dt,contactStiffness,force,h);
                                for (const auto& [index,corner]:incidence[v]) {
                                    const auto& s=stencils[index];
                                    const double deficit=s.plane-dot(s.exit,site(corners(current,t.face(s.face)),s.bary.data()));
                                    if (deficit<=0) continue;
                                    const double weight=stiffness*s.weight*faces.size()/area, beta=s.bary[corner];
                                    force+=s.exit*(deficit*weight*beta);
                                    h.addOuter(s.exit,s.exit,weight*beta*beta);
                                }
                                auto d=solvePositive(h,force);
                                const auto magnitude=length(d);
                                const double trust=(cleared?radius*.05:radius)*sweepScale;
                                if (magnitude>trust) d=d*(trust/magnitude);
                                d=bounds.project(v,p,d,nullptr,&h);
                                d=d*bounds.fraction(v,p,d);
                                for (unsigned trial=0;trial<=8;++trial) {
                                    if (elementPathFraction(t,current,current,v,d)==1) {
                                        moves.set(v,d);
                                        return;
                                    }
                                    d=d*.5;
                                }
                            };
                            const auto end=t.colors.offsets[color+1];
                            for (auto first=t.colors.offsets[color];first<end;first+=256) {
                                fitCheckpoint();
                                const auto last=std::min(first+256,end);
                                if (parallelFor&&last-first>=64) parallelFor(first,last,block);
                                else for (auto k=first;k<last;++k) block(k);
                                for (auto k=first;k<last;++k) {
                                    const auto v=t.colors.ids[k];
                                    current.set(v,current.get(v)+moves.get(v));
                                }
                            }
                        }
                    }
                    next=witnesses(current);
                    const bool protectedBody=std::all_of(next.begin(),next.end(),[&](const auto& pair) {
                        const auto& row=corridor[pair.cloth];
                        return std::binary_search(row.begin(),row.end(),pair.body);
                    });
                    if (protectedBody && validateSeed(t,current,why,1,parallelFor) &&
                        (!hasFrozen||validateWornExclusion(t,current,why,parallelFor))) {
                        accepted=true;
                        break;
                    }
                    ++receipt.rejectedSweeps;
                    current=previous;
                    receipt.reason=protectedBody?"protected surface: "+why:"unregistered body crossing";
                }
                if (!accepted) break;
                crossingPairs=next;
                lastMotion=0;
                for (const auto& m:t.meshes) if (m.active)
                    for (uint32_t v=m.vertexBegin;v<m.vertexEnd;++v)
                        lastMotion=std::max(lastMotion,length(current.get(v)-previous.get(v)));
                const uint32_t nextPairs=uint32_t(next.size());
                const double stretchCap=std::max(2.5,baseline.peak);
                const bool needFullScore=next.empty() || nextPairs==bestScore.pairs ||
                    (nextPairs<=incumbentPairs && nextPairs>=incumbentPairs*.99);
                Score measured;
                if (needFullScore) {
                    if (bestScore.burial>1e50 && nextPairs==bestScore.pairs)
                        bestScore=score(best,bestScore.pairs);
                    measured=score(current,nextPairs);
                } else {
                    measured.pairs=nextPairs;
                    measured.burial=1e100;
                    for (auto f:faces)
                        measured.peak=std::max(measured.peak,maximumStretch(material[f],corners(current,t.face(f))));
                }
                cleared=next.empty()&&measured.burial==0;
                fullBandSweeps=fullBand&&!driving&&cleared?fullBandSweeps+1:0;
                if (measured.peak<=stretchCap && (nextPairs<bestScore.pairs || (needFullScore && measured.key()<bestScore.key()))) {
                    best=current;
                    bestScore=measured;
                    receipt.bestPairs=measured.pairs;
                }
                const bool improved=nextPairs<incumbentPairs*.99 ||
                    (needFullScore && nextPairs<=incumbentPairs && measured.burial<incumbentBurial*.99);
                if (improved) {
                    incumbentPairs=nextPairs;
                    incumbentBurial=needFullScore?measured.burial:1e100;
                    stagnant=lowProgress=0;
                } else {
                    if (++lowProgress==3) {
                        penalty=std::min(64.,penalty*2);
                        lowProgress=0;
                    }
                    if (++stagnant>=20 && !crossingPairs.empty()) {
                        receipt.reason="body corridor stalled";
                        break;
                    }
                }
            }
        }
    } catch (const IntersectionRecoveryExpired&) {
        receipt.reason="body corridor deadline";
    }
    restore(original);
    diagnostic=originalDiagnostic;
    budget.beginCertification();
    const auto began=budget.now();
    // Private states never replace the scene. Only a completely scored,
    // structurally usable candidate can supersede the opening on cap.
    try {
        auto checked=auditFit(best);
        recoveryBestCheck=std::move(checked);
        recoveryBest=std::move(best);
    } catch (const IntersectionRecoveryExpired&) {
        receipt.reason="body corridor certification deadline";
    }
    receipt.certificationSeconds+=budget.elapsed(began);
    receipt.repairSeconds=std::max(0.,budget.elapsed(start)-receipt.certificationSeconds);
    receipt.endPairs=receipt.bestPairs;
    if (receipt.reason.empty()) receipt.reason="body corridor substep cap";
    return false;
}
}
