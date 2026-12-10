// SPDX-License-Identifier: Apache-2.0
// Own mesh-only recovery construction for S1.1. Deflation is outside DAT.
#include "VbdScene.h"
#include "SpeedProfile.h"
#include "Geometry.h"
#include "AnalyticCapsules.h"
#include "RecoveryWorkBudget.h"
#include "IntersectionRecovery.h"
#include <array>
namespace SansarClothFit {
VbdScene::WorkClock::time_point VbdScene::recoveryWorkTime() const {
    if(!recoveryClockForTesting)return fitWorkTime()-recoveryPresentationTime;
    return WorkClock::time_point(std::chrono::duration_cast<WorkClock::duration>(
        std::chrono::nanoseconds(recoveryClockForTesting(recoveryClockContext))));
}

bool VbdScene::recoveryBudgetAvailable(double pendingSeconds) {
    if(!recoveryBudgetActive_)return true;
    if(!std::isfinite(recoveryWorkSeconds)||recoveryWorkSeconds<=0)
        return fail(FitStatus::NumericFailure,"invalid recovery work budget");
    if(recoveryBudgetActive_&&recoveryWorkUsed_+pendingSeconds>=recoveryWorkSeconds)
        return fail(FitStatus::Stalled,"Fitting could not clear the full body in time; enlarge or move the garment and try again.");
    return true;
}
bool SurfaceCheck::improves(const SurfaceCheck& incumbent) const {
    // Without category information an incomplete audit cannot certify a move.
    if((!quality.auditComplete && !pendingMeasures) ||
       (!incumbent.quality.auditComplete && !incumbent.pendingMeasures))return false;
    struct Residual {
        FitMeasure measure;
        uint32_t SurfaceCheck::* count;
        double SurfaceCheck::* depth = nullptr;
    };
    static constexpr Residual residuals[]={
        {FitMeasure::Burial,&SurfaceCheck::inside,&SurfaceCheck::maxInsideDepth},
        {FitMeasure::BodyCrossing,&SurfaceCheck::bodyCrossings},
        {FitMeasure::SelfCrossing,&SurfaceCheck::selfCrossings},
        {FitMeasure::LayerCrossing,&SurfaceCheck::layerCrossings},
        {FitMeasure::Clearance,&SurfaceCheck::clearanceDeficits,&SurfaceCheck::maxDeficit},
        {FitMeasure::LayerOrder,&SurfaceCheck::orderViolations,&SurfaceCheck::maxOrderDepth},
        {FitMeasure::Seam,&SurfaceCheck::seamResiduals,&SurfaceCheck::maxSeamResidual},
        {FitMeasure::Pin,&SurfaceCheck::pinResiduals,&SurfaceCheck::maxPinResidual},
        {FitMeasure::Stretch,&SurfaceCheck::stretchResiduals,&SurfaceCheck::maxStretchResidual},
        {FitMeasure::ShellSign,nullptr}
    };
    bool better=false;
    for(const auto& residual:residuals) {
        const bool pending=isPending(residual.measure), priorPending=incumbent.isPending(residual.measure);
        if(pending && !priorPending)return false;
        if(priorPending)continue;
        if(residual.count) {
            if(this->*residual.count>incumbent.*residual.count)return false;
            better|=this->*residual.count<incumbent.*residual.count;
        }
        if(residual.depth) {
            const double prior=incumbent.*residual.depth;
            const double current=this->*residual.depth;
            // The peak-stretch guard must still reject material increases,
            // even below the warning threshold (legacy recovery relies on it).
            // A few parts per million of ordinary strain, however, must not
            // veto an otherwise measured crossing/clearance improvement.
            const double tolerance=residual.measure==FitMeasure::Stretch &&
                !stretchResiduals && !incumbent.stretchResiduals ? 1e-5*std::max(1.,prior) : 0.;
            if(!(current<=prior+tolerance))return false;
            better|=current<prior;
        }
    }
    return better;
}

const Soa3* VbdScene::considerRecoveryCandidate(const Soa3& candidate) {
    if(recoveryInput.size()!=positions.size())recoveryInput=onRequestedBody(positions);
    if(recoveryBest.size()!=positions.size()) {
        auto checked=auditFit(recoveryInput);
        recoveryBest=recoveryInput;
        recoveryBestCheck=std::move(checked);
    }
    auto full=onRequestedBody(candidate);
    if(recoveryCandidateObserverForTesting)
        recoveryCandidateObserverForTesting(recoveryCandidateContext,full.x.data(),full.y.data(),full.z.data(),full.size());
    try {validateElements(topology,full);} catch(const std::runtime_error&) {return nullptr;}
    auto check=auditFit(full);
    if(!check.improves(recoveryBestCheck))return nullptr;
    recoveryBest=std::move(full);
    recoveryBestCheck=std::move(check);
    return &recoveryBest;
}

bool VbdScene::retainUsableResult(bool workLimited, IntersectionRecoveryBudget* budget) {
    try {
        if(budget)budget->beginCertification();
        try {
            if(budget)budget->check();
            if (!intersectionRecoveryMetrics.attempts || recoveryBest.size()!=positions.size()) {
                for(const auto& candidate:recoveryCandidates)considerRecoveryCandidate(candidate);
                considerRecoveryCandidate(positions);
            }
        } catch (const IntersectionRecoveryExpired&) {
            workLimited=true;
            recoveryCapPhase="body intersection opening deadline";
        }
        auto best=std::move(recoveryBest);
        auto bestCheck=std::move(recoveryBestCheck);
        if(budget) {
            // The exact opening already passed structural admission. When an
            // audit expires, retain it or the last fully measured candidate.
            if(best.size()!=positions.size()) {
                best=std::move(recoveryInput);
                bestCheck={};
                bestCheck.quality.pending();
            }
        } else {
            std::string reason;
            if(!validateSeed(topology,best,reason,2,parallelFor))return fail(FitStatus::InvalidSurface,reason);
        }
        auto retained=snapshot(false);
        retained.positions=std::move(best);
        for(uint32_t v=0;v<retained.positions.size();++v)retained.velocity.set(v,{});
        retained.trajectory={};
        retained.status=FitStatus::Ready;
        restore(retained);
        trajectory.capture(topology,positions,staticNonSolidColliders);
        trajectory.initialize(positions);
        trajectory.acceptedProgress=trajectory.desiredProgress=1;
        residualFit=true;retainedWorkCap=workLimited;
        recoveryCandidates.clear();recoveryInput={};recoveryBest={};
        diagnostic={FitStatus::Ready,"","Best usable fit retained against the full collider"};
        finalCheck=std::move(bestCheck);
        if(workLimited)finalCheck.quality.workCapped();
        residualRequested=intersectionRecoveryEnabled && finalCheck.bodyCrossings &&
            !finalCheck.selfCrossings && !finalCheck.layerCrossings && !constructionPending() &&
            std::any_of(topology.meshes.begin(),topology.meshes.end(),
                        [](const auto& mesh) { return mesh.solid && !mesh.active; });
        return true;
    } catch(const std::exception& e) {
        return fail(FitStatus::InvalidSurface,e.what());
    }
}

bool VbdScene::recover() {
    SpeedScope profile(SpeedKernel::Recover);
    if(!cooked)return fail(FitStatus::InvalidSurface,"cook required after topology admission");
    if(std::none_of(topology.meshes.begin(),topology.meshes.end(),[](const auto& m){return m.active;}))
        return fail(FitStatus::InvalidSurface,"selected garment required");
    recoveryWorkUsed_=0;recoveryBudgetActive_=std::none_of(topology.meshes.begin(),topology.meshes.end(),
        [](const auto& mesh){return !mesh.active&&!mesh.solid;});
    recoveryCapPhase="";
    intersectionRecoveryMetrics={};
    const bool arbitrary=std::any_of(topology.arbitraryColliders.begin(),topology.arbitraryColliders.end(),
        [](const auto& collider){return bool(collider);});
    IntersectionRecoveryBudget corridorBudget(*this,intersectionRecoveryEnabled&&arbitrary&&
        capsules.empty()&&!constructionPending());
    RecoveryWorkScope work{*this,recoveryWorkUsed_,recoveryBudgetActive_};
    if(!recoveryBudgetAvailable() && diagnostic.status!=FitStatus::Stalled)return false;
    if(residualRequested)retireResidualEpoch();
    residualFit=false;retainedWorkCap=false;recoveryInput={};recoveryBest={};recoveryCandidates.clear();
    pushOutMetrics={};
    auto before = snapshot();
    recoveryBackup={};
    hasValidatedSnapshot=false;completedSteps=0;retryScale=1;recoveryIncrement=0;candidateCache.valid=false;
    try {
        surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
        if (!validator)
            return fail(FitStatus::SeedFailed, "independent surface validator required");
        for (uint32_t v = 0; v < pinStrength.size(); ++v)
            if (pinStrength[v] > 0 && pinFrames[v] == PinFrame::BodyAttached)
                if(std::none_of(attachments.begin(),attachments.end(),[&](const auto& a){return a.vertex==v;}))return fail(FitStatus::SeedFailed,
                            "body-attached correspondence/ramp not registered for this S1.1 scene", v);
        validateElements(topology, positions,trajectory.analytic());
        auto cloth = validator(topology, positions, positions, CheckPhase::Transformed);
        fitCheckpoint();
        ++metrics.checks;
        observations.push_back(cloth);
        std::string surfaceReason;
        const bool selfSeparated=validateSeed(topology,positions,surfaceReason,1,parallelFor,surfaceWorkspace.get());
        fitCheckpoint();
        Soa3 fullTarget = positions;
        if (trajectory.target.size() == positions.size())
            for (uint32_t v = 0; v < positions.size(); ++v)
                if (!topology.meshes[topology.vertexMesh[v]].active)
                    fullTarget.set(v, trajectory.target.get(v));
        SpeedScope targetProfile(SpeedKernel::AdmissionTarget);
        if(!validateSeed(topology,fullTarget,surfaceReason,2,parallelFor,surfaceWorkspace.get()))
            return fail(FitStatus::SeedFailed,"invalid target collider: "+surfaceReason);
        if(corridorBudget.active)recoveryInput=fullTarget;
        fitCheckpoint();
        trajectory.capture(topology, fullTarget,staticNonSolidColliders);
        if(!selfSeparated)return retainUsableResult(false,corridorBudget.active?&corridorBudget:nullptr);
        // Admission is an endpoint operation: unchanged cloth must exclude the
        // complete collider. Check the exact target before building any core.
        if(warmStartRecovery&&trajectory.vertices.size()<positions.size()&&
           (validateSeed(topology,fullTarget,surfaceReason,0,parallelFor,surfaceWorkspace.get())||
            validateTargetExclusion(topology,fullTarget,surfaceReason,parallelFor,surfaceWorkspace.get()))) {
            if(corridorBudget.active) {
                fitCheckpoint();
                auto certificate=validator(topology,fullTarget,fullTarget,CheckPhase::StrictFinal);
                ++metrics.checks;
                observations.push_back(certificate);
                if(!certificate.certifiesStrictEndpoint()) {
                    intersectionRecoveryMetrics.reason="warm endpoint refused: "+certificate.reason;
                    return retainUsableResult(false,&corridorBudget);
                }
                corridorBudget.check();
                finalCheck=std::move(certificate);
            }
            // Capsule-backed fitting handles remain compliant at the shortcut,
            // just as they do after ordinary capsule recovery.
            if(!capsules.empty())for(uint32_t v=0;v<pinStrength.size();++v)
                if(topology.meshes[topology.vertexMesh[v]].active&&pinFrames[v]==PinFrame::Adjustable)
                    pinStrength[v]=std::min(pinStrength[v],.95);
            bool hasBuyerHard=false;
            for(uint32_t v=0;v<pinStrength.size();++v)
                if(topology.meshes[topology.vertexMesh[v]].active&&pinBuyerHard[v]&&pinFrames[v]==PinFrame::Garment&&pinStrength[v]>=.999)
                    {hasBuyerHard=true;break;}
            if(hasBuyerHard) {
                surfaceWorkspace->update(topology,fullTarget);
                const auto& winding=surfaceWorkspace->winding(topology);
                const auto* field=winding.contactField();
                for(uint32_t v=0;v<pinStrength.size();++v) {
                    if(!topology.meshes[topology.vertexMesh[v]].active||!pinBuyerHard[v]||pinFrames[v]!=PinFrame::Garment||pinStrength[v]<.999)continue;
                    const auto target=pinTargets.get(v);
                    bool buried=false;
                    if(field) {
                        const auto sample=field->query(target);
                        if(sample.kind==BodyContactKind::Volume && sample.sign==BodyContactSign::Inside)buried=true;
                        else if(sample.face!=invalidId && sample.kind==BodyContactKind::Shell && field->isOrientedShell(sample.component) && sample.unsignedDistance<.08) {
                            const auto oriented=field->sampleFaceOriented(sample.face,target);
                            if(length(oriented.normal)>=.5 && dot(target-oriented.point,oriented.normal)<-1e-9)buried=true;
                        }
                        for(uint32_t m=0;m<topology.meshes.size();++m)
                            if(topology.meshes[m].solid&&!topology.arbitraryCollider(m)&&winding.inside(target,m))buried=true;
                    } else buried=winding.insideAny(target);
                    if(buried)pinTargets.set(v,fullTarget.get(v));
                }
            }
            positions=fullTarget;trajectory.initialize(fullTarget);
            trajectory.acceptedProgress=trajectory.desiredProgress=1;
            if(!corridorBudget.active) {
                observations.push_back(validator(topology,positions,positions,CheckPhase::Seed));++metrics.checks;
            }
            diagnostic={FitStatus::Ready,"","warm seed already separated on exact target"};
            validatedSnapshot=snapshot();
            if(corridorBudget.openingExpired())throw IntersectionRecoveryExpired{};
            hasValidatedSnapshot=true;
            return true;
        }
        targetProfile.stop();
        recoveryInput=fullTarget;
        if(corridorBudget.active)intersectionRecoveryMetrics.admissionSeconds=corridorBudget.elapsed(corridorBudget.started);
        // Exact-target warm admission precedes all private recovery setup.
        if(pushOutRecoveryEnabled){
            struct RestorePushOut {
                VbdScene& scene;
                double seconds=scene.pushOutWorkSeconds;
                uint32_t substeps=scene.pushOutSubstepCap;
                decltype(scene.pushOutCandidate) candidate=std::move(scene.pushOutCandidate);
                ~RestorePushOut() {
                    scene.pushOutWorkSeconds=seconds;
                    scene.pushOutSubstepCap=substeps;
                    scene.pushOutCandidate=std::move(candidate);
                }
            } restore{*this};
            if(recoveryBudgetActive_)pushOutWorkSeconds=std::min(restore.seconds,std::max(1e-9,recoveryWorkSeconds-work.elapsed()));
            const auto legacyStarted=corridorBudget.active?corridorBudget.now():IntersectionRecoveryBudget::Time{};
            bool legacyAllowed=true;
            if(corridorBudget.active) {
                pushOutWorkSeconds=std::min(pushOutWorkSeconds,corridorBudget.beginLegacy());
                pushOutSubstepCap=std::min(pushOutSubstepCap,IntersectionRecoveryBudget::legacySteps);
                legacyAllowed=pushOutWorkSeconds>0;
            }
            pushOutCandidate=[this](const Soa3& candidate) {
                // The helper must be able to roll back even if it cannot copy
                // optional fallback candidates under memory pressure.
                try { if(recoveryCandidates.size()<6)recoveryCandidates.push_back(candidate); }
                catch(const std::bad_alloc&) {}
            };
            const bool admitted=legacyAllowed&&pushOutRecovery();
            if(corridorBudget.active)intersectionRecoveryMetrics.legacySeconds=corridorBudget.elapsed(legacyStarted);
            if(admitted){recoveryCandidates.clear();recoveryInput={};return true;}
        }
        if(corridorBudget.active&&!trajectory.vertices.empty()) {
            corridorBudget.beginRepair(pushOutMetrics.substeps);
            if(repairBodyIntersections(fullTarget,corridorBudget)) {
                recoveryCandidates.clear();recoveryInput={};recoveryBest={};
                return true;
            }
            // A deliberately short legacy handoff is not itself a work cap.
            // But if the actual configured cap was exhausted and the corridor
            // cannot repair (e.g. protected frozen cloth), retain that limit.
            const bool workLimited=corridorBudget.exhausted() ||
                (pushOutMetrics.substeps>=pushOutSubstepCap &&
                 pushOutMetrics.reason.find("push-out substep cap")==0);
            if(workLimited)recoveryCapPhase="body intersection corridor";
            return retainUsableResult(workLimited,&corridorBudget);
        }
        if(!recoveryBudgetAvailable(work.elapsed())) {
            recoveryCapPhase=pushOutMetrics.attempted?"push-out / recovery budget":"target admission / recovery budget";
            return retainUsableResult(true);
        }
        // Custom body proposals and unfinished panels stay on the exact surface.
        if((arbitrary || (pushOutRecoveryEnabled&&capsules.empty()) || constructionPending()) &&
           !trajectory.vertices.empty()) {
            const bool capped=pushOutMetrics.reason.find("cap")!=std::string::npos;
            if(capped)recoveryCapPhase="push-out / private limit";
            return retainUsableResult(capped);
        }
        auto warmSeed=[&]() {
            SpeedScope warmProfile(SpeedKernel::WarmAdmission);
            if(!warmStartRecovery)return true;
            const auto base=positions;
            auto at=[&](double p) {
                trajectory.acceptedProgress=trajectory.desiredProgress=p;
                std::fill(trajectory.progress.begin(),trajectory.progress.end(),p);
                trajectory.desired=trajectory.progress;
                positions=base;
                for(auto v:trajectory.vertices)
                    positions.set(v,trajectory.seed.get(v)*(1-p)+trajectory.target.get(v)*p);
            };
            double low=trajectory.acceptedProgress,high=1;std::string why;
            // The admitted core is the valid lower bound. Keep its original
            // trajectory parameterization; only the accepted progress changes.
            if(warmAdmissionBisections<1||warmAdmissionBisections>7)throw std::runtime_error("invalid warm admission bisections");
            for(unsigned i=0;i<warmAdmissionBisections;++i) {
                fitCheckpoint();
                if(!recoveryBudgetAvailable(work.elapsed()))return false;
                double p=(low+high)*.5;at(p);bool valid=false;
                try {
                    valid=trajectory.analytic()?validateCapsuleSeed(topology,positions,trajectory.currentCapsules(),why,parallelFor,surfaceWorkspace.get())
                                               :validateSeed(topology,positions,why,0,parallelFor,surfaceWorkspace.get());
                } catch(const std::exception&) { valid=false; }
                if(valid)low=p;else high=p;
            }
            at(low);
            observations.push_back(validator(topology,positions,positions,CheckPhase::Seed));++metrics.checks;
            diagnostic.message+="; warm seed progress "+std::to_string(low)+" ("+std::to_string(warmAdmissionBisections)+" bisections)";
            primeRecoveryBounds();
            return true;
        };
        auto admitProxy=[&](const char* capPhase) {
            if(!warmSeed() || !recoveryBudgetAvailable(work.elapsed())) {
                recoveryCapPhase=capPhase;
                return retainUsableResult(true);
            }
            // Establish the first full-body preview on the solver path. A
            // status or render readback can arrive before the first step.
            if(trajectory.enabled && !trajectory.exact())considerRecoveryCandidate(positions);
            if(!recoveryBudgetAvailable(work.elapsed())) {
                recoveryCapPhase=capPhase;
                return retainUsableResult(true);
            }
            validatedSnapshot=snapshot();hasValidatedSnapshot=true;
            return true;
        };
        if (!capsules.empty()) {
            SpeedScope coreProfile(SpeedKernel::AdmissionCore);
            Soa3 proxy=deriveCapsuleCore(topology,fullTarget,capsules,trajectory,false,parallelFor,surfaceWorkspace.get());
            std::string reason;
            if(!validateCapsuleSeed(topology,positions,capsules,reason,parallelFor,surfaceWorkspace.get()))
                return retainUsableResult(false);
            if(!recoveryBudgetAvailable(work.elapsed())) {
                recoveryCapPhase="capsule proxy / recovery budget";
                return retainUsableResult(true);
            }
            // Each target facet is enclosed in one capsule. Their set union is
            // exact at initialization, convex per primitive throughout growth,
            // and conservatively covers the immutable body/lower targets at 1.
            // No bridge facet of the mapped driver array enters collision work.
            trajectory.capsuleSeed=capsules;
            trajectory.capsuleTargetRadius=capsuleEnvelope(topology,fullTarget,capsules,parallelFor);
            positions=proxy;trajectory.initialize(proxy);idleSteps=0;
            if(!recoveryBudgetAvailable(work.elapsed())) {
                recoveryCapPhase="capsule proxy / recovery budget";
                return retainUsableResult(true);
            }
            auto observed=validator(topology,positions,positions,CheckPhase::Seed);
            observations.push_back(observed);++metrics.checks;
            // A certified separated cage can replace the primitive union
            // during initialization. Their union excludes cloth because both
            // complete representations independently exclude it; no swept
            // interpolation of invalid bridge facets is claimed. This avoids
            // growing circular envelopes across real anatomical voids.
            coreProfile.stop();
            SpeedScope cageProfile(SpeedKernel::AdmissionCage);
            for(unsigned proposal=0;proposal<84;++proposal) {
                fitCheckpoint();
                if(!recoveryBudgetAvailable(work.elapsed())) {
                    recoveryCapPhase="capsule proxy / recovery budget";
                    return retainUsableResult(true);
                }
                if(proposal==42)proxy=deriveCapsuleCore(topology,fullTarget,capsules,trajectory,true,parallelFor,surfaceWorkspace.get());
                double retained=1-.05*(proposal%21);Soa3 candidate=positions;
                const auto& core=proposal%42<21?proxy:trajectory.nearestCore;
                for(auto v:trajectory.vertices)candidate.set(v,core.get(v)*(1-retained)+fullTarget.get(v)*retained);
                bool valid=false;
                try{valid=validateSeed(topology,candidate,reason,0,parallelFor,surfaceWorkspace.get());}catch(const std::exception& e){reason=e.what();}
                if(!valid)continue;
                positions=candidate;trajectory.cageHandoff=true;trajectory.cageRetainedFraction=retained;
                // Preserve the original core -> target parameterization for
                // warm admission. An already retained cage is not progress 0.
                trajectory.initialize(warmStartRecovery?core:candidate);
                trajectory.cageProgressFromCore=warmStartRecovery;
                if(warmStartRecovery) {
                    trajectory.acceptedProgress=trajectory.desiredProgress=retained;
                    std::fill(trajectory.progress.begin(),trajectory.progress.end(),retained);
                    trajectory.desired=trajectory.progress;
                }
                observed=validator(topology,positions,positions,CheckPhase::Seed);
                observations.push_back(observed);++metrics.checks;break;
            }
            cageProfile.stop();
            if(!recoveryBudgetAvailable(work.elapsed())) {
                recoveryCapPhase="capsule proxy / recovery budget";
                return retainUsableResult(true);
            }
            bool frozenShell=false;for(const auto& mesh:topology.meshes)frozenShell|=!mesh.active&&!mesh.solid;
            // Worn items stay at their exact endpoint. Require a separated
            // physical mesh cage so every recovery epoch includes their real
            // facets; an analytic body-only epoch would omit those obstacles.
            if(staticNonSolidColliders&&frozenShell&&!trajectory.cageHandoff) {
                return retainUsableResult(false);
            }
            if(!trajectory.cageHandoff&&!frozenShell) {
                // An enclosing circular envelope overfills anatomical voids.
                // Keep every analytic intermediate inside immutable skin. The
                // exact mesh still needs the existing owned exclusion handoff.
                auto inscribed=capsuleInscribedRadii(topology,fullTarget,trajectory.capsuleSeed);
                for(unsigned i=0;i<inscribed.size();++i)
                    trajectory.capsuleTargetRadius[i]=std::min(trajectory.capsuleTargetRadius[i],inscribed[i]);
                trajectory.targetContainedCapsules=true;
                if(!recoveryBudgetAvailable(work.elapsed())) {
                    recoveryCapPhase="capsule proxy / recovery budget";
                    return retainUsableResult(true);
                }
            }
                // Adjustable fixture anchors are fitting handles, not locked
                // world constraints. Relocate penetrating handles to the exact
                // target exterior; DAT still truncates their actual motion.
                // Their original targets remain in the reversible pre-pass.
                Bvh targetTree;targetTree.build(topology,fullTarget,false);
                unsigned moved=0;
                for(uint32_t v=0;v<pinStrength.size();++v)if(topology.meshes[topology.vertexMesh[v]].active&&pinStrength[v]>0&&pinFrames[v]==PinFrame::Adjustable) {
                    pinStrength[v]=std::min(pinStrength[v],.95);
                    Vec3 p=pinTargets.get(v),foot{},normal{};double best=.25,gap=0;Aabb box;box.add(p);
                    targetTree.query(box.expanded(.25),[&](uint32_t f){if(!topology.meshes[topology.faceMesh[f]].solid)return;
                        auto ids=topology.face(f);auto q=closestTriangle(p,fullTarget.get(ids[0]),fullTarget.get(ids[1]),fullTarget.get(ids[2])).point;
                        double dis=length(p-q);if(dis<best){best=dis;foot=q;normal=unit(cross(fullTarget.get(ids[1])-fullTarget.get(ids[0]),fullTarget.get(ids[2])-fullTarget.get(ids[0])));
                            gap=topology.meshes[topology.vertexMesh[v]].halfThickness+topology.meshes[topology.faceMesh[f]].halfThickness+.008;}
                    });
                    if(best<.25&&dot(p-foot,normal)<gap){pinTargets.set(v,foot+normal*gap);++moved;}
                }
                diagnostic={FitStatus::Ready,"","exact analytic capsule-union seed; target-contained regional radii"};
                if(frozenShell)diagnostic.message="exact analytic capsule-union seed; conservative layered envelopes";
                if(trajectory.cageHandoff)diagnostic.message="analytic-union initialization; cloth-separated mesh core handoff; retained fraction "+std::to_string(trajectory.cageRetainedFraction);
                diagnostic.message+="; exterior adjustable anchors "+std::to_string(moved);
                return admitProxy("capsule proxy / recovery budget");
        }
        auto full = validator(topology, fullTarget, fullTarget, CheckPhase::Target);
        ++metrics.checks;
        observations.push_back(full);
        if(!validateSeed(topology,fullTarget,surfaceReason,2))
            return fail(FitStatus::SeedFailed,"invalid target collider: "+surfaceReason);
        auto seedCheck = validator(topology, positions, fullTarget, CheckPhase::Seed);
        ++metrics.checks;
        observations.push_back(seedCheck);
        if (validateSeed(topology,fullTarget,surfaceReason)) {
            positions = fullTarget;
            trajectory.initialize(fullTarget);
            trajectory.acceptedProgress = trajectory.desiredProgress = 1;
            diagnostic = {FitStatus::Ready, "", "already separated on exact target"};
            validatedSnapshot=snapshot();hasValidatedSnapshot=true;
            return true;
        }
        Soa3 core = deriveAxialCore(topology, trajectory.target);
        // Bounded increasingly deflated proposals. Every proposal retains
        // full original target topology. No vertex-only seed acceptance.
        std::string reason;
        for (uint32_t proposal = 0; proposal < 28; ++proposal) {
            fitCheckpoint();
            if(!recoveryBudgetAvailable(work.elapsed())) {
                recoveryCapPhase="inner-core search / recovery budget";
                return retainUsableResult(true);
            }
            static constexpr double amounts[] = {.08, .16, .24, .32, .40, .48, .56,
                                                 .64, .72, .80, .88, .94, .97, .99};
            double amount = amounts[proposal % 14];
            Soa3 proxy = positions;
            if (proposal >= 14)
                for (auto v : trajectory.vertices)
                    proxy.set(v, trajectory.target.get(v) * (1 - amount) + core.get(v) * amount);
            else
                proxy = deriveInnerOffsetCore(topology, trajectory.target, .12 * amount);
            // The mesh-only cold path follows the same static-worn contract.
            // Its offset proposal may move body vertices, never worn geometry.
            if(staticNonSolidColliders)for(const auto& mesh:topology.meshes)if(!mesh.active&&!mesh.solid)
                for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)proxy.set(v,fullTarget.get(v));
            try {
                validateElements(topology, proxy);
            } catch (const std::exception&) {
                continue;
            }
            auto containment = validator(topology, trajectory.target, proxy, CheckPhase::CoreContainment);
            ++metrics.checks;
            observations.push_back(containment);
            auto valid = validator(topology, positions, proxy, CheckPhase::Seed);
            ++metrics.checks;

            observations.push_back(valid);
            if (!validateSeed(topology,proxy,surfaceReason))
                continue;
            if (!validateCoreContainment(topology,trajectory.target,proxy,surfaceReason))
                continue;
            positions = proxy;
            trajectory.initialize(proxy);
            idleSteps = 0;
            diagnostic = {FitStatus::Ready, "", "owned surface/containment validated inner-core seed; oracle observed"};
            return admitProxy("inner-core search / recovery budget");
        }
        return retainUsableResult(false);
    } catch (const FitWorkDiscarded&) {
        // Reuse the pre-pass backup. Unwind with checkpoints disabled so that
        // the caller can immediately Reset or start a placement on this scene.
        auto* prior=fitWork;
        struct RestoreCheckpoint {
            FitWorkCheckpoint* prior;
            ~RestoreCheckpoint(){fitWork=prior;}
        } checkpoints{prior};
        fitWork=nullptr;
        restore(before);
        throw;
    } catch (const IntersectionRecoveryExpired&) {
        restore(before);
        recoveryCapPhase="body intersection opening deadline";
        if(recoveryInput.size()!=positions.size())
            return fail(FitStatus::Stalled,"body intersection opening deadline during exact admission");
        return retainUsableResult(true,&corridorBudget);
    } catch (const CapsuleRecoveryUnavailable&) {
        return retainUsableResult(false);
    } catch (const std::exception& e) {
        restore(before);
        return fail(FitStatus::SeedFailed, e.what());
    }
}
} // namespace SansarClothFit
