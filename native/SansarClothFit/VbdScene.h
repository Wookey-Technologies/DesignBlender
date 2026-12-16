// SPDX-License-Identifier: Apache-2.0
// Changed for DesignBlender: triangle fabrics and rest-area support; see native/README.md.
#pragma once
#include "../elastic.h"
#include "BodyContactField.h"
#include "BodyTrajectory.h"
#include "FabricModel.h"
#include "PlanarDat.h"
#include "SurfaceValidation.h"
#include <chrono>
#include <deque>
#include <memory>
namespace SansarClothFit {
constexpr double cMinOpenPlacementScale = 0.05;
enum class PinFrame : uint8_t { Adjustable, WorldLocked, BodyAttached, Garment };
enum class FitStatus {
    Preview,
    Ready,
    Running,
    TargetReached,
    InvalidTransform,
    InvalidSurface,
    SeedFailed,
    Stalled,
    QualityRefusal,
    NumericFailure
};
struct Diagnostic {
    FitStatus status = FitStatus::Preview;
    std::string region, message;
    uint32_t vertex = invalidId;
};
struct FitMetrics {
    uint64_t epochs = 0, checks = 0, limited = 0, uncertified = 0;
    uint64_t dynamicIterations = 0;
    uint64_t boundRefreshes = 0, boundHits = 0;
    uint64_t detectionReuses = 0;
    uint64_t invalidBoundEpochs = 0, safetyCheckpoints = 0;
    uint32_t epochBoundHits = 0, peakEpochBoundHits = 0;
    uint64_t planeHits = 0, radiusHits = 0;
    uint64_t toolPlaneHits = 0, toolRadiusHits = 0, guessBacktracks = 0;
    uint32_t peakContacts = 0, peakCandidates = 0, crossings = 0;
    uint32_t currentContacts = 0, currentCandidates = 0, preparedPlanes = 0;
    double maxStep = 0, maxSpeed = 0;
    uint32_t capsuleBlockingFace = invalidId, capsuleBlockingRegion = invalidId;
    double capsuleSupportMargin = 0;
    double recoveryAcceptedFraction = 1, clothAcceptedFraction = 1;
};
enum class SettleVerdict { Dynamic, PendingWindow, Settled, Slow, DatLocked, WorkCap };
struct SettleMetrics {
    SettleVerdict verdict = SettleVerdict::Dynamic;
    double forceP95 = 0, forceMax = 0, reactionMax = 0, energyRelativeChange = 0;
    double windowPositionChange = 0, windowMaxSpeed = 0, seconds = 0;
    uint32_t steps = 0, datLimitedVertices = 0, freeVertices = 0;
    uint32_t pcgIterations = 0, backtracks = 0, fallbacks = 0, noOps = 0, rejectedDatLimits = 0;
    double linearRelativeResidual = 0, acceptedFraction = 0, frozenWork = 0, contactRefreshEnergy = 0;
    double trustScale = 100;
    bool sparsePreconditioner = false;
    uint64_t matrixContributions = 0;
    double forceMaxN = 0, forceL2N = 0, forceDensityMax = 0;
    std::array<double,7> forceComponentL2N{}; // membrane,seam,bend,normal,friction,attachment,gravity
    std::string linearStatus;
};
struct Transform {
    Mat3 rotation = Mat3::identity();
    Vec3 scale{1, 1, 1}, translation{}, pivot{};
};
struct BodyAttachment {
    uint32_t vertex, face;
    std::array<double,3> bary;
    double normalOffset;
    // Orientation of the volume face, or the shell side witnessed at attach
    // time, relative to the authored triangle order.
    int8_t normalSide = 1;
    bool operator==(const BodyAttachment& a) const {
        return vertex==a.vertex && face==a.face && bary==a.bary &&
            normalOffset==a.normalOffset && normalSide==a.normalSide;
    }
};
inline Vec3 bodyAttachmentTarget(const BodyAttachment& anchor,const Topology& topology,const Soa3& body) {
    const auto ids=topology.face(anchor.face);
    Vec3 target{};
    for(unsigned k=0;k<3;++k)target+=body.get(ids[k])*anchor.bary[k];
    const auto n=cross(body.get(ids[1])-body.get(ids[0]),body.get(ids[2])-body.get(ids[0]));
    // The registered path retains its original unit() and multiplication.
    if(!topology.arbitraryCollider(topology.faceMesh[anchor.face]))return target+unit(n)*anchor.normalOffset;
    const double magnitude=std::hypot(n.x,n.y,n.z);
    if(magnitude>0)target+=(n/magnitude)*(anchor.normalSide*anchor.normalOffset);
    return target;
}
struct PinIssue {
    uint32_t vertex;
    FitWarningCode code;
    double distance;
    uint32_t primitive = invalidId, other = invalidId;
    bool operator==(const PinIssue& p) const {
        return vertex==p.vertex && code==p.code && distance==p.distance && primitive==p.primitive && other==p.other;
    }
};
struct SceneTopologyState;
struct SceneSnapshot {
    Soa3 positions, rest, velocity, pinTargets;
    BodyTrajectory trajectory;
    std::vector<double> pinStrength;
    std::vector<PinFrame> pinFrames;
    FitStatus status = FitStatus::Preview;
    std::vector<BodyAttachment> attachments;
    std::vector<BoneCapsule> capsules;
    double seamProgress = 0;
    std::vector<Vec3> seamDifferences;
    std::vector<TriangleChart> charts;
    bool quasiStatic = false;
    Soa3 frictionReference;
    std::vector<std::array<Vec3,3>> panelRest;
    double recoveryIncrement = 0;
    bool requireWornLayerOrder = true; // restored with reset/private recovery state
    std::shared_ptr<const SceneTopologyState> topologyState;
    bool constructionPending = false;
    double constructionSeconds = 0;
    uint32_t constructionSteps = 0;
    std::vector<PinIssue> pinIssues;
    std::vector<uint8_t> pinBuyerHard;
};
struct ResidualEpochKey {
    uint64_t id = 0, maskGeneration = 0, contactEpoch = 0;
    bool operator==(const ResidualEpochKey& other) const {
        return id==other.id && maskGeneration==other.maskGeneration && contactEpoch==other.contactEpoch;
    }
};
struct ResidualCheckpoint {
    ResidualEpochKey key;
    SceneSnapshot scene;
    bool matches(ResidualEpochKey, const SceneSnapshot&) const;
};
struct ResidualBodyMask {
    uint64_t generation = 0;
    Bvh body;
    std::vector<std::vector<uint32_t>> pairs;
    bool allows(uint32_t cloth, uint32_t solid) const;
};
struct ParticleMap {
    std::vector<uint32_t> originalToParticle; // Global solver IDs, original order.
    std::vector<Triangle> originalTriangles;
    uint32_t weldedPairs = 0;
};
// Shared immutable topology epochs make pre-construction reset/rollback valid
// after a physical seam closure changes the number of solver particles.
struct SceneTopologyState {
    Topology topology;
    std::vector<ParticleMap> maps;
    SeamModel seams;
    std::vector<double> folds;
};
struct PushOutMetrics {
    struct Progress { uint32_t step, inside, bodyFaces, wornPairs; double exitDepth; };
    std::vector<Progress> progress;
    struct VertexProgress { uint32_t vertex, bodyUnsafe, wornUnsafe, frozen; Vec3 point, drive; double proposal, movement, dat, element, pin; };
    std::vector<VertexProgress> vertices;
    struct WornSideFallback { uint32_t step, clothFace, wornFace; int side; };
    uint32_t wornWitnessesStart = 0, wornWitnessesEnd = 0;
    uint32_t clothUnderLayerStart = 0, clothUnderLayerEnd = 0;
    std::vector<WornSideFallback> wornSideFallbacks;
    bool attempted = false, admitted = false, clean = false, pinsRestored = false;
    uint32_t substeps = 0, epochs = 0, reuses = 0, classifications = 0, infeasiblePins = 0;
    uint32_t attempts = 0, firstSubsteps = 0;
    double firstSeconds = 0;
    std::string firstReason;
    double seconds = 0, peakStretch = 1, seedStretch = 1, stretchLimit = 4;
    uint32_t seedStretchFace = invalidId, seedFacesAbove4 = 0;
    Vec3 seedStretchPoint{};
    static double growthLimit(double seed) { return std::min(20.,std::max(4.,seed*1.5)); }
    bool stretchExceeded(double current) const { return !std::isfinite(current)||current>stretchLimit; }
    // Wall time at serial phase boundaries; excludes observer/deferred audits.
    double treeMs = 0, orientationMs = 0, underLayerMs = 0;
    double classifyMs = 0, witnessMs = 0, featureMs = 0, detectionMs = 0, datMs = 0, solveMs = 0;
    uint32_t staticBuilds = 0, staticReuses = 0;
    double preSubstepMs = 0;
    double handoffMs = 0; // inclusive of final under-layer diagnostic and certificates
    double handoffOwnedMs = 0, handoffOracleMs = 0, handoffResumeMs = 0;
    std::string reason;
};
using ParallelFor = std::function<void(uint32_t, uint32_t, const std::function<void(uint32_t)>&)>;
class IntersectionRecoveryBudget;
struct IntersectionRecoveryMetrics {
    uint32_t attempts = 0, substeps = 0, patches = 0, migrations = 0, rejectedSweeps = 0;
    uint32_t startPairs = 0, bestPairs = 0, endPairs = 0;
    double admissionSeconds = 0, legacySeconds = 0, repairSeconds = 0, certificationSeconds = 0;
    bool admitted = false;
    std::string reason;
};
// Opt-in harness evidence. Components share the actual modified Newton block,
// displacement cap and scalar DAT fraction. With active fabric recovery,
// intended/accepted additionally expose the contact projection of that sum.
struct BlockTrace {
    double rawDatFraction = 1, datSlack = 0, datRemaining = 0, datApproach = 0;
    uint32_t datCause = 0, datPlaneCount = 0;
    double datSupportGap = 0, datReserve = 0;
    uint32_t datSource = invalidId; // 0 self, 1 solid body, 2 worn, 3 analytic/sewing
    Vec3 datNormal{};
    struct Pair { Contact contact; Vec3 force, move; double distance; };
    uint32_t vertex = invalidId, iteration = 0, color = 0;
    Vec3 before, intended, accepted;
    double datFraction = 1;
    std::array<Vec3,7> forces{}, moves{}; // inertia,seam,recovery guide,membrane,contact,bend,attachment
    std::vector<Pair> contacts;
};
class VbdScene {
  public:
    Topology topology;
    std::vector<ParticleMap> particleMaps;
    bool fitSewnSeams = true; // Disable only for authoring sewing controls.
    static constexpr double coincidentSeamTolerance = .010;
    static constexpr double constructionWeldTolerance = .001;
    bool weldConstructedSeams(double finishGap = 0);
    bool constructionPending() const { return constructionPending_; }
    std::function<bool()> constructionWeldAllowed; // Adapter keeps active grab IDs stable until release.
    std::function<void()> constructionWeldObserver; // Harness observation before normal body admission.
    std::function<void()> updateSoftPins; // Refresh coupled soft targets before each parallel color.
    std::vector<std::pair<uint32_t, uint32_t>> coupledPinGroups;
    std::vector<double> coupledPinStrength; // Internal springs do not resist shared cloth translation.
    std::vector<Vec3> uncoupledPinTargets;
    std::function<void(const ContactBatch&,const Soa3&)> constructionWeldBlockedObserver;
    uint32_t constructionSteps = 0;
    double constructionSeconds = 0;
    uint32_t particle(uint32_t mesh, uint32_t original) const { return particleMaps.at(mesh).originalToParticle.at(original); }
    std::vector<Vec3> expand(uint32_t mesh, const Soa3& values) const;
    SeamModel seams;
    Soa3 positions, rest, velocity, pinTargets;
    std::vector<double> masses, pinStrength;
    std::vector<DesignBlender::ElasticSegment> elasticSegments;
    std::vector<std::vector<DesignBlender::ElasticNeighbor>> elasticNeighbors;
    double elasticRestScale = 1;
    void cookElastics();
    void elasticBlock(uint32_t, Vec3&, Mat3&) const;
    double elasticEnergy(const Soa3&) const;
    uint32_t pieceLoadMesh = invalidId;
    std::vector<int32_t> triangleLayers;
    std::vector<double> trianglePressures, layerStiffness;
    Soa3 pressureForces, layerTargets;
    std::vector<Vec3> layerGuideNormals; // Frozen for one step. Zero keeps ordinary layer recovery.
    void preparePieceLoads();
    void pieceLoadBlock(uint32_t, Vec3&, Mat3&) const;
    double pieceLoadEnergy(uint32_t, Vec3) const;
    double pieceLoadEnergy(const Soa3&) const;
    std::vector<PinFrame> pinFrames;
    std::vector<uint8_t> pinBuyerHard;
    std::vector<BodyAttachment> attachments;
    BodyTrajectory trajectory;
    SurfaceValidator validator;
    bool animatedBody = false;
    bool animatedCloth = false;
    uint32_t animationRefusals = 0;
    Soa3 animationDisplacement;
    void acceptAnimationPose(const Soa3&, unsigned subdivision = 0);
    // Harness-only observer receives every actual publication chord. Never gates.
    SurfaceValidator updateObserver;
    std::function<void(const BlockTrace&)> blockObserver; // serial, diagnostic only
    std::function<void(uint32_t, double)> iterationObserver; // opt-in requested move residual, meters
    std::function<void(const ContactBatch&, const Soa3&, const DatResult&)> bodyObserver;
    std::vector<uint32_t> contactTraceVertices; // opt-in per-pair block evidence
    // Observation only. Runtime publication uses finite/element and DAT checks.
    uint32_t oracleEpochInterval = 0;
    uint32_t safetyStepInterval = 50; // owned surface/inside oracle checkpoints
    uint64_t safetyRollbacks = 0;
    std::vector<SurfaceCheck> observations;
    std::vector<BoneCapsule> capsules;
    Soa3 rejectedSeed; // diagnostic only; never published to collision epochs
    ParallelFor parallelFor;
    BoundMode boundMode = BoundMode::Planar;
    bool leanContactEpochs = true; // diagnostic A/B; planar dynamic path
    bool dynamicSafetyChecks = false; // exact mesh dynamics; admission/final gates stay synchronous
    bool recoverySafetyChecks = false; // core mesh growth uses admission/exact-arrival gates
    double recoveryBodyRetryRatio = .5; // refresh stale body bounds below this accepted/requested ratio
    double recoveryClothRatio = .7; // adaptive increment threshold for retained-epoch cloth proposals
    bool lazyDynamicDetection = true; // retain the scheduled epoch through all colors
    bool shareFixedContactQueries = true; // identical immutable points retain all original records
    bool pruneFixedContactBroadphase = true; // redundant fixed pairs remain certified by the original ball
    uint32_t dynamicDetectionSteps = 16; // exact mesh dynamics: maximum steps per detection epoch; 1 disables reuse
    uint32_t wornDetectionSteps = 16; // same bounded epoch as body; validity/pressure can refresh sooner
    double wornDetectionThreshold = .2; // earlier force/certificate refresh preserves P16 fabric recovery
    double dynamicDetectionThreshold = .8; // unique DAT-hit fraction; recovery keeps contactEpochThreshold
    double contactEpochThreshold = .05; // fraction of active vertices hit per color
    Diagnostic diagnostic;
    std::string lastPathRefusal; // owned certificate diagnostic, never oracle gating
    FitMetrics metrics;
    // Optional harness audit of the previous certificate, before refresh.
    std::function<void(const PreparedDat&, const ContactBatch&, bool, bool)> detectionObserver;
    std::function<void(const PreparedDat&, const ContactBatch&)> preparedObserver; // fresh epoch evidence only
    std::function<void(const std::vector<uint8_t>&,const PreparedDat&,const ContactBatch&)> pressureObserver; // observation only
    SettleMetrics settleMetrics;
    std::vector<uint8_t> lastDatLimited; // accepted outer-step proposal diagnostics
    bool quasiStatic = false;
    double settleWorkSeconds = 8, settleForceFloor = 1e-6;
    bool cacheStaticStructure = true; // diagnostic A/B retains the same tangent values
    double staticCurvatureDamping = 0; // dimensionless trust curvature; force/objective unchanged
    bool recoveryGuides = false; // optional external construction energies; off at exact target
    bool adaptiveRecovery = true;
    bool warmStartRecovery = true; // owned-valid uniform trajectory seed; diagnostic A/B switch
    bool pushOutRecoveryEnabled = true; // fixed exact-solid attempt before unchanged homotopy
    bool intersectionRecoveryEnabled = true;
    IntersectionRecoveryMetrics intersectionRecoveryMetrics;
    uint32_t pushOutSubstepCap = 450; // legacy body attempt: 150; surface retry: configured cap, at most 900
    double pushOutWorkSeconds = 120;
    using WorkClock = std::chrono::steady_clock;
    using WorkTime = int64_t (*)(void*) noexcept;
    WorkClock::duration recoveryPresentationTime{};
    WorkTime recoveryClockForTesting = nullptr;
    void* recoveryClockContext = nullptr;
    std::function<void()> recoveryContinuationForTesting;
    using RecoveryCandidateObserver = void (*)(void*,const double*,const double*,const double*,size_t);
    RecoveryCandidateObserver recoveryCandidateObserverForTesting = nullptr;
    void* recoveryCandidateContext = nullptr;
    WorkClock::time_point recoveryWorkTime() const;
    double recoveryWorkSeconds = 12; // active body-only push-out/core/growth work per recover()
    PushOutMetrics pushOutMetrics;
    const char* recoveryCapPhase = "";
    double recoveryWorkUsed() const { return recoveryWorkUsed_; }
    // Optional harness observation only; never participates in admission.
    std::function<void(uint32_t, const Soa3&)> pushOutObserver;
    // Render observation only; substep zero restores the pre-attempt preview.
    std::function<void(uint32_t, const Soa3&)> pushOutPreview;
    // Completed endpoint render proposal. The third argument is true only
    // for an independently certified strict corridor endpoint; otherwise
    // the bridge must audit it as a regular recovery candidate.
    std::function<void(uint32_t, const Soa3&, bool)> recoveryEndpointPreview;
    bool staticNonSolidColliders = false; // worn render items remain exact obstacles during body recovery
    uint32_t warmAdmissionBisections = 7;
    bool sweptRecoverySteps = false; // opt-in whole-step body proposal / start-end detection
    double recoveryDtScale = 1, recoveryVelocityRetention = .2;
    uint32_t recoveryIterations = 0;
    double recoveryIncrement = 0; // accepted-step controller, snapshotted for rollback
    bool experimentalCollapseBarrier = false; // set before cook; S1.3c trial did not pass garment gates
    double queryRadius = .03, contactStiffness = 100000, gravity = -9.81, velocityRetention = .985;
    bool windActive = false;
    double floorZ = -std::numeric_limits<double>::infinity();
    double adjustableAnchorStiffness = 100000;
    bool dynamicStrainLimiting = true; // ordinary exact-target dynamics only
    double dynamicStretchLimit = 1.2; // inherited admission strain may shrink, never grow
    bool dynamicFabricRecovery = true; // active spectral energy replaces the P14 Newton growth bound
    double fabricRecoveryStretch = 1.1;
    bool dynamicSettleDamping = false; // interactive exact-target warm-start taper + local energy descent
    double dynamicWarmStartScale = 1.0;
    double lastStepMaxDisplacement = 0.0;
    uint32_t dynamicWarmStartSteps = 0;
    void resetDynamicWarmStart() {
        dynamicWarmStartScale = 1.0;
        dynamicWarmStartSteps = 0;
        lastStepMaxDisplacement = 0.0;
        dynamicEmaDisplacement.clear();
    }
    // DesignBlender live Fit; implemented in native/rest_size.cpp.
    void resizeRest(uint32_t mesh, const MeshInput& source, double scale, double radius,
                    const std::vector<double>& triangleScales = {});
    double restStretch(uint32_t mesh, const std::vector<uint8_t>& locked) const;
    uint32_t addMesh(const MeshInput&, bool active, bool closeLegacySeams = false);
    void cook();
    SceneSnapshot snapshot(bool validate = true) const;
    void restore(const SceneSnapshot&);
    void reset();
    bool transform(const Transform&);
    bool transformAffine(const Affine&);
private:
    bool transformPlacement(const Affine&, const Transform* trs);
public:
    bool recover();
    bool pushOutRecovery(); // bounded private attempt; refusal restores the original snapshot
    bool attachPinToBody(uint32_t vertex, bool locked = false);
    void removeBodyAttachment(uint32_t vertex);
    std::vector<PinIssue> pinIssues;
    void addPinWarnings(FitQuality& quality) const;
    // Registered same-topology reference -> requested target; caller provides
    // evaluated positions, never index-interpolates unrelated body meshes.
    bool beginBodyTrajectory(const Soa3& evaluatedTarget, uint64_t revision);
    bool validateFinal(const Soa3* publication = nullptr); // Structural eligibility. Final geometry has its own quality result.
    bool retainUsableResult(bool workLimited, IntersectionRecoveryBudget* budget = nullptr);
    // Returns the full-body preview only when it improves the retained result.
    const Soa3* considerRecoveryCandidate(const Soa3&);
    const Soa3& recoveryPreview() const { return recoveryBest; }
    bool residualFit = false;
    bool retainedWorkCap = false;
    bool residualRunning() const { return residualRequested && !residualCapped; }
    uint64_t residualEpochId() const { return residualCheckpoint ? residualCheckpoint->key.id : 0; }
    uint32_t residualCompletedSteps = 0;
    uint32_t residualRejectedSweeps = 0;
    uint32_t residualBodyPairs = 0;
    bool residualCapped = false;
    bool residualEpochMismatch = false;
    std::function<bool()> residualPublicationPermit;
    std::function<bool()> residualPublicationForTesting;
    void retireResidualEpoch();
    void restoreUnpublishedResidual(const SceneSnapshot&,bool stepped);
    SurfaceCheck finalCheck;
private:
    std::shared_ptr<const ResidualCheckpoint> residualCheckpoint;
    std::shared_ptr<const ResidualBodyMask> residualMask;
    PreparedDat residualBounds;
    ContactBatch residualBatch;
    std::unique_ptr<SurfaceWorkspace> residualSurface;
    uint32_t residualDetectionSteps = 0;
    unsigned residualDetectionPolicy = 0;
    uint64_t residualSerial = 0;
    bool residualRequested = false;
    unsigned residualCleanSteps = 0;
    ResidualEpochKey currentResidualKey() const;
    void beginResidualEpoch();
    bool stepResidual(double dt, uint32_t iterations);
    Soa3 recoveryInput, recoveryBest;
    SurfaceCheck recoveryBestCheck;
    std::vector<Soa3> recoveryCandidates;
    std::function<void(const Soa3&)> pushOutCandidate;
    Soa3 onRequestedBody(const Soa3&) const;
    SurfaceCheck auditFit(const Soa3&);
public:
    bool step(double dt = 1. / 120, uint32_t iterations = 4, double trajectoryIncrement = .02);
    bool beginSettle(); // refuses until exact body/lower target and closed construction
    void hangCloth(unsigned iterations);
    bool resumeAtTarget(); // explicit continuation of an owned-valid contact-band state
    // Tool target is an intended displacement and is truncated, never teleported.
    bool moveTool(uint32_t vertex, Vec3 desired);
    double energy() const;

  private:
    bool repairBodyIntersections(const Soa3&, IntersectionRecoveryBudget&);
    bool pushOutRecoveryAttempt(bool coherentPanels, bool surfaceRelaxation = false);
    std::vector<MeshInput> meshSources;
    std::shared_ptr<const SceneTopologyState> topologyState;
    bool constructionPending_ = false;
    Soa3 dynamicGoodPositions, dynamicGoodVelocity; // cheap failure backup, every ten dynamic steps
    SceneSnapshot recoveryBackup; // OGC-protected state, copied every ten recovery steps
    bool dynamicChecksSuppressed = false;
    struct StaticCache;
    std::shared_ptr<StaticCache> staticCache;
    struct PushOutStaticCache;
    std::shared_ptr<PushOutStaticCache> pushOutStaticCache;
    CandidateCache candidateCache;
    ContactBatch dynamicContactStorage;
    DatWorkspace datWorkspace;
    std::unique_ptr<SurfaceWorkspace> surfaceWorkspace;
    PreparedDat dynamicBounds;
    Soa3 dynamicIntent;
    Soa3 dynamicEndpoint;
    Soa3 epochPinTargets;
    std::vector<double> epochPinStrength;
    std::vector<PinFrame> epochPinFrames;
    std::vector<uint8_t> epochHitVertices;
    uint32_t dynamicEpochSteps = 0;
    bool dynamicEpochValid = false;
    double dynamicRadius = 0;
    bool cacheCandidates = false;
    SceneSnapshot validatedSnapshot;
    bool hasValidatedSnapshot = false;
    uint64_t completedSteps = 0;
    double retryScale = 1;
    bool safetyCheckpoint(bool exactHandoff = false);
    Bvh faceBvh, edgeBvh, targetBvh;
    Soa3 targetBvhReference;
    struct PinContactCache {
        std::unique_ptr<BodyContactField> field;
        std::vector<std::shared_ptr<const ArbitraryCollider>> colliders;
        uint64_t targetRevision = 0;

        PinContactCache() = default;
        // The field borrows topology, target positions, and the BVH from its scene.
        PinContactCache(PinContactCache&& source) noexcept { source.reset(); }
        PinContactCache& operator=(PinContactCache&& source) noexcept {
            reset();
            source.reset();
            return *this;
        }
        void reset() {
            field.reset();
            colliders.clear();
            targetRevision = 0;
        }
    } targetPinContact;
    // Joined step scratch; a discarded trial may replace it during contact retry.
    // Refill previous/guess before every outer step.
    Soa3 stepPrevious, stepGuess, stepColorDisplacement;
    std::vector<double> stepColorFractions;
    std::vector<uint8_t> stepColorBoundCause;
    std::vector<Vec3> dynamicEmaDisplacement;
    void prepareTargetTree();
    std::vector<RestTriangle> material;
    std::vector<double> meshYoung, meshDensity, restAngles;
    std::vector<BendWeight> bendWeights;
    std::vector<double> vertexAreas;
    std::vector<FabricParameters> meshFabric;
    std::vector<TriangleChart> faceCharts;
    std::vector<uint8_t> chartPresent;
    std::vector<std::array<Vec3,3>> panelRest;
    std::vector<double> authoredFoldAngles;
    Soa3 frictionReference;
    struct SettleSample { Soa3 positions; double energy, speed, time, forceP95, forceMax; };
    std::deque<SettleSample> settleWindow;
    double lastResidual = 1e100, noProgressSeconds = 0;
    double acceptedWork = 0, stepWork = 0, lastFrozenEnergy = 0, energyScale = 1e-9;
    double elasticLoading = 1;
    double trustScale = 100;
    const Soa3* recoveryGuess = nullptr; // frozen for one coupled recovery iteration
    Soa3 recoveryGoals;
    std::vector<double> recoveryGoalWeights;
    struct RecoveryGuide { std::array<uint32_t,4> ids;std::array<double,4> weights;Vec3 target;double stiffness,forceCap; };
    std::vector<RecoveryGuide> recoveryGuidesFrozen;
    void validateStaticProfile() const;
    bool quasiStaticIteration(double, std::vector<uint8_t>&, bool garment = false);
    double objective(const Soa3&, const ContactBatch&, const Soa3&, double) const;
    void physicalBlock(uint32_t, const ContactBatch&, const Soa3&, double, Vec3&, Mat3&) const;
    void measureSettle(double, const std::vector<uint8_t>&);
    Csr hinges;
    SceneSnapshot prePass;
    bool captured = false;
    bool cooked = false;
    uint32_t idleSteps = 0;
    ContactBatch epoch(ContactBatch* recycle = nullptr, const ContactBandPolicy* policy = nullptr,
                       double minimumRadius = 0);
    double skinOffsetFraction(uint32_t,Vec3,Vec3) const;
    void primeRecoveryBounds();
    double recoveryWorkUsed_ = 0;
    bool recoveryBudgetActive_ = false;
    bool recoveryBudgetAvailable(double pendingSeconds = 0);
    bool publish(const Soa3&, CheckPhase);
    BendMaterial sideMaterial(HingeSide side) const;
    void rebuildMaterial();
    void rebuildPointMasses();
    void validateState() const;
    bool fail(FitStatus, const std::string&, uint32_t vertex = invalidId);
};
} // namespace SansarClothFit
