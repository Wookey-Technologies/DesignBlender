// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
namespace SansarClothFit {
// Opt-in diagnostic timers; nested categories are inclusive. Worker kernel
// totals sum thread elapsed time, while orchestration categories are wall time.
enum class SpeedKernel { BvhBuild, BvhRefit, ContactGather, WindingBuild, WindingInside,
    Surface, Elements, ElementPath, PrescribedPath, Dat, Epoch, Publish, Sweeps,
    Membrane, Bending, Seam, StaticSolve, Objective, SettleMeasure, Recover,
    Step, Checker, Snapshots, OgcEval, ContactBlock, Worker, LinearSolve, LineSearch,
    StaticRows, StaticMatrix, StaticOrdering, StaticFactor, GatherWorkers, ContactMerge,
    ContactSort, ContactCsr, DatPairs, StepSetup, StepGuess, StepBody, StepGuides,
    StepColors, StepFinish, SafetyCheckpoint, RollbackSnapshot, SoaCopies,
    CapsuleContacts, ContactWeights, Callbacks, ProgressLogging, SurfaceQueries, SurfaceInside, DatPrepare,
    AdmissionTarget, AdmissionCore, AdmissionCage, WarmAdmission, AdaptiveIncrement, ExactHandoff, WindingRefit, RestNearBounds, SkinBounds, SkinGather, PieceLoads, Count };
inline bool speedProfileEnabled() {
    static const bool enabled = std::getenv("SANSAR_CLOTH_PROFILE") != nullptr;
    return enabled;
}
struct SpeedTotals {
    std::array<std::atomic<uint64_t>, size_t(SpeedKernel::Count)> nanos{}, calls{};
};
inline SpeedTotals speedTotals;
enum class SpeedCounter { FaceQueries, EdgeQueries, NodeVisits, BroadPairs, CandidatePairs,
    RestGapQueries, CacheRefresh, CacheReuse, DatPairs, DatStationaryPairs, GeometryRefresh, GeometryReuse,
    Motion1um, Motion10um, Motion100um, Motion1mm, Motion5mm, MotionAbove5mm,
    FarFaces, FarEdges, SharedFixedQueries, RawContacts, DuplicateContacts, SkinProposals, SkinQueries, SkinTriangles, SkinBisections, LayerTriangles, Count };
inline std::array<std::atomic<uint64_t>,size_t(SpeedCounter::Count)> speedCounters{};
inline void speedCount(SpeedCounter counter,uint64_t value=1) {
    if(speedProfileEnabled())speedCounters[size_t(counter)].fetch_add(value,std::memory_order_relaxed);
}
struct SpeedScope {
    SpeedKernel kernel;
    std::chrono::steady_clock::time_point start;
    bool enabled;
    explicit SpeedScope(SpeedKernel k) : kernel(k), enabled(speedProfileEnabled()) {
        if(enabled)start=std::chrono::steady_clock::now();
    }
    void stop() {
        if(!enabled)return;
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
        speedTotals.nanos[size_t(kernel)].fetch_add(uint64_t(ns),std::memory_order_relaxed);
        speedTotals.calls[size_t(kernel)].fetch_add(1,std::memory_order_relaxed);
        enabled=false;
    }
    ~SpeedScope() { stop(); }
};
struct SpeedReport {
    ~SpeedReport() {
        if(!speedProfileEnabled())return;
        const char* names[]={"bvh_build","bvh_refit","candidate_gather_ogc","winding_build","winding_inside",
            "full_surface_validation","element_validation","element_path","prescribed_path","dat","epoch",
            "publication","color_sweeps","membrane","bending","seam","static_solve","objective",
            "settle_measure","recovery","step","harness_checker","snapshots_io",
            "ogc_active_contact_eval","contact_block","worker_busy","linear_solve","line_search",
            "static_rows_and_setup","static_matrix","static_ordering","static_factor",
            "gather_workers","contact_merge","contact_sort","contact_csr","dat_pairs",
            "step_setup","step_guess","step_body","step_guides","step_colors","step_finish",
            "safety_checkpoint","rollback_snapshot","soa_copies","capsule_contacts","contact_weights",
            "checker_callbacks","progress_logging","surface_pair_queries","surface_inside_and_layers","dat_prepare",
            "admission_target","admission_core","admission_cage","warm_admission","adaptive_increment","exact_handoff","winding_refit","rest_near_self_bounds","skin_bounds","skin_gather","piece_loads"};
        std::cerr<<"PROFILE kernel,calls,total_ms\n";
        for(size_t i=0;i<size_t(SpeedKernel::Count);++i)
            std::cerr<<"PROFILE "<<names[i]<<","<<speedTotals.calls[i].load()<<","<<speedTotals.nanos[i].load()/1e6<<"\n";
        const char* counters[]={"face_queries","edge_queries","bvh_node_visits","broad_pairs","candidate_pairs",
            "rest_gap_queries","cache_refresh","cache_reuse","dat_pairs","dat_stationary_pairs","geometry_refresh","geometry_reuse",
            "accepted_motion_le_1um","accepted_motion_le_10um","accepted_motion_le_100um","accepted_motion_le_1mm","accepted_motion_le_5mm","accepted_motion_gt_5mm",
            "far_faces","far_edges","shared_fixed_queries","raw_contacts","duplicate_contacts","skin_proposals","skin_queries","skin_triangles","skin_bisections","layer_triangles"};
        for(size_t i=0;i<size_t(SpeedCounter::Count);++i)
            std::cerr<<"COUNTER "<<counters[i]<<","<<speedCounters[i].load()<<"\n";
    }
};
} // namespace SansarClothFit
