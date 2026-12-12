// SPDX-License-Identifier: Apache-2.0
#include "SansarClothFit/VbdScene.h"
#include "SansarClothFit/Geometry.h"
#include "SansarClothFit/SurfaceValidation.h"
#include "fast_cloth.h"
#include "moving_frame.h"
#include "cloth_separation.h"
#include <numeric>

namespace SansarClothFit {
enum class Relief : uint8_t { Outside, Inside, ClearExit };

static void limitCloth(const VbdScene& scene, Soa3& next, const Bvh& body, const std::vector<Relief>& relief)
{
    Bvh tree;
    tree.build(scene.topology, scene.positions, false, scene.animatedCloth ? 5 : 1);
    Soa3 displacement;
    displacement.resize(scene.positions.size());
    for (auto v : scene.topology.colors.ids)
        displacement.set(v, next.get(v) - scene.positions.get(v));
    for (unsigned pass = 0; pass < 4; ++pass)
    {
        auto smooth = displacement;
        for (auto v : scene.topology.colors.ids)
        {
            if (scene.pinFrames[v] == PinFrame::WorldLocked)
                continue;
            Vec3 average{};
            const auto begin = scene.topology.neighbors.offsets[v], end = scene.topology.neighbors.offsets[v+1];
            for (auto j = begin; j < end; ++j)
                average += displacement.get(scene.topology.neighbors.ids[j]);
            if (end > begin)
                smooth.set(v, displacement.get(v) * .5 + average * (.5 / (end - begin)));
        }
        displacement = std::move(smooth);
    }
    for (auto v : scene.topology.colors.ids)
    {
        // At a held pose, keep a reachable exit for a small patch. During
        // motion or a deep pinch, spread the correction over several steps.
        if (relief[v] == Relief::ClearExit)
        {
            displacement.set(v, next.get(v) - scene.positions.get(v));
            continue;
        }
        if (relief[v] == Relief::Inside)
            continue;
        // Smoothing can pull a clear neighbor into a different face. Spend
        // at most half its distance to the nearest skin, in any direction.
        const auto p = scene.positions.get(v);
        const auto d = displacement.get(v);
        const double travel = length(d);
        if (travel == 0)
            continue;
        double distance = 2 * travel;
        body.nearest(p, distance, [&](uint32_t f) {
            const auto q = closestSurfaceTriangle(scene.topology, scene.positions, f, p);
            distance = std::min(distance, length(q.point - p));
        }, 2);
        if (distance < 2 * travel)
            displacement.set(v, d * (.5 * distance / travel));
    }
    std::vector<double> fractions(scene.positions.size(), 1);
    DesignBlender::limitFastCloth(scene.topology, scene.positions, displacement, fractions, 0,
        scene.positions, tree, scene.positions, scene.parallelFor, 0, checkedIndex(scene.topology.colors.ids.size()));
    for (auto v : scene.topology.colors.ids)
        next.set(v, scene.positions.get(v) + displacement.get(v) * fractions[v]);
    for (unsigned retry = 0; retry < 24 && !validElementPath(scene.topology, scene.positions, next, true, scene.parallelFor); ++retry)
    {
        for (auto v : scene.topology.colors.ids)
        {
            fractions[v] *= retry < 23 ? .5 : 0;
            next.set(v, scene.positions.get(v) + displacement.get(v) * fractions[v]);
        }
    }
}

// Carry first; the ordinary solve then applies world-space inertia from a
// valid starting position, rather than asking a collider to wait for cloth.
void VbdScene::acceptAnimationPose(const Soa3& next, unsigned subdivision)
{
    next.validate(positions.size());
    const auto before = positions;
    animationDisplacement.resize(positions.size());
    Bvh tree;
    const uint8_t carriedKinds = animatedCloth ? 6 : 2;
    tree.build(topology, positions, false, carriedKinds);
    std::vector<uint32_t> parent(positions.size());
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](uint32_t v) {
        while (parent[v] != v) { parent[v] = parent[parent[v]]; v = parent[v]; }
        return v;
    };
    auto join = [&](uint32_t a, uint32_t b) {
        if (topology.meshes[topology.vertexMesh[a]].active && topology.meshes[topology.vertexMesh[b]].active)
            parent[root(b)] = root(a);
    };
    for (uint32_t e = 0; e < topology.edgeA.size(); ++e)
        join(topology.edgeA[e], topology.edgeB[e]);
    for (auto v : topology.colors.ids)
        for (auto j = topology.seamNeighbors.offsets[v]; j < topology.seamNeighbors.offsets[v+1]; ++j)
            join(v, topology.seamNeighbors.ids[j]);
    for (const auto& pair : coupledPinGroups)
        join(pair.first, pair.second);
    auto prescribed = [&](uint32_t v) {
        return !topology.meshes[topology.vertexMesh[v]].active ||
            (animatedCloth && pinFrames[v] == PinFrame::WorldLocked);
    };
    bool bodyMoved = false;
    for (uint32_t v = 0; v < positions.size(); ++v)
        if (prescribed(v))
            bodyMoved |= !(before.get(v) == next.get(v));
    std::vector<Vec3> bodyBefore, bodyAfter;
    std::vector<double> bodyWeights;
    for (uint32_t v = 0; v < positions.size(); ++v)
        if (prescribed(v))
        {
            bodyBefore.push_back(before.get(v)); bodyAfter.push_back(next.get(v)); bodyWeights.push_back(1);
        }
    const auto common = DesignBlender::movingFrame(bodyBefore, bodyAfter, bodyWeights);
    bool rigidMotion = true;
    for (size_t i = 0; i < bodyBefore.size(); ++i)
        rigidMotion &= length(common.point(bodyBefore[i]) - bodyAfter[i]) < 1e-10;
    std::vector<std::vector<uint32_t>> groups(positions.size());
    if (bodyMoved)
        for (auto v : topology.colors.ids)
            groups[root(v)].push_back(v);

    const auto carryInHalves = [&] {
        const auto target = next;
        auto middle = before;
        for (uint32_t v = 0; v < positions.size(); ++v)
            if (prescribed(v))
                middle.set(v, (before.get(v) + target.get(v)) * .5);
        positions = before;
        acceptAnimationPose(middle, subdivision + 1);
        const auto firstCarry = animationDisplacement;
        acceptAnimationPose(target, subdivision + 1);
        for (auto v : topology.colors.ids)
            animationDisplacement.set(v, firstCarry.get(v) + animationDisplacement.get(v));
    };
    auto moved = before;
    for (uint32_t v = 0; v < positions.size(); ++v)
        if (prescribed(v))
            moved.set(v, next.get(v));
    for (const auto& group : groups)
    {
        if (group.empty() || tree.nodes.empty())
            continue;
        if (animatedCloth && std::all_of(group.begin(), group.end(), [&](uint32_t v) {
                return pinFrames[v] == PinFrame::WorldLocked;
            }))
            continue;
        if (rigidMotion)
        {
            bool nearby = false;
            for (auto v : group)
            {
                double distance = .25;
                const auto p = before.get(v);
                tree.nearest(p, distance, [&](uint32_t f) {
                    const auto ids = topology.face(f);
                    const auto q = closestTriangle(p, before.get(ids[0]), before.get(ids[1]), before.get(ids[2]));
                    distance = std::min(distance, length(p - q.point));
                }, carriedKinds);
                if (distance < .25) { nearby = true; break; }
            }
            if (nearby)
                for (auto v : group)
                    if (pinFrames[v] != PinFrame::WorldLocked)
                        moved.set(v, common.point(before.get(v)));
            continue;
        }
        std::vector<Vec3> a, b;
        std::vector<double> weights;
        std::vector<Vec3> local(group.size());
        std::vector<double> contact(group.size());
        bool nearby = false;
        for (size_t i = 0; i < group.size(); ++i)
        {
            const auto v = group[i];
            const auto p = before.get(v);
            double distance = std::numeric_limits<double>::infinity();
            uint32_t face = invalidId;
            ClosestTriangle foot;
            tree.nearest(p, distance, [&](uint32_t f) {
                const auto ids = topology.face(f);
                const auto q = closestTriangle(p, before.get(ids[0]), before.get(ids[1]), before.get(ids[2]));
                const double d = length(p - q.point);
                if (d < distance) { distance = d; face = f; foot = q; }
            }, carriedKinds);
            if (face == invalidId)
                continue;
            nearby |= distance < .25;
            const auto ids = topology.face(face);
            std::array<Vec3, 3> old, target;
            Vec3 q{};
            const double weight = 1 / std::max(.005, distance);
            for (unsigned k = 0; k < 3; ++k)
            {
                old[k] = before.get(ids[k]);
                target[k] = next.get(ids[k]);
                q += target[k] * foot.bary[k];
                a.push_back(old[k]); b.push_back(target[k]); weights.push_back(weight);
            }
            local[i] = q + DesignBlender::triangleOffset(old, target, p - foot.point);
            const auto& mesh = topology.meshes[topology.vertexMesh[v]];
            const double band = mesh.bodySkinOffset + mesh.halfThickness + .000501;
            const double fade = std::clamp((distance - band - queryRadius) / .10, 0., 1.);
            contact[i] = 1 - fade * fade * (3 - 2 * fade);
        }
        // Disconnected cloth away from the body keeps exactly its old state.
        if (!nearby)
            continue;
        const auto rigid = DesignBlender::movingFrame(a, b, weights);
        Soa3 residual;
        residual.resize(positions.size());
        for (size_t i = 0; i < group.size(); ++i)
            residual.set(group[i], local[i] - rigid.point(before.get(group[i])));
        const auto seed = residual;
        double deformation = 0;
        for (auto v : group)
            deformation = std::max(deformation, length(residual.get(v)));
        auto rigidStart = moved;
        for (auto v : group)
            if (pinFrames[v] != PinFrame::WorldLocked)
                rigidStart.set(v, rigid.point(before.get(v)));
        bool accepted = false;
        for (unsigned pass = 0; pass < 3; ++pass)
        {
            if (pass == 2 && subdivision < 3)
            {
                carryInHalves();
                return;
            }
            const unsigned count = deformation < 1e-12 || pass == 2 ? 0 : pass == 0 ? 8 : 32;
            for (unsigned iteration = 0; iteration < count; ++iteration)
            {
                auto smooth = residual;
                for (size_t i = 0; i < group.size(); ++i)
                {
                    const auto v = group[i];
                    Vec3 average{};
                    const auto begin = topology.neighbors.offsets[v], end = topology.neighbors.offsets[v+1];
                    for (auto j = begin; j < end; ++j)
                        average += residual.get(topology.neighbors.ids[j]);
                    const auto seamBegin = topology.seamNeighbors.offsets[v], seamEnd = topology.seamNeighbors.offsets[v+1];
                    for (auto j = seamBegin; j < seamEnd; ++j)
                        average += residual.get(topology.seamNeighbors.ids[j]);
                    const auto neighbors = end - begin + seamEnd - seamBegin;
                    if (neighbors)
                        smooth.set(v, seed.get(v) * contact[i] + average * ((1 - contact[i]) / neighbors));
                }
                residual = std::move(smooth);
            }
            for (auto v : group)
                if (pinFrames[v] != PinFrame::WorldLocked)
                    moved.set(v, rigid.point(before.get(v)) + (pass < 2 ? residual.get(v) : Vec3{}));
            // Cached cloth has its own safe path below, once every group has a target.
            if (animatedCloth)
            {
                accepted = true;
                break;
            }
            std::string reason;
            if (validateSeed(topology, moved, reason, 1, parallelFor) &&
                DesignBlender::validCarryPath(*this, rigidStart, moved))
            {
                accepted = true;
                break;
            }
        }
        // A proper rigid transform preserves each connected garment's shape.
        // Even a prescribed impossible pinch must not strand it at the old pose.
        if (!accepted)
            ++animationRefusals;
    }
    std::string reason;
    if (!rigidMotion && !animatedCloth && !validateSeed(topology, moved, reason, 1, parallelFor))
        for (auto v : topology.colors.ids)
            if (pinFrames[v] != PinFrame::WorldLocked)
                moved.set(v, common.point(before.get(v)));
    if (animatedCloth)
    {
        // Touching layers rest microns apart, so a small difference between
        // their carries would cross. Separate them; only a checked path is used.
        const auto safe = [&] {
            return validateSeed(topology, moved, reason, 1, parallelFor) && DesignBlender::validCarryPath(*this, before, moved);
        };
        if (!safe())
        {
            DesignBlender::separateCarry(*this, before, moved);
            if (!safe())
            {
                if (subdivision == 5)
                    throw std::runtime_error("The cached garment cannot move safely through this outfit. Choose Simulate Too.");
                carryInHalves();
                return;
            }
        }
    }
    positions = std::move(moved);
    for (auto v : topology.colors.ids)
        animationDisplacement.set(v, positions.get(v) - before.get(v));
    // A prescribed pinch can leave cloth inside. Take bounded outward relief
    // on later steps too, including after the collider stops moving.
    tree.refit(topology, positions);
    BodyWinding winding(topology, positions, tree);
    auto relieved = positions;
    // Small trapped patches can use an exit beyond overlapping shells.
    std::vector<Relief> relief(positions.size(), Relief::Outside);
    auto classify = [&](uint32_t v) {
        if (pinFrames[v] != PinFrame::WorldLocked && winding.insideAny(positions.get(v)))
            relief[v] = Relief::Inside;
    };
    for (const auto& mesh : topology.meshes)
        if (mesh.active)
        {
            if (parallelFor)
                parallelFor(mesh.vertexBegin, mesh.vertexEnd, classify);
            else
                for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                    classify(v);
        }
    std::vector<uint32_t> enclosed(positions.size()), count(positions.size());
    for (auto v : topology.colors.ids)
    {
        parent[v] = root(v);
        enclosed[parent[v]] += relief[v] == Relief::Inside;
        ++count[parent[v]];
    }
    auto relieve = [&](uint32_t v) {
        if (relief[v] == Relief::Outside)
            return;
        const bool smallPatch = enclosed[parent[v]] <= std::max(3u, count[parent[v]] / 50);
        const auto p = positions.get(v);
        double best = std::numeric_limits<double>::infinity();
        Vec3 foot{}, normal{};
        tree.nearest(p, best, [&](uint32_t face) {
            const auto ids = topology.face(face);
            const auto a = positions.get(ids[0]), b = positions.get(ids[1]), c = positions.get(ids[2]);
            const auto q = closestTriangle(p, a, b, c).point;
            const double distance = length(p - q);
            if (distance < best)
            {
                const auto n = unit(cross(b - a, c - a));
                const auto& mesh = topology.meshes[topology.vertexMesh[v]];
                const auto outside = q + n * (mesh.bodySkinOffset + mesh.halfThickness + .000501);
                if (smallPatch && winding.insideAny(outside))
                    return;
                best = distance;
                foot = q;
                normal = n;
            }
        }, 2);
        if (!std::isfinite(best))
            return;
        const auto& mesh = topology.meshes[topology.vertexMesh[v]];
        auto correction = foot + normal * (mesh.bodySkinOffset + mesh.halfThickness + .000501) - p;
        const double size = length(correction), cap = .5 * queryRadius;
        if (size > cap)
            correction = correction * (cap / size);
        else if (!bodyMoved && smallPatch)
            relief[v] = Relief::ClearExit;
        relieved.set(v, p + correction);
        velocity.set(v, {});
    };
    for (const auto& mesh : topology.meshes)
        if (mesh.active)
        {
            if (parallelFor)
                parallelFor(mesh.vertexBegin, mesh.vertexEnd, relieve);
            else
                for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                    relieve(v);
        }
    if (relieved.x != positions.x || relieved.y != positions.y || relieved.z != positions.z)
    {
        limitCloth(*this, relieved, tree, relief);
        std::string reason;
        for (unsigned retry = 0; retry < 24 && !validateSeed(topology, relieved, reason, 1, parallelFor); ++retry)
            for (auto v : topology.colors.ids)
                relieved.set(v, retry < 23 ? (positions.get(v) + relieved.get(v)) * .5 : positions.get(v));
        positions = std::move(relieved);
    }
    const bool changed = before.x != positions.x || before.y != positions.y || before.z != positions.z;
    trajectory.capture(topology, positions);
    trajectory.initialize(positions);
    trajectory.acceptedProgress = trajectory.desiredProgress = 1;
    if (changed)
    {
        dynamicEndpoint = positions;
        dynamicGoodPositions = positions;
        dynamicGoodVelocity = velocity;
        resetDynamicWarmStart();
    }
    dynamicEpochValid = false;
    candidateCache.valid = false;
    hasValidatedSnapshot = true;
    diagnostic = {FitStatus::Ready, "", "animated body pose"};
}
}
