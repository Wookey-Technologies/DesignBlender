// SPDX-License-Identifier: Apache-2.0
#include "SansarClothFit/VbdScene.h"
#include "SansarClothFit/Geometry.h"
#include "SansarClothFit/SurfaceValidation.h"
#include "fast_cloth.h"

namespace SansarClothFit {
static void limitCloth(const VbdScene& scene, Soa3& next)
{
    Bvh tree;
    tree.build(scene.topology, scene.positions, false, 1);
    Soa3 displacement;
    displacement.resize(scene.positions.size());
    for (auto v : scene.topology.colors.ids)
        displacement.set(v, next.get(v) - scene.positions.get(v));
    for (unsigned pass = 0; pass < 2; ++pass)
    {
        auto smooth = displacement;
        for (auto v : scene.topology.colors.ids)
        {
            Vec3 average{};
            const auto begin = scene.topology.neighbors.offsets[v], end = scene.topology.neighbors.offsets[v+1];
            for (auto j = begin; j < end; ++j)
                average += displacement.get(scene.topology.neighbors.ids[j]);
            if (end > begin)
                smooth.set(v, displacement.get(v) * .5 + average * (.5 / (end - begin)));
        }
        displacement = std::move(smooth);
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

// Timed animation cannot delay a collider to preserve exclusion. Sweep its
// complete chord, transfer approaching surface motion, then rebuild contacts.
void VbdScene::acceptAnimationPose(const Soa3& next)
{
    next.validate(positions.size());
    const auto before = positions;
    Bvh tree;
    tree.build(topology, positions, false, 2);
    double travel = 0;
    for (const auto& mesh : topology.meshes)
        if (!mesh.active)
            for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                travel = std::max(travel, length(next.get(v) - positions.get(v)));
    auto moved = positions;
    auto carry = [&](uint32_t v) {
        if (pinFrames[v] == PinFrame::WorldLocked)
            return;
        const auto p = positions.get(v);
        const auto& mesh = topology.meshes[topology.vertexMesh[v]];
        const double gap = mesh.bodySkinOffset + mesh.halfThickness + .000501;
        Aabb box;
        box.add(p);
        Vec3 correction{};
        tree.query(box.expanded(travel + gap), [&](uint32_t face) {
            const auto ids = topology.face(face);
            std::array<Vec3, 3> x, d;
            double speed = 0;
            for (unsigned k = 0; k < 3; ++k)
            {
                x[k] = positions.get(ids[k]);
                d[k] = next.get(ids[k]) - x[k];
                speed = std::max(speed, length(d[k]));
            }
            if (speed < 1e-12)
                return;
            double time = 0;
            for (unsigned iteration = 0; iteration < 48; ++iteration)
            {
                std::array<Vec3, 3> at;
                for (unsigned k = 0; k < 3; ++k)
                    at[k] = x[k] + d[k] * time;
                const auto foot = closestTriangle(p, at[0], at[1], at[2]);
                const double distance = length(p - foot.point);
                if (distance <= gap + 1e-7)
                {
                    const auto normal = unit(cross(at[1] - at[0], at[2] - at[0]));
                    Vec3 motion{};
                    for (unsigned k = 0; k < 3; ++k)
                        motion += d[k] * foot.bary[k];
                    const double push = dot(motion, normal) * (1 - time);
                    if (push > 0 && dot(p - foot.point, normal) >= -gap)
                        correction += normal * std::max(0., push - dot(correction, normal));
                    return;
                }
                const double safe = (distance - gap) / speed;
                if (safe > 1 - time)
                    return;
                time += .9 * safe;
            }
        });
        const double size = length(correction);
        if (size > travel + gap)
            correction = correction * ((travel + gap) / size);
        moved.set(v, p + correction);
    };
    for (const auto& mesh : topology.meshes)
        if (mesh.active)
        {
            if (parallelFor)
                parallelFor(mesh.vertexBegin, mesh.vertexEnd, carry);
            else
                for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                    carry(v);
        }
        else
            for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                moved.set(v, next.get(v));
    limitCloth(*this, moved);
    positions = std::move(moved);
    // A prescribed pinch can leave cloth inside. Take bounded outward relief
    // on later steps too, including after the collider stops moving.
    tree.refit(topology, positions);
    BodyWinding winding(topology, positions, tree);
    auto relieved = positions;
    auto relieve = [&](uint32_t v) {
        if (pinFrames[v] == PinFrame::WorldLocked || !winding.insideAny(positions.get(v)))
            return;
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
                best = distance;
                foot = q;
                normal = unit(cross(b - a, c - a));
            }
        }, 2);
        const auto& mesh = topology.meshes[topology.vertexMesh[v]];
        auto correction = foot + normal * (mesh.bodySkinOffset + mesh.halfThickness + .000501) - p;
        const double size = length(correction), cap = .5 * queryRadius;
        if (size > cap)
            correction = correction * (cap / size);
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
    limitCloth(*this, relieved);
    positions = std::move(relieved);
    std::string reason;
    if (!validateSeed(topology, positions, reason, 1, parallelFor))
    {
        ++animationRefusals;
        for (auto v : topology.colors.ids)
        {
            positions.set(v, before.get(v));
            velocity.set(v, {});
        }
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
