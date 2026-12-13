// SPDX-License-Identifier: Apache-2.0
#include "SansarClothFit/VbdScene.h"
#include "SansarClothFit/Geometry.h"
#include "SansarClothFit/SurfaceValidation.h"
#include "fast_cloth.h"
#include "moving_frame.h"
#include "cloth_separation.h"
#include <algorithm>
#include <atomic>
#include <numeric>

namespace SansarClothFit {
enum class Relief : uint8_t { Outside, Inside, ClearExit };

// A target can be clear on the far side of a thin shell. Stop in the
// first gap instead, even if both shells belong to the same body mesh.
static double exitFraction(const VbdScene& scene, const Bvh& body, Vec3 p, Vec3 d)
{
    Aabb path;
    path.add(p);
    path.add(p + d);
    double entry = std::numeric_limits<double>::infinity();
    std::vector<double> exits;
    body.query(path, [&](uint32_t f) {
        if (!scene.topology.meshes[scene.topology.faceMesh[f]].solid)
            return;
        const auto ids = scene.topology.face(f);
        const auto a = scene.positions.get(ids[0]), b = scene.positions.get(ids[1]), c = scene.positions.get(ids[2]);
        const auto normal = cross(b - a, c - a);
        const double speed = dot(normal, d);
        if (speed == 0)
            return;
        const double t = dot(normal, a - p) / speed;
        if (t < 0 || t > 1)
            return;
        const auto hit = p + d * t;
        if (length(hit - closestTriangle(hit, a, b, c).point) > separationEpsilon)
            return;
        if (speed < 0)
            entry = std::min(entry, t);
        else
            exits.push_back(t);
    });
    if (entry > 1)
        return 1;
    // Leave all overlapping shells we can before the first inward hit.
    double lastExit = 0;
    for (double t : exits)
        if (t < entry)
            lastExit = std::max(lastExit, t);
    return .5 * (lastExit + entry);
}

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
    std::vector<double> fractions(scene.positions.size(), 1);
    for (auto v : scene.topology.colors.ids)
    {
        const auto p = scene.positions.get(v);
        // At a held pose, try the point's own exit before limiting its path.
        if (relief[v] == Relief::ClearExit)
            displacement.set(v, next.get(v) - p);
        const auto d = displacement.get(v);
        const double travel = length(d);
        if (travel == 0)
            continue;
        // Keep a positive height for the next step's floor constraint.
        if (d.z < 0 && std::isfinite(scene.floorZ))
            fractions[v] = std::clamp(.85 * (p.z - scene.floorZ) / -d.z, 0., 1.);
        if (relief[v] != Relief::Outside)
        {
            fractions[v] = std::min(fractions[v], exitFraction(scene, body, p, d));
            continue;
        }
        // A clear neighbor keeps at least half its gap in any direction.
        double distance = 2 * travel;
        body.nearest(p, distance, [&](uint32_t f) {
            const auto q = closestSurfaceTriangle(scene.topology, scene.positions, f, p);
            distance = std::min(distance, length(q.point - p));
        }, 2);
        if (distance < 2 * travel)
            fractions[v] = std::min(fractions[v], .5 * distance / travel);
    }
    // Cloth and element checks can only shorten these safe paths.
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

// How many distinct points of the body surface the segment from p to q crosses.
static unsigned surfaceCrossings(const VbdScene& scene, const Bvh& tree, Vec3 p, Vec3 q)
{
    const auto d = q - p;
    std::vector<double> hits;
    tree.ray(p, d, [&](uint32_t face) {
        const auto ids = scene.topology.face(face);
        const auto a = scene.positions.get(ids[0]), b = scene.positions.get(ids[1]), c = scene.positions.get(ids[2]);
        const auto e1 = b - a, e2 = c - a, h = cross(d, e2);
        const double det = dot(e1, h);
        if (std::abs(det) < 1e-30)
            return;
        const auto s = p - a;
        const double u = dot(s, h) / det;
        const auto k = cross(s, e1);
        const double w = dot(d, k) / det, t = dot(e2, k) / det;
        if (u >= 0 && w >= 0 && u + w <= 1 && t >= 0 && t <= 1)
            hits.push_back(t);
    });
    std::sort(hits.begin(), hits.end());
    const double same = 1e-7 / std::max(length(d), 1e-12);
    unsigned count = 0;
    for (size_t i = 0; i < hits.size(); ++i)
        count += i == 0 || hits[i] - hits[i-1] > same;
    return count;
}

// The closest outward exit from every body shell around p whose clearance point
// is outside every shell and is reached by crossing the body surface once:
// never through another part or across a gap too narrow for the cloth.
struct Exit { double distance = std::numeric_limits<double>::infinity(); Vec3 foot{}, normal{}; uint32_t face = invalidId; };
static Exit closestExit(const VbdScene& scene, const Bvh& tree, const BodyWinding& winding, uint32_t v, Vec3 p, bool clear)
{
    Exit best;
    const auto& mesh = scene.topology.meshes[scene.topology.vertexMesh[v]];
    tree.nearest(p, best.distance, [&](uint32_t face) {
        const auto ids = scene.topology.face(face);
        const auto a = scene.positions.get(ids[0]), b = scene.positions.get(ids[1]), c = scene.positions.get(ids[2]);
        const auto q = closestTriangle(p, a, b, c).point;
        const double distance = length(p - q);
        if (distance < best.distance)
        {
            const auto n = unit(cross(b - a, c - a));
            const auto target = q + n * (mesh.bodySkinOffset + mesh.halfThickness + .000501);
            if (clear && (winding.insideAny(target) || target.z < scene.floorZ || surfaceCrossings(scene, tree, p, target) > 1))
                return;
            best = {distance, q, n, face};
        }
    }, 2);
    return best;
}

// The carry follows the closest body triangle, so where body parts overlap it
// can take cloth from one part into another. Propose a way back out. Each step
// gains on what the body swept over, so deeper cloth comes out over several steps
// instead of being carried along. The least motion keeps a pinch open. With
// `spread`, nearby cloth moves too, fading with distance: a smooth, gentle shift
// keeps folds and layers in order. Returns whether any cloth was inside.
static bool clearSweptCloth(const VbdScene& scene, const Bvh& tree, const BodyWinding& winding,
                            const Soa3& before, const Soa3& moved, Soa3& to,
                            std::vector<DesignBlender::CarryPlane>& planes, bool spread)
{
    const auto& topology = scene.topology;
    const auto& ids = topology.colors.ids;
    const auto each = [&](auto&& visit) {
        if (scene.parallelFor)
            scene.parallelFor(0, checkedIndex(ids.size()), [&](uint32_t i) { visit(ids[i]); });
        else
            for (auto v : ids)
                visit(v);
    };
    struct Push { Vec3 at, path; double radius; };
    std::vector<uint8_t> inside(scene.positions.size());
    planes.clear();
    to = moved;
    for (unsigned round = 0; round < 6; ++round)
    {
        each([&](uint32_t v) {
            inside[v] = scene.pinFrames[v] != PinFrame::WorldLocked && winding.insideAny(to.get(v));
        });
        std::vector<Push> pushes;
        for (auto v : ids)
        {
            if (!inside[v])
                continue;
            const auto p = to.get(v);
            const auto exit = closestExit(scene, tree, winding, v, p, true);
            if (exit.face == invalidId)
                continue;
            double sweep = 0;
            for (auto b : topology.face(exit.face))
                sweep = std::max(sweep, length(scene.positions.get(b) - before.get(b)));
            const double limit = .5 * scene.queryRadius + sweep + length(moved.get(v) - before.get(v)) - length(p - moved.get(v));
            if (limit <= 1e-6)
                continue;
            const auto& mesh = topology.meshes[topology.vertexMesh[v]];
            const double clearance = mesh.bodySkinOffset + mesh.halfThickness + .000501;
            const auto path = exit.foot + exit.normal * clearance - p;
            const double distance = length(path), size = std::min(distance, limit);
            const auto direction = path / distance;
            planes.push_back({v, direction, dot(direction, p) + size, clearance});
            double spacing = 0;
            for (auto j = topology.neighbors.offsets[v]; j < topology.neighbors.offsets[v+1]; ++j)
                spacing = std::max(spacing, length(to.get(topology.neighbors.ids[j]) - p));
            pushes.push_back({p, direction * size, std::max(3 * spacing, 8 * size)});
        }
        if (pushes.empty())
            break;
        if (!spread)
        {
            DesignBlender::separateCarry(scene, moved, to, planes);
            continue;
        }
        each([&](uint32_t v) {
            if (scene.pinFrames[v] == PinFrame::WorldLocked)
                return;
            const auto p = to.get(v);
            Vec3 sum{};
            double total = 0;
            for (const auto& push : pushes)
            {
                const auto away = p - push.at;
                const double r = dot(away, away) / (push.radius * push.radius);
                if (r >= 1)
                    continue;
                const double weight = (1 - r) * (1 - r);
                sum += push.path * weight;
                total += weight;
            }
            if (total > 0)
                to.set(v, p + sum / std::max(1., total));
        });
    }
    return !planes.empty();
}

static void keepCarryOutside(const VbdScene& scene, const Bvh& tree, const BodyWinding& winding, const Soa3& before, Soa3& moved)
{
    Soa3 to;
    std::vector<DesignBlender::CarryPlane> planes;
    const auto& ids = scene.topology.colors.ids;
    std::vector<uint8_t> wasInside(scene.positions.size()), nowInside(scene.positions.size());
    // How far the body moved this substep, to find its faces where they were.
    double bodySweep = 0;
    for (uint32_t v = 0; v < scene.positions.size(); ++v)
        if (!scene.topology.movingVertex(v))
            bodySweep = std::max(bodySweep, length(scene.positions.get(v) - before.get(v)));
    for (auto v : ids)
        wasInside[v] = winding.insideAny(moved.get(v));
    const auto accept = [&] {
        // Cloth that was clear of the body and the floor stays clear of them.
        std::atomic<bool> entered{false};
        const auto check = [&](uint32_t i) {
            const auto v = ids[i];
            const auto p = to.get(v);
            nowInside[v] = p == moved.get(v) ? wasInside[v] : winding.insideAny(p);
            if (!wasInside[v] && ((p.z < scene.floorZ && p.z < moved.get(v).z) || nowInside[v]))
                entered = true;
        };
        if (scene.parallelFor)
            scene.parallelFor(0, checkedIndex(ids.size()), check);
        else
            for (uint32_t i = 0; i < ids.size(); ++i)
                check(i);
        // Nor may a moved cloth triangle with every corner outside cut through
        // the body, as at the edge of a thin part, unless it already did at the
        // start of the substep. A corner still inside crosses the surface anyway.
        const auto& topology = scene.topology;
        for (uint32_t f = 0; f < topology.faceA.size() && !entered; ++f)
        {
            if (!topology.movingFace(f))
                continue;
            const auto v = topology.face(f);
            const std::array<Vec3, 3> now{to.get(v[0]), to.get(v[1]), to.get(v[2])},
                                      was{moved.get(v[0]), moved.get(v[1]), moved.get(v[2])};
            if (now == was || nowInside[v[0]] || nowInside[v[1]] || nowInside[v[2]])
                continue;
            const auto cuts = [&](const std::array<Vec3, 3>& cloth, const Soa3& at, double margin) {
                Aabb box;
                for (const auto& p : cloth)
                    box.add(p);
                bool cut = false;
                tree.query(box.expanded(margin), [&](uint32_t g) {
                    if (cut || topology.movingFace(g))
                        return;
                    const auto w = topology.face(g);
                    cut = exactBodyCrossing(cloth, {at.get(w[0]), at.get(w[1]), at.get(w[2])});
                });
                return cut;
            };
            if (cuts(now, scene.positions, 0) && !cuts({before.get(v[0]), before.get(v[1]), before.get(v[2])}, before, bodySweep))
                entered = true;
        }
        std::string reason;
        if (entered || !validateSeed(scene.topology, to, reason, 1, scene.parallelFor) || !DesignBlender::validCarryPath(scene, moved, to))
            return false;
        moved = std::move(to);
        return true;
    };
    const auto acceptPart = [&] {
        for (unsigned retry = 0; retry < 3; ++retry)
        {
            for (auto v : scene.topology.colors.ids)
                to.set(v, (moved.get(v) + to.get(v)) * .5);
            if (accept())
                return true;
        }
        return false;
    };
    if (!clearSweptCloth(scene, tree, winding, before, moved, to, planes, false) || accept() || acceptPart())
        return;
    clearSweptCloth(scene, tree, winding, before, moved, to, planes, true);
    if (accept())
        return;
    // Layers in a tight fold can rest microns apart, closer than straight
    // triangles follow the shift.
    DesignBlender::separateCarry(scene, moved, to, planes);
    if (!accept())
        acceptPart();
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
    tree.refit(topology, positions);
    BodyWinding winding(topology, positions, tree);
    std::vector<Relief> relief(positions.size(), Relief::Outside);
    auto classify = [&](uint32_t v) {
        relief[v] = pinFrames[v] != PinFrame::WorldLocked && winding.insideAny(positions.get(v)) ? Relief::Inside : Relief::Outside;
    };
    const auto classifyAll = [&] {
        for (const auto& mesh : topology.meshes)
            if (mesh.active)
            {
                if (parallelFor)
                    parallelFor(mesh.vertexBegin, mesh.vertexEnd, classify);
                else
                    for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                        classify(v);
            }
    };
    classifyAll();
    // Most substeps leave no cloth inside; only then is the carry corrected.
    if (bodyMoved && std::any_of(topology.colors.ids.begin(), topology.colors.ids.end(),
                                 [&](uint32_t v) { return relief[v] == Relief::Inside; }))
    {
        moved = positions;
        keepCarryOutside(*this, tree, winding, before, moved);
        positions = std::move(moved);
        classifyAll();
    }
    for (auto v : topology.colors.ids)
        animationDisplacement.set(v, positions.get(v) - before.get(v));
    // A prescribed pinch can leave cloth inside. Take bounded outward relief
    // on later steps too, including after the collider stops moving.
    auto relieved = positions;
    // Count all trapped points in each connected garment, even across clear cloth.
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
        const bool fewInside = enclosed[parent[v]] <= std::max(3u, count[parent[v]] / 50);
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
                if (fewInside && winding.insideAny(outside))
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
        else if (!bodyMoved && fewInside)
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
