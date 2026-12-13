// SPDX-License-Identifier: Apache-2.0
// Linearized contact constraints between touching surfaces, projected one at a
// time, with constraints added for any path that still meets (Bridson, Fedkiw and
// Anderson, 2002; Harmon, Vouga, Tamstorf and Grinspun, 2008).
#include "cloth_separation.h"
#include "SansarClothFit/Bvh.h"
#include "SansarClothFit/Geometry.h"
#include "SansarClothFit/SurfaceValidation.h"
#include "fast_cloth.h"
#include <algorithm>
#include <tuple>

namespace DesignBlender {
namespace cf = SansarClothFit;
namespace {
struct Feature
{
    std::array<uint32_t, 4> ids; // point then triangle, or two edges
    bool edges;
    bool operator<(const Feature& b) const { return std::tie(edges, ids) < std::tie(b.edges, b.ids); }
    bool operator==(const Feature& b) const { return edges == b.edges && ids == b.ids; }
};

// weights * points along normal, at the end of the path, is at least gap.
struct Constraint
{
    Feature feature;
    std::array<double, 4> weights;
    cf::Vec3 normal;
    double gap;
};

struct Closest
{
    double distance;
    cf::Vec3 offset;
    std::array<double, 4> weights;
};

Closest closest(const Feature& f, const std::array<cf::Vec3, 4>& x)
{
    if (f.edges)
    {
        const auto q = cf::closestEdges(x[0], x[1], x[2], x[3]);
        return {cf::length(q.a - q.b), q.a - q.b, {1 - q.s, q.s, q.t - 1, -q.t}};
    }
    const auto q = cf::closestTriangle(x[0], x[1], x[2], x[3]);
    return {cf::length(x[0] - q.point), x[0] - q.point, {1, -q.bary[0], -q.bary[1], -q.bary[2]}};
}
}

bool validCarryPath(const cf::VbdScene& scene, const cf::Soa3& from, const cf::Soa3& to)
{
    if (!cf::validElementPath(scene.topology, from, to, true, scene.parallelFor))
        return false;
    cf::Soa3 displacement;
    displacement.resize(from.size());
    for (auto v : scene.topology.colors.ids)
        displacement.set(v, to.get(v) - from.get(v));
    cf::Bvh tree;
    tree.build(scene.topology, from, false, scene.animatedCloth ? 5 : 1);
    std::vector<double> fractions(from.size(), 1);
    limitFastCloth(scene.topology, from, displacement, fractions, 0,
        from, tree, from, scene.parallelFor, 0, cf::checkedIndex(scene.topology.colors.ids.size()));
    for (auto v : scene.topology.colors.ids)
        if (fractions[v] < 1)
            return false;
    return true;
}

void separateCarry(const cf::VbdScene& scene, const cf::Soa3& from, cf::Soa3& to,
                   const std::vector<CarryPlane>& planes)
{
    const auto& topology = scene.topology;
    cf::Bvh tree;
    tree.build(topology, from, false, 5);
    if (tree.nodes.empty())
        return;
    std::vector<uint32_t> faces;
    for (uint32_t f = 0; f < topology.faceA.size(); ++f)
        if (topology.movingFace(f))
            faces.push_back(f);
    std::vector<Constraint> constraints;
    for (unsigned round = 0; round < 16; ++round)
    {
        double travel = 0;
        for (auto v : topology.colors.ids)
            travel = std::max(travel, cf::length(to.get(v) - from.get(v)));
        std::vector<std::vector<Constraint>> found(faces.size());
        auto gather = [&](uint32_t index) {
            const auto f = faces[index];
            const auto a = topology.face(f);
            cf::Aabb box;
            for (auto v : a)
            {
                box.add(from.get(v));
                box.add(to.get(v));
            }
            auto add = [&](Feature feature) {
                const auto& ids = feature.ids;
                const unsigned split = feature.edges ? 2 : 1;
                bool free = false, prescribed = false;
                for (unsigned i = 0; i < 4; ++i)
                {
                    (topology.movingVertex(ids[i]) ? free : prescribed) = true;
                    if (i >= split)
                        for (unsigned j = 0; j < split; ++j)
                            if (ids[i] == ids[j] || topology.isStitched(ids[i], ids[j]))
                                return;
                }
                if (!free)
                    return;
                std::array<cf::Vec3, 4> x, d;
                double speed = 0;
                for (unsigned i = 0; i < 4; ++i)
                {
                    x[i] = from.get(ids[i]);
                    d[i] = to.get(ids[i]) - x[i];
                }
                for (unsigned i = 0; i < split; ++i)
                    for (unsigned j = split; j < 4; ++j)
                        speed = std::max(speed, cf::length(d[i] - d[j]));
                const auto start = closest(feature, x);
                const double band = topology.contactBand(topology.vertexMesh[ids[0]], topology.vertexMesh[ids[split]]);
                const double contact = feature.edges ? topology.edgeContactGap(ids[0], ids[1], ids[2], ids[3], band) :
                    topology.vertexFaceContactGap(ids[0], {ids[1], ids[2], ids[3]}, band);
                // Cloth that is close when flat only has to stay apart.
                const double goal = contact > 0 ? .25 * contact : 1e-5;
                if (start.distance - speed > goal || start.distance < 1e-12)
                    return;
                // Keep the gap the contact already has: prying touching layers apart
                // would unload them and let the upper garment slip.
                const double gap = prescribed ? std::min(goal, std::max(start.distance, 1e-5)) :
                                                .5 * std::min(goal, start.distance);
                if (round == 0)
                {
                    found[index].push_back({feature, start.weights, start.offset / start.distance, gap});
                    return;
                }
                // Later rounds look along the path for contacts the first ones missed.
                double time = 0;
                auto at = start;
                for (unsigned i = 0; i < 64 && time < 1 && speed > 0; ++i)
                {
                    const double reserve = std::min(gap, start.distance) * .25;
                    if (at.distance <= reserve || (at.distance - reserve) / speed < 1e-6)
                        break;
                    time = std::min(1., time + .8 * (at.distance - .5 * reserve) / speed);
                    auto moved = x;
                    for (unsigned k = 0; k < 4; ++k)
                        moved[k] += d[k] * time;
                    at = closest(feature, moved);
                }
                if ((time < 1 || at.distance < .5 * std::min(gap, start.distance)) && at.distance > 1e-12)
                    found[index].push_back({feature, at.weights, at.offset / at.distance, gap});
            };
            tree.query(box.expanded(travel + .25 * topology.contactBand(topology.faceMesh[f], topology.faceMesh[f])), [&](uint32_t g) {
                if (f == g)
                    return;
                const auto b = topology.face(g);
                for (unsigned k = 0; k < 3; ++k)
                {
                    add({{a[k], b[0], b[1], b[2]}, false});
                    add({{b[k], a[0], a[1], a[2]}, false});
                    for (unsigned j = 0; j < 3; ++j)
                    {
                        // One name per pair of edges, whichever triangle finds it.
                        const std::pair<uint32_t, uint32_t> p = std::minmax({a[k], a[(k+1)%3]}), q = std::minmax({b[j], b[(j+1)%3]});
                        const auto first = std::min(p, q), second = std::max(p, q);
                        add({{first.first, first.second, second.first, second.second}, true});
                    }
                }
            });
        };
        if (scene.parallelFor)
            scene.parallelFor(0, cf::checkedIndex(faces.size()), gather);
        else
            for (uint32_t i = 0; i < faces.size(); ++i)
                gather(i);
        std::vector<Constraint> fresh;
        for (auto& own : found)
            fresh.insert(fresh.end(), own.begin(), own.end());
        if (round && fresh.empty())
            return;
        std::stable_sort(fresh.begin(), fresh.end(), [](const auto& a, const auto& b) { return a.feature < b.feature; });
        fresh.erase(std::unique(fresh.begin(), fresh.end(),
            [](const auto& a, const auto& b) { return a.feature == b.feature; }), fresh.end());
        constraints.insert(constraints.end(), fresh.begin(), fresh.end());
        for (unsigned sweep = 0; sweep < 200; ++sweep)
        {
            double worst = 0;
            for (const auto& plane : planes)
            {
                const double depth = plane.offset - cf::dot(plane.normal, to.get(plane.vertex));
                if (depth <= 0)
                    continue;
                worst = std::max(worst, depth / plane.clearance);
                to.set(plane.vertex, to.get(plane.vertex) + plane.normal * depth);
            }
            for (const auto& c : constraints)
            {
                double value = -c.gap, scale = 0;
                for (unsigned i = 0; i < 4; ++i)
                {
                    value += c.weights[i] * cf::dot(c.normal, to.get(c.feature.ids[i]));
                    if (topology.movingVertex(c.feature.ids[i]))
                        scale += c.weights[i] * c.weights[i];
                }
                if (value >= 0 || scale < 1e-12)
                    continue;
                worst = std::max(worst, -value / c.gap);
                for (unsigned i = 0; i < 4; ++i)
                    if (topology.movingVertex(c.feature.ids[i]))
                        to.set(c.feature.ids[i], to.get(c.feature.ids[i]) - c.normal * (value * c.weights[i] / scale));
            }
            if (worst < .05)
            {
                // New constraints that already hold cannot change the path.
                if (round && sweep == 0)
                    return;
                break;
            }
        }
    }
}
}
