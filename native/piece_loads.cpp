// SPDX-License-Identifier: Apache-2.0
#include "piece_loads.h"
#include "SansarClothFit/Geometry.h"
#include <set>
#include <map>
#include "SansarClothFit/SpeedProfile.h"

namespace {
namespace cf = SansarClothFit;

// A stitch pulls its incident triangles as it closes. Stay on that side
// of the seam and within one mesh edge of a moving stitch endpoint.
std::vector<uint8_t> sewingVertices(const cf::VbdScene& scene, const std::vector<int32_t>& order)
{
    const auto& t = scene.topology;
    const auto& seams = scene.seams;
    if (!t.outfit || scene.animatedBody || scene.animatedCloth ||
        !scene.constructionPending() || seams.progress >= 1)
        return {};
    std::vector<uint8_t> sewing(scene.positions.size());
    for (const auto& stitch : seams.stitches)
    {
        // A surface attachment or a stitch already at its final target
        // does not pull open boundaries together.
        if (stitch.side != 0 || stitch.targetGap(seams.progress) <= stitch.targetGap(1))
            continue;
        cf::Vec3 difference{};
        for (unsigned i = 0; i < 4; ++i)
            if (stitch.weights[i] != 0)
                difference += scene.positions.get(stitch.vertices[i]) * stitch.weights[i];
        if (cf::length(difference) <= stitch.gap + cf::VbdScene::constructionWeldTolerance)
            continue;
        for (unsigned i = 0; i < 4; ++i)
        {
            const auto v = stitch.vertices[i];
            if (stitch.weights[i] == 0 || !t.movingVertex(v) || scene.pinStrength[v] >= .999)
                continue;
            sewing[v] = 1;
            for (auto j = t.neighbors.offsets[v]; j < t.neighbors.offsets[v+1]; ++j)
            {
                const auto w = t.neighbors.ids[j];
                if (order[w] == order[v] && t.movingVertex(w))
                    sewing[w] = 1;
            }
        }
    }
    return sewing;
}

struct LayerSurface {
    const cf::Topology& topology;
    const cf::Soa3& positions;
    cf::Bvh tree;
    uint32_t mesh;
    const std::vector<int32_t>& layers;
    std::map<int32_t, std::vector<uint8_t>> lowerNodes;
    double sewingRadius = 0;

    LayerSurface(const cf::Topology& t, const cf::Soa3& x, uint32_t m,
                 const std::vector<int32_t>& order) : topology(t), positions(x), mesh(m), layers(order)
    {
        tree.build(t, x, false);
        const auto begin = t.meshes[mesh].faceBegin;
        for (auto layer : std::set<int32_t>(layers.begin(), layers.end()))
        {
            auto& mask = lowerNodes[layer];
            mask.resize(tree.nodes.size());
            for (size_t i = tree.nodes.size(); i-->0;)
            {
                const auto& node = tree.nodes[i];
                mask[i] = node.primitive == cf::invalidId ? mask[node.left] || mask[node.right] :
                    t.faceMesh[node.primitive] == mesh && layers[node.primitive-begin] < layer;
            }
        }
    }

    // The two sides of a finished seam can still have separate particle IDs
    // while a different seam waits for the common weld.
    bool stitchedAcross(uint32_t a, uint32_t b) const
    {
        const auto& pairs = topology.stitched;
        const auto close = [&](uint32_t v, uint32_t w) {
            return cf::length(positions.get(v) - positions.get(w)) <= cf::VbdScene::constructionWeldTolerance;
        };
        auto it = std::lower_bound(pairs.begin(), pairs.end(), std::make_pair(a, 0u));
        for (; it != pairs.end() && it->first == a; ++it)
        {
            const auto c = it->second;
            if (!close(a, c))
                continue;
            for (auto j = topology.neighbors.offsets[c]; j < topology.neighbors.offsets[c+1]; ++j)
            {
                const auto d = topology.neighbors.ids[j];
                if (topology.isStitched(b, d) && close(b, d))
                    return true;
            }
        }
        return false;
    }

    // Whether a corner or edge of a lower triangle is on the cloth's open boundary.
    bool onOpenEdge(const std::vector<uint32_t>& feature) const
    {
        if (feature.size() == 3)
            return false;
        const auto a = feature[0];
        for (auto j = topology.vertexEdges.offsets[a]; j < topology.vertexEdges.offsets[a+1]; ++j)
        {
            const auto e = topology.vertexEdges.ids[j];
            if (topology.edgeOpp1[e] != cf::invalidId)
                continue;
            const auto b = topology.edgeA[e] == a ? topology.edgeB[e] : topology.edgeA[e];
            if (feature.size() == 2 && feature[1] != b)
                continue;
            if (!topology.outfit || !stitchedAcross(a, b))
                return true;
        }
        return false;
    }

    bool target(cf::Vec3 p, int32_t layer, double gap, double threshold, cf::Vec3& goal,
                cf::Vec3* guideNormal = nullptr, bool worn = false, double reach = .25) const
    {
        const auto mask = lowerNodes.find(layer);
        if (mask == lowerNodes.end() || mask->second.empty() || !mask->second[0])
            return false;
        double distance = reach;
        uint32_t nearest = cf::invalidId;
        cf::Vec3 foot{};
        const auto begin = topology.meshes[mesh].faceBegin;
        tree.nearest(p, distance, [&](uint32_t f) {
            cf::speedCount(cf::SpeedCounter::LayerTriangles);
            if (topology.faceMesh[f] != mesh || layers[f - begin] >= layer)
                return;
            const auto q = cf::closestSurfaceTriangle(topology, positions, f, p).point;
            const double d = cf::length(p - q);
            if (d < distance) { distance = d; nearest = f; foot = q; }
        }, 7, &mask->second);
        if (nearest == cf::invalidId)
            return false;
        const auto ids = topology.face(nearest);
        const auto closest = cf::closestSurfaceTriangle(topology, positions, nearest, p);
        std::vector<uint32_t> feature;
        for (unsigned k = 0; k < 3; ++k)
            if (closest.bary[k] > 1e-8)
                feature.push_back(ids[k]);
        cf::Vec3 normal{};
        for (auto j = topology.faces.offsets[feature.front()]; j < topology.faces.offsets[feature.front()+1]; ++j)
        {
            const auto f = topology.faces.ids[j];
            if (topology.faceMesh[f] != mesh || layers[f-begin] != layers[nearest-begin])
                continue;
            const auto face = topology.face(f);
            if (!std::all_of(feature.begin(), feature.end(), [&](uint32_t v) {
                    return std::find(face.begin(), face.end(), v) != face.end(); }))
                continue;
            normal += cf::unit(cf::cross(positions.get(face[1])-positions.get(face[0]),
                                         positions.get(face[2])-positions.get(face[0])));
        }
        normal = cf::unit(normal);
        double bodyDistance = .25;
        cf::Vec3 bodyFoot{};
        bool nearBody = false;
        if (!worn)
            tree.nearest(foot, bodyDistance, [&](uint32_t f) {
                if (!topology.meshes[topology.faceMesh[f]].solid)
                    return;
                const auto q = cf::closestSurfaceTriangle(topology, positions, f, foot).point;
                const double d = cf::length(foot - q);
                if (d < bodyDistance) { bodyDistance = d; bodyFoot = q; nearBody = true; }
            }, 2);
        if (nearBody && cf::dot(normal, foot-bodyFoot) < 0)
            normal = -normal;
        const double side = cf::dot(p-foot, normal);
        if (onOpenEdge(feature))
        {
            // A closing seam can draw cloth around a fixed armhole and trap
            // it underneath. Keep the starting clearance within one contact
            // search radius of that edge until the panels are sewn.
            if (guideNormal && distance < sewingRadius && !topology.movingFace(nearest))
            {
                threshold = gap;
                *guideNormal = normal;
            }
            else if (cf::length(p - foot - normal * side) > gap)
                return false; // Cloth past an open hem can hang freely.
        }
        if (side >= threshold - 1e-10)
            return false;
        goal = p + normal * (gap - side);
        return true;
    }
};

std::vector<int32_t> vertexLayers(const cf::Topology& t, uint32_t mesh,
                                  const std::vector<int32_t>& layers)
{
    std::vector<int32_t> result(t.vertexMesh.size(), -1001);
    std::vector<int32_t> minimum(t.vertexMesh.size(), 1001);
    const auto range = t.meshes[mesh];
    for (uint32_t f = range.faceBegin; f < range.faceEnd; ++f)
        for (auto v : t.face(f))
        {
            result[v] = std::max(result[v], layers[f - range.faceBegin]);
            minimum[v] = std::min(minimum[v], layers[f - range.faceBegin]);
        }
    for (uint32_t v = range.vertexBegin; v < range.vertexEnd; ++v)
        if (minimum[v] != result[v])
            result[v] = -1001; // A sewn boundary belongs to both layers.
    return result;
}
}

namespace DesignBlender {
bool layerCornersOrdered(const cf::VbdScene& scene)
{
    const auto& layers = scene.triangleLayers;
    if (layers.empty())
        return true;
    const auto mesh = scene.pieceLoadMesh;
    const auto range = scene.topology.meshes[mesh];
    LayerSurface surface(scene.topology, scene.positions, mesh, layers);
    for (uint32_t f = range.faceBegin; f < range.faceEnd; ++f)
        for (auto v : scene.topology.face(f))
        {
            cf::Vec3 goal;
            if (surface.target(scene.positions.get(v), layers[f-range.faceBegin],
                               2 * range.halfThickness + .0015, 0, goal, nullptr, true, scene.queryRadius))
                return false;
        }
    return true;
}

void arrangeLayers(cf::VbdScene& scene)
{
    const auto& layers = scene.triangleLayers;
    if (layers.empty())
        return;
    const auto& topology = scene.topology;
    auto& positions = scene.positions;
    const auto mesh = scene.pieceLoadMesh;
    const auto range = topology.meshes[mesh];
    const auto order = vertexLayers(topology, mesh, layers);
    const double gap = 2 * range.halfThickness + .0015;
    if (scene.animatedBody && topology.outfit)
    {
        LayerSurface surface(topology, positions, mesh, layers);
        bool ordered = true;
        auto check = [&](cf::Vec3 point, int32_t layer) {
            cf::Vec3 goal;
            ordered &= !surface.target(point, layer, gap, 0, goal, nullptr, true, scene.queryRadius);
        };
        for (uint32_t f = range.faceBegin; f < range.faceEnd && ordered; ++f)
        {
            const auto ids = topology.face(f);
            const auto layer = layers[f-range.faceBegin];
            cf::Vec3 center{};
            for (unsigned k = 0; k < 3; ++k)
            {
                check(positions.get(ids[k]), layer);
                check((positions.get(ids[k]) + positions.get(ids[(k+1)%3])) * .5, layer);
                center += positions.get(ids[k]) / 3;
            }
            check(center, layer);
        }
        // A worn outfit needs no new gap opening at its sewn shoulders.
        if (ordered)
            return;
    }
    // Repair the private starting shape in layer order. Only its certified
    // endpoint is handed to ordinary body and cloth admission.
    for (auto layer : std::set<int32_t>(layers.begin(), layers.end()))
        for (unsigned pass = 0; pass < 128; ++pass)
        {
            LayerSurface surface(topology, positions, mesh, layers);
            auto next = positions;
            std::vector<cf::Vec3> moves(positions.size());
            std::vector<double> weights(positions.size());
            bool moved = false;
            auto correct = [&](const std::array<uint32_t,3>& ids, const std::array<double,3>& bary) {
                cf::Vec3 point{};
                double movable = 0;
                for (unsigned k = 0; k < 3; ++k)
                {
                    point += positions.get(ids[k]) * bary[k];
                    if (scene.pinStrength[ids[k]] < .999 && order[ids[k]] == layer)
                        movable += bary[k] * bary[k];
                }
                cf::Vec3 goal;
                if (movable == 0 || !surface.target(point, layer, gap, gap, goal))
                    return;
                for (unsigned k = 0; k < 3; ++k)
                    if (bary[k] > 0 && scene.pinStrength[ids[k]] < .999 && order[ids[k]] == layer)
                    {
                        moves[ids[k]] += (goal - point) * (bary[k] / movable);
                        weights[ids[k]] += 1;
                    }
            };
            for (uint32_t f = range.faceBegin; f < range.faceEnd; ++f)
                if (layers[f-range.faceBegin] == layer)
                {
                    const auto ids = topology.face(f);
                    correct(ids, {1./3,1./3,1./3});
                    for (unsigned k = 0; k < 3; ++k)
                    {
                        std::array<double,3> bary{};
                        bary[k] = bary[(k+1)%3] = .5;
                        correct(ids, bary);
                    }
                }
            for (uint32_t v = range.vertexBegin; v < range.vertexEnd; ++v)
            {
                if (scene.pinStrength[v] >= .999 || order[v] != layer)
                    continue;
                cf::Vec3 goal;
                if (surface.target(positions.get(v), layer, gap, gap, goal))
                {
                    moves[v] += goal - positions.get(v);
                    weights[v] += 1;
                }
                if (weights[v] == 0)
                    continue;
                moves[v] = moves[v] / weights[v];
            }
            // Spread recovery over neighboring cloth instead of making a
            // sharp crease at a change in the nearest lower triangle.
            for (unsigned smoothing = 0; smoothing < 8; ++smoothing)
            {
                auto smooth = moves;
                for (uint32_t v = range.vertexBegin; v < range.vertexEnd; ++v)
                {
                    if (scene.pinStrength[v] >= .999 || order[v] != layer)
                        continue;
                    cf::Vec3 sum = moves[v];
                    unsigned count = 1;
                    for (auto j = topology.neighbors.offsets[v]; j < topology.neighbors.offsets[v+1]; ++j)
                    {
                        const auto other = topology.neighbors.ids[j];
                        if (order[other] == layer) { sum += moves[other]; ++count; }
                    }
                    smooth[v] = moves[v] * .5 + sum * (.5 / count);
                }
                moves = std::move(smooth);
            }
            for (uint32_t v = range.vertexBegin; v < range.vertexEnd; ++v)
            {
                if (scene.pinStrength[v] >= .999 || order[v] != layer)
                    continue;
                auto move = moves[v];
                const double distance = cf::length(move);
                if (distance < 1e-10)
                    continue;
                if (distance > .005)
                    move = move * (.005 / distance);
                next.set(v, positions.get(v) + move);
                moved = true;
            }
            positions = std::move(next);
            if (!moved)
                break;
        }
}
}

namespace SansarClothFit {
void VbdScene::preparePieceLoads()
{
    SpeedScope profile(SpeedKernel::PieceLoads);
    if (trianglePressures.empty() && triangleLayers.empty())
        return;
    pressureForces.resize(positions.size());
    layerTargets = positions;
    layerStiffness.assign(positions.size(), 0);
    layerGuideNormals.clear();
    for (uint32_t v = 0; v < positions.size(); ++v)
        pressureForces.set(v, {});
    const auto range = topology.meshes[pieceLoadMesh];
    if (!trianglePressures.empty())
        for (uint32_t f = range.faceBegin; f < range.faceEnd; ++f)
        {
            const auto ids = topology.face(f);
            const auto force = cross(positions.get(ids[1]) - positions.get(ids[0]),
                                     positions.get(ids[2]) - positions.get(ids[0])) *
                               (trianglePressures[f - range.faceBegin] / 6);
            for (auto v : ids)
                pressureForces.set(v, pressureForces.get(v) + force);
        }
    if (triangleLayers.empty())
        return;
    const auto order = vertexLayers(topology, pieceLoadMesh, triangleLayers);
    LayerSurface surface(topology, positions, pieceLoadMesh, triangleLayers);
    const auto sewing = sewingVertices(*this, order);
    surface.sewingRadius = queryRadius;
    layerGuideNormals.resize(sewing.size());
    for (uint32_t v = range.vertexBegin; v < range.vertexEnd; ++v)
    {
        if (pinStrength[v] >= .999)
            continue;
        cf::Vec3 goal;
        auto* normal = !sewing.empty() && sewing[v] ? &layerGuideNormals[v] : nullptr;
        if (surface.target(positions.get(v), order[v], 2 * range.halfThickness + .0015, 0, goal, normal))
        {
            const auto move = goal - positions.get(v);
            layerTargets.set(v, positions.get(v) + move * std::min(1., .005 / length(move)));
            layerStiffness[v] = 1000 * vertexAreas[v];
        }
    }
}

void VbdScene::pieceLoadBlock(uint32_t v, Vec3& force, Mat3& hessian) const
{
    if (pressureForces.size() != positions.size())
        return;
    force += pressureForces.get(v);
    const double stiffness = layerStiffness[v];
    if (!layerGuideNormals.empty() && !(layerGuideNormals[v] == Vec3{}))
    {
        const auto n = layerGuideNormals[v];
        force += n * (stiffness * dot(layerTargets.get(v) - positions.get(v), n));
        hessian.addOuter(n, n, stiffness);
        return;
    }
    force += (layerTargets.get(v) - positions.get(v)) * stiffness;
    for (unsigned k = 0; k < 3; ++k)
        hessian.a[k][k] += stiffness;
}

double VbdScene::pieceLoadEnergy(uint32_t v, Vec3 point) const
{
    if (pressureForces.size() != positions.size())
        return 0;
    const auto d = point - layerTargets.get(v);
    if (!layerGuideNormals.empty() && !(layerGuideNormals[v] == Vec3{}))
    {
        const double offset = dot(d, layerGuideNormals[v]);
        return -dot(pressureForces.get(v), d) + .5 * layerStiffness[v] * offset * offset;
    }
    return -dot(pressureForces.get(v), d) + .5 * layerStiffness[v] * dot(d, d);
}

double VbdScene::pieceLoadEnergy(const Soa3& x) const
{
    double result = 0;
    for (auto v : topology.colors.ids)
        result += pieceLoadEnergy(v, x.get(v));
    return result;
}
}
