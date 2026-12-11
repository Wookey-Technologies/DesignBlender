// SPDX-License-Identifier: Apache-2.0
#include "SansarClothFit/VbdScene.h"
#include <algorithm>
#include <map>
#include <numeric>

namespace SansarClothFit {

static std::vector<Vec3> scaledPattern(const MeshInput& source, double scale)
{
    std::vector<uint32_t> parent(source.rest.size());
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](uint32_t v) {
        while (parent[v] != v) { parent[v] = parent[parent[v]]; v = parent[v]; }
        return v;
    };
    for (const auto tri : source.triangles)
        for (unsigned k = 1; k < 3; ++k)
            parent[root(tri[k])] = root(tri[0]);
    std::map<uint32_t, std::pair<double, double>> bounds;
    for (uint32_t i = 0; i < parent.size(); ++i)
    {
        parent[i] = root(i);
        const auto x = source.rest[i].x;
        auto inserted = bounds.emplace(parent[i], std::make_pair(x, x));
        auto& range = inserted.first->second;
        range.first = std::min(range.first, x);
        range.second = std::max(range.second, x);
    }
    std::vector<std::pair<double, uint32_t>> order;
    for (const auto& item : bounds)
        order.emplace_back(item.second.first, item.first);
    std::sort(order.begin(), order.end());
    std::map<uint32_t, double> offsets;
    double left = 0, previous = 0, correction = 0;
    bool first = true;
    for (const auto& item : order)
    {
        const auto range = bounds.at(item.second);
        // cloth_input separates pieces by one metre; it is not cloth length.
        if (first || range.first - previous > .999999)
        {
            correction = left - range.first * scale;
            first = false;
        }
        offsets[item.second] = correction;
        previous = std::max(previous, range.second);
        left = previous * scale + correction + 1;
    }
    auto rest = source.rest;
    for (uint32_t i = 0; i < rest.size(); ++i)
    {
        rest[i] = rest[i] * scale;
        rest[i].x += offsets.at(parent[i]);
    }
    return rest;
}

// The stretch that 98% of the cloth area stays below. One bad spot, at a pin or
// the end of a seam, must not keep the rest of the garment from shrinking.
double VbdScene::restStretch(uint32_t mesh, const std::vector<uint8_t>& locked) const
{
    std::vector<std::pair<double, double>> stretches; // stretch, pattern area
    double total = 0;
    const auto range = topology.meshes.at(mesh);
    const auto& triangles = particleMaps.at(mesh).originalTriangles;
    for (uint32_t f = range.faceBegin; f < range.faceEnd; ++f)
    {
        const auto original = triangles[f - range.faceBegin];
        if (locked[original[0]] && locked[original[1]] && locked[original[2]])
            continue;
        const auto ids = topology.face(f);
        const auto u = panelRest[f][1] - panelRest[f][0], v = panelRest[f][2] - panelRest[f][0];
        const double area = std::abs(u.x * v.y - u.y * v.x);
        stretches.emplace_back(maximumStretch(material[f],
            {positions.get(ids[0]), positions.get(ids[1]), positions.get(ids[2])}), area);
        total += area;
    }
    std::sort(stretches.begin(), stretches.end());
    double below = 0;
    for (const auto& item : stretches)
        if ((below += item.second) >= .98 * total)
            return item.first;
    return 0;
}

void VbdScene::resizeRest(uint32_t mesh, const MeshInput& source, double scale, double radius,
                          const std::vector<double>& triangleScales)
{
    auto saved = snapshot(false);
    const auto range = topology.meshes.at(mesh);
    const auto& mapping = particleMaps.at(mesh);
    const auto pattern = scaledPattern(source, scale);
    std::vector<uint8_t> written(positions.size(), 0);
    // A weld retains its first panel's rest, just as addMesh does.
    for (uint32_t i = 0; i < source.rest.size(); ++i)
    {
        const auto v = particle(mesh, i);
        if (!written[v])
            saved.rest.set(v, pattern[i]);
        written[v] = 1;
    }
    for (uint32_t f = range.faceBegin; f < range.faceEnd; ++f)
    {
        const auto local = f - range.faceBegin;
        const double localScale = triangleScales.empty() ? 1 : triangleScales[local];
        saved.charts[f] = source.charts[local];
        for (unsigned k = 0; k < 3; ++k)
        {
            saved.charts[f].metric[k] = (source.charts[local].metric[k] * localScale) * scale;
            saved.panelRest[f][k] = source.cornerRest.empty()
                ? (triangleScales.empty() ? pattern[mapping.originalTriangles[local][k]]
                                          : (source.charts[local].metric[k] * localScale) * scale)
                : (source.cornerRest[local][k] * localScale) * scale;
        }
    }
    auto& input = meshSources[mesh];
    if (!triangleScales.empty())
        input.cornerRest.assign(saved.panelRest.begin() + range.faceBegin,
                                saved.panelRest.begin() + range.faceEnd);
    else
        input.cornerRest = source.cornerRest;
    input.bodySkinOffset = topology.meshes[mesh].bodySkinOffset =
        std::min({source.fabric.bodySkinOffset, .55 * radius,
                  radius - 2 * source.halfThickness - .0005 - 1e-6});
    queryRadius = radius;
    elasticRestScale = scale;
    // Restore rebuilds triangles, areas, masses, bending and seam weights,
    // recooks contact rest gaps and invalidates the old contact/settle caches.
    restore(saved);
    prePass = snapshot(false);
}
}
