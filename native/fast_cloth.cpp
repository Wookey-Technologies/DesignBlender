// SPDX-License-Identifier: Apache-2.0
#include "fast_cloth.h"

namespace DesignBlender {
namespace cf = SansarClothFit;

// Distance cannot close faster than the largest relative corner speed.
// Stop at a positive distance, including when advancement takes too long.
template <class Distance>
static double advance(const std::array<cf::Vec3, 4>& x, const std::array<cf::Vec3, 4>& d,
                      double speed, double limit, Distance distance)
{
    if (speed == 0)
        return limit;
    const double reserve = std::min(1e-6, distance(x) * .1);
    double time = 0;
    for (unsigned iteration = 0; iteration < 64; ++iteration)
    {
        std::array<cf::Vec3, 4> at;
        for (unsigned k = 0; k < 4; ++k)
            at[k] = x[k] + d[k] * time;
        const double safe = (distance(at) - reserve) / speed;
        if (safe >= limit - time)
            return limit;
        if (safe <= 1e-8)
            return time;
        time += .9 * safe;
    }
    return time;
}

double fastClothFraction(const cf::Topology& topology, const cf::Soa3& positions,
                         const cf::Soa3& displacement, const std::vector<double>& fractions,
                         double radius, const cf::Soa3& reference, const cf::Bvh& tree, const cf::Soa3& anchor,
                         const cf::ContactExecutor& executor, uint32_t begin, uint32_t end)
{
    bool moving = false, translation = begin == 0 && end == topology.colors.ids.size(), first = true;
    cf::Vec3 common{};
    std::vector<cf::Vec3> moves(positions.size());
    for (uint32_t k = begin; k < end; ++k)
    {
        const auto v = topology.colors.ids[k];
        const auto move = displacement.get(v) * fractions[v];
        moves[v] = move;
        if (first) { common = move; first = false; }
        translation = translation && cf::length(move - common) <= 1e-12;
        moving |= cf::length(move) > 1e-12;
    }
    if (!moving || translation)
        return 1;
    std::vector<uint8_t> fast(positions.size());
    std::vector<uint32_t> faces;
    for (auto v : topology.colors.ids)
    {
        fast[v] = cf::length(positions.get(v) + moves[v] - reference.get(v)) > radius + 1e-10;
        if (fast[v])
            for (auto j = topology.faces.offsets[v]; j < topology.faces.offsets[v + 1]; ++j)
                faces.push_back(topology.faces.ids[j]);
    }
    if (faces.empty())
        return 1;
    std::sort(faces.begin(), faces.end());
    faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    // The tree stays at its gather anchor. Expand queries by all intervening
    // travel, then test each leaf against its actual swept box.
    double padding = 1e-9;
    for (auto v : topology.colors.ids)
    {
        const auto before = positions.get(v) - anchor.get(v);
        const auto after = before + moves[v];
        for (unsigned k = 0; k < 3; ++k)
            padding = std::max({padding, std::abs(before[k]), std::abs(after[k])});
    }
    std::vector<double> limits(topology.faceA.size(), 1);
    auto check = [&](uint32_t index) {
        const auto f = faces[index];
        const auto a = topology.face(f);
        if (!(fast[a[0]] || fast[a[1]] || fast[a[2]]))
            return;
        cf::Aabb box;
        for (auto v : a)
        {
            box.add(positions.get(v));
            box.add(positions.get(v) + moves[v]);
        }
        box = box.expanded(1e-6);
        const auto query = box.expanded(padding);
        auto feature = [&](std::array<uint32_t, 4> ids, unsigned split, auto distance) {
            if (!(fast[ids[0]] || fast[ids[1]] || fast[ids[2]] || fast[ids[3]]))
                return;
            double speed = 0;
            for (unsigned i = 0; i < split; ++i)
                for (unsigned j = split; j < 4; ++j)
                {
                    if (ids[i] == ids[j])
                        return;
                    speed = std::max(speed, cf::length(moves[ids[i]] - moves[ids[j]]));
                }
            if (speed <= 1e-12)
                return;
            const double contactBand = topology.contactBand(topology.vertexMesh[ids[0]], topology.vertexMesh[ids[split]]);
            const double gap = split == 1 ? topology.vertexFaceContactGap(ids[0], {ids[1], ids[2], ids[3]}, contactBand) :
                                           topology.edgeContactGap(ids[0], ids[1], ids[2], ids[3], contactBand);
            if (gap == 0)
                return;
            std::array<cf::Vec3, 4> x, d;
            cf::Aabb positive, negative;
            for (unsigned k = 0; k < 4; ++k)
            {
                x[k] = positions.get(ids[k]);
                d[k] = moves[ids[k]];
                auto& side = k < split ? positive : negative;
                side.add(x[k]);
                side.add(x[k] + d[k]);
            }
            if (!positive.expanded(1e-6).overlaps(negative))
                return;
            const double initial = distance(x);
            if (initial > speed * limits[f] + 1e-6)
                return;
            limits[f] = advance(x, d, speed, limits[f], distance);
        };
        auto vertexFace = [](const auto& x) {
            return cf::length(x[0] - cf::closestTriangle(x[0], x[1], x[2], x[3]).point);
        };
        auto edgeEdge = [](const auto& x) {
            const auto pair = cf::closestEdges(x[0], x[1], x[2], x[3]);
            return cf::length(pair.a - pair.b);
        };
        std::array<uint32_t, 128> stack{};
        size_t size = tree.nodes.empty() ? 0 : 1;
        while (size)
        {
            const auto i = stack[--size];
            const auto& node = tree.nodes[i];
            if (!(node.kinds & 1) || !query.overlaps(node.box))
                continue;
            if (node.primitive == cf::invalidId)
            {
                if (size + 2 > stack.size())
                    throw std::runtime_error("The garment is too complex to check for overlaps.");
                stack[size++] = node.left;
                stack[size++] = node.right;
                continue;
            }
            const auto g = node.primitive;
            const auto b = topology.face(g);
            if (f == g || (g < f && (fast[b[0]] || fast[b[1]] || fast[b[2]])))
                continue;
            cf::Aabb swept;
            for (auto v : b)
            {
                swept.add(positions.get(v));
                swept.add(positions.get(v) + moves[v]);
            }
            if (!box.overlaps(swept))
                continue;
            for (unsigned k = 0; k < 3; ++k)
            {
                feature({a[k], b[0], b[1], b[2]}, 1, vertexFace);
                feature({b[k], a[0], a[1], a[2]}, 1, vertexFace);
                for (unsigned j = 0; j < 3; ++j)
                    feature({a[k], a[(k + 1) % 3], b[j], b[(j + 1) % 3]}, 2, edgeEdge);
            }
        }
    };
    if (executor)
        executor(0, cf::checkedIndex(faces.size()), check);
    else
        for (uint32_t f = 0; f < faces.size(); ++f)
            check(f);
    return *std::min_element(limits.begin(), limits.end());
}
}
