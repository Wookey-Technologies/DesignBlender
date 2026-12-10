// SPDX-License-Identifier: Apache-2.0
#include "fast_cloth.h"

namespace DesignBlender {
namespace cf = SansarClothFit;

// Distance cannot close faster than the largest relative corner speed.
// Stop at a positive distance, including when advancement takes too long.
template <class Distance>
static double advance(const std::array<cf::Vec3, 4>& x, const std::array<cf::Vec3, 4>& d,
                      unsigned split, double limit, Distance distance)
{
    double speed = 0;
    for (unsigned i = 0; i < split; ++i)
        for (unsigned j = split; j < 4; ++j)
            speed = std::max(speed, cf::length(d[i] - d[j]));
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
                         const cf::PreparedDat& bounds, const cf::Bvh& tree,
                         const cf::ContactExecutor& executor)
{
    bool moving = false, translation = true, first = true;
    cf::Vec3 common{};
    for (auto v : topology.colors.ids)
    {
        const auto move = displacement.get(v) * fractions[v];
        if (first)
        {
            common = move;
            first = false;
        }
        translation &= cf::length(move - common) <= 1e-12;
        moving |= cf::length(move) > 1e-12;
    }
    // Translating the whole cloth preserves every cloth/cloth distance.
    if (!moving || translation)
        return 1;
    std::vector<cf::Vec3> moves(positions.size());
    std::vector<uint8_t> fast(positions.size());
    for (auto v : topology.colors.ids)
        moves[v] = displacement.get(v) * fractions[v];
    bool needed = false;
    for (const auto& mesh : topology.meshes)
        if (mesh.active)
            for (uint32_t v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
            {
                fast[v] = cf::length(positions.get(v) + moves[v] - bounds.reference.get(v)) > bounds.radius + 1e-10;
                needed |= fast[v];
            }
    if (!needed)
        return 1;

    // Reuse the contact tree's partition, with boxes enclosing the whole chord.
    std::vector<cf::Aabb> boxes(tree.nodes.size());
    for (size_t i = tree.nodes.size(); i-- > 0;)
    {
        const auto& node = tree.nodes[i];
        if (!(node.kinds & 1))
            continue;
        if (node.primitive != cf::invalidId)
            for (auto v : topology.face(node.primitive))
            {
                boxes[i].add(positions.get(v));
                boxes[i].add(positions.get(v) + moves[v]);
            }
        else
        {
            if (tree.nodes[node.left].kinds & 1)
                boxes[i].add(boxes[node.left]);
            if (tree.nodes[node.right].kinds & 1)
                boxes[i].add(boxes[node.right]);
        }
    }
    std::vector<double> limits(topology.faceA.size(), 1);
    auto check = [&](uint32_t f) {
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
            std::array<cf::Vec3, 4> x, d;
            for (unsigned k = 0; k < 4; ++k)
            {
                x[k] = positions.get(ids[k]);
                d[k] = moves[ids[k]];
            }
            if (distance(x) > speed * limits[f] + 1e-6)
                return;
            const double band = topology.contactBand(topology.vertexMesh[ids[0]], topology.vertexMesh[ids[split]]);
            const double gap = split == 1 ? topology.vertexFaceContactGap(ids[0], {ids[1], ids[2], ids[3]}, band) :
                                           topology.edgeContactGap(ids[0], ids[1], ids[2], ids[3], band);
            if (gap == 0)
                return;
            limits[f] = advance(x, d, split, limits[f], distance);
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
            if (!(node.kinds & 1) || !box.overlaps(boxes[i]))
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
            for (unsigned k = 0; k < 3; ++k)
            {
                feature({a[k], b[0], b[1], b[2]}, 1, vertexFace);
                feature({b[k], a[0], a[1], a[2]}, 1, vertexFace);
                for (unsigned j = 0; j < 3; ++j)
                    feature({a[k], a[(k + 1) % 3], b[j], b[(j + 1) % 3]}, 2, edgeEdge);
            }
        }
    };
    for (const auto& mesh : topology.meshes)
        if (mesh.active)
        {
            if (executor)
                executor(mesh.faceBegin, mesh.faceEnd, check);
            else
                for (uint32_t f = mesh.faceBegin; f < mesh.faceEnd; ++f)
                    check(f);
        }
    return *std::min_element(limits.begin(), limits.end());
}
}
