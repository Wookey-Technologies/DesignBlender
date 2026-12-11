// SPDX-License-Identifier: Apache-2.0
// A tack is a short thread between two grips of cloth, or from cloth to the body.
#include "point_holds.h"

namespace DesignBlender {
namespace cf = SansarClothFit;

constexpr double closing = .5; // m/s; a hand drawing the thread in
constexpr double lead = .01;   // m; the most it pulls ahead of cloth that cannot follow
constexpr double steep = .5;   // rise over distance of an end that comes down by itself
constexpr double level = .03;  // m; nearer than this, the last of the rise fades

// Bodies come before the cloth in the solver, in the order they were added.
static cf::Vec3 onBody(const cf::VbdScene& scene, uint32_t cloth, const Tack& tack)
{
    std::array<cf::Vec3, 3> corner;
    for (unsigned k = 0; k < 3; ++k)
    {
        auto index = tack.b[k];
        for (uint32_t mesh = 0; mesh < scene.topology.meshes.size(); ++mesh)
        {
            const auto& range = scene.topology.meshes[mesh];
            if (mesh == cloth)
                continue;
            if (index < range.vertexEnd - range.vertexBegin)
            {
                corner[k] = scene.positions.get(range.vertexBegin + index);
                break;
            }
            index -= range.vertexEnd - range.vertexBegin;
        }
    }
    const auto& own = scene.topology.meshes[cloth];
    const auto normal = cf::unit(cf::cross(corner[1] - corner[0], corner[2] - corner[0]));
    return corner[0] * tack.wb[0] + corner[1] * tack.wb[1] + corner[2] * tack.wb[2] +
           normal * (own.bodySkinOffset + own.halfThickness + .0005);
}

// The thread from one end to the other, and how long it may be when tight.
static cf::Vec3 thread(const cf::VbdScene& scene, uint32_t cloth, const Tack& tack, double& tight)
{
    cf::Vec3 a{}, b{};
    for (unsigned k = 0; k < 3; ++k)
    {
        a += scene.positions.get(scene.particle(cloth, tack.a[k])) * tack.wa[k];
        if (!tack.body)
            b += scene.positions.get(scene.particle(cloth, tack.b[k])) * tack.wb[k];
    }
    tight = tack.length;
    if (tack.body)
        b = onBody(scene, cloth, tack);
    else
        tight += 2 * scene.topology.meshes[cloth].halfThickness + .001;
    return b - a;
}

// Level cloth would only crumple between its two ends. Raise the freer end over
// the other one, as a hand folds a corner, until it can come down on it.
static cf::Vec3 raise(const cf::VbdScene& scene, uint32_t cloth, const Tack& tack, cf::Vec3 delta, double pull)
{
    const double distance = cf::length(delta);
    if (!tack.side || distance < 1e-9)
        return {};
    std::array<cf::Vec3, 3> corner;
    for (unsigned k = 0; k < 3; ++k)
        corner[k] = scene.positions.get(scene.particle(cloth, tack.b[k]));
    const auto up = cf::unit(cf::cross(corner[1] - corner[0], corner[2] - corner[0])) * double(tack.side);
    const double risen = std::max(0., -cf::dot(delta, up)) / (steep * distance);
    return up * (pull * std::max(0., 1 - risen) * std::min(1., distance / level));
}

void PointHolds::shorten(const cf::VbdScene& scene, uint32_t mesh, double seconds)
{
    // Open seams come first: a tacked collar has to be sewn on before it folds.
    if (scene.constructionPending() && scene.seams.progress < 1)
        return;
    for (auto& tack : tacks)
    {
        double tight;
        const auto delta = thread(scene, mesh, tack, tight);
        const double distance = cf::length(delta);
        tack.reach = std::max(tight, std::max(std::min(tack.reach, distance), distance - lead) - closing * seconds);
    }
}

void PointHolds::pull(const cf::VbdScene& scene, uint32_t mesh, const Pull& add) const
{
    for (const auto& tack : tacks)
    {
        double tight;
        auto delta = thread(scene, mesh, tack, tight);
        const double distance = cf::length(delta);
        if (distance <= tack.reach) // a slack thread pulls nothing
            continue;
        const double pull = distance - tack.reach;
        delta = delta * (pull / distance) + raise(scene, mesh, tack, delta, pull);
        auto frozen = [&](const std::array<uint32_t, 3>& ids) {
            return std::all_of(ids.begin(), ids.end(), [&](auto v) {
                return scene.pinFrames[scene.particle(mesh, v)] == cf::PinFrame::WorldLocked;
            });
        };
        const double left = tack.body || frozen(tack.b) ? 1 : .5, right = frozen(tack.a) ? 1 : .5;
        for (const auto& spring : tack.left)
            add(spring, scene.positions.get(scene.particle(mesh, spring.vertex)) + delta * left, !tack.body);
        for (const auto& spring : tack.right)
            add(spring, scene.positions.get(scene.particle(mesh, spring.vertex)) - delta * right, true);
    }
}
}
