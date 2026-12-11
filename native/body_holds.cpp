// SPDX-License-Identifier: Apache-2.0
#include "body_holds.h"
#include "SansarClothFit/Geometry.h"

namespace DesignBlender {
namespace cf = SansarClothFit;

void BodyHolds::prepare(const cf::VbdScene& scene)
{
    bodyTree.build(scene.topology, scene.positions, false, 2);
}

cf::Vec3 BodyHolds::nearest(const cf::VbdScene& scene, cf::Vec3 p, double clearance) const
{
    double radius = std::numeric_limits<double>::infinity();
    cf::Vec3 foot, normal;
    bodyTree.nearest(p, radius, [&](uint32_t face) {
        const auto ids = scene.topology.face(face);
        const auto a = scene.positions.get(ids[0]), b = scene.positions.get(ids[1]), c = scene.positions.get(ids[2]);
        const auto q = cf::closestTriangle(p, a, b, c).point;
        const double distance = cf::length(p - q);
        if (distance < radius)
        {
            radius = distance;
            foot = q;
            normal = cf::unit(cf::cross(b - a, c - a));
        }
    }, 2);
    const auto offset = p - foot;
    if (cf::length(offset) > 1e-12 && cf::dot(offset, normal) >= 0)
        normal = cf::unit(offset);
    return foot + normal * clearance;
}

// Follow the body within each point's starting cross-band plane.
cf::Vec3 BodyHolds::surface(const cf::VbdScene& scene, cf::Vec3 p, cf::Vec3 reference,
                           cf::Vec3 across, double clearance) const
{
    p = p - across * cf::dot(p - reference, across);
    double radius = std::numeric_limits<double>::infinity();
    cf::Vec3 foot, normal;
    bodyTree.nearest(p, radius, [&](uint32_t face) {
        const auto ids = scene.topology.face(face);
        const std::array<cf::Vec3, 3> tri{scene.positions.get(ids[0]), scene.positions.get(ids[1]), scene.positions.get(ids[2])};
        std::array<double, 3> height;
        for (unsigned k = 0; k < 3; ++k)
        {
            height[k] = cf::dot(tri[k] - reference, across);
            if (std::abs(height[k]) < 1e-12)
                height[k] = 0;
        }
        std::vector<cf::Vec3> cuts;
        for (unsigned k = 0; k < 3; ++k)
        {
            const auto a = tri[k], b = tri[(k + 1) % 3];
            const double da = height[k], db = height[(k + 1) % 3];
            if (da == 0)
                cuts.push_back(a);
            if ((da < 0 && db > 0) || (da > 0 && db < 0))
                cuts.push_back(a + (b - a) * (da / (da - db)));
        }
        if (cuts.empty())
            return;
        const auto arm = cuts.size() > 1 ? cuts[1] - cuts[0] : cf::Vec3{};
        const auto size = cf::dot(arm, arm);
        const auto q = cuts.size() == 3 ? cf::closestTriangle(p, tri[0], tri[1], tri[2]).point :
            cuts[0] + arm * (size > 0 ? std::clamp(cf::dot(p - cuts[0], arm) / size, 0., 1.) : 0.);
        const double distance = cf::length(p - q);
        if (distance < radius)
        {
            radius = distance;
            foot = q;
            normal = cf::unit(cf::cross(tri[1] - tri[0], tri[2] - tri[0]));
        }
    }, 2);
    const auto outward = normal - across * cf::dot(normal, across);
    if (std::isfinite(radius) && cf::dot(outward, outward) > 1e-12)
        return foot + outward * (clearance / cf::dot(outward, outward));
    // The starting plane can miss a short body part. Still bring the band in.
    return nearest(scene, p, clearance);
}

void BodyHolds::apply(cf::VbdScene& scene, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds)
{
    const auto n = scene.positions.size();
    std::vector<uint8_t> grabbed(n, 0);
    for (auto vertex : hand)
        grabbed[scene.particle(mesh, vertex)] = 1;
    std::vector<double> stiffness(n, 0);
    std::vector<cf::Vec3> weighted(n);
    std::vector<uint8_t> anchored(n, 0);
    std::vector<cf::Mat3> axes(n);
    const auto& cloth = scene.topology.meshes[mesh];
    const double skin = cloth.bodySkinOffset + cloth.halfThickness + .0005;
    // Leave room for the seam's joining chord before bringing the band in.
    const double clearance = scene.constructionPending() ? std::max(skin, 1.6 * scene.queryRadius) : skin;
    for (auto& band : bands)
    {
        for (size_t i = 0; i < band.vertices.size(); ++i)
        {
            const auto v = scene.particle(mesh, band.vertices[i]);
            if (scene.pinFrames[v] == cf::PinFrame::WorldLocked)
                continue;
            if (!band.anchored[i])
            {
                band.targets[i] = surface(scene, scene.positions.get(v), band.reference[i], band.across[i], clearance);
                band.anchored[i] = !scene.constructionPending() &&
                        cf::length(scene.positions.get(v) - band.targets[i]) < .5 * scene.queryRadius &&
                        cf::length(scene.velocity.get(v)) < (5./3) * scene.queryRadius && !grabbed[v];
            }
            stiffness[v] += band.stiffness[i];
            weighted[v] += band.targets[i] * band.stiffness[i];
            axes[v].addOuter(band.across[i], band.across[i], band.stiffness[i]);
            anchored[v] |= band.anchored[i];
        }
    }
    // Welded points carry the areas and forces from both sides of the seam.
    for (uint32_t v = 0; v < n; ++v)
        if (stiffness[v] > 0 && !grabbed[v])
        {
            scene.pinStrength[v] = stiffness[v] / scene.adjustableAnchorStiffness;
            scene.pinFrames[v] = cf::PinFrame::Adjustable;
            scene.pinTargets.set(v, weighted[v] / stiffness[v]);
            // Leave sliding free while sewing; quiet the spring once anchored.
            const double damping = 1 / (1 + 2 * seconds * std::sqrt(stiffness[v] / scene.masses[v]));
            auto velocity = scene.velocity.get(v);
            if (anchored[v])
                velocity = velocity * damping;
            else
            {
                velocity += (axes[v] * velocity) * ((damping - 1) / stiffness[v]);
            }
            scene.velocity.set(v, velocity);
        }
}
}
