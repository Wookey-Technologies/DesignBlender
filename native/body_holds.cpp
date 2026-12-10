// SPDX-License-Identifier: Apache-2.0
#include "body_holds.h"
#include "SansarClothFit/Geometry.h"

namespace DesignBlender {
namespace cf = SansarClothFit;

void BodyHolds::prepare(const cf::VbdScene& scene)
{
    bodyTree.build(scene.topology, scene.positions, false, 2);
}

// The nearest place on the body at the band's original height. The body is static.
cf::Vec3 BodyHolds::surface(const cf::VbdScene& scene, cf::Vec3 p, double clearance) const
{
    double radius = std::numeric_limits<double>::infinity();
    cf::Vec3 foot, normal;
    bodyTree.nearest(p, radius, [&](uint32_t face) {
        const auto ids = scene.topology.face(face);
        const std::array<cf::Vec3, 3> tri{scene.positions.get(ids[0]), scene.positions.get(ids[1]), scene.positions.get(ids[2])};
        std::vector<cf::Vec3> cuts;
        for (unsigned k = 0; k < 3; ++k)
        {
            const auto a = tri[k], b = tri[(k + 1) % 3];
            if (a.z == p.z)
                cuts.push_back(a);
            if ((a.z < p.z && b.z > p.z) || (a.z > p.z && b.z < p.z))
                cuts.push_back(a + (b - a) * ((p.z - a.z) / (b.z - a.z)));
        }
        if (cuts.size() < 2)
            return;
        const auto arm = cuts[1] - cuts[0];
        const auto size = cf::dot(arm, arm);
        const auto q = cuts[0] + arm * (size > 0 ? std::clamp(cf::dot(p - cuts[0], arm) / size, 0., 1.) : 0.);
        const double distance = cf::length(p - q);
        if (distance < radius)
        {
            radius = distance;
            foot = q;
            normal = cf::unit(cf::cross(tri[1] - tri[0], tri[2] - tri[0]));
        }
    }, 2);
    if (!std::isfinite(radius))
        throw std::runtime_error("Place the held band beside the body, at the height where it should sit.");
    const double horizontal = normal.x * normal.x + normal.y * normal.y;
    if (horizontal > 1e-12)
        foot += cf::Vec3{normal.x, normal.y, 0} * (clearance / horizontal);
    foot.z = p.z;
    return foot;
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
    const auto& cloth = scene.topology.meshes[mesh];
    const double skin = cloth.bodySkinOffset + cloth.halfThickness + .0005;
    // Leave room for the seam's joining chord before bringing the band in.
    const double clearance = scene.constructionPending() ? std::max(skin, .0095) : skin;
    for (auto& band : bands)
    {
        bool near = !scene.constructionPending();
        for (size_t i = 0; i < band.vertices.size(); ++i)
        {
            const auto v = scene.particle(mesh, band.vertices[i]);
            if (scene.pinFrames[v] == cf::PinFrame::WorldLocked)
                continue;
            if (!band.anchored)
            {
                auto p = scene.positions.get(v);
                p.z = band.heights[i];
                band.targets[i] = surface(scene, p, clearance);
                near &= cf::length(scene.positions.get(v) - band.targets[i]) < .015 && !grabbed[v];
            }
            stiffness[v] += band.stiffness[i];
            weighted[v] += band.targets[i] * band.stiffness[i];
            anchored[v] |= band.anchored;
        }
        band.anchored |= near;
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
                velocity.z *= damping;
            scene.velocity.set(v, velocity);
        }
}
}
