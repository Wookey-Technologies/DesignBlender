// SPDX-License-Identifier: Apache-2.0
#include "cloth_translation.h"
#include <numeric>

namespace DesignBlender {
namespace cf = SansarClothFit;

cf::Soa3 clothTranslation(const cf::VbdScene& scene, const cf::Soa3& guess,
                         const cf::Soa3& previous, const cf::ContactBatch& contacts, double dt,
                         std::vector<uint8_t>* freeMotion)
{
    const auto& t = scene.topology;
    const auto n = scene.positions.size();
    std::vector<uint32_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](uint32_t v) {
        while (parent[v] != v) { parent[v] = parent[parent[v]]; v = parent[v]; }
        return v;
    };
    auto join = [&](uint32_t a, uint32_t b) {
        if (t.meshes[t.vertexMesh[a]].active && t.meshes[t.vertexMesh[b]].active)
            parent[root(b)] = root(a);
    };
    for (uint32_t e = 0; e < t.edgeA.size(); ++e)
        join(t.edgeA[e], t.edgeB[e]);
    for (uint32_t v = 0; v + 1 < t.seamNeighbors.offsets.size(); ++v)
        for (auto j = t.seamNeighbors.offsets[v]; j < t.seamNeighbors.offsets[v + 1]; ++j)
            join(v, t.seamNeighbors.ids[j]);
    for (const auto& pair : scene.coupledPinGroups)
        join(pair.first, pair.second);
    for (uint32_t v = 0; v < n; ++v)
        parent[v] = root(v);
    std::vector<uint8_t> elastic(n);
    for (const auto& spring : scene.elasticSegments)
        elastic[parent[scene.particle(spring.mesh, spring.a)]] = 1;
    if (!scene.trianglePressures.empty())
        for (auto v : t.colors.ids)
            elastic[parent[v]] |= cf::length(scene.pressureForces.get(v)) > 0;

    const bool isolated = std::all_of(t.colors.ids.begin(), t.colors.ids.end(),
                                     [&](uint32_t v) { return parent[v] == parent[t.colors.ids.front()]; });
    std::vector<cf::Vec3> force(n);
    std::vector<cf::Vec3> travel(n);
    std::vector<double> mass(n);
    std::vector<cf::Mat3> hessian(n);
    std::vector<uint8_t> fixed(n), pulled(n), held(n), touching(n);
    for (auto v : t.colors.ids)
    {
        const auto group = parent[v];
        // Wind and a lifting fold can move free cloth even with gravity off.
        pulled[group] |= scene.gravity != 0 || scene.windActive || (isolated && scene.seams.balanceLift);
        pulled[group] |= elastic[group];
        fixed[group] |= scene.pinStrength[v] >= .999 ||
                        (scene.pinStrength[v] > 0 && scene.pinFrames[v] == cf::PinFrame::BodyAttached);
        const double inertia = scene.masses[v] / (dt * dt);
        const auto p = scene.positions.get(v);
        // The local solve handles floor friction outside the contact batch.
        if (scene.windActive && p.z - scene.floorZ <= t.meshes[t.vertexMesh[v]].halfThickness + .0005)
            fixed[group] = 1;
        travel[group] += (p - previous.get(v)) * scene.masses[v];
        mass[group] += scene.masses[v];
        force[group] += (guess.get(v) - p) * inertia;
        if (!scene.trianglePressures.empty())
            force[group] += scene.pressureForces.get(v);
        double stiffness = inertia;
        const double internal = scene.coupledPinStrength.empty() ? 0 : scene.coupledPinStrength[v];
        const double strength = std::max(0., scene.pinStrength[v] - internal);
        if (strength > 0 && scene.pinFrames[v] == cf::PinFrame::Adjustable)
        {
            held[group] = 1;
            const auto target = internal > 0 ? scene.uncoupledPinTargets[v] : scene.pinTargets.get(v);
            const auto error = target - p;
            const double hold = scene.adjustableAnchorStiffness * strength;
            force[group] += error * hold;
            stiffness += hold;
            pulled[group] |= cf::length(error) > .01;
        }
        for (unsigned k = 0; k < 3; ++k)
            hessian[group].a[k][k] += stiffness;
    }
    // Internal forces cancel under a translation of the connected cloth.
    for (const auto& contact : contacts.contacts)
    {
        std::array<uint32_t, 4> groups;
        unsigned count = 0;
        for (auto v : contact.vertices)
        {
            const auto group = parent[v];
            if (!t.meshes[t.vertexMesh[v]].active || std::find(groups.begin(), groups.begin() + count, group) != groups.begin() + count)
                continue;
            groups[count++] = group;
            double weight = 0;
            for (unsigned k = 0; k < 4; ++k)
                if (parent[contact.vertices[k]] == group)
                    weight += contact.weights[k];
            if (std::abs(weight) < 1e-12)
                continue;
            touching[group] = 1;
            for (unsigned k = 0; k < 4; ++k)
                if (parent[contact.vertices[k]] == group &&
                    std::find(contact.vertices.begin(), contact.vertices.begin() + k, contact.vertices[k]) == contact.vertices.begin() + k)
                    cf::contactBlock(contact, contact.vertices[k], scene.positions, previous, dt,
                                     scene.contactStiffness, force[group], hessian[group]);
        }
    }
    std::vector<cf::Vec3> move(n);
    for (uint32_t group = 0; group < n; ++group)
        if (pulled[group] && !fixed[group] &&
            ((!held[group] && (elastic[group] || (scene.windActive ? !touching[group] : isolated))) ||
             (held[group] && cf::length(travel[group]) < .00025 * mass[group])))
        {
            move[group] = cf::solvePositive(hessian[group], force[group], true);
            const double length = cf::length(move[group]);
            if (held[group] && length > .01)
                move[group] = move[group] * (.01 / length);
        }
    cf::Soa3 result;
    result.resize(n);
    if (freeMotion)
        freeMotion->resize(n);
    for (auto v : t.colors.ids)
    {
        const auto group = parent[v];
        result.set(v, move[group]);
        if (freeMotion)
            (*freeMotion)[v] = !fixed[group] && !held[group] && !touching[group];
    }
    return result;
}
}
