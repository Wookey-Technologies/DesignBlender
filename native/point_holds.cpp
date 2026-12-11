// SPDX-License-Identifier: Apache-2.0
#include "point_holds.h"
#include <map>
#include <set>

namespace DesignBlender {
namespace cf = SansarClothFit;

static std::set<uint32_t> grabbed(const cf::VbdScene& scene, uint32_t mesh, const std::vector<uint32_t>& hand)
{
    std::set<uint32_t> result;
    for (auto v : hand)
        result.insert(scene.particle(mesh, v));
    return result;
}

void PointHolds::clear(cf::VbdScene& scene, uint32_t mesh, const std::vector<uint32_t>& hand)
{
    scene.updateSoftPins = {};
    scene.coupledPinGroups.clear();
    scene.coupledPinStrength.clear();
    scene.uncoupledPinTargets.clear();
    const auto held = grabbed(scene, mesh, hand);
    for (auto vertex : previous)
    {
        const auto v = scene.particle(mesh, vertex);
        if (scene.pinFrames[v] != cf::PinFrame::WorldLocked && !held.count(v))
            scene.pinStrength[v] = 0;
    }
    previous.clear();
}

void PointHolds::apply(cf::VbdScene& scene, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds)
{
    shorten(scene, mesh, seconds);
    refresh(scene, mesh, hand, seconds);
    if (joined())
        scene.updateSoftPins = [this, &scene, mesh, hand] { refresh(scene, mesh, hand, 0); };
}

void PointHolds::refresh(cf::VbdScene& scene, uint32_t mesh, const std::vector<uint32_t>& hand, double seconds)
{
    const auto held = grabbed(scene, mesh, hand);
    // A thread can go slack between solver colors. Remove its last pull first.
    for (auto vertex : previous)
    {
        const auto v = scene.particle(mesh, vertex);
        if (scene.pinFrames[v] != cf::PinFrame::WorldLocked && !held.count(v))
            scene.pinStrength[v] = 0;
    }
    previous.clear();
    struct Sum { double k = 0, damping = 0, coupled = 0; cf::Vec3 weighted, external; };
    std::map<uint32_t, Sum> sums;
    auto add = [&](const PointSpring& spring, cf::Vec3 target, bool stationary, bool coupled) {
        const auto v = scene.particle(mesh, spring.vertex);
        if (scene.pinFrames[v] == cf::PinFrame::WorldLocked || held.count(v))
            return;
        auto& sum = sums[v];
        sum.k += spring.stiffness;
        if (stationary)
            sum.damping += spring.stiffness;
        if (coupled)
            sum.coupled += spring.stiffness;
        else
            sum.external += target * spring.stiffness;
        sum.weighted += target * spring.stiffness;
        previous.push_back(spring.vertex);
    };
    for (const auto& spring : base)
        add(spring, spring.target, false, false);
    for (const auto& pin : pins)
        add(pin, pin.target, true, false);
    if (joined())
    {
        scene.coupledPinStrength.assign(scene.positions.size(), 0);
        scene.uncoupledPinTargets.resize(scene.positions.size());
        scene.coupledPinGroups.clear();
    }
    for (const auto& button : buttons)
    {
        scene.coupledPinGroups.emplace_back(scene.particle(mesh, button.a[0]), scene.particle(mesh, button.b[0]));
        cf::Vec3 a, b;
        for (unsigned i = 0; i < 3; ++i)
        {
            a += scene.positions.get(scene.particle(mesh, button.a[i])) * button.wa[i];
            b += scene.positions.get(scene.particle(mesh, button.b[i])) * button.wb[i];
        }
        auto delta = b - a;
        const double distance = cf::length(delta);
        delta = distance > button.gap ? delta * ((distance - button.gap) / distance) : cf::Vec3{};
        // A frozen side supplies the entire reaction rather than half of it.
        auto frozen = [&](const std::array<uint32_t, 3>& ids) {
            return std::all_of(ids.begin(), ids.end(), [&](auto v) {
                return scene.pinFrames[scene.particle(mesh, v)] == cf::PinFrame::WorldLocked;
            });
        };
        const double left = frozen(button.b) ? 1 : .5, right = frozen(button.a) ? 1 : .5;
        // Refresh between colors so shared motion is never anchored to space.
        for (const auto& spring : button.left)
            add(spring, scene.positions.get(scene.particle(mesh, spring.vertex)) + delta * left, false, true);
        for (const auto& spring : button.right)
            add(spring, scene.positions.get(scene.particle(mesh, spring.vertex)) - delta * right, false, true);
    }
    for (const auto& tack : tacks)
        if (!tack.body)
            scene.coupledPinGroups.emplace_back(scene.particle(mesh, tack.a[0]), scene.particle(mesh, tack.b[0]));
    pull(scene, mesh, [&](const PointSpring& spring, cf::Vec3 target, bool cloth) { add(spring, target, false, cloth); });
    double total = 0;
    for (const auto& entry : sums)
        total += entry.second.k;
    const double old = scene.adjustableAnchorStiffness;
    scene.adjustableAnchorStiffness = std::max(old, 4 * total);
    if (old != scene.adjustableAnchorStiffness)
        for (auto& strength : scene.pinStrength)
            if (strength > 0 && strength < .999)
                strength *= old / scene.adjustableAnchorStiffness;
    for (const auto& [v, sum] : sums)
    {
        const double other = !joined() ? scene.pinStrength[v] * scene.adjustableAnchorStiffness : 0;
        scene.pinTargets.set(v, (sum.weighted + scene.pinTargets.get(v) * other) / (sum.k + other));
        scene.pinStrength[v] = (sum.k + other) / scene.adjustableAnchorStiffness;
        if (joined())
        {
            scene.coupledPinStrength[v] = sum.coupled / scene.adjustableAnchorStiffness;
            scene.uncoupledPinTargets[v] = sum.k > sum.coupled ? sum.external / (sum.k-sum.coupled) : scene.positions.get(v);
        }
        scene.pinFrames[v] = cf::PinFrame::Adjustable;
        if (sum.damping > 0 && seconds > 0)
            scene.velocity.set(v, scene.velocity.get(v) / (1 + 2 * seconds * std::sqrt(sum.damping / scene.masses[v])));
    }
}
}
