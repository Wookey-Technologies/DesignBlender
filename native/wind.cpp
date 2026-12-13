// SPDX-License-Identifier: Apache-2.0
#include "wind.h"

namespace DesignBlender {
namespace cf = SansarClothFit;

constexpr double air = 1.225;       // kg/m³
constexpr double across = 1.2;      // drag of a plate facing the wind
constexpr double along = .05;       // drag of cloth streaming with the wind
constexpr double eddySize = .4;     // m
constexpr double gustSeconds = 1.2;

static double corner(uint32_t seed, int64_t x, int64_t y, int64_t z)
{
    uint64_t h = seed;
    for (auto v : {x, y, z})
    {
        h = (h ^ uint64_t(v)) * 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
    }
    return double(h >> 11) / double(1ull << 52) - 1;
}

// Smooth between random values on a lattice, from -1 to 1. Integer hashing and
// plain arithmetic repeat the same gusts on every run and computer.
static double noise(uint32_t seed, cf::Vec3 p)
{
    const double fx = std::floor(p.x), fy = std::floor(p.y), fz = std::floor(p.z);
    const int64_t x = int64_t(fx), y = int64_t(fy), z = int64_t(fz);
    auto smooth = [](double t) { return t * t * (3 - 2 * t); };
    const double u = smooth(p.x - fx), v = smooth(p.y - fy), w = smooth(p.z - fz);
    auto mix = [](double a, double b, double t) { return a + (b - a) * t; };
    auto row = [&](int64_t j, int64_t k) { return mix(corner(seed, x, j, k), corner(seed, x + 1, j, k), u); };
    return mix(mix(row(y, z), row(y + 1, z), v), mix(row(y, z + 1), row(y + 1, z + 1), v), w);
}

cf::Vec3 Wind::at(cf::Vec3 point) const
{
    cf::Vec3 result{};
    for (const auto& source : sources)
    {
        result += source.velocity;
        if (source.gusts == 0)
            continue;
        const double speed = cf::length(source.velocity), gusts = source.gusts;
        const double swell = std::max(-1., .5 * gusts * noise(4 * source.seed, {time / gustSeconds, .5, .5}));
        const auto p = (point - source.travel) / eddySize;
        const cf::Vec3 eddy{noise(4 * source.seed + 1, p), noise(4 * source.seed + 2, p), noise(4 * source.seed + 3, p)};
        result += source.velocity * swell + eddy * (.5 * gusts * speed * (1 + swell));
    }
    return result;
}

unsigned Wind::substeps(double seconds)
{
    // Short steps keep the first push beside a hold inside the strain limit
    // even on fine cloth. Carry the rounding error forward so changing the
    // caller rate by one doesn't add a whole solve to every step.
    constexpr double rate = 600;
    if (!active() || seconds * rate <= 1)
        return 1;
    const double wanted = seconds * rate + remainder;
    const auto steps = unsigned(std::round(wanted));
    remainder = wanted - steps;
    return steps;
}

void Wind::apply(cf::VbdScene& scene, double seconds)
{
    const bool blowing = active();
    if (blowing != scene.windActive)
        scene.resetDynamicWarmStart();
    scene.windActive = blowing;
    if (!scene.windActive)
        return;
    const auto& t = scene.topology;
    const auto n = scene.positions.size();
    // Bring the wind in with gravity, while open seams are still closing.
    const double load = scene.constructionPending() ? scene.seams.progress : 1;
    std::vector<cf::Vec3> wind(n);
    double change = 0, mass = 0;
    auto kernel = [&](uint32_t v) {
        if (!t.meshes[t.vertexMesh[v]].active)
            return;
        wind[v] = at(scene.positions.get(v));
        const auto relative = wind[v] - scene.velocity.get(v);
        const double speed = cf::length(relative);
        double flow = 0;
        for (auto j = t.faces.offsets[v]; j < t.faces.offsets[v + 1]; ++j)
        {
            const auto ids = t.face(t.faces.ids[j]);
            const auto normal = cf::cross(scene.positions.get(ids[1]) - scene.positions.get(ids[0]),
                                          scene.positions.get(ids[2]) - scene.positions.get(ids[0]));
            const double size = cf::length(normal);
            if (size < 1e-16)
                continue;
            // Drag follows the relative air flow. Folds change the area
            // facing the wind without steering the force sideways. The
            // cross product gives twice the area, shared by three points.
            flow += (along * size * speed + (across - along) * std::abs(cf::dot(normal, relative))) / 6;
        }
        const double gain = .5 * air * seconds * flow / scene.masses[v];
        // Very light cloth in a gale reaches the wind's speed, never more.
        scene.velocity.set(v, scene.velocity.get(v) + relative * (load * std::min(1., gain)));
    };
    if (scene.parallelFor)
        scene.parallelFor(0, uint32_t(n), kernel);
    else
        for (uint32_t v = 0; v < n; ++v)
            kernel(v);
    if (steady.size() != n)
        steady.assign(n, {});
    for (auto v : t.colors.ids)
    {
        change += cf::length(wind[v] - steady[v]) * scene.masses[v];
        mass += scene.masses[v];
    }
    // Wake when the air changes by 5 cm/s. The cloth can then settle as
    // it swings through steady air, even if the step length changes.
    if (change > .05 * mass)
    {
        steady = std::move(wind);
        scene.resetDynamicWarmStart();
    }
    advance(seconds);
}

void Wind::advance(double seconds)
{
    time += seconds;
    for (auto& source : sources)
        source.travel += source.velocity * seconds;
}
}
