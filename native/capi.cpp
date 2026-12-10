// SPDX-License-Identifier: Apache-2.0
// Plain C interface to SansarClothFit for DesignBlender.
//
// One session holds one garment and any number of solid bodies. Functions that
// can fail return 0 and leave a message for dbs_message. A session must not be
// used from two threads at once.
#include "SansarClothFit/CpuExecutor.h"
#include "SansarClothFit/VbdScene.h"

#include <algorithm>
#include <cmath>
#include <string>

#ifdef _WIN32
#define DBS_API extern "C" __declspec(dllexport)
#else
#define DBS_API extern "C" __attribute__((visibility("default")))
#endif

namespace cf = SansarClothFit;

struct dbs_session
{
    explicit dbs_session(uint32_t threads) : executor(threads) {}

    cf::CpuExecutor executor;
    cf::VbdScene scene;
    cf::MeshInput cloth;
    std::vector<uint8_t> locked;
    std::string message;
    uint32_t clothMesh = cf::invalidId;
    std::vector<uint32_t> held; // cloth vertices, not solver particles
    double motion = 0;
    bool started = false;
};

// Fields match _Fabric in designblender/solver/sansar_clothfit.py.
struct dbs_fabric
{
    double weft, warp, shear, bending, density, friction, thickness;
};

template <class F>
static int guarded(dbs_session* s, F&& work)
{
    try
    {
        work();
        return 1;
    }
    catch (const std::exception& error)
    {
        s->message = error.what();
    }
    catch (...)
    {
        s->message = "unknown solver error";
    }
    return 0;
}

static void require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

static std::vector<cf::Triangle> readTriangles(const uint32_t* ids, uint32_t count, uint32_t vertices)
{
    std::vector<cf::Triangle> result(count);
    for (uint32_t i = 0; i < count; ++i)
        for (unsigned k = 0; k < 3; ++k)
        {
            require(ids[3 * i + k] < vertices, "triangle uses a missing vertex");
            result[i][k] = ids[3 * i + k];
        }
    return result;
}

static std::vector<cf::Vec3> readPoints(const double* xyz, uint32_t count)
{
    std::vector<cf::Vec3> result(count);
    for (uint32_t i = 0; i < count; ++i)
        result[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    return result;
}

static bool done(const cf::VbdScene& scene)
{
    return scene.diagnostic.status != cf::FitStatus::Ready && scene.diagnostic.status != cf::FitStatus::Running &&
           scene.diagnostic.status != cf::FitStatus::TargetReached;
}

// Increase whenever a function or struct here changes.
DBS_API uint32_t dbs_version() { return 2; }

DBS_API dbs_session* dbs_create(uint32_t threads)
{
    try
    {
        return new dbs_session(threads);
    }
    catch (...)
    {
        return nullptr;
    }
}

DBS_API void dbs_destroy(dbs_session* s) { delete s; }

DBS_API const char* dbs_message(const dbs_session* s) { return s->message.c_str(); }

// A closed surface with outward-facing triangles.
DBS_API int dbs_add_body(dbs_session* s, const double* xyz, uint32_t vertices, const uint32_t* ids, uint32_t triangles)
{
    return guarded(s, [&] {
        require(!s->started, "bodies must be added before starting");
        cf::MeshInput body;
        body.name = "body";
        body.solid = true;
        body.halfThickness = 0; // the surface given is the skin itself
        body.positions = readPoints(xyz, vertices);
        body.triangles = readTriangles(ids, triangles, vertices);
        s->scene.addMesh(body, false);
    });
}

// rest holds pattern positions with pieces spread apart. metric holds each
// triangle corner's (weft, warp) coordinates, six values per triangle.
DBS_API int dbs_set_cloth(dbs_session* s, const double* xyz, const double* rest, const uint8_t* locked,
                          uint32_t vertices, const uint32_t* ids, const double* metric, uint32_t triangles,
                          const dbs_fabric* fabric)
{
    return guarded(s, [&] {
        require(!s->started && s->cloth.positions.empty(), "the garment is already set");
        cf::MeshInput cloth;
        cloth.name = "garment";
        cloth.positions = readPoints(xyz, vertices);
        cloth.rest = readPoints(rest, vertices);
        cloth.triangles = readTriangles(ids, triangles, vertices);
        cloth.charts.resize(triangles);
        for (uint32_t i = 0; i < triangles; ++i)
            for (unsigned k = 0; k < 3; ++k)
                cloth.charts[i].metric[k] = {metric[6 * i + 2 * k], metric[6 * i + 2 * k + 1], 0};
        cloth.calibratedFabric = true;
        cloth.fabricName = "designblender";
        cloth.fabric.weft = fabric->weft;
        cloth.fabric.warp = fabric->warp;
        cloth.fabric.shear = fabric->shear;
        cloth.fabric.bending = fabric->bending;
        cloth.fabric.density = fabric->density;
        cloth.fabric.friction = cloth.friction = fabric->friction;
        cloth.fabric.validate();
        cloth.bodySkinOffset = cloth.fabric.bodySkinOffset;
        cloth.halfThickness = fabric->thickness / 2;
        s->locked.assign(locked, locked + vertices);
        s->cloth = std::move(cloth);
    });
}

// Vertex a[i] is sewn to b[i]. Neighbors in each list share a boundary edge.
DBS_API int dbs_add_seam(dbs_session* s, const uint32_t* a, const uint32_t* b, uint32_t count)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "seams go after the garment and before starting");
        cf::SeamChain chain;
        chain.name = "seam " + std::to_string(s->cloth.seams.size());
        chain.a.assign(a, a + count);
        chain.b.assign(b, b + count);
        chain.pairedSamples = true;
        chain.distributed = true;
        // 100 times stiffer than the cloth over a 1 mm wide strip.
        chain.stiffness = 100 * std::sqrt(s->cloth.fabric.weft * s->cloth.fabric.warp) / .001;
        chain.bending = s->cloth.fabric.bending;
        s->cloth.seams.push_back(std::move(chain));
    });
}

static constexpr double contactClearance = .0005; // fixed inside the solver
static constexpr double smallestBodyGap = .001;

// How far around each point to look for collisions, in meters. Points closer
// than this limit each other's movement, so a radius that reaches neighbors in
// the same sheet makes the cloth crawl instead of fall. Stay below the height
// of all but the narrowest triangles.
static double searchRadius(const cf::MeshInput& cloth)
{
    std::vector<double> heights;
    heights.reserve(cloth.triangles.size());
    for (const auto& triangle : cloth.triangles)
    {
        const auto a = cloth.rest[triangle[0]], b = cloth.rest[triangle[1]], c = cloth.rest[triangle[2]];
        const double longest = std::max({cf::length(b - a), cf::length(c - b), cf::length(a - c)});
        heights.push_back(longest > 0 ? cf::length(cf::cross(b - a, c - a)) / longest : 0);
    }
    const auto low = heights.begin() + heights.size() / 20;
    std::nth_element(heights.begin(), low, heights.end());
    return std::max(std::min(.6 * *low, .012), 2 * cloth.halfThickness + contactClearance + smallestBodyGap + 2e-6);
}

// Moves cloth out of the bodies if needed. This can take several seconds.
DBS_API int dbs_start(dbs_session* s, double gravity, double floor)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "there is no garment to simulate");
        auto& scene = s->scene;
        const double radius = searchRadius(s->cloth);
        // The gap to the body has to fit inside the search radius.
        s->cloth.bodySkinOffset = std::min({s->cloth.bodySkinOffset, .55 * radius,
                                            radius - 2 * s->cloth.halfThickness - contactClearance - 1e-6});
        s->clothMesh = scene.addMesh(s->cloth, true);
        scene.parallelFor = [s](uint32_t first, uint32_t last, const std::function<void(uint32_t)>& kernel) {
            s->executor.run(first, last, kernel);
        };
        // Required by the solver. Its own checks still run; this hook is for
        // a second opinion in test builds.
        scene.validator = [](const cf::Topology&, const cf::Soa3&, const cf::Soa3&, cf::CheckPhase) {
            return cf::SurfaceCheck{};
        };
        scene.queryRadius = radius;
        // Without this, hanging cloth jitters and slides down. Checked against a
        // reference with 15 times the work: top edge 2 cm off with it, 6 cm without.
        scene.dynamicSettleDamping = true;
        scene.gravity = gravity;
        scene.floorZ = floor;
        // Seams that start nearly closed are joined at their midpoint, which
        // would shift frozen cloth. Put it back before the solver prepares.
        for (uint32_t i = 0; i < s->locked.size(); ++i)
            if (s->locked[i])
                scene.positions.set(scene.particle(s->clothMesh, i), s->cloth.positions[i]);
        scene.cook();
        for (uint32_t i = 0; i < s->locked.size(); ++i)
            if (s->locked[i])
            {
                const auto v = scene.particle(s->clothMesh, i);
                scene.pinStrength[v] = 1;
                scene.pinFrames[v] = cf::PinFrame::WorldLocked;
                scene.pinTargets.set(v, scene.positions.get(v));
            }
        require(scene.recover(), scene.diagnostic.message);
        s->started = true;
    });
}

DBS_API int dbs_step(dbs_session* s, double seconds)
{
    return guarded(s, [&] {
        require(s->started, "the simulation has not started");
        // Measured here because the solver's own figure restarts when seams join.
        const auto before = s->scene.expand(s->clothMesh, s->scene.positions);
        require(s->scene.step(seconds, 4) && !done(s->scene), s->scene.diagnostic.message);
        const auto after = s->scene.expand(s->clothMesh, s->scene.positions);
        s->motion = 0;
        for (size_t i = 0; i < before.size(); ++i)
            s->motion = std::max(s->motion, cf::length(after[i] - before[i]));
    });
}

DBS_API int dbs_set_gravity(dbs_session* s, double gravity)
{
    return guarded(s, [&] {
        require(std::isfinite(gravity), "gravity must be a finite number");
        s->scene.gravity = gravity;
        s->scene.resetDynamicWarmStart();
    });
}

static bool isLocked(const cf::VbdScene& scene, uint32_t particle)
{
    return scene.pinFrames[particle] == cf::PinFrame::WorldLocked;
}

// How hard held cloth is pulled, where 1 is nearly rigid. Full strength tears
// fine cloth ahead of the solver: lifting a 2 cm patch of 6 mm cloth 10 cm in a
// quarter second stretched it 6x. At this value it was 1.4x, and the patch
// still ended within 3 mm of its target.
static constexpr double holdStrength = .01;

static void release(dbs_session* s)
{
    // A held vertex may have been sewn to a frozen one since; that stays put.
    for (const auto vertex : s->held)
    {
        const auto v = s->scene.particle(s->clothMesh, vertex);
        if (!isLocked(s->scene, v))
            s->scene.pinStrength[v] = 0;
    }
    s->held.clear();
    s->scene.resetDynamicWarmStart();
}

// Pulls cloth vertices toward points, instead of any that were held before.
DBS_API int dbs_grab(dbs_session* s, const uint32_t* vertices, const double* xyz, uint32_t count)
{
    return guarded(s, [&] {
        require(s->started, "the simulation has not started");
        for (uint32_t i = 0; i < count; ++i)
        {
            require(vertices[i] < s->cloth.positions.size(), "there is no such cloth vertex");
            require(!s->locked[vertices[i]], "frozen cloth cannot be grabbed");
        }
        release(s);
        const auto targets = readPoints(xyz, count);
        for (uint32_t i = 0; i < count; ++i)
        {
            const auto v = s->scene.particle(s->clothMesh, vertices[i]);
            if (isLocked(s->scene, v))
                continue;
            s->scene.pinStrength[v] = holdStrength;
            s->scene.pinTargets.set(v, targets[i]);
            s->held.push_back(vertices[i]);
        }
    });
}

DBS_API void dbs_release(dbs_session* s) { release(s); }

// Writes x, y, z for every cloth vertex given to dbs_set_cloth.
DBS_API int dbs_positions(dbs_session* s, double* xyz)
{
    return guarded(s, [&] {
        require(s->started, "the simulation has not started");
        for (const auto& p : s->scene.expand(s->clothMesh, s->scene.positions))
        {
            *xyz++ = p.x;
            *xyz++ = p.y;
            *xyz++ = p.z;
        }
    });
}

// 1 when every seam is closed and joined.
DBS_API int dbs_sewn(const dbs_session* s) { return s->started && !s->scene.constructionPending(); }

// Furthest any point moved in the last step, in meters.
DBS_API double dbs_motion(const dbs_session* s) { return s->motion; }
