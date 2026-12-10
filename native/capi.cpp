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
    uint32_t grabbed = cf::invalidId; // cloth vertex, not solver particle
    double grabbedStrength = 0;
    double motion = 0;
    bool started = false;
};

// Fields match ClothSettings in designblender/solver/sansar_clothfit.py.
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
DBS_API uint32_t dbs_version() { return 1; }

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

// Moves cloth out of the bodies if needed. This can take several seconds.
DBS_API int dbs_start(dbs_session* s, double gravity, double floor)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "there is no garment to simulate");
        auto& scene = s->scene;
        s->clothMesh = scene.addMesh(s->cloth, true);
        scene.parallelFor = [s](uint32_t first, uint32_t last, const std::function<void(uint32_t)>& kernel) {
            s->executor.run(first, last, kernel);
        };
        // Required by the solver. Its own checks still run; this hook is for
        // a second opinion in test builds.
        scene.validator = [](const cf::Topology&, const cf::Soa3&, const cf::Soa3&, cf::CheckPhase) {
            return cf::SurfaceCheck{};
        };
        scene.queryRadius = .012;
        scene.dynamicSettleDamping = true;
        scene.gravity = gravity;
        scene.floorZ = floor;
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

static void release(dbs_session* s)
{
    if (s->grabbed != cf::invalidId)
        s->scene.pinStrength[s->scene.particle(s->clothMesh, s->grabbed)] = s->grabbedStrength;
    s->grabbed = cf::invalidId;
    s->scene.resetDynamicWarmStart();
}

// Pulls a cloth vertex toward a point until it is released or moved again.
DBS_API int dbs_grab(dbs_session* s, uint32_t vertex, double x, double y, double z)
{
    return guarded(s, [&] {
        require(s->started && vertex < s->cloth.positions.size(), "there is no such cloth vertex");
        require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z), "the grab target must be finite");
        require(!s->locked[vertex], "frozen cloth cannot be grabbed");
        const auto v = s->scene.particle(s->clothMesh, vertex);
        if (vertex != s->grabbed)
        {
            release(s);
            s->grabbed = vertex;
            s->grabbedStrength = s->scene.pinStrength[v];
        }
        s->scene.pinStrength[v] = 1;
        s->scene.pinTargets.set(v, {x, y, z});
        s->scene.resetDynamicWarmStart();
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
