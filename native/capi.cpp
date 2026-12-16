// SPDX-License-Identifier: Apache-2.0
// Plain C interface to SansarClothFit for DesignBlender.
//
// One session holds one garment and any number of solid bodies. Functions that
// can fail return 0 and leave a message for dbs_message. A session must not be
// used from two threads at once.
#include "SansarClothFit/CpuExecutor.h"
#include "SansarClothFit/VbdScene.h"
#include "SansarClothFit/SpeedProfile.h"
#include "body_holds.h"
#include "point_holds.h"
#include "piece_loads.h"
#include "cloth_separation.h"
#include "thread_priority.h"
#include "threads.h"
#include "wind.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <thread>

#ifdef _WIN32
#define DBS_API extern "C" __declspec(dllexport)
#else
#define DBS_API extern "C" __attribute__((visibility("default")))
#endif

namespace cf = SansarClothFit;
static cf::SpeedReport speedReport;

struct dbs_session
{
    explicit dbs_session(uint32_t threads)
    {
        if (threads)
            executor.emplace(threads);
    }

    std::optional<cf::CpuExecutor> executor;
    cf::VbdScene scene;
    struct Resting
    {
        cf::SceneSnapshot state;
        DesignBlender::PointHolds points;
        double radius, stiffness;
    };
    std::optional<Resting> resting;
    cf::MeshInput cloth;
    std::vector<uint8_t> locked;
    std::vector<DesignBlender::ElasticSegment> elastics;
    std::vector<int32_t> layers;
    std::vector<double> pressures;
    std::string message;
    uint32_t clothMesh = cf::invalidId;
    std::vector<uint32_t> held; // cloth vertices, not solver particles
    DesignBlender::BodyHolds holds;
    DesignBlender::PointHolds points;
    DesignBlender::Wind wind;
    std::vector<std::vector<double>> holdStiffness;
    double motion = 0;
    double restScale = 1;
    std::vector<double> triangleScales;
    uint32_t animationRefusals = 0, profileSteps = 0;
    uint32_t iterations = 4;
    bool started = false;
};

// Fields match _Fabric in designblender/solver/sansar_clothfit.py.
struct dbs_fabric
{
    double weft, warp, shear, bendWeft, density, friction, thickness;
    double bendWarp = bendWeft, buckling = 0;
};

template <class F>
static int guarded(dbs_session* s, F&& work)
{
    DesignBlender::ThreadPriority priority;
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

using EdgeKey = std::pair<uint32_t, uint32_t>;
struct ClothEdge
{
    uint32_t index, face;
    int direction;
    unsigned faces = 1;
};

// Cooked edges are sorted by their vertex pair. Their first triangle sets
// the dihedral sign; the garment's front is set by triangle winding.
static std::map<EdgeKey, ClothEdge> clothEdges(const cf::MeshInput& cloth)
{
    std::map<EdgeKey, ClothEdge> edges;
    for (uint32_t f = 0; f < cloth.triangles.size(); ++f)
        for (unsigned k = 0; k < 3; ++k)
        {
            const auto a = cloth.triangles[f][k], b = cloth.triangles[f][(k + 1) % 3];
            auto inserted = edges.emplace(std::minmax(a, b), ClothEdge{0, f, a < b ? 1 : -1});
            if (!inserted.second)
                ++inserted.first->second.faces;
        }
    uint32_t index = 0;
    for (auto& edge : edges)
        edge.second.index = index++;
    return edges;
}

static void checkAngle(double angle)
{
    require(std::isfinite(angle) && std::abs(angle) <= 3.14159265358979323846,
            "A fold angle must be between -180 and 180 degrees.");
}

static bool done(const cf::VbdScene& scene)
{
    return scene.diagnostic.status != cf::FitStatus::Ready && scene.diagnostic.status != cf::FitStatus::Running &&
           scene.diagnostic.status != cf::FitStatus::TargetReached;
}

// Increase whenever a function, struct or behavior contract here changes.
DBS_API uint32_t dbs_version() { return 47; }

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
// Each triangle selects one entry from fabrics using fabricIds.
DBS_API int dbs_set_cloth(dbs_session* s, const double* xyz, const double* rest, const uint8_t* locked,
                          uint32_t vertices, const uint32_t* ids, const double* metric, uint32_t triangles,
                          const uint32_t* fabricIds, const dbs_fabric* fabrics, uint32_t fabricCount)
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
        require(triangles && fabricCount, "A piece has no fabric assigned.");
        bool uniform = true;
        for (uint32_t i = 0; i < triangles; ++i)
        {
            require(fabricIds[i] < fabricCount, "A piece has no fabric assigned.");
            const auto& f = fabrics[fabricIds[i]];
            cf::FabricParameters material;
            material.weft = f.weft;
            material.warp = f.warp;
            material.shear = f.shear;
            material.bendWeft = f.bendWeft;
            material.bendWarp = f.bendWarp;
            material.buckling = f.buckling;
            material.density = f.density;
            material.friction = f.friction;
            material.validate();
            require(std::isfinite(f.thickness) && f.thickness > 0, "Fabric thickness must be positive.");
            cloth.triangleFabrics.push_back(material);
            uniform &= fabricIds[i] == fabricIds[0];
            if (i == 0)
            {
                cloth.fabric = material;
                cloth.friction = f.friction;
                cloth.halfThickness = f.thickness / 2;
            }
            cloth.friction = std::max(cloth.friction, f.friction);
            cloth.halfThickness = std::max(cloth.halfThickness, f.thickness / 2);
        }
        if (uniform)
            cloth.triangleFabrics.clear();
        cloth.bodySkinOffset = cloth.fabric.bodySkinOffset;
        s->locked.assign(locked, locked + vertices);
        s->cloth = std::move(cloth);
    });
}

// Opt in only for combined garments; frozen pieces in one garment keep their trajectory.
DBS_API int dbs_set_outfit(dbs_session* s)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "Set the garments before starting the outfit.");
        s->scene.topology.outfit = true;
        s->cloth.locked = s->locked;
    });
}

// Cached garments prescribe their locked cloth before the body carry.
DBS_API int dbs_set_animation_obstacles(dbs_session* s)
{
    return guarded(s, [&] {
        require(!s->started && s->scene.topology.outfit, "Set the outfit before its cached garments.");
        s->scene.animatedCloth = true;
    });
}

// Additional kg per original cloth point, before starting. Calls add together.
DBS_API int dbs_add_point_masses(dbs_session* s, const double* masses, uint32_t count)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "Set hardware weight before starting the cloth.");
        require(count == s->cloth.positions.size(), "Hardware weight needs one mass for each cloth point.");
        auto added = s->cloth.pointMasses;
        if (added.empty())
            added.assign(count, 0);
        bool positive = false;
        for (uint32_t i = 0; i < count; ++i)
        {
            require(std::isfinite(masses[i]) && masses[i] >= 0, "Hardware weight must be finite and at least zero.");
            added[i] += masses[i];
            require(std::isfinite(added[i]), "Hardware weight is too large.");
            positive |= added[i] > 0;
        }
        if (positive)
            s->cloth.pointMasses = std::move(added);
    });
}

DBS_API int dbs_set_layers(dbs_session* s, const int32_t* layers, uint32_t count)
{
    return guarded(s, [&] {
        require(!s->started && count == s->cloth.triangles.size(), "Set each piece's layer before simulating.");
        for (uint32_t f = 0; f < count; ++f)
            require(layers[f] >= -1000 && layers[f] <= 1000,
                    "Layer must be a whole number between -1000 and 1000.");
        s->layers.assign(layers, layers + count);
        if (count && std::all_of(s->layers.begin(), s->layers.end(), [&](int32_t layer) { return layer == layers[0]; }))
            s->layers.clear();
    });
}

DBS_API int dbs_set_pressures(dbs_session* s, const double* pressures, uint32_t count)
{
    return guarded(s, [&] {
        require(!s->started && count == s->cloth.triangles.size(), "Set each piece's pressure before simulating.");
        for (uint32_t f = 0; f < count; ++f)
            require(std::isfinite(pressures[f]) && std::abs(pressures[f]) <= 100000,
                    "Pressure must be between -100000 and 100000 Pa.");
        s->pressures.assign(pressures, pressures + count);
        if (std::all_of(s->pressures.begin(), s->pressures.end(), [](double p) { return p == 0; }))
            s->pressures.clear();
    });
}

DBS_API int dbs_set_metric_rest(dbs_session* s)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "Set piece shrinkage before simulating.");
        s->cloth.cornerRest.clear();
        for (const auto& chart : s->cloth.charts)
            s->cloth.cornerRest.push_back(chart.metric);
    });
}

DBS_API int dbs_set_elastics(dbs_session* s, const uint32_t* ids, const double* values, uint32_t count)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "Add elastic before simulating.");
        const auto edges = clothEdges(s->cloth);
        std::vector<DesignBlender::ElasticSegment> springs;
        for (uint32_t i = 0; i < count; ++i)
        {
            const auto a = ids[2*i], b = ids[2*i+1];
            require(edges.count(std::minmax(a,b)), "Elastic must follow an edge or internal line.");
            const double relaxed = values[2*i], stiffness = values[2*i+1];
            require(std::isfinite(relaxed) && relaxed > 0 && std::isfinite(stiffness) && stiffness > 0,
                    "Elastic length and strength must be positive and finite.");
            if (!(s->locked[a] && s->locked[b]))
                springs.push_back({0, a, b, relaxed, stiffness});
        }
        s->elastics = std::move(springs);
    });
}

// Signed radians, positive mountain seen from the front, independent of edge order.
DBS_API int dbs_set_folds(dbs_session* s, const uint32_t* ids, const double* angles, uint32_t count)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "folds go after the garment and before starting");
        const auto edges = clothEdges(s->cloth);
        s->cloth.foldAngles.resize(edges.size(), 0);
        for (uint32_t i = 0; i < count; ++i)
        {
            checkAngle(angles[i]);
            const auto edge = edges.find(std::minmax(ids[2 * i], ids[2 * i + 1]));
            require(edge != edges.end(), "A fold line does not follow the cloth mesh.");
            s->cloth.foldAngles[edge->second.index] = angles[i] * edge->second.direction;
        }
    });
}

// Vertex a[i] is sewn to b[i]. Neighbors share a cloth edge, including interior lines.
// angle uses the same sign and units as dbs_set_folds.
DBS_API int dbs_add_seam(dbs_session* s, const uint32_t* a, const uint32_t* b, uint32_t count, double angle)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "seams go after the garment and before starting");
        cf::SeamChain chain;
        chain.name = "seam " + std::to_string(s->cloth.seams.size());
        chain.a.assign(a, a + count);
        chain.b.assign(b, b + count);
        if (count > 3 && a[0] == a[count-1] && b[0] == b[count-1])
        {
            chain.closed = true;
            chain.a.pop_back();
            chain.b.pop_back();
        }
        chain.pairedSamples = true;
        chain.distributed = true;
        require(count > 1, "A seam needs at least two cloth points.");
        const auto edges = clothEdges(s->cloth);
        const auto ea = edges.find(std::minmax(a[0], a[1]));
        const auto eb = edges.find(std::minmax(b[0], b[1]));
        require(ea != edges.end() && eb != edges.end(), "A sewing line does not follow the cloth mesh. Move the line inside the piece.");
        bool interior[2] = {};
        for (uint32_t i = 1; i < count; ++i)
            for (unsigned side = 0; side < 2; ++side)
            {
                const auto ids = side ? b : a;
                const auto edge = edges.find(std::minmax(ids[i - 1], ids[i]));
                require(edge != edges.end(), "A sewing line does not follow the cloth mesh.");
                interior[side] |= edge->second.faces == 2;
            }
        chain.permanent = interior[0] || interior[1];
        chain.joinsLayers = !s->layers.empty() && s->layers[ea->second.face] != s->layers[eb->second.face];
        if (chain.permanent)
        {
            chain.surfaceSide = interior[1] ? 1 : 0;
            if (interior[0] && interior[1] && !s->layers.empty())
                chain.surfaceSide = s->layers[ea->second.face] < s->layers[eb->second.face] ? 0 : 1;
            if (chain.joinsLayers)
                chain.side = s->layers[ea->second.face] > s->layers[eb->second.face] ? 1 : -1;
            chain.gap = 2 * s->cloth.halfThickness + .0015;
        }
        const auto& materials = s->cloth.triangleFabrics;
        const auto& fa = materials.empty() ? s->cloth.fabric : materials[ea->second.face];
        const auto& fb = materials.empty() ? s->cloth.fabric : materials[eb->second.face];
        // 100 times stiffer than the cloth over a 1 mm wide strip.
        chain.stiffness = 100 * std::max(std::sqrt(fa.weft * fa.warp), std::sqrt(fb.weft * fb.warp)) / .001;
        // Initial value for seam validation. Cooking resolves each segment in its own charts.
        chain.bending = cf::joinedRigidity(fa.bendWeft, fb.bendWeft);
        checkAngle(angle);
        if (angle != 0 && !chain.permanent)
        {
            s->cloth.foldAngles.resize(edges.size(), 0);
            for (uint32_t i = 1; i < count; ++i)
            {
                const auto ea = edges.find(std::minmax(a[i - 1], a[i]));
                const auto eb = edges.find(std::minmax(b[i - 1], b[i]));
                require(ea != edges.end() && eb != edges.end(), "A sewing line does not follow the cloth mesh. Move the line inside the piece.");
                if (i == 1)
                    chain.restAngle = angle * ea->second.direction * (a[0] < a[1] ? 1 : -1);
                // Once sewn, both boundaries become one hinge. Preserve its
                // target through welding, including reversed seam spans.
                const int first = ea->second.face < eb->second.face ? 1 : -1;
                s->cloth.foldAngles[ea->second.index] = angle * ea->second.direction * first;
                s->cloth.foldAngles[eb->second.index] = -angle * eb->second.direction * first;
            }
        }
        s->cloth.seams.push_back(std::move(chain));
    });
}

// Spring coefficients are N/m, already multiplied by flat cloth area.
DBS_API int dbs_add_hold(dbs_session* s, const uint32_t* vertices, const double* stiffness,
                         const double* reference, const double* across, uint32_t count)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "held bands go after the garment and before starting");
        DesignBlender::HeldBand band;
        band.reference = readPoints(reference, count);
        band.across = readPoints(across, count);
        for (uint32_t i = 0; i < count; ++i)
        {
            require(vertices[i] < s->cloth.positions.size(), "a held band uses a missing cloth point");
            require(std::isfinite(stiffness[i]) && stiffness[i] > 0 && cf::finite(band.reference[i]) &&
                    cf::finite(band.across[i]) && cf::length(band.across[i]) > 1e-12,
                    "Spread out the held band before simulating, and give it a positive stiffness.");
            band.vertices.push_back(vertices[i]);
            band.stiffness.push_back(stiffness[i]);
            band.across[i] = cf::unit(band.across[i]);
        }
        band.targets.resize(count);
        band.anchored.resize(count, 0);
        s->holdStiffness.push_back(band.stiffness);
        s->holds.bands.push_back(std::move(band));
    });
}

static std::vector<DesignBlender::PointSpring> readSprings(dbs_session* s, const uint32_t* ids,
                                                         const double* stiffness, uint32_t count)
{
    std::vector<DesignBlender::PointSpring> result;
    for (uint32_t i = 0; i < count; ++i)
    {
        require(ids[i] < s->cloth.positions.size() && std::isfinite(stiffness[i]) && stiffness[i] > 0,
                "A pin needs a cloth patch and a positive holding force.");
        result.push_back({ids[i], stiffness[i], {}});
    }
    return result;
}

DBS_API int dbs_set_pins(dbs_session* s, const uint32_t* ids, const double* stiffness,
                         const double* xyz, uint32_t count)
{
    return guarded(s, [&] {
        auto springs = readSprings(s, ids, stiffness, count);
        const auto targets = readPoints(xyz, count);
        for (uint32_t i = 0; i < count; ++i)
        {
            require(cf::finite(targets[i]), "A pin's place must be finite.");
            springs[i].target = targets[i];
        }
        s->points.pins = std::move(springs);
        if (s->started)
            s->scene.resetDynamicWarmStart();
    });
}

DBS_API int dbs_add_button(dbs_session* s, const uint32_t* triangles, const double* weights,
                           const uint32_t* ids, const double* stiffness, uint32_t left, uint32_t right, double gap)
{
    return guarded(s, [&] {
        require(!s->started && std::isfinite(gap) && gap > 0, "Fasten buttons before starting the simulation.");
        DesignBlender::ButtonSpring button;
        for (unsigned i = 0; i < 3; ++i)
        {
            require(triangles[i] < s->cloth.positions.size() && triangles[i+3] < s->cloth.positions.size() &&
                    std::isfinite(weights[i]) && std::isfinite(weights[i+3]), "Place the button on its cloth.");
            button.a[i] = triangles[i]; button.b[i] = triangles[i+3];
            button.wa[i] = weights[i]; button.wb[i] = weights[i+3];
        }
        button.left = readSprings(s, ids, stiffness, left);
        button.right = readSprings(s, ids + left, stiffness + left, right);
        button.gap = gap;
        s->points.buttons.push_back(std::move(button));
    });
}

// triangles and weights place both ends. With body, the second end's vertices
// count through every body in the order added, and right is 0. length is the
// thread left between the ends, beyond cloth that touches. side is the side of
// the second end's cloth to fold the first end onto: front 1, back -1.
DBS_API int dbs_add_tack(dbs_session* s, const uint32_t* triangles, const double* weights, const uint32_t* ids,
                         const double* stiffness, uint32_t left, uint32_t right, double length, int body, int side)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "Add tacks before starting the simulation.");
        require(std::isfinite(length) && length >= 0, "A tack's length must be at least zero.");
        uint32_t bodyPoints = 0;
        for (const auto& mesh : s->scene.topology.meshes)
            bodyPoints += mesh.vertexEnd - mesh.vertexBegin;
        DesignBlender::Tack tack;
        for (unsigned i = 0; i < 3; ++i)
        {
            require(triangles[i] < s->cloth.positions.size() &&
                    triangles[i+3] < (body ? bodyPoints : s->cloth.positions.size()) &&
                    std::isfinite(weights[i]) && std::isfinite(weights[i+3]), "Place the tack on its cloth.");
            tack.a[i] = triangles[i]; tack.b[i] = triangles[i+3];
            tack.wa[i] = weights[i]; tack.wb[i] = weights[i+3];
        }
        tack.left = readSprings(s, ids, stiffness, left);
        tack.right = readSprings(s, ids + left, stiffness + left, body ? 0 : right);
        tack.length = length;
        tack.body = body;
        tack.side = body ? 0 : side;
        s->points.tacks.push_back(std::move(tack));
    });
}

// Five values each: velocity in m/s, gusts and seed. Replaces every wind, and
// keeps the eddies already blown where the same number of winds goes on.
DBS_API int dbs_set_wind(dbs_session* s, const double* values, uint32_t count)
{
    return guarded(s, [&] {
        auto& sources = s->wind.sources;
        std::vector<DesignBlender::WindSource> next(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            const double* v = values + 5 * i;
            next[i].velocity = {v[0], v[1], v[2]};
            next[i].gusts = v[3];
            require(cf::finite(next[i].velocity) && cf::length(next[i].velocity) <= 100 && std::isfinite(v[3]) &&
                    v[3] >= 0 && v[3] <= 10 && v[4] >= 0 && v[4] <= 1e6,
                    "Wind must be 100 m/s or less, with gusts from 0 to 10.");
            next[i].seed = uint32_t(v[4]);
            if (count == sources.size())
                next[i].travel = sources[i].travel;
        }
        if (count != sources.size() && s->started)
            s->scene.resetDynamicWarmStart();
        sources = std::move(next);
    });
}

// radius is how far around each point to look for collisions, in meters.
// Moves cloth out of the bodies if needed. This can take several seconds.
DBS_API int dbs_start(dbs_session* s, double gravity, double floor, double radius)
{
    return guarded(s, [&] {
        require(!s->started && !s->cloth.positions.empty(), "there is no garment to simulate");
        if (!s->executor)
            s->executor.emplace(
                DesignBlender::clothThreads(uint32_t(s->scene.topology.outfit ? std::count(s->locked.begin(), s->locked.end(), 0) : s->locked.size()), std::thread::hardware_concurrency()));
        auto& scene = s->scene;
        if (!s->holds.bands.empty() && std::isfinite(radius) && radius > 0)
            radius = std::max(2 * s->cloth.halfThickness + .001002, .5 * radius);
        // The gap to the body has to fit inside the radius, together with the
        // cloth and the solver's own .5 mm clearance.
        s->cloth.bodySkinOffset = std::min({s->cloth.bodySkinOffset, .55 * radius,
                                            radius - 2 * s->cloth.halfThickness - .0005 - 1e-6});
        s->clothMesh = scene.addMesh(s->cloth, true);
        scene.pieceLoadMesh = s->clothMesh;
        scene.triangleLayers = s->layers;
        scene.trianglePressures = s->pressures;
        scene.elasticSegments = s->elastics;
        for (auto& spring : scene.elasticSegments)
            spring.mesh = s->clothMesh;
        scene.parallelFor = [s](uint32_t first, uint32_t last, const std::function<void(uint32_t)>& kernel) {
            s->executor->run(first, last, kernel);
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
        if (!s->layers.empty())
        {
            std::string reason;
            const auto before = scene.animatedCloth ? scene.positions : cf::Soa3{};
            const bool worn = scene.animatedCloth && cf::validateSeed(scene.topology, before, reason, 1) &&
                DesignBlender::layerCornersOrdered(scene);
            DesignBlender::arrangeLayers(scene);
            if (worn)
            {
                const auto safe = [&] {
                    return cf::validateSeed(scene.topology, scene.positions, reason, 1) &&
                        DesignBlender::validCarryPath(scene, before, scene.positions);
                };
                if (!safe())
                {
                    DesignBlender::separateCarry(scene, before, scene.positions);
                    require(safe(), "Spread the layered pieces apart before simulating.");
                }
            }
            scene.cook();
            const bool valid = cf::validateSeed(scene.topology, scene.positions, reason, 1);
            require(valid, "Spread the layered pieces apart before simulating. " + reason);
        }
        if (scene.animatedBody)
            scene.acceptAnimationPose(scene.positions);
        else
            require(scene.recover(), scene.diagnostic.message);
        if (!s->layers.empty())
        {
            std::string reason;
            const bool valid = cf::validateRuntimeSurface(scene.topology, scene.positions, reason);
            require(valid, "Spread the layered pieces clear of the body before simulating. " + reason);
        }
        if (!s->holds.bands.empty())
        {
            // Keep every spring soft, even for an unusually large authored value.
            double total = 0;
            for (const auto& band : s->holds.bands)
                for (auto stiffness : band.stiffness)
                    total += stiffness;
            scene.adjustableAnchorStiffness = std::max(scene.adjustableAnchorStiffness, 2 * total);
            s->holds.prepare(scene);
        }
        s->started = true;
    });
}

// One clamped swatch. A small dynamic step can mean the local sweeps have
// stalled. Solve all free points together and check the remaining force.
DBS_API int dbs_settle_swatch(dbs_session* s)
{
    return guarded(s, [&] {
        auto& scene = s->scene;
        require(s->started && scene.topology.meshes.size() == 1 && s->cloth.seams.empty() &&
                std::any_of(s->locked.begin(), s->locked.end(), [](auto held) { return held; }),
                "Hold part of the swatch flat before settling it.");
        require(scene.beginSettle(), scene.diagnostic.message);
        for (unsigned batch = 0; batch < 100; ++batch)
        {
            require(scene.step(1./120, 10), scene.diagnostic.message);
            const auto& m = scene.settleMetrics;
            const double weight = m.forceComponentL2N[6];
            if (scene.lastStepMaxDisplacement < .00005 && m.forceL2N <= .005 * weight)
                return;
        }
        throw std::runtime_error("The swatch did not settle.");
    });
}

DBS_API int dbs_start_animation(dbs_session* s, double gravity, double floor, double radius)
{
    s->scene.animatedBody = true;
    return dbs_start(s, gravity, floor, radius);
}

DBS_API int dbs_animation_pose(dbs_session* s, const double* xyz, uint32_t count, const double* frozen)
{
    return guarded(s, [&] {
        require(s->started && s->scene.animatedBody, "Start animation before moving the body.");
        auto next = s->scene.positions;
        uint32_t i = 0;
        for (const auto& mesh : s->scene.topology.meshes)
            if (!mesh.active)
                for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                {
                    require(i < count, "The body changed its number of points.");
                    const cf::Vec3 p{xyz[3*i], xyz[3*i+1], xyz[3*i+2]};
                    require(cf::finite(p), "The animated body has invalid coordinates.");
                    next.set(v, p);
                    ++i;
                }
        require(i == count, "The body changed its number of points.");
        if (s->scene.animatedCloth)
            for (uint32_t v = 0; v < s->locked.size(); ++v)
                if (s->locked[v])
                {
                    const cf::Vec3 p{frozen[3*v], frozen[3*v+1], frozen[3*v+2]};
                    require(cf::finite(p), "The cached garment has invalid coordinates.");
                    next.set(s->scene.particle(s->clothMesh, v), p);
                }
        s->scene.acceptAnimationPose(next);
        for (uint32_t v = 0; v < s->locked.size(); ++v)
            if (s->locked[v])
            {
                const cf::Vec3 p{frozen[3*v], frozen[3*v+1], frozen[3*v+2]};
                require(cf::finite(p), "The garment has invalid coordinates.");
                const auto particle = s->scene.particle(s->clothMesh, v);
                s->scene.positions.set(particle, p);
                s->scene.pinTargets.set(particle, p);
            }
        if (!s->holds.bands.empty())
            s->holds.prepare(s->scene);
    });
}

DBS_API int dbs_animation_holds(dbs_session* s, const double* xyz, uint32_t count)
{
    return guarded(s, [&] {
        uint32_t i = 0;
        for (auto& band : s->holds.bands)
            for (size_t k = 0; k < band.vertices.size(); ++k)
            {
                require(i < count, "The held band changed its number of points.");
                band.targets[k] = {xyz[3*i], xyz[3*i+1], xyz[3*i+2]};
                band.anchored[k] = 1;
                ++i;
            }
        require(i == count, "The held band changed its number of points.");
    });
}

DBS_API int dbs_set_iterations(dbs_session* s, uint32_t iterations)
{
    return guarded(s, [&] {
        require(iterations >= 1 && iterations <= 16, "Use 1 to 16 contact iterations.");
        s->iterations = iterations;
    });
}

DBS_API int dbs_step(dbs_session* s, double seconds)
{
    return guarded(s, [&] {
        require(s->started, "the simulation has not started");
        require(seconds > 0 && seconds <= .05, "invalid step configuration");
        // Measured here because the solver's own figure restarts when seams join.
        const auto before = s->scene.expand(s->clothMesh, s->scene.positions);
        s->points.clear(s->scene, s->clothMesh, s->held);
        const bool holding = !s->holds.bands.empty();
        if (holding)
            s->holds.apply(s->scene, s->clothMesh, s->held, seconds);
        if (s->points.joined())
        {
            s->points.base.clear();
            for (const auto& band : s->holds.bands)
                for (size_t i = 0; i < band.vertices.size(); ++i)
                    s->points.base.push_back({band.vertices[i], band.stiffness[i], band.targets[i]});
        }
        if (!s->points.pins.empty() || s->points.joined())
            s->points.apply(s->scene, s->clothMesh, s->held, seconds);
        const bool pullingSurface = !s->held.empty() && std::any_of(s->scene.seams.chains.begin(), s->scene.seams.chains.end(),
            [](const cf::SeamChain& chain) { return chain.permanent; });
        const unsigned iterations = pullingSurface ? 16 : holding && s->scene.constructionPending() ? 1 : s->iterations;
        const auto animationBefore = s->scene.animatedBody ? s->scene.positions : cf::Soa3{};
        const unsigned steps = s->wind.substeps(seconds);
        const double dt = seconds / steps;
        // The pose already carried the cloth for the whole interval. Keep
        // the same carry speed when solving motion relative to the body.
        if (s->scene.animatedBody && steps > 1)
            for (auto v : s->scene.topology.colors.ids)
                s->scene.animationDisplacement.set(v, s->scene.animationDisplacement.get(v) / steps);
        bool advanced = true;
        unsigned attempted = 0;
        for (; attempted < steps && advanced; ++attempted)
        {
            s->wind.apply(s->scene, dt);
            if (s->scene.animatedBody)
                for (auto v : s->scene.topology.colors.ids)
                    s->scene.velocity.set(v, s->scene.velocity.get(v) - s->scene.animationDisplacement.get(v) / dt);
            advanced = s->scene.step(dt, iterations) && !done(s->scene);
        }
        std::string reason;
        const bool crossed = advanced && s->scene.animatedBody &&
            !cf::validateSeed(s->scene.topology, s->scene.positions, reason, 1, s->scene.parallelFor);
        if ((!advanced || crossed) && s->scene.animatedBody)
        {
            // Timed poses continue after a refused cloth update. The scene
            // restored its finite endpoint; later poses can release the pinch.
            for (; attempted < steps; ++attempted)
                s->wind.advance(dt);
            ++s->animationRefusals;
            s->scene.positions = animationBefore;
            s->scene.acceptAnimationPose(s->scene.positions);
            for (auto v : s->scene.topology.colors.ids)
                s->scene.velocity.set(v, {});
        }
        else
            require(advanced, s->scene.diagnostic.message);
        if (s->scene.animatedBody)
            for (auto v : s->scene.topology.colors.ids)
                s->scene.animationDisplacement.set(v, {});
        if (cf::speedProfileEnabled() && ++s->profileSteps % 120 == 0)
        {
            double gap = 0;
            for (const auto& seam : s->scene.seams.gaps(s->scene.positions))
                gap = std::max(gap, seam.errorMax);
            std::cerr << "OUTFIT step=" << s->profileSteps << " epochs=" << s->scene.metrics.epochs
                      << " candidates=" << s->scene.metrics.currentCandidates << " contacts=" << s->scene.metrics.currentContacts
                      << " seam_mm=" << 1000*gap << " " << s->scene.diagnostic.message << "\n";
        }
        const auto after = s->scene.expand(s->clothMesh, s->scene.positions);
        s->motion = 0;
        for (size_t i = 0; i < before.size(); ++i)
            s->motion = std::max(s->motion, cf::length(after[i] - before[i]));
    });
}

DBS_API uint32_t dbs_animation_refusals(const dbs_session* s)
{
    return s->animationRefusals + s->scene.animationRefusals;
}

DBS_API int dbs_set_gravity(dbs_session* s, double gravity)
{
    return guarded(s, [&] {
        require(std::isfinite(gravity), "gravity must be a finite number");
        s->scene.gravity = gravity;
        s->scene.resetDynamicWarmStart();
    });
}

// The runner limits the rate. This gate limits additional material stretch. The
// radius follows the rules of _search_radius in sansar_clothfit.py and dbs_start.
DBS_API int dbs_set_rest_scale(dbs_session* s, double scale, double spacing)
{
    return guarded(s, [&] {
        require(s->started, "the simulation has not started");
        require(std::isfinite(scale) && scale >= .3 && scale <= 1.5 &&
                std::isfinite(spacing) && spacing > 0, "Fit must be between 30% and 150%.");
        if (scale == s->restScale)
            return;
        if (scale < s->restScale)
            scale = std::min(s->restScale, std::max(scale,
                s->restScale * s->scene.restStretch(s->clothMesh, s->locked) / 1.20));
        const double smallest = 2 * s->cloth.halfThickness + .001002;
        scale = std::max(scale, std::min(s->restScale, smallest / (.8 * spacing)));
        if (scale == s->restScale)
            return;
        double radius = std::max(.6 * spacing * scale, smallest);
        if (!s->holds.bands.empty())
            radius = std::max(smallest, .5 * radius);
        const double skin = s->scene.topology.meshes[s->clothMesh].bodySkinOffset;
        s->scene.resizeRest(s->clothMesh, s->cloth, scale, radius, s->triangleScales);
        for (size_t b = 0; b < s->holds.bands.size(); ++b)
        {
            for (size_t i = 0; i < s->holds.bands[b].stiffness.size(); ++i)
                s->holds.bands[b].stiffness[i] = s->holdStiffness[b][i] * (scale * scale);
            if (skin != s->scene.topology.meshes[s->clothMesh].bodySkinOffset)
                std::fill(s->holds.bands[b].anchored.begin(), s->holds.bands[b].anchored.end(), 0);
        }
        s->restScale = scale;
    });
}

// Absolute triangle sizes relative to start. Return the small step actually used.
DBS_API int dbs_set_triangle_rest_scales(dbs_session* s, double* scales, uint32_t count, double spacing)
{
    return guarded(s, [&] {
        require(s->started, "the simulation has not started");
        require(scales && count == s->cloth.triangles.size(), "Steam needs one size for each cloth triangle");
        for (uint32_t i = 0; i < count; ++i)
            require(std::isfinite(scales[i]) && scales[i] >= .5 && scales[i] <= 2,
                    "Steam is outside its cloth size limits");
        auto next = s->triangleScales;
        if (next.empty())
            next.assign(count, 1);
        bool changed = false;
        for (uint32_t i = 0; i < count; ++i)
        {
            const auto tri = s->cloth.triangles[i];
            const bool locked = s->locked[tri[0]] && s->locked[tri[1]] && s->locked[tri[2]];
            const double value = locked ? 1 : next[i] + std::clamp(scales[i] - next[i], -.001, .001);
            changed = changed || value != next[i];
            scales[i] = next[i] = value;
        }
        if (!changed)
            return;
        require(std::isfinite(spacing) && spacing > 0, "Steam needs a positive cloth spacing");
        const double smallest = 2 * s->cloth.halfThickness + .001002;
        double radius = std::max(.6 * spacing * s->restScale, smallest);
        if (!s->holds.bands.empty())
            radius = std::max(smallest, .5 * radius);
        const double skin = s->scene.topology.meshes[s->clothMesh].bodySkinOffset;
        if (std::all_of(next.begin(), next.end(), [](double value) { return value == 1; }))
            next.clear();
        s->scene.resizeRest(s->clothMesh, s->cloth, s->restScale, radius, next);
        if (skin != s->scene.topology.meshes[s->clothMesh].bodySkinOffset)
            for (auto& band : s->holds.bands)
                std::fill(band.anchored.begin(), band.anchored.end(), 0);
        s->triangleScales = std::move(next);
    });
}

DBS_API double dbs_rest_scale(const dbs_session* s) { return s->restScale; }

DBS_API double dbs_stretch(const dbs_session* s)
{
    return s->scene.restStretch(s->clothMesh, s->locked);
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
            s->scene.pinStrength[v] = holdStrength * 100000 / s->scene.adjustableAnchorStiffness;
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

// Retry a slow join without advancing the clock or applying a load.
DBS_API int dbs_finish_sewing(dbs_session* s, double limit)
{
    return guarded(s, [&] {
        auto& scene = s->scene;
        require(s->started && !scene.animatedBody && s->held.empty() &&
                limit > 0 && limit <= cf::VbdScene::coincidentSeamTolerance, "Invalid sewing request.");
        if (scene.constructionPending() && scene.seams.progress == 1)
            require(scene.weldConstructedSeams(limit), scene.diagnostic.message);
    });
}

// Interior joins stay stitched; measure their separation without requiring a weld.
DBS_API int dbs_sewn(const dbs_session* s) {
    if (!s->started || s->scene.constructionPending()) return 0;
    for (const auto& stitch : s->scene.seams.stitches) if (stitch.side != 0) {
        double error = 0;
        for (const auto& row : cf::surfaceStitchRows(stitch, s->scene.positions, 1))
            error += row.residual * row.residual;
        if (error > .002 * .002) return 0;
    }
    return 1;
}

// Furthest any point moved in the last step, in meters.
DBS_API double dbs_motion(const dbs_session* s) { return s->motion; }

// Keep one rollback point for the whole pass. The fitted pattern, band
// targets and welded mesh are already in the live scene.
DBS_API int dbs_hang(dbs_session* s, uint32_t iterations)
{
    return guarded(s, [&] {
        auto& scene = s->scene;
        require(iterations && iterations <= 4, "Invalid settling batch size.");
        require(dbs_sewn(s) && !scene.animatedBody && s->held.empty() && !s->wind.active(),
                "Finish sewing and let go of the cloth before settling it.");
        if (!s->resting)
        {
            s->resting = dbs_session::Resting{scene.snapshot(), s->points, scene.queryRadius,
                                              scene.adjustableAnchorStiffness};
            require(scene.beginSettle(), scene.diagnostic.message);
            // Held bands halve the search radius during sewing. Allow longer
            // checked moves here (about a third of the local mesh spacing).
            if (!s->holds.bands.empty())
                scene.queryRadius *= 2.6;
        }
        scene.hangCloth(iterations);
        require(dbs_sewn(s), "A seam opened while settling.");
    });
}

DBS_API int dbs_end_hang(dbs_session* s, int keep)
{
    return guarded(s, [&] {
        if (!s->resting)
            return;
        auto& scene = s->scene;
        if (keep)
        {
            s->resting->state.positions = scene.positions;
            s->resting->state.velocity = scene.velocity;
        }
        // A tack can go slack. Restore the matching list of spring vertices
        // so the next dynamic step clears exactly these pins.
        s->points = std::move(s->resting->points);
        scene.queryRadius = s->resting->radius;
        scene.adjustableAnchorStiffness = s->resting->stiffness;
        scene.restore(s->resting->state);
        s->resting.reset();
    });
}
