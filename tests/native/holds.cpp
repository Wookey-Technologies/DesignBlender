// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include "../../native/band_hessian.h"
#include <iostream>
#include <numeric>

static void near(double actual, double expected)
{
    require(std::isfinite(actual) && std::abs(actual - expected) < 1e-9,
            "expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

static void check(bool result, const dbs_session& s) { require(result, s.message); }

static void rotatedTargets(dbs_session& s)
{
    auto& scene = s.scene;
    auto& band = s.holds.bands[0];
    band.anchored.assign(band.vertices.size(), 0);
    const auto positions = scene.positions;
    const auto reference = band.reference, across = band.across;
    const cf::Vec3 speed{.1,.2,.3};
    for (uint32_t v = 0; v < positions.size(); ++v)
        scene.velocity.set(v, speed);
    s.holds.apply(scene, s.clothMesh, {}, 1./120);
    const auto targets = scene.pinTargets, velocity = scene.velocity;
    for (double angle : {45., 90., 180.})
    {
        const double c = std::cos(angle * std::acos(-1.) / 180), t = std::sin(angle * std::acos(-1.) / 180);
        auto turn = [&](cf::Vec3 p) { return cf::Vec3{p.x, c*p.y-t*p.z, t*p.y+c*p.z}; };
        for (uint32_t v = 0; v < positions.size(); ++v)
        {
            scene.positions.set(v, turn(positions.get(v)));
            scene.velocity.set(v, turn(speed));
        }
        for (size_t i = 0; i < reference.size(); ++i)
        {
            band.reference[i] = turn(reference[i]);
            band.across[i] = turn(across[i]);
        }
        scene.gravity = angle; // Targets must not depend on gravity.
        s.holds.prepare(scene);
        s.holds.apply(scene, s.clothMesh, {}, 1./120);
        for (auto vertex : {1,2,5})
        {
            const auto v = scene.particle(s.clothMesh, vertex);
            near(cf::length(scene.pinTargets.get(v) - turn(targets.get(v))), 0);
            near(cf::length(scene.velocity.get(v) - turn(velocity.get(v))), 0);
        }
    }
}

static void rotatedHessian()
{
    cf::Mat3 h;
    h.a[0][0]=2; h.a[0][1]=h.a[1][0]=3; h.a[1][1]=1;
    h.a[1][2]=h.a[2][1]=.3; h.a[2][2]=.2;
    const auto positive = DesignBlender::bandHessian(h);
    const cf::Vec3 compressed{1,-1,0};
    require(cf::dot(compressed, positive * compressed) > 0, "band block remained indefinite");
    auto stable = cf::Mat3::identity(3);
    stable.a[0][1] = stable.a[1][0] = 1;
    const auto unchanged = DesignBlender::bandHessian(stable);
    for (unsigned i=0; i<3; ++i)
        for (unsigned j=0; j<3; ++j)
            near(unchanged.a[i][j], stable.a[i][j]);
    for (double angle : {45., 90., 180.})
    {
        const double c = std::cos(angle * std::acos(-1.) / 180), s = std::sin(angle * std::acos(-1.) / 180);
        const double r[3][3] = {{1,0,0},{0,c,-s},{0,s,c}};
        cf::Mat3 turned, expected;
        for (unsigned i=0; i<3; ++i)
            for (unsigned j=0; j<3; ++j)
                for (unsigned a=0; a<3; ++a)
                    for (unsigned b=0; b<3; ++b)
                    {
                        turned.a[i][j] += r[i][a]*h.a[a][b]*r[j][b];
                        expected.a[i][j] += r[i][a]*positive.a[a][b]*r[j][b];
                    }
        const auto actual = DesignBlender::bandHessian(turned);
        for (unsigned i=0; i<3; ++i)
            for (unsigned j=0; j<3; ++j)
                near(actual.a[i][j], expected.a[i][j]);
    }
}

static void staticSag(double spacing, double stiffness)
{
    dbs_session s(1);
    auto& cloth = s.cloth;
    cloth.name = "Hanging denim";
    cloth.calibratedFabric = true;
    cloth.fabricName = "denim";
    cloth.fabric.weft = 80000;
    cloth.fabric.warp = 120000;
    cloth.fabric.shear = 450;
    cloth.fabric.bending = .0003;
    cloth.fabric.density = .4;
    cloth.halfThickness = .0003;
    const unsigned nx = std::round(.08 / spacing), ny = std::ceil(.45 / spacing);
    DesignBlender::HeldBand band;
    for (unsigned y = 0; y <= ny; ++y)
        for (unsigned x = 0; x <= nx; ++x)
        {
            cloth.positions.push_back({x * .08 / nx, 0, 1 - y * .45 / ny});
            cloth.rest.push_back({x * .08 / nx, y * .45 / ny, 0});
            if (y * .45 / ny <= .03 + 1e-10)
                band.vertices.push_back(cloth.positions.size() - 1);
        }
    for (unsigned y = 0; y < ny; ++y)
        for (unsigned x = 0; x < nx; ++x)
        {
            const auto v = y * (nx + 1) + x;
            cloth.triangles.push_back({v, v + 1, v + nx + 2});
            cloth.triangles.push_back({v, v + nx + 2, v + nx + 1});
        }
    std::vector<double> area(cloth.positions.size());
    for (const auto& face : cloth.triangles)
    {
        const auto a = cloth.rest[face[0]], b = cloth.rest[face[1]], c = cloth.rest[face[2]];
        const double third = cf::length(cf::cross(b - a, c - a)) / 6;
        for (auto v : face)
            area[v] += third;
    }
    double sampledArea = 0;
    for (auto v : band.vertices)
        sampledArea += area[v];
    // Give the isolated support exactly 3 cm of area at either spacing.
    for (auto v : band.vertices)
    {
        band.stiffness.push_back(area[v] * (.08 * .03 / sampledArea) * stiffness);
        band.reference.push_back(cloth.positions[v]);
        band.across.push_back({0,0,1});
    }
    // Fixed targets isolate the load from body contact, sliding and sewing.
    band.targets = band.reference;
    band.anchored.assign(band.vertices.size(), 1);
    s.holds.bands.push_back(band);
    s.locked.resize(cloth.positions.size());
    check(dbs_start(&s, -9.81, -INFINITY, .004), s);
    for (unsigned step = 0; step < 480; ++step)
        check(dbs_step(&s, 1./120), s);
    const double weight = std::accumulate(s.scene.masses.begin(), s.scene.masses.end(), 0.) * 9.81;
    const double spring = std::accumulate(band.stiffness.begin(), band.stiffness.end(), 0.);
    double reaction = 0, speed = 0;
    for (size_t i = 0; i < band.vertices.size(); ++i)
    {
        const auto v = band.vertices[i];
        reaction += band.stiffness[i] * (band.reference[i].z - s.scene.positions.get(v).z);
        speed = std::max(speed, cf::length(s.scene.velocity.get(v)));
    }
    const double sag = reaction / spring, expected = weight / spring;
    require(std::abs(sag / expected - 1) < .005, "band springs do not carry the hanging weight");
    require(speed < 1e-5, "hanging band has not reached rest");
    std::cout << spacing * 1000 << " mm, " << stiffness << " N/m3: " << sag * 1000
              << " mm sag; weight/stiffness " << expected * 1000 << " mm\n";
}

int main()
{
    try
    {
        rotatedHessian();
        for (auto spacing : {.02, .01})
            for (auto stiffness : {300000., 3000000.})
                staticSag(spacing, stiffness);
        dbs_session s(1);
        const double body[] = {-.2,-.2,0, .2,-.2,0, .2,.2,0, -.2,.2,0,
                               -.2,-.2,2, .2,-.2,2, .2,.2,2, -.2,.2,2};
        const uint32_t faces[] = {0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,
                                  1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7};
        check(dbs_add_body(&s, body, 8, faces, 12), s);
        const double xyz[] = {-.1,-.21,1, 0,-.21,1, 0,-.21,1.1, -.1,-.21,1.1,
                               0,-.21,1, .1,-.21,1, .1,-.21,1.1, 0,-.21,1.1};
        const double rest[] = {0,0,0,.1,0,0,.1,.1,0,0,.1,0, 1,0,0,1.1,0,0,1.1,.1,0,1,.1,0};
        const uint8_t locked[] = {1,0,0,0,0,0,0,0};
        const uint32_t triangles[] = {0,1,2,0,2,3,4,5,6,4,6,7}, fabrics[] = {0,0,0,0};
        const double metric[] = {0,0,.1,0,.1,.1,0,0,.1,.1,0,.1,0,0,.1,0,.1,.1,0,0,.1,.1,0,.1};
        const dbs_fabric fabric{3000,3000,25,.000006,.15,.3,.0006};
        check(dbs_set_cloth(&s, xyz, rest, locked, 8, triangles, metric, 4, fabrics, &fabric, 1), s);
        const uint32_t a[] = {1,2}, b[] = {4,7};
        check(dbs_add_seam(&s, a, b, 2, 0), s);
        const uint32_t vertices[] = {0,1,2,3,4,5,6,7};
        const double stiffness[] = {10,20,30,40,50,60,70,80};
        const double across[] = {0,0,1, 0,0,1, 0,0,1, 0,0,1, 0,0,-1, 0,0,1, 0,0,1, 0,0,-1};
        const double collapsed[] = {0,0,0};
        require(!dbs_add_hold(&s, vertices, stiffness, xyz, collapsed, 1), "collapsed band direction was accepted");
        check(dbs_add_hold(&s, vertices, stiffness, xyz, across, 8), s);
        check(dbs_start(&s, 0, -INFINITY, .012), s);
        require(dbs_sewn(&s), "coincident seams should weld");
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        require(!s.holds.bands[0].anchored[1], "band anchored before reaching the body");
        for (size_t i = 1; i < 8; ++i)
            s.scene.positions.set(s.scene.particle(s.clothMesh, i), s.holds.bands[0].targets[i]);
        const auto joined = s.scene.particle(s.clothMesh, 1);
        s.scene.velocity.set(joined, {0,0,.1});
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        require(!s.holds.bands[0].anchored[1], "band anchored while moving");
        require(s.holds.bands[0].anchored[5], "a moving seam point blocked nearby quiet support");
        require(s.scene.velocity.get(joined).z < .1, "opposite span directions cancelled the damping");
        s.scene.velocity.set(joined, {});
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        require(s.holds.bands[0].anchored[1], "nearby quiet band did not anchor");
        for (auto vertex : {1,2})
        {
            const auto p = s.scene.particle(s.clothMesh, vertex);
            near(s.scene.pinStrength[p] * s.scene.adjustableAnchorStiffness, vertex == 1 ? 70 : 110);
            near(s.scene.pinTargets.get(p).z, xyz[3*vertex+2]);
        }
        const auto frozen = s.scene.particle(s.clothMesh, 0);
        near(s.scene.pinStrength[frozen], 1);
        require(s.scene.pinFrames[frozen] == cf::PinFrame::WorldLocked, "held band changed frozen cloth");

        const auto v = s.scene.particle(s.clothMesh, 5);
        auto p = s.scene.positions.get(v);
        const auto target = s.scene.pinTargets.get(v);
        const double displacement = .002;
        bool observed = false;
        s.scene.blockObserver = [&](const cf::BlockTrace& trace) {
            if (trace.vertex == v && !observed)
            {
                near(trace.forces[6].z, stiffness[5] * displacement);
                observed = true;
            }
        };
        s.scene.pinTargets.set(v, {target.x, target.y, target.z + displacement});
        require(s.scene.step(1./120, 4), s.scene.diagnostic.message);
        require(observed, "spring force was not measured");
        s.scene.blockObserver = {};
        s.scene.pinTargets.set(v, target);

        auto moved = s.scene.positions.get(v);
        const auto original = moved;
        moved.x += .02;
        s.scene.positions.set(v, moved);
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        near(s.scene.pinTargets.get(v).x, target.x);
        s.holds.bands[0].anchored.assign(8, 0);
        s.scene.velocity.set(v, {.1, 0, .1});
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        near(s.scene.pinTargets.get(v).x, moved.x);
        near(s.scene.velocity.get(v).x, .1);
        require(s.scene.velocity.get(v).z < .1, "the cross-band spring was not damped");
        s.scene.positions.set(v, original);

        const uint32_t grabbed[] = {5};
        const double hand[] = {p.x, p.y, p.z + .05};
        check(dbs_grab(&s, grabbed, hand, 1), s);
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        near(s.scene.pinStrength[v] * s.scene.adjustableAnchorStiffness, 1000);
        near(s.scene.pinTargets.get(v).z, p.z + .05);
        dbs_release(&s);
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        near(s.scene.pinStrength[v] * s.scene.adjustableAnchorStiffness, stiffness[5]);
        near(s.scene.pinTargets.get(v).z, xyz[17]);
        near(s.scene.pinStrength[frozen], 1);
        rotatedTargets(s);
        std::cout << "area springs, welded forces, sliding, anchoring, frozen cloth and hand priority passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
