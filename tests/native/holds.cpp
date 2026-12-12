// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>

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
    for (double angle : {30., 60., 90., 180.})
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

static void slackTack(dbs_session& s)
{
    auto& scene = s.scene;
    auto particle = [&](uint32_t vertex) { return scene.particle(s.clothMesh, vertex); };
    auto position = [&](uint32_t vertex) { return scene.positions.get(particle(vertex)); };
    DesignBlender::Tack tack{};
    tack.a = {3,3,3};
    tack.b = {6,6,6};
    tack.wa = tack.wb = {1,0,0};
    tack.reach = 0;
    for (auto vertex : {0,3,5,6,7})
        tack.left.push_back({uint32_t(vertex), 40, {}});
    s.points.tacks.push_back(tack);
    s.points.base.push_back({6, 20, position(6)});
    s.points.pins.push_back({7, 30, position(7)});
    const uint32_t hand[] = {5};
    const auto target = position(5);
    const double xyz[] = {target.x, target.y, target.z};
    check(dbs_grab(&s, hand, xyz, 1), s);
    s.points.apply(scene, s.clothMesh, s.held, 0);
    require(scene.pinStrength[particle(3)] > 0, "tight tack did not pull");
    s.points.tacks[0].reach = INFINITY;
    scene.updateSoftPins();
    near(scene.pinStrength[particle(3)], 0);
    near(scene.pinStrength[particle(6)] * scene.adjustableAnchorStiffness, 20);
    near(scene.pinStrength[particle(7)] * scene.adjustableAnchorStiffness, 30);
    near(scene.pinStrength[particle(5)] * scene.adjustableAnchorStiffness, 1000);
    near(scene.pinStrength[particle(0)], 1);
}

int main()
{
    try
    {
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
        require(s.scene.queryRadius < .01, "bands still search through nearby cloth points");
        {
            dbs_session large(1);
            check(dbs_add_body(&large, body, 8, faces, 12), large);
            large.cloth = s.cloth;
            large.locked = s.locked;
            large.holds.bands = s.holds.bands;
            check(dbs_start(&large, 0, -INFINITY, .06), large);
            near(large.scene.queryRadius, .03);
            large.holds.apply(large.scene, large.clothMesh, {}, 1./120);
            for (uint32_t i = 1; i < 8; ++i)
            {
                const auto v = large.scene.particle(large.clothMesh, i);
                large.scene.positions.set(v, large.holds.bands[0].targets[i] + cf::Vec3{0,0,.008});
                large.scene.velocity.set(v, {0,0,.02});
            }
            large.holds.apply(large.scene, large.clothMesh, {}, 1./120);
            require(large.holds.bands[0].anchored[1], "large bands still use human-sized anchoring limits");
        }
        {
            dbs_session sewing(1);
            check(dbs_add_body(&sewing, body, 8, faces, 12), sewing);
            sewing.cloth = s.cloth;
            sewing.locked = s.locked;
            sewing.holds.bands = s.holds.bands;
            for (size_t i = 4; i < 8; ++i)
                sewing.cloth.positions[i].y += .04;
            check(dbs_start(&sewing, 0, -INFINITY, .06), sewing);
            require(sewing.scene.constructionPending(), "clearance test needs an open seam");
            sewing.holds.apply(sewing.scene, sewing.clothMesh, {}, 1./120);
            near(sewing.holds.bands[0].targets[1].y, -.2 - 1.6 * sewing.scene.queryRadius);
        }
        for (bool marked : {false, true})
        {
            dbs_session wide(1);
            check(dbs_add_body(&wide, body, 8, faces, 12), wide);
            wide.cloth = s.cloth;
            wide.locked = s.locked;
            if (marked)
            {
                wide.cloth.halfThickness = .004;
                wide.holds.bands = s.holds.bands;
            }
            check(dbs_start(&wide, 0, -INFINITY, .012), wide);
            if (marked)
                require(wide.scene.queryRadius > .009, "thick fabric lost its collision clearance");
            else
                near(wide.scene.queryRadius, .012);
        }
        require(dbs_sewn(&s), "coincident seams should weld");
        {
            dbs_session points(1);
            points.cloth = s.cloth;
            points.locked = s.locked;
            check(dbs_start(&points, 0, -INFINITY, .012), points);
            const uint32_t ids[] = {0,1,4};
            const double k[] = {10,20,30}, targets[] = {0,0,0, 1,2,3, 4,5,6};
            check(dbs_set_pins(&points, ids, k, targets, 3), points);
            points.points.apply(points.scene, points.clothMesh, {}, 1./120);
            const auto frozen = points.scene.particle(points.clothMesh, 0);
            const auto v = points.scene.particle(points.clothMesh, 1);
            near(points.scene.pinStrength[frozen], 1);
            near(points.scene.pinStrength[v] * points.scene.adjustableAnchorStiffness, 50);
            near(cf::length(points.scene.pinTargets.get(v) - cf::Vec3{2.8,3.8,4.8}), 0);
            require(points.scene.pinStrength[v] < .999, "a patch became a hard constraint");
            const uint32_t hand[] = {1};
            check(dbs_grab(&points, hand, xyz+3, 1), points);
            const auto target = points.scene.pinTargets.get(v);
            points.points.clear(points.scene, points.clothMesh, points.held);
            points.points.apply(points.scene, points.clothMesh, points.held, 1./120);
            near(cf::length(points.scene.pinTargets.get(v)-target), 0);
            dbs_release(&points);
            check(dbs_set_pins(&points, nullptr, nullptr, nullptr, 0), points);
            points.points.clear(points.scene, points.clothMesh, {});
            near(points.scene.pinStrength[v], 0);
        }
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        require(!s.holds.bands[0].anchored[1], "band anchored before reaching the body");
        for (uint32_t i = 1; i < 8; ++i)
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
        slackTack(s);
        std::cout << "area springs, welded forces, sliding, anchoring, frozen cloth and hand priority passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
