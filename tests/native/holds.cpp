// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>

static void near(double actual, double expected)
{
    require(std::isfinite(actual) && std::abs(actual - expected) < 1e-9,
            "expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

static void check(bool result, const dbs_session& s) { require(result, s.message); }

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
        const double heights[] = {1,1,1.1,1.1,1,1,1.1,1.1};
        check(dbs_add_hold(&s, vertices, stiffness, heights, 8), s);
        check(dbs_start(&s, 0, -INFINITY, .012), s);
        require(dbs_sewn(&s), "coincident seams should weld");
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        for (auto vertex : {1,2})
        {
            const auto p = s.scene.particle(s.clothMesh, vertex);
            near(s.scene.pinStrength[p] * s.scene.adjustableAnchorStiffness, vertex == 1 ? 70 : 110);
            near(s.scene.pinTargets.get(p).z, heights[vertex]);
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
        s.holds.bands[0].anchored = false;
        s.scene.velocity.set(v, {.1, 0, .1});
        s.holds.apply(s.scene, s.clothMesh, s.held, 1./120);
        near(s.scene.pinTargets.get(v).x, moved.x);
        near(s.scene.velocity.get(v).x, .1);
        require(s.scene.velocity.get(v).z < .1, "the height spring was not damped");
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
        near(s.scene.pinTargets.get(v).z, heights[5]);
        near(s.scene.pinStrength[frozen], 1);
        std::cout << "area springs, welded forces, sliding, anchoring, frozen cloth and hand priority passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
