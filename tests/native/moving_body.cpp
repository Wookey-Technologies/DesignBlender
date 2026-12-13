// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>

static void check(bool result, const dbs_session& s) { require(result, s.message); }
static void near(cf::Vec3 a, cf::Vec3 b, double tolerance = 1e-10)
{
    require(cf::length(a-b) < tolerance, "moving cloth differs by " + std::to_string(cf::length(a-b)));
}
static void prepare(dbs_session& s, double distance, double secondWall = 0)
{
    const double body[] = {-.2,-.2,0, .2,-.2,0, .2,.2,0, -.2,.2,0,
                           -.2,-.2,2, .2,-.2,2, .2,.2,2, -.2,.2,2};
    const uint32_t faces[] = {0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,
                              1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7};
    check(dbs_add_body(&s, body, 8, faces, 12), s);
    if (secondWall)
    {
        auto other = std::vector<double>(std::begin(body), std::end(body));
        for (unsigned i = 0; i < 8; ++i)
            other[3*i+1] = body[3*i+1] < 0 ? -.5 : secondWall;
        check(dbs_add_body(&s, other.data(), 8, faces, 12), s);
    }
    const double y = -.2-distance;
    const double xyz[] = {-.05,y,1, .05,y,1, .05,y,1.1, -.05,y,1.1};
    const double rest[] = {0,0,0,.1,0,0,.1,.1,0,0,.1,0};
    const uint8_t locked[] = {0,0,0,0};
    const uint32_t triangles[] = {0,1,2,0,2,3}, fabrics[] = {0,0};
    const double metric[] = {0,0,.1,0,.1,.1,0,0,.1,.1,0,.1};
    const dbs_fabric fabric{3000,3000,25,.000006,.15,.3,.0006};
    check(dbs_set_cloth(&s, xyz, rest, locked, 4, triangles, metric, 2, fabrics, &fabric, 1), s);
    check(dbs_start_animation(&s, -9.81, -INFINITY, .012), s);
}

static void addBox(cf::MeshInput& body, double left, double right, double front, bool shareCorner = false)
{
    const auto base = cf::checkedIndex(body.positions.size());
    body.positions.insert(body.positions.end(), {
        {left,front,.8}, {right,front,.8}, {right,.1,.8}, {left,.1,.8},
        {left,front,1.2}, {right,front,1.2}, {right,.1,1.2}, {left,.1,1.2}});
    if (shareCorner)
        body.positions.pop_back();
    const cf::Triangle faces[] = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    for (auto face : faces)
    {
        for (auto& v : face)
            if (!shareCorner || v != 7)
                v += base;
        body.triangles.push_back(face);
    }
}

// The panel follows a stationary box while two faces sweep over it.
// Read the carry alone, before the smaller relief and physics steps.
static double overlapCarry(double travel, bool joined, bool third = false)
{
    dbs_session s(1);
    cf::MeshInput body;
    body.solid = true;
    body.halfThickness = 0;
    addBox(body, -.25, .15, -.198);
    addBox(body, -.25, .15, -.1985, joined);
    if (third)
        addBox(body, -.25, .15, -.19825);
    s.scene.addMesh(body, false);
    prepare(s, .001);
    auto pose = s.scene.positions;
    for (auto v = 0u; v < body.positions.size(); ++v)
        pose.y[v] -= travel;
    s.scene.acceptAnimationPose(pose);
    return s.scene.animationDisplacement.y[s.scene.particle(s.clothMesh, 0)];
}

int main()
{
    try
    {
        // The first corner lies on a triangle diagonal. Count each shell
        // once, even when the two faces of a folded skin overlap.
        require(overlapCarry(.004, false) < -.0015, "did not leave two nearby shells");
        require(std::abs(overlapCarry(.004, true)) < 1e-10, "left two folds of one connected skin");
        require(std::abs(overlapCarry(.004, false, true)) < 1e-10, "missed a third shell on a diagonal");
        require(std::abs(overlapCarry(.009, false)) < 1e-10, "second exit beyond half the query radius");
        require(std::abs(overlapCarry(.006, false)) < 1e-10, "clearance beyond half the query radius");
        const auto shellPull = [](double travel, double radius = .012)
        {
            // Each end of the edge follows a different half of the body.
            // Share the pull but follow a closing gap exactly.
            dbs_session s(1);
            cf::MeshInput body;
            body.solid = true;
            body.halfThickness = 0;
            addBox(body, -.2, -.01, -.2005);
            addBox(body, .01, .2, -.2005);
            s.scene.addMesh(body, false);
            prepare(s, .001);
            s.scene.queryRadius = radius;
            auto pose = s.scene.positions;
            for (auto v = 0u; v < body.positions.size(); ++v)
                pose.x[v] += pose.x[v] < 0 ? -travel : travel;
            s.scene.acceptAnimationPose(pose);
            const auto& carry = s.scene.animationDisplacement;
            return carry.x[s.scene.particle(s.clothMesh, 1)] - carry.x[s.scene.particle(s.clothMesh, 0)];
        };
        const double pull = shellPull(.01);
        require(pull > 0 && pull < .019, "adjacent points took the full motion of opposing shells");
        require(shellPull(.0001) > .99 * .0002, "a slight pull lost too much contact");
        require(std::abs(shellPull(-.005) + .01) < 1e-10, "cloth did not follow the closing gap");
        const double shortEdge = shellPull(.01, .2);
        require(shortEdge > pull && shortEdge < .02, "an edge shorter than the search radius lost contact");
        // Carry alone must be an exact proper rigid motion, including a
        // distant hem connected to contacting cloth and arbitrary travel.
        for (double angle : {0., .8, 3.141592653589793})
        {
            dbs_session s(1);
            prepare(s, .01);
            for (auto original : {2, 3})
            {
                const auto v = s.scene.particle(s.clothMesh, original);
                auto p = s.scene.positions.get(v);
                p.z = 4;
                s.scene.positions.set(v, p);
            }
            for (auto v : s.scene.topology.colors.ids)
                s.scene.velocity.set(v, {2, 3, 4});
            const auto before = s.scene.positions;
            auto turn = [&](cf::Vec3 p) {
                return cf::Vec3{std::cos(angle)*p.x-std::sin(angle)*p.y+12,
                               std::sin(angle)*p.x+std::cos(angle)*p.y-7, p.z+3};
            };
            auto pose = before;
            for (const auto& mesh : s.scene.topology.meshes)
                if (!mesh.active)
                    for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                        pose.set(v, turn(before.get(v)));
            s.scene.acceptAnimationPose(pose);
            for (auto v : s.scene.topology.colors.ids)
            {
                near(s.scene.positions.get(v), turn(before.get(v)));
                near(s.scene.velocity.get(v), {2, 3, 4});
            }
            require(s.scene.animationRefusals == 0, "rigid carry refused");
            std::string reason;
            require(cf::validateRuntimeSurface(s.scene.topology, s.scene.positions, reason), reason);
        }
        {
            dbs_session s(1);
            prepare(s, 5.);
            auto target = s.scene.positions;
            for (auto v : s.scene.topology.colors.ids)
                s.scene.positions.set(v, s.scene.positions.get(v) + cf::Vec3{.1, 0, 0});
            const auto current = s.scene.positions;
            for (const auto& mesh : s.scene.topology.meshes)
                if (!mesh.active)
                    for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                        target.set(v, target.get(v) + cf::Vec3{0, .1, 0});
            s.scene.acceptAnimationPose(target);
            for (auto v : s.scene.topology.colors.ids)
                near(s.scene.positions.get(v), current.get(v));
        }
        {
            dbs_session s(1);
            prepare(s, -.01, -.195);
            const auto stray = s.scene.particle(s.clothMesh, 0);
            for (auto v : s.scene.topology.colors.ids)
                if (v != stray)
                {
                    auto p = s.scene.positions.get(v);
                    p.y = -.6;
                    s.scene.positions.set(v, p);
                }
            const auto before = s.scene.positions;
            s.scene.acceptAnimationPose(before);
            require(s.scene.positions.get(stray).x < before.get(stray).x - 1e-7,
                    "trapped point relief aimed at a covered body face");
        }
        {
            // Leave a 10 mm slot between the boxes. One corner is caught in
            // the first box and its neighbor barely clears the opposite wall.
            dbs_session s(1);
            prepare(s, .005, -.21);
            const auto caught = s.scene.particle(s.clothMesh, 0);
            const auto neighbor = s.scene.particle(s.clothMesh, 1);
            const auto fixed = s.scene.particle(s.clothMesh, 3);
            s.scene.pinFrames[fixed] = cf::PinFrame::WorldLocked;
            const auto anchor = s.scene.positions.get(fixed);
            s.scene.positions.y[caught] = -.199;
            s.scene.positions.y[neighbor] = -.2099;
            s.scene.acceptAnimationPose(s.scene.positions);
            require(s.scene.positions.y[neighbor] + .21 >= .00005 - 1e-12,
                    "relief pushed a clear neighbor into the other wall");
            require(s.scene.positions.y[caught] < -.202,
                    "relief lost the trapped corner's clearance");
            near(s.scene.positions.get(fixed), anchor);
            std::string reason;
            require(cf::validateRuntimeSurface(s.scene.topology, s.scene.positions, reason), reason);
        }
        {
            dbs_session full(1), half(1);
            for (auto* s : {&full, &half})
            {
                prepare(*s, 5.);
                s->scene.gravity = 0;
                s->scene.dynamicSettleDamping = false;
                for (auto v : s->scene.topology.colors.ids)
                    s->scene.velocity.set(v, {1, 0, 0});
            }
            auto step = [](dbs_session& s, double dt) {
                auto pose = s.scene.positions;
                for (const auto& mesh : s.scene.topology.meshes)
                    if (!mesh.active)
                        for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                            pose.set(v, pose.get(v) + cf::Vec3{0, 4.8*dt, 0});
                s.scene.acceptAnimationPose(pose);
                check(dbs_step(&s, dt), s);
            };
            step(full, 1./120);
            step(half, 1./240);
            step(half, 1./240);
            for (auto v : full.scene.topology.colors.ids)
                near(full.scene.velocity.get(v), half.scene.velocity.get(v));
            dbs_session ordinary(1);
            prepare(ordinary, 5.);
            ordinary.scene.animatedBody = false;
            ordinary.scene.gravity = 0;
            ordinary.scene.dynamicSettleDamping = false;
            for (auto v : ordinary.scene.topology.colors.ids)
                ordinary.scene.velocity.set(v, {1, 0, 0});
            // Free cloth keeps the same speed after two half steps as after one 120 Hz step.
            check(dbs_step(&ordinary, 1./240), ordinary);
            for (auto v : ordinary.scene.topology.colors.ids)
                near(ordinary.scene.velocity.get(v), {std::sqrt(ordinary.scene.velocityRetention), 0, 0});
            check(dbs_step(&ordinary, 1./240), ordinary);
            for (auto v : ordinary.scene.topology.colors.ids)
                near(ordinary.scene.velocity.get(v), {ordinary.scene.velocityRetention, 0, 0});
        }
        // A nearby free panel must retain its world inertial target. The
        // moving body recedes, leaving no contact impulse to explain drift.
        for (double distance : {.10, 5.})
        {
            dbs_session moving(1), still(1);
            prepare(moving, distance); prepare(still, distance);
            for (unsigned step = 0; step < 120; ++step)
            {
                auto pose = moving.scene.positions;
                for (const auto& mesh : moving.scene.topology.meshes)
                    if (!mesh.active)
                        for (auto v = mesh.vertexBegin; v < mesh.vertexEnd; ++v)
                            pose.set(v, pose.get(v) + cf::Vec3{0,.04,0});
                moving.scene.acceptAnimationPose(pose);
                check(dbs_step(&moving, 1./120), moving);
                check(dbs_step(&still, 1./120), still);
                for (auto v : moving.scene.topology.colors.ids)
                {
                    near(moving.scene.positions.get(v), still.scene.positions.get(v), 1e-9);
                    near(moving.scene.velocity.get(v), still.scene.velocity.get(v), 1e-9);
                    if (distance == 5.)
                        require(moving.scene.positions.get(v) == still.scene.positions.get(v), "distant motion changed free fall bits");
                }
            }
        }
        std::cout << "moving body: rigid carry and free momentum passed\n";
        return 0;
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
