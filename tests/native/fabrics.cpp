// SPDX-License-Identifier: Apache-2.0
// Exercise the adapter without adding inspection functions to the shipped API.
#include "../../native/capi.cpp"
#include <iostream>
#include <numeric>

static void near(double actual, double expected)
{
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual - expected) > 1e-12)
        throw std::runtime_error("expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

static void check(bool condition, const dbs_session& s)
{
    if (!condition)
        throw std::runtime_error(s.message);
}

static void seamedPanels(dbs_session& s, double gap = 0)
{
    double xyz[] = {0,0,1, .1,0,1, 0,.1,1, .1,.1,1,
                    .1,0,1, .2,0,1, .1,.1,1, .2,.1,1};
    for (unsigned v = 4; v < 8; ++v) xyz[3*v] += gap;
    const double rest[] = {0,0,0, .1,0,0, 0,.1,0, .1,.1,0,
                          1.1,0,0, 1.2,0,0, 1.1,.1,0, 1.2,.1,0};
    const uint8_t locked[] = {0,0,0,0,0,0,0,0};
    const uint32_t triangles[] = {0,1,2, 1,3,2, 4,5,6, 5,7,6}, ids[] = {0,0,1,1};
    const double metric[] = {0,0,.1,0,0,.1, .1,0,.1,.1,0,.1,
                            0,0,.1,0,0,.1, .1,0,.1,.1,0,.1};
    const dbs_fabric fabrics[] = {{3000,3000,25,.000006,.1,.3,.0006},
                                  {80000,120000,450,.0003,.4,.3,.0006}};
    check(dbs_set_cloth(&s,xyz,rest,locked,8,triangles,metric,4,ids,fabrics,2),s);
    const uint32_t a[] = {1,3}, b[] = {4,6};
    check(dbs_add_seam(&s,a,b,2,0),s);
}

static void seamBending()
{
    dbs_session s(1);
    seamedPanels(s);
    const double rigidity = 2*.000006*.0003/(.000006+.0003);
    near(s.cloth.seams[0].bending,rigidity);
    check(dbs_start(&s,0,-INFINITY,.012),s);
    require(dbs_sewn(&s),"coincident seam did not weld");
    near(std::accumulate(s.scene.masses.begin(),s.scene.masses.end(),0.),.005);
    near(s.scene.masses[s.scene.particle(s.clothMesh,1)],(.1+.4)*.005/3+.1*.005/3);
    const double angle = .5;
    for (unsigned v : {5,7})
    {
        auto p = s.cloth.positions[v];
        p.x = .1 + .1 * std::cos(angle);
        p.z = 1 + .1 * std::sin(angle);
        s.scene.positions.set(s.scene.particle(s.clothMesh,v),p);
    }
    near(s.scene.energy(),.5*rigidity*angle*angle);
    auto saved = s.scene.snapshot();
    s.scene.restore(saved);
    near(s.scene.energy(),.5*rigidity*angle*angle);
}

static void grainAtSeam()
{
    // The join runs along warp on the left and weft on the right.
    for (double gap : {.02, 0.})
    {
        dbs_session s(1);
        seamedPanels(s,gap);
        for (unsigned f = 0; f < 4; ++f)
        {
            s.cloth.triangleFabrics[f].bendWarp = .000024;
            if (f >= 2)
                for (auto& p : s.cloth.charts[f].metric)
                    p = {p.y,-p.x,0};
        }
        const double rigidity = cf::joinedRigidity(.000006,.000024);
        check(dbs_start(&s,0,-INFINITY,.012),s);
        if (gap)
        {
            require(!dbs_sewn(&s),"separated seam already joined");
            near(s.scene.seams.bends.at(0).bend.stiffness,rigidity);
        }
        else
        {
            require(dbs_sewn(&s),"coincident seam did not weld");
            for (unsigned v : {5,7})
            {
                auto p = s.cloth.positions[v];
                p.x = .1 + .1 * std::cos(.5);
                p.z = 1 + .1 * std::sin(.5);
                s.scene.positions.set(s.scene.particle(s.clothMesh,v),p);
            }
            near(s.scene.energy(),.5*rigidity*.5*.5);
        }
    }
}

static void shrunkSeamBuckling()
{
    // A 20 mm join shrinks to 15 mm. At .6 radians only the shorter
    // rest shape has passed the buckling threshold.
    for (double r : {.02, .015}) for (double gap : {.02, 0.})
    {
        dbs_session s(1);
        const double points[] = {-r,0,1, 0,0,1, 0,r,1, gap,0,1, gap+r,0,1, gap,r,1};
        const double rest[] = {0,0,0, .02,0,0, .02,.02,0, 1.02,0,0, 1.04,0,0, 1.02,.02,0};
        const double metric[] = {0,0,r,0,r,r, 0,0,r,0,0,r};
        const uint32_t triangles[] = {0,1,2,3,4,5}, ids[] = {0,0}, a[] = {1,2}, b[] = {3,5};
        const uint8_t locked[6] = {};
        const dbs_fabric cloth{3000,3000,25,6e-6,.12,.3,.0004,12e-6,1};
        check(dbs_set_cloth(&s,points,rest,locked,6,triangles,metric,2,ids,&cloth,1),s);
        check(dbs_set_metric_rest(&s),s);
        check(dbs_add_seam(&s,a,b,2,0),s);
        check(dbs_start(&s,0,-INFINITY,.006),s);
        const double expected = cf::BendWeight::fromRest(6e-6,r,1,0).energy(.6);
        if (gap)
        {
            const auto bend = s.scene.seams.bends.at(0).bend;
            near(bend.limit,32*r);
            near(bend.energy(.6),expected);
        }
        else
        {
            require(dbs_sewn(&s),"shrunk seam did not weld");
            const auto before = s.scene.energy();
            s.scene.positions.set(s.scene.particle(s.clothMesh,4),{r*std::cos(.6),0,1+r*std::sin(.6)});
            near(s.scene.energy()-before,expected);
        }
    }
}

static void buckling()
{
    const auto bend = cf::BendWeight::fromRest(.0001,.01,1,0);
    const auto pressed = cf::BendWeight::fromRest(.0001,.01,1,.001);
    near(bend.effective(.1),.0001);
    require(bend.effective(1) < .00005,"tight bends did not soften");
    near(pressed.effective(1)-bend.effective(1),.001);
    near(cf::BendWeight::fromRest(.0001,.02,1,0).effective(1),bend.effective(.5));
    double previous = 0;
    for (double a : {.1, bend.limit, bend.limit+.001, .5, 1., 2.})
    {
        const double moment = bend.effective(a)*a;
        require(moment > previous,"folding moment must keep increasing");
        previous = moment;
        near(bend.energy(a),bend.energy(-a));
        const double h = 1e-6;
        if (a != bend.limit)
            near((bend.energy(a+h)-bend.energy(a-h))/(2*h),moment);
    }
}

static void foldedSeam(bool blocked, bool floor = false)
{
    // Two panels and the tip of a nearby fold. The closest corners are
    // about 2 microns apart. The seam midpoint approaches by .59 mm.
    dbs_session s(1);
    auto& cloth = s.cloth;
    cloth.positions = {{0,0,.000002}, {.02,0,.003}, {0,.02,.000002}, {.02,.02,.003},
                       {.02,0,.001824}, {.04,0,.001824}, {.02,.02,.001824}, {.04,.02,.001824},
                       {-.01,-.01,0}, {-.000001,.01,0}, {-.01,.03,0}, {-.000001,.03,0}};
    cloth.rest = cloth.positions;
    for (unsigned v = 0; v < 12; ++v)
    {
        cloth.rest[v].z = 0;
        cloth.rest[v].x += v / 4;
    }
    cloth.triangles = {{0,1,2}, {1,3,2}, {4,5,6}, {5,7,6}, {8,9,10}, {9,11,10}};
    s.locked.resize(12);
    if (blocked)
    {
        // Put a fixed flap between the two sides instead of beside them.
        for (unsigned v = 8; v < 12; ++v)
            cloth.positions[v] = {.015+.01*(v%2),v<10?-.01:.03,.0024};
        std::fill(s.locked.begin()+4,s.locked.end(),1);
    }
    if (floor)
    {
        for (auto& p : cloth.positions) p.z += .0001;
        cloth.calibratedFabric = true;
        cloth.fabric = {3000,3000,25,.2,.000006,.15,.3};
        cloth.halfThickness = .0003;
        cloth.charts.resize(cloth.triangles.size());
        for (unsigned f = 0; f < cloth.triangles.size(); ++f)
            for (unsigned k = 0; k < 3; ++k)
                cloth.charts[f].metric[k] = cloth.rest[cloth.triangles[f][k]];
    }
    // Start apart to avoid the automatic weld on import.
    for (unsigned v = 0; v < 4; ++v)
        cloth.positions[v].z += .012;
    const uint32_t a[] = {1,3}, b[] = {4,6};
    check(dbs_add_seam(&s,a,b,2,0),s);
    check(dbs_start(&s,floor ? -9.81 : 0,floor ? 0 : -INFINITY,.012),s);
    require(!dbs_sewn(&s),"Folded seam must start open");
    // Isolate the final weld from the preceding spring solve.
    for (unsigned v = 0; v < 4; ++v)
        s.scene.positions.set(v,cloth.positions[v] - cf::Vec3{0,0,.012});
    s.scene.seams.progress = 1;
    s.scene.constructionSeconds = s.scene.seams.duration + .1;
    if (floor)
    {
        // A retry can move a corner on the third panel through the floor.
        // Check the weld itself and the subsequent fall under gravity.
        for (unsigned step = 0; step < 120; ++step)
        {
            check(dbs_step(&s,1./120),s);
            for (double z : s.scene.positions.z)
                require(z >= 0,"A folded seam pushed cloth through the floor");
        }
    }
    else
        check(dbs_step(&s,1e-7),s);
    if (blocked)
    {
        require(!dbs_sewn(&s),"Weld ignored the locked fold and seam");
        for (unsigned v = 4; v < 12; ++v)
            require(s.scene.positions.get(v)==cloth.positions[v],"Weld moved frozen cloth");
        return;
    }
    require(dbs_sewn(&s),s.scene.diagnostic.message);
    std::string reason;
    require(cf::validateRuntimeSurface(s.scene.topology,s.scene.positions,reason),reason);
    for (unsigned k = 0; k < 2; ++k)
        require(s.scene.particle(s.clothMesh,a[k]) == s.scene.particle(s.clothMesh,b[k]),
                "Folded seam still has separate particles");
}

static void startUnderFold(dbs_session& s, bool clear, unsigned seed = 0, bool tab = false)
{
    // The straight stitch from the first panel to the second passes through
    // the free end of a folded third panel. It needs room to turn back.
    auto& cloth = s.cloth;
    cloth.positions = {{-.04,0,.02}, {-.02,0,.02}, {-.04,.02,.02}, {-.02,.02,.02},
                       {0,0,0}, {.02,0,0}, {0,.02,0}, {.02,.02,0},
                       {.02,0,.0006}, {-.014,0,.006}, {.02,.02,.0006}, {-.014,.02,.006}};
    if (clear)
        for (unsigned v : {9,11})
            cloth.positions[v] = {.008, cloth.positions[v].y, .032};
    cloth.rest = cloth.positions;
    for (unsigned v = 8; v < 12; ++v)
        cloth.rest[v] = {1 + .034 * (v%2), cloth.positions[v].y, 0};
    cloth.triangles = {{0,1,2}, {1,3,2}, {4,5,6}, {5,7,6}, {8,9,10}, {9,11,10}};
    if (tab)
    {
        // Continue the one-row flap past the end of the sewn hinge.
        for (unsigned v : {10,11})
        {
            auto p = cloth.positions[v], r = cloth.rest[v];
            p.y = r.y = .04;
            cloth.positions.push_back(p);
            cloth.rest.push_back(r);
        }
        cloth.triangles.push_back({10,11,12});
        cloth.triangles.push_back({11,13,12});
    }
    s.locked.resize(cloth.positions.size());
    // Leave the two ends on the same cross sections of the flap.
    if (seed)
        for (unsigned v = 0; v < cloth.positions.size(); ++v)
            for (unsigned axis : {0,2})
                cloth.positions[v][axis] += 3e-8 * std::sin(seed * (1 + 3*v + axis));
    const uint32_t a[] = {1,3}, b[] = {4,6}, c[] = {5,7}, d[] = {8,10};
    check(dbs_add_seam(&s,a,b,2,0),s);
    check(dbs_add_seam(&s,c,d,2,2.9),s);
    check(dbs_start(&s,0,-INFINITY,.012),s);
    require(!dbs_sewn(&s),"Fold must start open");
    require(s.scene.seams.folds.empty()==clear,"Only a fold covering a stitch needs a guide");
}

static void partialHinge()
{
    dbs_session s(1);
    startUnderFold(s,false,0,true);
    const auto& folds = s.scene.seams.folds;
    require(folds[13].anchor != cf::invalidId,"Missing guide on the free corner");
    for (const auto& fold : folds)
        require(!fold.retract,"A free corner past the seam counted as a second row");
}

static void splitAndJunction()
{
    dbs_session s(1);
    startUnderFold(s,false);
    // Continue the seam in reverse order. Points 1 and 4 still meet
    // each other. Point 5 now meets both 0 and the flap at 8.
    s.scene.seams.chains.push_back({"return",{5,4},{0,1}});
    s.scene.cook();
    require(s.scene.seams.guidedJunctions==std::vector<uint32_t>{5},
            "Only a change of stitch partner should make a junction");
}

enum class Run { Straight, Curved, Tapered, MeetsCurve, MeetsAngle };

static void straightSeam(Run run)
{
    // Straight strips with a 20 mm opening, widening to 40 mm in the tapered case.
    dbs_session s(1);
    auto& cloth = s.cloth;
    double spacing = run == Run::Tapered ? .06 : .02;
    for (double x : {0., .02, .04, .06})
        for (double y : {0., spacing, 2*spacing})
            cloth.positions.push_back({x,y,0});
    cloth.rest = cloth.positions;
    if (run == Run::Curved) cloth.positions[4].z = .005;
    if (run == Run::Tapered)
        for (unsigned i = 6; i < 12; ++i) cloth.positions[i].x += .01 * (i % 3);
    cloth.triangles = {{0,3,1},{1,3,4},{1,4,2},{2,4,5},
                       {6,9,7},{7,9,10},{7,10,8},{8,10,11}};
    s.locked.resize(12);
    const uint32_t a[] = {3,4,5}, b[] = {6,7,8};
    check(dbs_add_seam(&s,a,b,3,0),s);
    if (run == Run::MeetsCurve)
    {
        const uint32_t left[] = {3,0,1}, right[] = {6,9,10};
        check(dbs_add_seam(&s,left,right,3,0),s);
    }
    if (run == Run::MeetsAngle)
    {
        const uint32_t left[] = {3,0}, right[] = {6,9};
        check(dbs_add_seam(&s,left,right,2,.5),s);
    }
    check(dbs_start(&s,0,-INFINITY,.012),s);
    auto& seams = s.scene.seams;
    auto pins = s.scene.pinStrength;
    auto guess = s.scene.positions;
    seams.progress = .05;
    seams.balanceGuess(pins,guess);
    if (run != Run::Straight)
    {
        for (auto v : a) near(guess.x[v],.02);
        for (auto v : b) near(guess.x[v],s.scene.positions.x[v]);
        return;
    }
    for (unsigned i = 0; i < 3; ++i)
    {
        near(guess.x[a[i]] + guess.x[b[i]],.06);
        near(guess.x[b[i]] - guess.x[a[i]],.01901);
    }
    pins[4] = 1;
    guess = s.scene.positions;
    seams.progress = .5;
    seams.balanceGuess(pins,guess);
    near(guess.x[4],.02);
    near(guess.x[7],.04);
    near(guess.x[5],.021);

    // A held band spanning the seam at either end guides the whole run.
    for (auto end : {0,2})
    {
        pins = s.scene.pinStrength;
        pins[a[end]] = pins[b[end]] = .01;
        guess = s.scene.positions;
        seams.balanceGuess(pins,guess);
        for (auto v : a) near(guess.x[v],.02);
        for (auto v : b) near(guess.x[v],.04);
    }
}

static void splitSeam()
{
    dbs_session s(1);
    auto& cloth = s.cloth;
    for (double x : {0.,.9})
        for (unsigned j = 0; j < 5; ++j)
        {
            auto v = cf::checkedIndex(cloth.positions.size());
            cloth.positions.push_back({x,.1*j,0});
            cloth.positions.push_back({x+.1,.1*j,0});
            if (j)
            {
                cloth.triangles.push_back({v-2,v-1,v});
                cloth.triangles.push_back({v,v-1,v+1});
            }
        }
    cloth.rest = cloth.positions;
    s.locked.resize(cloth.positions.size());
    const uint32_t a[] = {1,3,5,7,9}, b[] = {10,12,14,16,18};
    check(dbs_add_seam(&s,a,b,3,0),s);
    check(dbs_add_seam(&s,b+2,a+2,3,0),s);
    check(dbs_start(&s,0,-INFINITY,.03),s);
    auto guess = s.scene.positions;
    s.scene.seams.progress = .5;
    s.scene.seams.balanceGuess(s.scene.pinStrength,guess);
    // The repeated middle pair gets the same 1 mm as every other pair.
    for (auto v : a) near(guess.x[v],.101);
    for (auto v : b) near(guess.x[v],.899);
}

static void looseLining()
{
    cf::SeamModel seams;
    seams.liningGuides.push_back({0,1,0,{0,0,0},{0,1,0},.06});
    std::vector<double> pins(2);
    auto advance = [&](double progress, double y) {
        cf::Soa3 guess;
        guess.push({.01,y,0});
        guess.push({-.1,0,0});
        seams.progress = progress;
        seams.balanceGuess(pins,guess);
        near(guess.x[0],.01); // The lining can slide along the band.
        near(guess.y[1],0);
        return guess.y[0];
    };
    near(advance(.5,.0296),.0298); // Half the lag behind the moving side.
    near(advance(.5,.031),.031);   // Never pull a leading corner back.
    near(advance(.5,0),.0005);     // A blocked corner catches up gradually.
    near(advance(1,0),0);
    for (auto v : {0,1})
    {
        pins[v] = 1;
        near(advance(.5,0),0);
        pins[v] = 0;
    }
}

static void doubledCorner()
{
    // Both ends of the first edge also belong to other stitches.
    // The second edge has free ends. Both start straight.
    cf::SeamModel seams;
    seams.chains.push_back({"edge",{0,1,2},{3,4,5}});
    seams.guidedChains = {1};
    seams.guidedJunctions = {0,2};
    seams.folds.resize(6);
    seams.participation = cf::makeCsr(6,{{0,0},{0,3},{1,1},{2,2},{2,4},{3,0},{4,1},{5,2}});
    cf::Soa3 seed, x;
    for (double z : {0.,.01})
    {
        for (double y : {0.,.018,.036}) seed.push({0,y,z});
        x.push({0,0,z});
        x.push({.006,-.002,z});
        x.push({0,.003,z});
    }
    std::vector<double> pins(6);
    pins[2] = 1;
    auto guess = x;
    seams.guideGuess(seed,x,pins,guess);
    require(guess.y[0] < x.y[0] && guess.y[1] > x.y[1],"Corner stayed folded over its next stitch");
    for (unsigned v : {2,3,5})
        require(guess.get(v)==x.get(v),"Straightening a corner pulled a pinned or free end");

    pins[2] = 0;
    guess = x;
    seams.guideGuess(seed,x,pins,guess);
    require(guess.y[0] < x.y[0] && guess.y[2] < x.y[2],"Both corners should help straighten the edge");
    near(guess.y[0]+guess.y[1]+guess.y[2],x.y[0]+x.y[1]+x.y[2]);
    near(guess.x[0]+guess.x[1]+guess.x[2],x.x[0]+x.x[1]+x.x[2]);
}

static void closeUnderFold()
{
    // Catch up after a flap has held the panels apart until the last
    // 16 steps of sewing. The two ends hit their movement bounds together.
    for (unsigned seed = 0; seed < 6; ++seed)
    {
        dbs_session s(1);
        startUnderFold(s,false,seed);
        s.scene.seams.progress = 1 - 16./180;
        s.scene.constructionSeconds = s.scene.seams.progress * s.scene.seams.duration;
        for (unsigned i = 0; i < 40 && !dbs_sewn(&s); ++i) check(dbs_step(&s,1./120),s);
        require(dbs_sewn(&s),s.scene.diagnostic.message);
        std::string reason;
        require(cf::validateRuntimeSurface(s.scene.topology,s.scene.positions,reason),reason);
    }
}

static void sewUnderFold(bool clear)
{
    dbs_session s(1);
    startUnderFold(s,clear);
    const auto start = s.scene.snapshot();
    bool guided = false;
    for (unsigned i = 0; i < 210 && !dbs_sewn(&s); ++i)
    {
        const auto builds = cf::speedTotals.calls[size_t(cf::SpeedKernel::BvhBuild)].load();
        const auto checks = cf::speedTotals.calls[size_t(cf::SpeedKernel::Surface)].load();
        check(dbs_step(&s,1./120),s);
        if (i == 5 && !clear && cf::speedProfileEnabled())
        {
            require(cf::speedTotals.calls[size_t(cf::SpeedKernel::Surface)].load() > checks,
                    "Guided sewing skipped its crossing check");
            require(cf::speedTotals.calls[size_t(cf::SpeedKernel::BvhBuild)].load() == builds,
                    "Guided sewing rebuilt the surface tree");
        }
        guided |= !s.scene.seams.folds.empty();
    }
    require(guided,"The flap covered a stitch after startup without getting a guide");
    require(dbs_sewn(&s),s.scene.diagnostic.message);
    require(s.scene.seams.folds.empty(),"Fold guide survived welding");
    std::string reason;
    require(cf::validateRuntimeSurface(s.scene.topology,s.scene.positions,reason),reason);
    if (clear)
    {
        s.scene.restore(start);
        require(s.scene.seams.folds.empty(),"Restoring a clear fold retained a later guide");
        for (unsigned i = 0; i < 60; ++i) check(dbs_step(&s,1./120),s);
        require(!s.scene.seams.folds.empty(),"Restored scene stopped checking for obstructions");
    }
}

static void seamMomentum()
{
    dbs_session s(1);
    seamedPanels(s,.025);
    check(dbs_start(&s,0,-INFINITY,.012),s);
    require(!dbs_sewn(&s),"seam must start open");
    bool welded = false;
    double momentum = 0;
    s.scene.constructionWeldAllowed = [&] {
        momentum = 0;
        // Isolate the join from the preceding sewing forces.
        for (unsigned v = 0; v < 8; ++v)
        {
            const auto particle = s.scene.particle(s.clothMesh,v);
            s.scene.velocity.set(particle,{v<4?1.:0.,0,0});
            momentum += s.scene.masses[particle]*s.scene.velocity.get(particle).x;
        }
        return true;
    };
    s.scene.constructionWeldObserver = [&] {
        welded = true;
        double after = 0;
        for (unsigned v = 0; v < s.scene.masses.size(); ++v)
            after += s.scene.masses[v]*s.scene.velocity.get(v).x;
        near(after,momentum);
        near(s.scene.velocity.get(s.scene.particle(s.clothMesh,1)).x,1./3);
        near(s.scene.velocity.get(s.scene.particle(s.clothMesh,3)).x,1./9);
    };
    for (unsigned step = 0; step < 600 && !welded; ++step)
        check(dbs_step(&s,1./120),s);
    require(welded,"open seam did not weld");
}

// Small-deflection cantilever under its own weight. Two fixed rows clamp
// the first hinge. The other rows form a strip of equilateral triangles.
static double cantilever(double density, unsigned cells, unsigned degrees,
                         unsigned sweeps = 0, unsigned hz = 120, bool hang = false)
{
    const double length = .04, h = length / cells, gravity = .5;
    const double load = density * gravity;
    const double bend = load * length * length * length / .25; // same small slope for both weights
    const double angle = degrees * std::acos(-1.) / 180;
    const unsigned width = cells / 2, row = width + 1;
    std::vector<double> xyz, metric;
    std::vector<uint8_t> locked;
    std::vector<uint32_t> triangles;
    for (unsigned i = 0; i <= cells + 1; ++i)
        for (unsigned j = 0; j <= width; ++j)
        {
            const bool offset = i % 2 == 0;
            xyz.insert(xyz.end(), {(i - 1.) * h, (2 * j + offset) * h / std::sqrt(3.), 0});
            locked.push_back(i <= 1);
            if (i > cells || j == width) continue;
            const auto a = i * row + j, b = a + row;
            if (offset) triangles.insert(triangles.end(), {a,b,b+1, a,b+1,a+1});
            else triangles.insert(triangles.end(), {a,b,a+1, b,b+1,a+1});
        }
    for (auto v : triangles)
    {
        const double x = xyz[3*v], y = xyz[3*v+1];
        metric.insert(metric.end(), {x*std::cos(angle)-y*std::sin(angle), x*std::sin(angle)+y*std::cos(angle)});
    }
    const dbs_fabric fabric{3000,4500,30,bend,density,.4,.0003};
    std::vector<uint32_t> ids(triangles.size()/3, 0);
    dbs_session s(1);
    check(dbs_set_cloth(&s, xyz.data(), xyz.data(), locked.data(), cf::checkedIndex(locked.size()), triangles.data(),
                        metric.data(), cf::checkedIndex(ids.size()), ids.data(), &fabric, 1), s);
    check(dbs_start(&s, -gravity, -INFINITY, .55*h), s);
    if (sweeps)
    {
        // Compare fixed amounts of work without the early exit for tiny moves.
        s.scene.adaptiveRecovery = false;
        for (unsigned step = 0; step < 2*hz; ++step)
            check(s.scene.step(1./hz, sweeps), s);
    }
    else
        check(dbs_settle_swatch(&s), s);
    if (hang)
    {
        check(dbs_hang(&s, 4), s);
        check(dbs_end_hang(&s, true), s);
    }
    double sag = 0;
    for (unsigned j = 0; j <= width; ++j)
        sag -= s.scene.positions.get((cells+1)*row+j).z * (j == 0 || j == width ? .5 : 1.);
    // q L^4 / (8 D), with the root hinge carrying a full cell of bend.
    // Sum the tip contributions q h^4 i^3 / (2 D) for i = 1..cells.
    const double expected = load * length * length * (length+h) * (length+h) / (8*bend);
    return sag / width / expected;
}

int main(int argc, char** argv)
{
    try
    {
        if (argc == 2 && std::string(argv[1]) == "--cantilever")
        {
            std::cout << "kg/m2,spacing_mm,grain_deg,sweeps,hz,sag_ratio,settled_ratio\n";
            for (double density : {.085, .7})
                for (unsigned n : {4, 8, 10})
                    for (unsigned grain : {0, 45, 90})
                    {
                        const double settled = cantilever(density, n, grain);
                        for (unsigned sweeps : {1, 4, 16})
                            for (unsigned hz : {60, 120, 240})
                                std::cout << density << ',' << 40/n << ',' << grain << ',' << sweeps << ',' << hz
                                          << ',' << cantilever(density, n, grain, sweeps, hz) << ',' << settled << '\n';
                    }
            return 0;
        }
        for (double density : {.085, .7})
            for (unsigned grain : {0, 45, 90})
                require(std::abs(cantilever(density, 8, grain) - 1) < .12, "Unexpected cantilever sag");

        // A strip can already look still at very different tip heights.
        // The garment pass should recover the same bend at either step size.
        for (unsigned hz : {60, 120})
            require(std::abs(cantilever(.085, 8, 0, 4, hz, true) - 1) < .12,
                    "Settled strip does not bend under its own weight");

        dbs_session s(1);
        const double xyz[] = {0,0,1, .1,0,1, 0,.1,1, .1,.1,1};
        const double rest[] = {0,0,0, .1,0,0, 0,.1,0, .1,.1,0};
        const uint8_t locked[] = {0,0,0,0};
        const uint32_t triangles[] = {0,1,2, 1,3,2}, ids[] = {0,1};
        const double metric[] = {0,0,.1,0,0,.1, .1,0,.1,.1,0,.1};
        const dbs_fabric fabrics[] = {{3000,3000,25,.000006,.1,.2,.0004},
                                      {80000,120000,450,.0003,.4,.5,.0012}};
        check(dbs_set_cloth(&s,xyz,rest,locked,4,triangles,metric,2,ids,fabrics,2),s);
        near(s.cloth.friction,.5);
        near(s.cloth.halfThickness,.0006);
        check(dbs_start(&s,0,-INFINITY,.012),s);
        // Each triangle covers .005 m2. Shared points carry both materials.
        near(s.scene.masses[0],.1*.005/3);
        near(s.scene.masses[3],.4*.005/3);
        near(s.scene.masses[1],(.1+.4)*.005/3);
        near(std::accumulate(s.scene.masses.begin(),s.scene.masses.end(),0.),.0025);
        // Axial loads and a shear load use each triangle's cooked grain chart.
        for (unsigned loading = 0; loading < 3; ++loading)
        {
            auto points = readPoints(xyz,4);
            for (auto& p : points)
            {
                if (loading == 0) p.x *= 1.03;
                if (loading == 1) p.y *= 1.02;
                if (loading == 2) p.x += .05 * p.y;
            }
            double expected = 0;
            for (unsigned f = 0; f < 2; ++f)
            {
                const auto tri = s.cloth.triangles[f];
                const auto& p = fabrics[f];
                const cf::FabricParameters material{p.weft,p.warp,p.shear,.2,p.bendWeft,p.density,p.friction};
                expected += cf::membraneEnergy(cf::restTriangle(s.cloth.charts[f],material),
                                               {points[tri[0]],points[tri[1]],points[tri[2]]});
            }
            for (unsigned v = 0; v < 4; ++v) s.scene.positions.set(v,points[v]);
            near(s.scene.energy(),expected);
        }
        // Contact force integrates area, independent of the incident densities.
        for (unsigned v = 0; v < 4; ++v) s.scene.positions.set(v,readPoints(xyz,4)[v]);
        s.scene.floorZ = .999;
        bool observed[4]{};
        s.scene.blockObserver = [&](const cf::BlockTrace& trace) {
            const auto v = trace.vertex;
            const double gap = .0011, distance = trace.before.z - s.scene.floorZ;
            if (distance < gap)
            {
                const double area = (v==0||v==3?1:2)*.005/3;
                const double tau = gap/2;
                const double load = s.scene.contactStiffness*area*(distance>=tau?gap-distance:tau*tau/distance);
                near(trace.forces[4].z,load);
                observed[v] = true;
            }
        };
        check(dbs_step(&s,1./120),s);
        for (bool seen : observed) require(seen,"floor contact was not exercised");
        near(cf::joinedRigidity(.000006,.0003),2*.000006*.0003/(.000006+.0003));
        near(cf::joinedRigidity(0,.0003),0);
        seamBending();
        shrunkSeamBuckling();
        grainAtSeam();
        buckling();
        foldedSeam(false);
        foldedSeam(true);
        foldedSeam(false,true);
        partialHinge();
        splitAndJunction();
        straightSeam(Run::Straight);
        straightSeam(Run::Curved);
        straightSeam(Run::Tapered);
        straightSeam(Run::MeetsCurve);
        straightSeam(Run::MeetsAngle);
        splitSeam();
        looseLining();
        doubledCorner();
        closeUnderFold();
        sewUnderFold(true);
        sewUnderFold(false);
        seamMomentum();

        // The native boundary also refuses a missing fabric and bad thickness.
        dbs_session bad(1);
        const uint32_t missing[] = {0,2};
        require(!dbs_set_cloth(&bad,xyz,rest,locked,4,triangles,metric,2,missing,fabrics,2),"missing fabric accepted");
        auto invalid = fabrics[0];
        invalid.thickness = -1;
        const uint32_t uniform[] = {0,0};
        require(!dbs_set_cloth(&bad,xyz,rest,locked,4,triangles,metric,2,uniform,&invalid,1),"negative thickness accepted");
        invalid = fabrics[0];
        invalid.bendWarp = -1;
        require(!dbs_set_cloth(&bad,xyz,rest,locked,4,triangles,metric,2,uniform,&invalid,1),"negative bend accepted");
        invalid = fabrics[0];
        invalid.buckling = 1.01;
        require(!dbs_set_cloth(&bad,xyz,rest,locked,4,triangles,metric,2,uniform,&invalid,1),"invalid buckling accepted");
        std::cout << "Fabric masses and collision values passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
