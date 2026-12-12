// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>
#include <numeric>

static void check(bool value, const dbs_session& s) { require(value, s.message); }
static void near(double a, double b, double tolerance = 1e-12)
{
    require(std::isfinite(a) && std::abs(a-b) < tolerance,
            "Expected " + std::to_string(b) + ", got " + std::to_string(a));
}

static void panel(dbs_session& s)
{
    const double xyz[] = {0,0,1,.1,0,1,0,.1,1,.1,.1,1};
    const double rest[] = {0,0,0,.1,0,0,0,.1,0,.1,.1,0};
    const uint8_t locked[4]{};
    const uint32_t tri[] = {0,1,2,1,3,2}, ids[2]{};
    const double metric[] = {0,0,.1,0,0,.1,.1,0,.1,.1,0,.1};
    const dbs_fabric fabric{1500,1500,6,.000001,.04,.25,.0003};
    check(dbs_set_cloth(&s,xyz,rest,locked,4,tri,metric,2,ids,&fabric,1),s);
}

static void masses()
{
    dbs_session base(1), loaded(1);
    panel(base); panel(loaded);
    const double added[] = {.001,.002,.003,.004};
    check(dbs_add_point_masses(&loaded,added,4),loaded);
    check(dbs_add_point_masses(&loaded,added,4),loaded);
    check(dbs_start(&base,-9.81,-INFINITY,.012),base);
    check(dbs_start(&loaded,-9.81,-INFINITY,.012),loaded);
    auto& scene = loaded.scene;
    double force = 0;
    for (unsigned v = 0; v < 4; ++v)
    {
        near(scene.masses[v]-base.scene.masses[v],2*added[v]);
        force += (scene.masses[v]-base.scene.masses[v])*scene.gravity;
    }
    near(force,-9.81*.02);
    // With gravity disabled, stretched and bent shapes have identical energy.
    base.scene.gravity = scene.gravity = 0;
    const auto original = scene.positions;
    for (unsigned v = 0; v < 4; ++v)
    {
        auto p = original.get(v);
        p.x *= 1.03; p.y *= 1.02;
        if (v==3) p.z += .02;
        scene.positions.set(v,p); base.scene.positions.set(v,p);
    }
    near(scene.energy(),base.scene.energy());
    scene.positions = base.scene.positions = original;
    base.scene.gravity = scene.gravity = -9.81;
    auto saved = scene.snapshot();
    scene.restore(saved);
    near(std::accumulate(scene.masses.begin(),scene.masses.end(),0.),.0204);
    check(dbs_set_rest_scale(&loaded,.9,.02),loaded);
    near(std::accumulate(scene.masses.begin(),scene.masses.end(),0.),.02+.0004*.81);
    // A rigid fall has no material force: added mass changes momentum, not g.
    dbs_session falling(1);
    panel(falling);
    check(dbs_add_point_masses(&falling,added,4),falling);
    check(dbs_start(&falling,-9.81,-INFINITY,.012),falling);
    falling.scene.dynamicSettleDamping = false;
    falling.scene.velocityRetention = 1;
    check(dbs_step(&falling,1./120),falling);
    double momentum = 0;
    for (unsigned v = 0; v < 4; ++v)
        momentum += falling.scene.masses[v]*falling.scene.velocity.get(v).z;
    near(momentum,-.0104*9.81/120,1e-9);
}

static void emptyAndInvalid()
{
    dbs_session a(1), b(1);
    panel(a); panel(b);
    const double zero[4]{}, bad[] = {0,.01,-1,0}, nan[] = {0,NAN,0,0};
    check(dbs_add_point_masses(&b,zero,4),b);
    require(!dbs_add_point_masses(&b,bad,4),"Negative weight accepted");
    require(!dbs_add_point_masses(&b,nan,4),"Nonfinite weight accepted");
    require(!dbs_add_point_masses(&b,zero,3),"Wrong mass count accepted");
    require(b.cloth.pointMasses.empty(),"Zero or failed input changed the unweighted path");
    check(dbs_start(&a,-9.81,0,.012),a);
    check(dbs_start(&b,-9.81,0,.012),b);
    require(!dbs_add_point_masses(&b,zero,4),"Weight changed during simulation");
    for (unsigned step = 0; step < 240; ++step)
    {
        check(dbs_step(&a,1./120),a); check(dbs_step(&b,1./120),b);
        require(a.scene.positions.x==b.scene.positions.x && a.scene.positions.y==b.scene.positions.y &&
                a.scene.positions.z==b.scene.positions.z,"Zero weights changed the bits");
    }
}

static void sewing(bool open)
{
    dbs_session s(1);
    double xyz[] = {0,0,1,.1,0,1,0,.1,1,.1,.1,1,
                    .1,0,1,.2,0,1,.1,.1,1,.2,.1,1};
    if (open) for (unsigned v = 4; v < 8; ++v) xyz[3*v] += .025;
    const double rest[] = {0,0,0,.1,0,0,0,.1,0,.1,.1,0,
                          1.1,0,0,1.2,0,0,1.1,.1,0,1.2,.1,0};
    const uint8_t locked[8]{};
    const uint32_t tri[] = {0,1,2,1,3,2,4,5,6,5,7,6}, ids[4]{};
    const double metric[] = {0,0,.1,0,0,.1,.1,0,.1,.1,0,.1,
                            0,0,.1,0,0,.1,.1,0,.1,.1,0,.1};
    const dbs_fabric fabric{3000,3000,25,.000006,.1,.3,.0006};
    check(dbs_set_cloth(&s,xyz,rest,locked,8,tri,metric,4,ids,&fabric,1),s);
    const uint32_t a[] = {1,3}, b[] = {4,6};
    const double added[] = {0,.001,0,.002,.003,0,.004,0};
    check(dbs_add_point_masses(&s,added,8),s);
    check(dbs_add_seam(&s,a,b,2,0),s);
    check(dbs_start(&s,0,-INFINITY,.012),s);
    bool welded = !open;
    double momentum = 0;
    s.scene.constructionWeldAllowed = [&] {
        momentum = 0;
        for (unsigned v = 0; v < s.scene.positions.size(); ++v)
        {
            s.scene.velocity.set(v,{v<4?1.:0.,0,0});
            momentum += s.scene.masses[v]*s.scene.velocity.get(v).x;
        }
        return true;
    };
    s.scene.constructionWeldObserver = [&] {
        welded = true;
        double after = 0;
        for (unsigned v = 0; v < s.scene.positions.size(); ++v)
            after += s.scene.masses[v]*s.scene.velocity.get(v).x;
        near(after,momentum);
    };
    for (unsigned step = 0; step < 600 && !welded; ++step) check(dbs_step(&s,1./120),s);
    require(welded,"Weighted seam did not weld");
    near(std::accumulate(s.scene.masses.begin(),s.scene.masses.end(),0.),.012);
    const auto v = s.scene.particle(s.clothMesh,1);
    require(v==s.scene.particle(s.clothMesh,4),"Sewn points differ");
    near(s.scene.masses[v],.004+.0005);
}

static double strip(double spacing, double weight)
{
    dbs_session s(1);
    const unsigned rows = unsigned(std::round(.24/spacing)), columns = unsigned(std::round(.08/spacing));
    std::vector<double> xyz, rest, metric;
    std::vector<uint32_t> triangles, ids;
    std::vector<uint8_t> locked;
    for (unsigned row = 0; row <= rows; ++row)
        for (unsigned side = 0; side <= columns; ++side)
        {
            xyz.insert(xyz.end(),{side*spacing,0,1-row*spacing});
            rest.insert(rest.end(),{side*spacing,row*spacing,0});
            locked.push_back(row==0);
        }
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned col = 0; col < columns; ++col)
        {
            const auto a = row*(columns+1)+col, b = a+columns+1;
            triangles.insert(triangles.end(),{a,a+1,b,a+1,b+1,b});
            ids.insert(ids.end(),{0,0});
        }
    for (auto v : triangles) metric.insert(metric.end(),{rest[3*v],rest[3*v+1]});
    const dbs_fabric fabric{150,150,60,0,.04,0,.0003};
    check(dbs_set_cloth(&s,xyz.data(),rest.data(),locked.data(),unsigned(locked.size()),
                       triangles.data(),metric.data(),unsigned(ids.size()),ids.data(),&fabric,1),s);
    std::vector<double> added(locked.size());
    for (unsigned col = 0; col <= columns; ++col)
        added[rows*(columns+1)+col] = weight*(col==0||col==columns?.5:1)/columns;
    check(dbs_add_point_masses(&s,added.data(),unsigned(added.size())),s);
    check(dbs_start(&s,-9.81,-INFINITY,.004),s);
    for (unsigned step = 0; step < 2400; ++step) check(dbs_step(&s,1./120),s);
    double length = 0;
    for (unsigned col = 0; col <= columns; ++col)
        length += (1-s.scene.positions.get(s.scene.particle(s.clothMesh,rows*(columns+1)+col)).z)/(columns+1);
    const double expected = (weight*9.81*.24/.08 + .04*9.81*.24*.24/2)/150;
    const double extension = length-.24;
    std::cout << spacing*1000 << " mm, " << weight*1000 << " g: " << extension*1000
              << " mm extension; analytic " << expected*1000 << " mm\n";
    require(std::abs(extension-expected)<expected*.10,"Hanging strip missed analytic force/extension by 10%");
    return extension;
}

int main()
{
    try
    {
        masses(); emptyAndInvalid(); sewing(false); sewing(true);
        double referenceA = 0, referenceB = 0;
        for (double spacing : {.01,.02,.04})
        {
            const auto a = strip(spacing,.005), b = strip(spacing,.01);
            require(b/a>1.8 && b/a<2.1,"Deflection did not scale with hardware weight");
            if (referenceA != 0)
            {
                near(a,referenceA,referenceA*.03);
                near(b,referenceB,referenceB*.03);
            }
            else { referenceA = a; referenceB = b; }
        }
        std::cout << "Hardware mass, force, inertia, Fit, sewing and zero-weight checks passed\n";
        return 0;
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
