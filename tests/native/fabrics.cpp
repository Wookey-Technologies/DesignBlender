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

int main()
{
    try
    {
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
                const cf::FabricParameters material{p.weft,p.warp,p.shear,.2,p.bending,p.density,p.friction};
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
        seamMomentum();

        // The native boundary also refuses a missing fabric and bad thickness.
        dbs_session bad(1);
        const uint32_t missing[] = {0,2};
        require(!dbs_set_cloth(&bad,xyz,rest,locked,4,triangles,metric,2,missing,fabrics,2),"missing fabric accepted");
        auto invalid = fabrics[0];
        invalid.thickness = -1;
        const uint32_t uniform[] = {0,0};
        require(!dbs_set_cloth(&bad,xyz,rest,locked,4,triangles,metric,2,uniform,&invalid,1),"negative thickness accepted");
        std::cout << "Fabric masses and collision values passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
