// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>

static void check(bool value, const dbs_session& s)
{
    require(value, s.message);
}

static void loaded(double spacing)
{
    dbs_session s(1);
    const unsigned count = unsigned(std::round(.1 / spacing));
    std::vector<double> xyz, rest, metric;
    std::vector<uint32_t> triangles, fabrics, elasticIds;
    std::vector<double> springs;
    std::vector<uint8_t> locked;
    for (unsigned row = 0; row <= count; ++row)
        for (unsigned side = 0; side < 2; ++side)
        {
            xyz.insert(xyz.end(), {side * .004, 0, 1 - row * spacing});
            rest.insert(rest.end(), {side * .004, row * spacing, 0});
            locked.push_back(row == 0);
        }
    for (unsigned row = 0; row < count; ++row)
    {
        const auto a = row * 2;
        triangles.insert(triangles.end(), {a,a+1,a+2, a+1,a+3,a+2});
        fabrics.insert(fabrics.end(), {0,0});
        for (unsigned side = 0; side < 2; ++side)
        {
            elasticIds.insert(elasticIds.end(), {a+side,a+side+2});
            springs.insert(springs.end(), {.8*spacing, 1/(.2*spacing)});
        }
    }
    for (auto v : triangles)
        metric.insert(metric.end(), {rest[3*v],rest[3*v+1]});
    const dbs_fabric fabric{.00001,.00001,.000001,0,.1,0,.0001};
    check(dbs_set_cloth(&s,xyz.data(),rest.data(),locked.data(),unsigned(locked.size()),
                        triangles.data(),metric.data(),unsigned(fabrics.size()),fabrics.data(),&fabric,1),s);
    check(dbs_set_elastics(&s,elasticIds.data(),springs.data(),unsigned(elasticIds.size()/2)),s);
    check(dbs_start(&s,-1,-INFINITY,.0016),s);
    // A 0.5 N load on each end; the other points carry negligible load.
    for (unsigned row = 0; row <= count; ++row)
        for (unsigned side = 0; side < 2; ++side)
            s.scene.masses[s.scene.particle(s.clothMesh,2*row+side)] = row == count ? .5 : 1e-7;
    for (unsigned step = 0; step < 2400; ++step)
        check(dbs_step(&s,1./120),s);
    const double reached = 1 - s.scene.positions.get(s.scene.particle(s.clothMesh,2*count)).z;
    // 80 mm relaxed + (0.5 N / 1 N) * 20 mm extension.
    std::cout << spacing*1000 << " mm: loaded length " << reached*1000 << " mm\n";
    require(std::abs(reached-.09) < .00015, "Elastic did not reach its length under a known load.");
}

static void sewn(bool open)
{
    dbs_session s(1);
    double xyz[] = {0,0,1,.1,0,1,0,.1,1,.1,.1,1,
                    .1,0,1,.2,0,1,.1,.1,1,.2,.1,1};
    if(open)for(unsigned v=4;v<8;++v)xyz[3*v]+=.025;
    const double rest[] = {0,0,0,.1,0,0,0,.1,0,.1,.1,0,
                          1.1,0,0,1.2,0,0,1.1,.1,0,1.2,.1,0};
    const uint8_t locked[8]{};
    const uint32_t triangles[] = {0,1,2,1,3,2,4,5,6,5,7,6}, fabrics[] = {0,0,0,0};
    const double metric[] = {0,0,.1,0,0,.1,.1,0,.1,.1,0,.1,
                            0,0,.1,0,0,.1,.1,0,.1,.1,0,.1};
    const dbs_fabric fabric{3000,3000,25,.000006,.1,.3,.0006};
    check(dbs_set_cloth(&s,xyz,rest,locked,8,triangles,metric,4,fabrics,&fabric,1),s);
    require(s.cloth.cornerRest.empty(),"Untreated cloth must retain its original rest path.");
    if(open) {
        check(dbs_set_metric_rest(&s),s);
        require(s.cloth.cornerRest.size()==s.cloth.triangles.size(),"Shrinkage needs bending corner rest.");
        require(s.cloth.cornerRest[0]==s.cloth.charts[0].metric,"Bending must use the shrunk metric.");
    }
    const uint32_t a[] = {1,3}, b[] = {4,6}, ids[] = {1,3,4,6};
    const double values[] = {.08,100,.08,100};
    check(dbs_add_seam(&s,a,b,2,0),s);
    check(dbs_set_elastics(&s,ids,values,2),s);
    check(dbs_start(&s,0,-INFINITY,.012),s);
    if(open)for(unsigned step=0;step<600&&!dbs_sewn(&s);++step)check(dbs_step(&s,1./120),s);
    require(dbs_sewn(&s),"Elastic sewing did not weld.");
    const auto v=s.scene.particle(s.clothMesh,1);
    require(v==s.scene.particle(s.clothMesh,4),"Sewn points must match point for point.");
    require(s.scene.elasticNeighbors[v].size()==2,"Both sewn elastic edges must pull after welding.");
    cf::Vec3 sum{};
    for(uint32_t i=0;i<s.scene.positions.size();++i){cf::Vec3 f{};cf::Mat3 h;s.scene.elasticBlock(i,f,h);sum+=f;}
    require(cf::length(sum)<1e-12,"Internal elastic forces must cancel.");
    if(!open){cf::Vec3 f{};cf::Mat3 h;s.scene.elasticBlock(v,f,h);
        require(std::abs(f.y-4)<1e-12,"Both sewn elastic edges must contribute their full pull.");}
}

int main()
{
    try
    {
        cf::Vec3 force{};cf::Mat3 hessian;
        DesignBlender::elasticBlock({.008,0,0},.008,100,force,hessian);
        require(cf::length(force)==0 && hessian.a[0][0]==0, "Relaxed elastic must never push.");
        DesignBlender::elasticBlock({.006,0,0},.008,100,force,hessian);
        require(cf::length(force)==0, "Short elastic must never push.");
        DesignBlender::elasticBlock({.01,0,0},.008,500,force,hessian);
        require(std::abs(force.x-1)<1e-12, "Strength must be the pull at the pattern length.");
        for (double spacing : {.005,.01,.02})
            loaded(spacing);
        sewn(false);
        sewn(true);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
