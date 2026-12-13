// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>

static void pressure()
{
    dbs_session s(1);
    const double xyz[] = {0,0,1,.1,0,1,0,.1,1};
    const double rest[] = {0,0,0,.1,0,0,0,.1,0};
    const uint8_t locked[3]{};
    const uint32_t triangles[] = {0,1,2}, fabricIds[] = {0};
    const double metric[] = {0,0,.1,0,0,.1}, pressures[] = {120};
    const dbs_fabric fabric{3000,3000,25,0,.15,0,.0006};
    require(dbs_set_cloth(&s,xyz,rest,locked,3,triangles,metric,1,fabricIds,&fabric,1),s.message);
    require(dbs_set_pressures(&s,pressures,1),s.message);
    require(dbs_start(&s,0,-INFINITY,.012),s.message);
    auto& scene = s.scene;
    scene.preparePieceLoads();
    for (uint32_t v = 0; v < 3; ++v)
    {
        cf::Vec3 force{};cf::Mat3 h;
        scene.pieceLoadBlock(v,force,h);
        require(std::abs(force.z-.2)<1e-12,"Pressure must be Pa times current area, shared by three corners.");
        for (unsigned axis = 0; axis < 3; ++axis)
        {
            auto a=scene.positions.get(v),b=a;
            a[axis]+=1e-7;b[axis]-=1e-7;
            const double derivative=(scene.pieceLoadEnergy(v,a)-scene.pieceLoadEnergy(v,b))/2e-7;
            require(std::abs(derivative+force[axis])<1e-9,"Pressure force and line-search energy disagree.");
        }
    }
    // Turn the cloth front from +Z to +X and double both lengths.
    for(uint32_t v=0;v<3;++v){auto p=scene.positions.get(v);scene.positions.set(v,{p.z,2*p.x,2*p.y});}
    scene.preparePieceLoads();
    require(cf::length(scene.pressureForces.get(0)-cf::Vec3{.8,0,0})<1e-12,
            "Pressure must turn with the cloth and use its current area.");
    scene.trianglePressures[0]=-120;scene.preparePieceLoads();
    require(cf::length(scene.pressureForces.get(0)-cf::Vec3{-.8,0,0})<1e-12,
            "Negative pressure must push toward the back.");
}

static void layerSpring()
{
    cf::MeshInput cloth;
    cloth.positions={{0,0,1},{.1,0,1},{0,.1,1},
                     {0,0,1.01},{.1,0,1.01},{0,.1,1.01}};
    cloth.rest=cloth.positions;
    for(uint32_t v=3;v<6;++v)cloth.rest[v].x+=1;
    cloth.triangles={{0,1,2},{3,4,5}};
    cf::VbdScene scene;
    scene.pieceLoadMesh=scene.addMesh(cloth,true);
    scene.triangleLayers={0,1};scene.cook();
    const auto queries=cf::speedCounters[size_t(cf::SpeedCounter::LayerTriangles)].load();
    scene.preparePieceLoads();
    if(cf::speedProfileEnabled())
        require(cf::speedCounters[size_t(cf::SpeedCounter::LayerTriangles)].load()-queries==3,
                "Layer queries visited triangles on the same or an outer layer");
    for(auto k:scene.layerStiffness)require(k==0,"Correct layer order must have no permanent spring.");
    for(uint32_t v=3;v<6;++v){auto p=scene.positions.get(v);p.z=.99;scene.positions.set(v,p);}
    scene.preparePieceLoads();
    require(scene.layerStiffness[3]>0,"Wrong layer order must receive a temporary outward spring.");
    cf::Vec3 f{};cf::Mat3 h;scene.pieceLoadBlock(3,f,h);
    require(f.z>0,"Layer recovery must follow the lower front without a body.");
    auto p=scene.positions.get(3),q=p;p.z+=1e-7;q.z-=1e-7;
    require(std::abs((scene.pieceLoadEnergy(3,p)-scene.pieceLoadEnergy(3,q))/2e-7+f.z)<1e-9,
            "Layer spring and line-search energy disagree.");
    for(uint32_t v=3;v<6;++v)scene.pinStrength[v]=1;
    scene.preparePieceLoads();
    for(auto k:scene.layerStiffness)require(k==0,"Frozen cloth must receive no layer spring.");
}

static void sewingOverOpenEdge()
{
    // The first panel is 1 mm above the lower sheet and 6 mm past its rim.
    // Its partner pulls it back across the rim as the seam closes. A loose
    // flap on the same layer is just as close to the rim.
    cf::MeshInput cloth;
    cloth.positions={{0,0,1},{.1,0,1},{0,.1,1},
                     {.02,-.006,1.001},{.04,-.03,1.001},{.06,-.006,1.001},
                     {.02,.02,1.001},{.06,.02,1.001},{.02,.05,1.001},
                     {.07,-.006,1.001},{.08,-.03,1.001},{.09,-.006,1.001}};
    cloth.rest=cloth.positions;
    cloth.triangles={{0,1,2},{3,4,5},{6,7,8},{9,10,11}};
    cloth.locked={1,1,1,0,0,0,0,0,0,0,0,0};
    auto check = [&](bool guide, bool animatedBody=false, bool animatedCloth=false) {
        cf::VbdScene scene;
        scene.topology.outfit=true;
        scene.animatedBody=animatedBody;
        scene.animatedCloth=animatedCloth;
        scene.queryRadius=.012;
        scene.pieceLoadMesh=scene.addMesh(cloth,true);
        scene.triangleLayers={0,1,1,1};
        scene.cook();
        scene.preparePieceLoads();
        require((scene.layerStiffness[3]>0)==guide,
                "Only guide cloth around a fixed edge during sewing.");
        require(scene.layerStiffness[4]==0 && scene.layerStiffness[6]==0,
                "Leave distant cloth and correctly ordered face contacts free.");
        require(scene.layerStiffness[9]==0,"A closing seam must leave the loose flap free.");
        if(guide)
        {
            const auto move=scene.layerTargets.get(3)-scene.positions.get(3);
            require(move.z>0 && move.x==0 && move.y==0,"Guide the panel outward.");
            const auto p=scene.positions.get(3);
            const cf::Vec3 slide{.001,0,0};
            scene.positions.set(3,p+slide);
            cf::Vec3 force{};
            cf::Mat3 h;
            scene.pieceLoadBlock(3,force,h);
            require(force.z>0 && force.x==0 && force.y==0 && h.a[2][2]>0 && cf::length(h*slide)==0,
                    "The edge guide must have no tangential force or stiffness.");
            require(scene.pieceLoadEnergy(3,p)==scene.pieceLoadEnergy(3,p+slide),
                    "Sliding along the edge must cost no energy.");
            const cf::Vec3 dz{0,0,1e-7};
            const auto derivative=(scene.pieceLoadEnergy(3,p+dz)-scene.pieceLoadEnergy(3,p-dz))/2e-7;
            require(std::abs(derivative+force.z)<1e-9 && std::abs(force.z-h.a[2][2]*move.z)<1e-12,
                    "The guide force, stiffness and energy must use the same normal.");
            scene.positions.set(3,p);
            scene.positions.set(4,{.04,-.009,1.001});
            scene.preparePieceLoads();
            require(scene.layerStiffness[4]>0,"Guide the moving triangle beside the stitches.");
            const auto before=scene.positions;
            scene.positions.set(6,p);
            scene.positions.set(7,scene.positions.get(5));
            scene.preparePieceLoads();
            require(scene.layerStiffness[3]==0,"A closed stitch must release the guide before welding.");
            scene.positions=before;
            scene.seams.progress=1;
            scene.preparePieceLoads();
            require(scene.layerStiffness[3]==0,"A pending weld must not prolong the sewing guide.");
        }
    };
    check(false);
    cloth.seams.push_back({"join",{3,5},{6,7}});
    check(true);
    check(false,true);
    check(false,false,true);
    cloth.locked[3]=cloth.locked[5]=cloth.locked[6]=cloth.locked[7]=1;
    check(false);
    cloth.locked.clear();
    check(false);
}

static void unrelatedSeam(bool animated)
{
    // Drop a loose panel 6 mm beyond the rim. A separate 20 mm seam
    // either stays frozen open or closes while the cached shirt moves.
    dbs_session s(1);
    double xyz[]={0,0,1, .1,0,1, 0,.1,1,
                  .02,-.006,1.2, .04,-.036,1.2, .06,-.006,1.2,
                  .3,.1,1, .32,.07,1, .34,.1,1,
                  .3,.12,1, .34,.12,1, .32,.15,1};
    uint8_t locked[12]={1,1,1};
    if(!animated) std::fill(locked+6,locked+12,1);
    double rest[36]{},metric[24]{};
    uint32_t triangles[12],fabrics[4]{};
    for(unsigned i=0;i<12;++i)
    {
        triangles[i]=i;
        rest[3*i]=xyz[3*i]+i/3;
        rest[3*i+1]=xyz[3*i+1];
        metric[2*i]=xyz[3*i];
        metric[2*i+1]=xyz[3*i+1];
    }
    const int32_t layers[]={0,1,animated?1:0,animated?1:0};
    const dbs_fabric fabric{3000,3000,25,0,.15,0,.0006};
    const uint32_t a[]={6,8},b[]={9,10};
    require(dbs_set_cloth(&s,xyz,rest,locked,12,triangles,metric,4,fabrics,&fabric,1),s.message);
    require(dbs_set_outfit(&s),s.message);
    if(animated) require(dbs_set_animation_obstacles(&s),s.message);
    require(dbs_set_layers(&s,layers,4),s.message);
    require(dbs_add_seam(&s,a,b,2,0),s.message);
    require((animated?dbs_start_animation:dbs_start)(&s,-9.81,-INFINITY,.018),s.message);
    const auto v=s.scene.particle(s.clothMesh,3);
    for(unsigned step=1;step<=360;++step)
    {
        if(animated)
        {
            for(unsigned i=0;i<3;++i)
                xyz[3*i]=rest[3*i]+.0005*std::sin(.01*step);
            require(dbs_animation_pose(&s,nullptr,0,xyz),s.message);
        }
        require(dbs_step(&s,1./120),s.message);
        require(s.scene.layerStiffness[v]==0,"An unrelated seam caught the free hem.");
    }
    require(s.scene.constructionPending() && s.scene.positions.get(v).z<.98,
            "The loose panel should fall past the rim even with a pending weld.");
}

static void sleeveWeld()
{
    // Sew a vertical sleeve together just beyond a horizontal shirt edge.
    dbs_session s(1);
    const double xyz[]={0,0,1, .1,0,1, 0,.1,1,
                        .02,-.006,1.015, .06,-.006,1.015, .04,-.006,1.045,
                        .02,-.006,.996, .04,-.006,.966, .06,-.006,.996};
    const double rest[]={0,0,0, .1,0,0, 0,.1,0, 1,0,0, 1.04,0,0, 1.02,.03,0,
                         2,0,0, 2.02,-.03,0, 2.04,0,0};
    const double metric[]={0,0,.1,0,0,.1, 0,0,.04,0,.02,.03, 0,0,.02,-.03,.04,0};
    const uint8_t locked[9]={1,1,1};
    const uint32_t faces[]={0,1,2,3,4,5,6,7,8}, fabrics[3]{}, a[]={3,4}, b[]={6,8};
    const int32_t layers[]={0,1,1};
    const dbs_fabric fabric{3000,3000,25,0,.15,0,.0006};
    require(dbs_set_cloth(&s,xyz,rest,locked,9,faces,metric,3,fabrics,&fabric,1),s.message);
    require(dbs_set_outfit(&s),s.message);
    require(dbs_set_layers(&s,layers,3),s.message);
    require(dbs_add_seam(&s,a,b,2,0),s.message);
    require(dbs_start(&s,0,-INFINITY,.012),s.message);
    auto& scene=s.scene;
    bool guided=false;
    for(unsigned step=0;step<300 && !dbs_sewn(&s);++step)
    {
        scene.preparePieceLoads();
        guided|=scene.layerStiffness[scene.particle(s.clothMesh,3)]>0;
        require(dbs_step(&s,1./120),s.message);
    }
    const auto v=scene.particle(s.clothMesh,3);
    require(guided && dbs_sewn(&s) && v==scene.particle(s.clothMesh,6),"The guided seam should weld.");
    scene.preparePieceLoads();
    require(scene.layerStiffness[v]==0 && scene.positions.get(v).z<1,
            "Release the welded sleeve while it is still beside the rim.");
}

static void foldedShirtSeam()
{
    // Two sloping shirt faces meet at a ridge with distinct vertex IDs.
    // Keep the outer join local so it would need guidance over a real opening.
    cf::MeshInput cloth;
    cloth.positions={{0,0,1},{.1,0,1},{0,.1,.95}, {0,0,1},{0,-.1,.95},{.1,0,1},
                     {.02,-.0003,1.002},{.04,-.0303,1.002},{.06,-.0003,1.002},
                     {.02,.02,1.002},{.06,.02,1.002},{.04,.05,1.002}};
    cloth.rest=cloth.positions;
    cloth.triangles={{0,1,2},{3,4,5},{6,7,8},{9,10,11}};
    cloth.locked={1,1,1,1,1,1,0,0,0,0,0,0};
    cloth.seams.push_back({"jacket",{6,8},{9,10}});
    for(bool sewn:{false,true})
    {
        if(sewn) cloth.seams.push_back({"shirt",{0,1},{3,5}});
        cf::VbdScene scene;
        scene.topology.outfit=true;
        scene.queryRadius=.012;
        scene.pieceLoadMesh=scene.addMesh(cloth,true);
        scene.triangleLayers={0,0,1,1};
        scene.cook();
        scene.preparePieceLoads();
        require((scene.layerStiffness[6]>0)==!sewn,"A stitched shirt fold is not an opening.");
    }
}

static void animatedRestart()
{
    cf::MeshInput cloth;
    cloth.positions={{0,0,1},{.1,0,1},{0,.1,1},
                     {0,0,1.001},{.1,0,1.001},{0,.1,1.001}};
    cloth.rest=cloth.positions;
    for(uint32_t v=3;v<6;++v)cloth.rest[v].x+=1;
    cloth.triangles={{0,1,2},{3,4,5}};
    cf::VbdScene scene;
    scene.pieceLoadMesh=scene.addMesh(cloth,true);
    scene.triangleLayers={0,1};scene.cook();
    scene.animatedBody=true;scene.topology.outfit=true;
    const auto before=scene.positions;
    DesignBlender::arrangeLayers(scene);
    require(before.x==scene.positions.x&&before.y==scene.positions.y&&before.z==scene.positions.z,
            "Restarting a correctly worn animated outfit must keep its existing gap exactly.");
    for(uint32_t v=3;v<6;++v){auto p=scene.positions.get(v);p.z=.999;scene.positions.set(v,p);}
    DesignBlender::arrangeLayers(scene);
    require(scene.positions.get(3).z>1,"An inside-out starting order still needs layer arrangement.");
}

int main()
{
    try
    {
        pressure();
        layerSpring();
        sewingOverOpenEdge();
        unrelatedSeam(false);
        unrelatedSeam(true);
        sleeveWeld();
        foldedShirtSeam();
        animatedRestart();
        std::cout<<"Pressure follower, area, energy and layer spring checks passed\n";
        return 0;
    }
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
