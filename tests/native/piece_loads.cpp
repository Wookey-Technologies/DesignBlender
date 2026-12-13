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
    // Its partner pulls it back across the rim as the seam closes.
    cf::MeshInput cloth;
    cloth.positions={{0,0,1},{.1,0,1},{0,.1,1},
                     {.02,-.006,1.001},{.04,-.03,1.001},{.06,-.006,1.001},
                     {.02,.02,1.001},{.06,.02,1.001},{.02,.05,1.001}};
    cloth.rest=cloth.positions;
    cloth.triangles={{0,1,2},{3,4,5},{6,7,8}};
    cloth.locked={1,1,1,0,0,0,0,0,0};
    auto check = [&](bool guide) {
        cf::VbdScene scene;
        scene.topology.outfit=true;
        scene.queryRadius=.012;
        scene.pieceLoadMesh=scene.addMesh(cloth,true);
        scene.triangleLayers={0,1,1};
        scene.cook();
        scene.preparePieceLoads();
        require((scene.layerStiffness[3]>0)==guide,
                "Only guide cloth around a fixed edge during sewing.");
        if(guide)
        {
            const auto move=scene.layerTargets.get(3)-scene.positions.get(3);
            require(move.z>0 && move.x==0 && move.y==0,"Guide the panel outward without stopping its slide.");
        }
        require(scene.layerStiffness[4]==0 && scene.layerStiffness[6]==0,
                "Leave distant cloth and correctly ordered face contacts free.");
    };
    check(false);
    cloth.seams.push_back({"join",{3,5},{6,7}});
    check(true);
    cloth.locked.clear();
    check(false);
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
    try { pressure();layerSpring();sewingOverOpenEdge();animatedRestart();std::cout<<"Pressure follower, area, energy and layer spring checks passed\n";return 0; }
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
