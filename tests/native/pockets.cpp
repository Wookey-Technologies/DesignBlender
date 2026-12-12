// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <iostream>

static void unequalSamples() {
    cf::MeshInput cloth;cloth.halfThickness=.0003;
    for(unsigned y=0;y<3;++y)for(unsigned x=0;x<3;++x)cloth.positions.push_back({.1*x,.1*y,0});
    for(unsigned y=0;y<2;++y)for(unsigned x=0;x<2;++x){uint32_t v=3*y+x;
        cloth.triangles.push_back({v,v+1,v+4});cloth.triangles.push_back({v,v+4,v+3});}
    cloth.positions.insert(cloth.positions.end(),{{.1,0,.0021},{.2,0,.0021},{.2,.2,.0021},{.1,.2,.0021}});
    cloth.rest=cloth.positions;for(unsigned i=9;i<13;++i){cloth.rest[i].x+=1;cloth.rest[i].z=0;}
    cloth.triangles.push_back({9,10,11});cloth.triangles.push_back({9,11,12});
    cf::SeamChain seam;seam.a={9,12};seam.b={1,4,7};cloth.seams.push_back(seam);
    cf::VbdScene scene;scene.addMesh(cloth,true);
    require(!scene.constructionPending(),"Unequal interior sampling was measured by vertex index instead of arclength");
    require(scene.positions.size()==13,"Unequal surface sewing welded its sheets");
}

int main() {
    unequalSamples();
    dbs_session s(1);
    std::vector<double> xyz,rest,metric;
    std::vector<uint32_t> faces;
    for(unsigned sheet=0;sheet<2;++sheet){unsigned base=cf::checkedIndex(xyz.size()/3),columns=sheet?2:3;
        for(unsigned y=0;y<3;++y)for(unsigned x=0;x<columns;++x){
            xyz.insert(xyz.end(),{.1*(x+sheet),.1*y,sheet?.006:0});
            rest.insert(rest.end(),{.1*x+sheet, .1*y,0});}
        for(unsigned y=0;y<2;++y)for(unsigned x=0;x<columns-1;++x){auto v=base+y*columns+x;
            faces.insert(faces.end(),{v,v+1,v+columns+1,v,v+columns+1,v+columns});}}
    for(auto v:faces)metric.insert(metric.end(),{rest[3*v],rest[3*v+1]});
    std::vector<uint8_t> locked(xyz.size()/3);for(unsigned i=0;i<9;++i)locked[i]=1;
    std::vector<uint32_t> fabrics(faces.size()/3);
    dbs_fabric fabric{3000,3000,40,.00002,.15,.3,.0006};
    require(dbs_set_cloth(&s,xyz.data(),rest.data(),locked.data(),cf::checkedIndex(xyz.size()/3),
                          faces.data(),metric.data(),cf::checkedIndex(faces.size()/3),
                          fabrics.data(),&fabric,1),s.message);
    uint32_t a[]={9,11,13},b[]={1,4,7};
    const uint32_t fold[]={1,4};const double angle[]={.4};
    require(dbs_set_folds(&s,fold,angle,1),s.message);
    auto authored=s.cloth.foldAngles;
    require(dbs_add_seam(&s,a,b,2,.7),s.message);
    require(dbs_add_seam(&s,a+1,b+1,2,.7),s.message);
    require(s.cloth.foldAngles==authored,"A seam fold overwrote the supporting internal fold");
    require(dbs_start(&s,0,-INFINITY,.04),s.message);
    auto& seam=s.scene.seams;auto st=seam.stitches[0];
    require(seam.chains[0].permanent&&seam.bends.empty(),"Interior sewing invented a hinge between sheets");
    require(s.scene.positions.size()==15,"Interior sewing welded three sheets together");
    require(seam.stitches[1].surface==seam.stitches[2].surface,"Meeting seams disagree about their shared corner's surface");
    auto x=s.scene.positions;
    x.set(st.surface[1],x.get(st.surface[1])+cf::Vec3{.003,.001,.004});
    constexpr double epsilon=1e-7;
    auto rows=cf::surfaceStitchRows(st,x,.63);
    for(const auto& row:rows)for(auto v:row.vertices)for(unsigned axis=0;axis<3;++axis){
        cf::Vec3 gradient{};for(unsigned k=0;k<8;++k)if(row.vertices[k]==v)gradient+=row.gradient[k];
        auto plus=x,minus=x;auto p=x.get(v),q=p;p[axis]+=epsilon;q[axis]-=epsilon;plus.set(v,p);minus.set(v,q);
        auto rp=cf::surfaceStitchRows(st,plus,.63),rm=cf::surfaceStitchRows(st,minus,.63);
        const auto component=&row-&rows[0];
        require(std::abs((rp[component].residual-rm[component].residual)/(2*epsilon)-gradient[axis])<1e-7,
                "Moving surface stitch gradient does not match its energy");}
    for(unsigned i=0;i<360;++i)require(dbs_step(&s,1./120),s.message);
    auto result=s.scene.expand(s.clothMesh,s.scene.positions);
    require(std::abs(result[9].z-.0021)<.0001,"Permanent stitch did not reach the cloth gap");
    require(dbs_sewn(&s),"A closed permanent stitch still needs a weld");
    require(s.scene.positions.size()==15&&s.scene.seams.bends.empty(),"Closing changed the supporting topology");
    const auto edge=clothEdges(s.cloth).at({1,4}).index;
    require(s.scene.topology.edgeOpp1[edge]!=cf::invalidId&&s.cloth.foldAngles==authored,
            "Closing removed the supporting fold or its two cloth triangles");
    auto before=s.scene.snapshot();
    for(auto v:a)s.scene.positions.set(v,s.scene.positions.get(v)+cf::Vec3{0,0,.01});
    require(!dbs_sewn(&s),"A stretched permanent stitch was reported closed");
    s.scene.restore(before);
    require(dbs_sewn(&s),"Restoring the drape lost permanent stitch closure");
    require(s.scene.beginSettle(),"Closed stitched cloth cannot settle");
    for(unsigned i=0;i<60;++i)require(dbs_step(&s,1./120),s.message);
    require(dbs_sewn(&s),"Settling opened the permanent stitch");
    std::cout<<"Permanent sewing: derivatives, topology, closure, restore and settling passed\n";
}
