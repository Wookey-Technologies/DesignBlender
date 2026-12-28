// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include <functional>
#include <iostream>
#include <set>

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

// Two strips wrapped into tubes, one around the other. `turns` columns go once
// around. The outer strip's lower edge is sewn to the inner strip's middle row.
struct Tubes {
    dbs_session s{1};
    uint32_t columns;
    std::vector<uint32_t> cuff,line;
    explicit Tubes(uint32_t turns) : columns(turns+1) {
        const double pi=std::acos(-1.);
        std::vector<double> xyz,rest,metric;std::vector<uint32_t> faces;
        for(uint32_t sheet=0;sheet<2;++sheet){
            // The seam closes at angle zero, where both ends of a row meet.
            const double radius=.02*turns/(2*pi)+(sheet?.0021:0);
            const auto base=cf::checkedIndex(xyz.size()/3);
            for(uint32_t y=0;y<3;++y)for(uint32_t x=0;x<columns;++x){
                const double angle=2*pi*(x%turns)/turns,flat=2*radius*std::sin(pi/turns);
                xyz.insert(xyz.end(),{radius*std::cos(angle),radius*std::sin(angle),.02*(y+sheet)});
                rest.insert(rest.end(),{flat*x+2*sheet,.02*y,0});}
            for(uint32_t y=0;y<2;++y)for(uint32_t x=0;x<turns;++x){const auto v=base+y*columns+x;
                faces.insert(faces.end(),{v,v+1,v+columns+1,v,v+columns+1,v+columns});}}
        for(auto v:faces)metric.insert(metric.end(),{rest[3*v],rest[3*v+1]});
        std::vector<uint8_t> locked(xyz.size()/3);std::vector<uint32_t> fabrics(faces.size()/3);
        dbs_fabric fabric{3000,3000,40,.00002,.15,.3,.0006};
        require(dbs_set_cloth(&s,xyz.data(),rest.data(),locked.data(),cf::checkedIndex(locked.size()),
                              faces.data(),metric.data(),cf::checkedIndex(fabrics.size()),fabrics.data(),&fabric,1),s.message);
        for(uint32_t x=0;x<columns;++x){cuff.push_back(3*columns+x);line.push_back(columns+x);}
        for(uint32_t sheet=0;sheet<2;++sheet){uint32_t a[3],b[3];
            for(uint32_t y=0;y<3;++y){a[y]=(3*sheet+y)*columns;b[y]=a[y]+turns;}
            require(dbs_add_seam(&s,a,b,3,0),s.message);}
    }
    // Two flat squares beside the tubes, with an ordinary seam 5 cm open.
    void looseSeam() {
        const auto cloth=std::exchange(s.cloth,{});const auto base=cf::checkedIndex(cloth.positions.size());
        std::vector<double> xyz,rest,metric;std::vector<uint32_t> faces;
        for(const auto& p:cloth.positions)xyz.insert(xyz.end(),{p.x,p.y,p.z});
        for(const auto& p:cloth.rest)rest.insert(rest.end(),{p.x,p.y,p.z});
        for(const auto& t:cloth.triangles)faces.insert(faces.end(),t.begin(),t.end());
        for(uint32_t k=0;k<2;++k){
            for(uint32_t y=0;y<3;++y)for(uint32_t x=0;x<3;++x){
                xyz.insert(xyz.end(),{.5+.09*k+.02*x,0,.02*y});rest.insert(rest.end(),{10+2.*k+.02*x,.02*y,0});}
            for(uint32_t y=0;y<2;++y)for(uint32_t x=0;x<2;++x){const auto v=base+9*k+3*y+x;
                faces.insert(faces.end(),{v,v+1,v+4,v,v+4,v+3});}}
        for(auto v:faces)metric.insert(metric.end(),{rest[3*v],rest[3*v+1]});
        std::vector<uint8_t> locked(xyz.size()/3);std::vector<uint32_t> fabrics(faces.size()/3);
        dbs_fabric fabric{3000,3000,40,.00002,.15,.3,.0006};
        require(dbs_set_cloth(&s,xyz.data(),rest.data(),locked.data(),cf::checkedIndex(locked.size()),
                              faces.data(),metric.data(),cf::checkedIndex(fabrics.size()),fabrics.data(),&fabric,1),s.message);
        s.cloth.seams=cloth.seams;
        const uint32_t a[]={base+2,base+5,base+8},b[]={base+9,base+12,base+15};
        require(dbs_add_seam(&s,a,b,3,0),s.message);
    }
    void sew(size_t from,size_t to) {
        require(dbs_add_seam(&s,cuff.data()+from,line.data()+from,cf::checkedIndex(to-from+1),0),s.message);}
};

// A turned-back cuff (#337): its line closes on itself when the ends weld.
static void lineClosedByWeld() {
    constexpr uint32_t turns=12;
    Tubes loop(turns),halves(turns);
    loop.sew(0,turns);halves.sew(0,turns/2);halves.sew(turns/2,turns);
    require(dbs_start(&loop.s,0,-INFINITY,.012),loop.s.message);
    require(dbs_start(&halves.s,0,-INFINITY,.012),halves.s.message);
    auto check=[&](const char* when){
        const auto& seams=loop.s.scene.seams;const auto& chain=seams.chains.at(0);
        require(chain.closed&&chain.a.size()==turns&&chain.b.size()==turns,"A welded line kept its shared end twice");
        require(seams.stitches.size()==turns&&seams.gaps(loop.s.scene.positions).at(0).stitches==turns,
                "A welded line needs one stitch at each point");
        double low=INFINITY,high=0;std::set<uint32_t> sewn;
        for(const auto& stitch:seams.stitches){low=std::min(low,stitch.stiffness);high=std::max(high,stitch.stiffness);
            sewn.insert(stitch.vertices[stitch.weights[0]!=0?0:1]);}
        require(sewn.size()==turns,"A welded line's stitches share a point");
        // Every segment has the same length, including the one across the weld.
        if(!(high<low*(1+1e-9)))throw std::runtime_error(std::string("Uneven stitches around a welded line ")+when);};
    check("at the start");
    require(loop.s.scene.positions.size()==halves.s.scene.positions.size(),"Sewing in halves changed the welded cloth");
    for(auto* tubes:{&loop,&halves})for(unsigned i=0;i<120;++i)require(dbs_step(&tubes->s,1./120),tubes->s.message);
    require(dbs_sewn(&loop.s)&&dbs_sewn(&halves.s),"A closed cuff line did not stay sewn");
    const auto a=loop.s.scene.expand(loop.s.clothMesh,loop.s.scene.positions);
    const auto b=halves.s.scene.expand(halves.s.clothMesh,halves.s.scene.positions);
    double apart=0;for(size_t i=0;i<a.size();++i)apart=std::max(apart,cf::length(a[i]-b[i]));
    require(apart<.001,"One cuff line drapes unlike the same line in two halves");
    // Starting again from the sewn cuff, even with another seam still open.
    // The two edges beside the join meet at 30 degrees, so measuring its one
    // stitch over both of them leaves it more than 1 mm off.
    for(bool open:{false,true}){
        Tubes again(turns);again.sew(0,turns);
        std::copy(a.begin(),a.end(),again.s.cloth.positions.begin());
        if(open)again.looseSeam();
        require(dbs_start(&again.s,0,-INFINITY,.012),again.s.message);
        require(again.s.scene.constructionPending()==open,"A sewn cuff started sewing again");
        for(unsigned i=0;i<300&&!dbs_sewn(&again.s);++i)require(dbs_step(&again.s,1./120),again.s.message);
        require(dbs_sewn(&again.s),"A sewn cuff stalled when it started again");
        require(again.s.scene.seams.chains.at(0).closed,"A restarted cuff line did not close");
        const auto now=again.s.scene.expand(again.s.clothMesh,again.s.scene.positions);
        double moved=0;for(size_t i=0;i<a.size();++i)moved=std::max(moved,cf::length(now[i]-a[i]));
        require(moved<.001,"Starting again moved a sewn cuff");
    }
    require(dbs_set_rest_scale(&loop.s,.97,.02),loop.s.message);
    check("after Fit");
}

static void refused(const char* message,const std::function<void()>& run) {
    try{run();}catch(const std::exception& error){
        require(std::string(error.what()).find(message)!=std::string::npos,error.what());return;}
    throw std::runtime_error(std::string("Bad sewing input was accepted: ")+message);
}

static void badLines() {
    const char* distinct="needs distinct points on active cloth";
    auto start=[](Tubes& tubes){if(!dbs_start(&tubes.s,0,-INFINITY,.012))throw std::runtime_error(tubes.s.message);};
    // Turning back along the line repeats points between its ends.
    refused(distinct,[&]{Tubes t(12);t.cuff={39,40,41,40,41,42};t.line={13,14,15,14,15,16};t.sew(0,5);start(t);});
    // The ends weld, but an extra turn also repeats points in the middle.
    refused(distinct,[&]{Tubes t(12);
        for(uint32_t x:{11u,10u,11u,12u}){t.cuff.push_back(39+x);t.line.push_back(13+x);}
        t.sew(0,t.cuff.size()-1);start(t);});
    // Out and back leaves only two different points.
    refused(distinct,[&]{Tubes t(12);t.cuff={39,40,39};t.line={13,14,13};t.sew(0,2);start(t);});
    // The cuff closes and the other line does not, so the line has two ends at one point.
    refused(distinct,[&]{Tubes t(12);t.s.cloth.seams.erase(t.s.cloth.seams.begin());t.sew(0,12);start(t);});
    // A line on cloth that is not active, and lines that collapse or repeat a point.
    Tubes t(12);t.sew(0,12);
    cf::Topology topology;cf::Soa3 positions,rest;topology.add(t.s.cloth,false,positions,rest);
    cf::SeamModel model;model.chains={t.s.cloth.seams.back()};
    refused(distinct,[&]{model.cook(topology,rest,positions);});
    topology.meshes[0].active=1;
    model.cook(topology,rest,positions);
    for(auto line:{std::vector<uint32_t>{39,39},std::vector<uint32_t>{39,40,41,39}}){
        model.chains[0].a=line;model.chains[0].b.assign(t.line.begin(),t.line.begin()+line.size());
        refused(distinct,[&]{model.cook(topology,rest,positions);});}
}

static void surfaceStitches() {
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

int main() {
    try {
        unequalSamples();
        surfaceStitches();
        lineClosedByWeld();
        badLines();
        std::cout<<"Lines closed by a weld: one stitch per point, even strength and bad lines refused\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<"\n";
        return 1;
    }
}
