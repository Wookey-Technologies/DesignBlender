// SPDX-License-Identifier: Apache-2.0
#include "../../native/capi.cpp"
#include "../../native/fast_cloth.h"
#include "../../native/cloth_translation.h"
#include <iostream>

struct MovingCloth
{
    cf::Topology topology;
    cf::Soa3 positions, rest, displacement;
    cf::Bvh tree;
    std::vector<double> fractions;

    void triangle(std::vector<cf::Vec3> points, cf::Vec3 move = {})
    {
        cf::MeshInput mesh;
        mesh.positions = points;
        mesh.triangles = {{0,1,2}};
        topology.add(mesh, true, positions, rest);
        for (unsigned k = 0; k < 3; ++k)
            displacement.push(move);
    }

    bool limit(bool reverse = false, double radius = 0, const cf::Soa3* reference = nullptr)
    {
        topology.cook();
        tree.build(topology, positions, false);
        fractions.assign(positions.size(), 1);
        cf::ContactExecutor executor;
        if (reverse)
            executor = [](uint32_t begin, uint32_t end, const auto& check) {
                while (end > begin) check(--end);
            };
        return DesignBlender::limitFastCloth(topology, positions, displacement, fractions,
                                            radius, reference ? *reference : positions, tree, positions,
                                            executor, 0, cf::checkedIndex(topology.colors.ids.size()));
    }
};

static std::vector<cf::Vec3> flat(double z, double x = 0)
{
    return {{x-1,-1,z}, {x+1,-1,z}, {x,1,z}};
}

static void localImpactAndRecheck()
{
    MovingCloth cloth;
    cloth.triangle(flat(0));
    cloth.triangle(flat(.1), {0,0,-.2});
    cloth.triangle(flat(.15), {0,0,-.2});
    cloth.triangle(flat(.1, 4), {0,0,-.2});
    require(cloth.limit(), "The falling layer was not limited");
    for (unsigned v = 3; v < 6; ++v)
        require(cloth.fractions[v] < .5, "The first contact was not stopped above the lower layer");
    // These layers originally had equal moves. Stopping one creates a new impact.
    for (unsigned v = 6; v < 9; ++v)
    {
        require(cloth.fractions[v] < 1, "A previously clear pair was not rechecked");
        const double lower = cloth.positions.get(v-3).z - .2*cloth.fractions[v-3];
        require(cloth.positions.get(v).z - .2*cloth.fractions[v] > lower,
                "Rechecking changed relative motion lost the layer order");
    }
    for (unsigned v = 9; v < 12; ++v)
        require(cloth.fractions[v] == 1, "An impact slowed distant cloth");
    const auto forward = cloth.fractions;
    require(cloth.limit(true), "Reverse contact traversal missed an impact");
    require(forward == cloth.fractions, "Contact traversal order changed the local limits");
}

static void edgeImpact()
{
    MovingCloth cloth;
    cloth.triangle({{-1,0,0}, {1,0,0}, {1,-.01,0}});
    cloth.triangle({{0,-1,.1}, {0,1,.1}, {.01,1,.1}}, {0,0,-.2});
    require(cloth.limit(), "Crossing edge interiors were not limited");
    require(cloth.fractions[3] < .5 && cloth.fractions[4] < .5,
            "The crossing edge was allowed through cloth");
}

static void returnedInsideBound()
{
    MovingCloth cloth;
    cloth.triangle(flat(0));
    cloth.triangle(flat(.1), {0,0,-.2});
    auto reference = cloth.positions;
    for (unsigned v = 3; v < 6; ++v)
        reference.set(v, reference.get(v) + cf::Vec3{0,0,-.2});
    require(cloth.limit(false, .05, &reference),
            "Returning inside the query ball skipped an impact outside it");
}

static void clearMotion()
{
    MovingCloth cloth;
    cloth.triangle(flat(0), {0,0,-.2});
    cloth.triangle(flat(.1), {0,0,-.2});
    require(!cloth.limit(), "A common translation was limited");
    cloth.displacement.set(3, {0,0,-.1});
    require(!cloth.limit(false, 1), "Motion inside the query balls needed a swept check");
    cloth.displacement = {};
    cloth.displacement.resize(cloth.positions.size());
    require(!cloth.limit(), "Stationary cloth was limited");
}

static void contactChain(unsigned count)
{
    MovingCloth cloth;
    cloth.triangle({{-.3,-.8,0}, {-.1,-.8,0}, {-.2,-.6,0}});
    for (unsigned i = 0; i < count; ++i)
    {
        const double x = i*.7, z = .1+i*.001;
        cloth.triangle({{x-.6,-1,z}, {x+.6,-1,z}, {x,1,z}}, {0,0,-.2});
    }
    cloth.triangle(flat(.1, 30), {0,0,-.2});
    require(cloth.limit(), "The contact chain was not limited");
    for (unsigned i = 1; i <= count; ++i)
        require(cloth.fractions[3*i] < 1, "A changed pair did not reach the next contact");
    for (unsigned v = 3*(count+1); v < cloth.positions.size(); ++v)
        require(cloth.fractions[v] == (count < 16 ? 1 : 0),
                "The contact fallback did not stay local until the last resort");
}

static void translationScope()
{
    MovingCloth cloth;
    cloth.triangle(flat(0));
    cloth.topology.cook();
    cf::VbdScene scene;
    auto prepare = [&]() {
        scene.topology = cloth.topology;
        scene.positions = cloth.positions;
        scene.masses.assign(cloth.positions.size(), 1);
        scene.pinStrength.assign(cloth.positions.size(), 0);
        scene.pinFrames.assign(cloth.positions.size(), cf::PinFrame::Adjustable);
        scene.pinTargets = scene.positions;
    };
    prepare();
    auto guess = scene.positions;
    for (unsigned v = 0; v < guess.size(); ++v)
        guess.set(v, guess.get(v) + cf::Vec3{0,0,-.001});
    auto move = DesignBlender::clothTranslation(scene,guess,cloth.positions,{},1./120);
    require(move.get(0).z < -.0009, "Isolated cloth lost its free translation");

    cloth.triangle(flat(.1, 4));
    cloth.topology.cook();
    prepare();
    guess = scene.positions;
    for (unsigned v = 0; v < guess.size(); ++v)
        guess.set(v, guess.get(v) + cf::Vec3{0,0,-.001});
    move = DesignBlender::clothTranslation(scene,guess,cloth.positions,{},1./120);
    for (unsigned v = 0; v < move.size(); ++v)
        require(cf::length(move.get(v)) == 0, "A component correction coupled cloth during an impact");

    scene.pinStrength[0] = .25;
    scene.pinTargets.set(0,scene.positions.get(0)+cf::Vec3{0,0,-.02});
    move = DesignBlender::clothTranslation(scene,guess,cloth.positions,{},1./120);
    require(move.get(0).z < 0 && cf::length(move.get(3)) == 0,
            "A stalled hand correction moved another piece");
    for (unsigned v = 0; v < 3; ++v)
        scene.positions.set(v,scene.positions.get(v)+cf::Vec3{0,0,-.0005});
    move = DesignBlender::clothTranslation(scene,guess,cloth.positions,{},1./120);
    require(cf::length(move.get(0)) == 0, "A hand correction changed cloth already moving freely");
}

static void oneSolvePerStep()
{
    dbs_session s(1);
    std::vector<double> xyz, rest, metric;
    std::vector<uint32_t> faces;
    std::vector<uint8_t> locked;
    for (unsigned layer = 0; layer < 2; ++layer)
    {
        const unsigned side = layer ? 25 : 33, base = cf::checkedIndex(locked.size());
        for (unsigned y = 0; y < side; ++y)
            for (unsigned x = 0; x < side; ++x)
            {
                xyz.insert(xyz.end(), {x*.005-.08, y*.005-.08, layer ? .2+x*.0025 : 0});
                rest.insert(rest.end(), {x*.005+layer, y*.005, 0});
                locked.push_back(layer == 0);
                if (x+1 < side && y+1 < side)
                {
                    const auto v = base+y*side+x;
                    faces.insert(faces.end(), {v,v+1,v+side, v+1,v+side+1,v+side});
                    metric.insert(metric.end(), {0,0,.005,0,0,.005, .005,0,.005,.005,0,.005});
                }
            }
    }
    const auto count = cf::checkedIndex(locked.size()), triangles = cf::checkedIndex(faces.size()/3);
    const std::vector<uint32_t> fabrics(triangles, 0);
    const dbs_fabric fabric = {3000,3000,25,.000006,.1,.3,.0006};
    require(dbs_set_cloth(&s,xyz.data(),rest.data(),locked.data(),count,faces.data(),metric.data(),
                          triangles,fabrics.data(),&fabric,1),s.message);
    require(s.cloth.locked.empty()&&!s.scene.topology.outfit,"Single garments unexpectedly opted into outfit contacts");
    require(dbs_set_outfit(&s),s.message);
    require(dbs_start(&s,-9.81,-INFINITY,.006),s.message);
    require(s.scene.topology.vertexLocked[s.scene.particle(s.clothMesh,0)],
            "The garment adapter dropped its locked collision mask");
    const auto targets = s.scene.pinTargets;
    const auto recoveryWork = s.scene.recoveryWorkUsed();
    unsigned guesses = 0;
    s.scene.updateObserver = [&](const cf::Topology&, const cf::Soa3&, const cf::Soa3&, cf::CheckPhase phase) {
        guesses += phase == cf::CheckPhase::Guess;
        return cf::SurfaceCheck{};
    };
    for (unsigned step = 0; step < 80; ++step)
    {
        const auto iterations = s.scene.metrics.dynamicIterations;
        require(dbs_step(&s,1./120),s.message);
        require(guesses == step+1, "An impact discarded and repeated a trial solve");
        require(s.scene.metrics.dynamicIterations-iterations <= 4, "A trial solve counted its iterations twice");
        require(s.scene.dynamicWarmStartSteps == step+1, "An impact advanced settling state twice");
        require(s.scene.pinTargets.x == targets.x && s.scene.pinTargets.y == targets.y && s.scene.pinTargets.z == targets.z,
                "An impact changed the pin targets");
        require(s.scene.trajectory.exact() && s.scene.recoveryWorkUsed() == recoveryWork,
                "An exact-body impact advanced recovery");
    }
    require(!dbs_set_iterations(&s,0) && !dbs_set_iterations(&s,17), "Invalid iteration count accepted");
    require(dbs_set_iterations(&s,1),s.message);
    const auto before = s.scene.metrics.dynamicIterations;
    require(dbs_step(&s,1./120),s.message);
    require(s.scene.metrics.dynamicIterations == before+1, "Ignored contact iteration count");
}

static void translatedBodyBound()
{
    dbs_session s(1);
    const double body[] = {0,0,0, -.2,-.2,-.2, .2,-.2,-.2, 0,.2,-.2};
    const uint32_t bodyFaces[] = {0,1,2, 0,2,3, 0,3,1, 1,3,2};
    require(dbs_add_body(&s,body,4,bodyFaces,4),s.message);
    const double xyz[] = {-.02,-.02,.4, .02,-.02,.4, 0,.02,.4};
    const double rest[] = {0,0,0, .04,0,0, .02,.04,0};
    const double metric[] = {0,0,.04,0,.02,.04};
    const uint8_t locked[] = {0,0,0};
    const uint32_t face[] = {0,1,2}, fabricId[] = {0};
    const dbs_fabric fabric = {3000,3000,25,.000006,.1,.3,.0006};
    require(dbs_set_cloth(&s,xyz,rest,locked,3,face,metric,1,fabricId,&fabric,1),s.message);
    require(dbs_start(&s,-9.81,-INFINITY,.012),s.message);
    cf::PreparedDat prepared;
    unsigned checked = 0;
    s.scene.preparedObserver = [&](const cf::PreparedDat& bounds, const cf::ContactBatch&) { prepared = bounds; };
    s.scene.detectionObserver = [&](const cf::PreparedDat& bounds, const cf::ContactBatch&, bool, bool) {
        if (prepared.reference.size() == 0) return;
        for (auto v : s.scene.topology.colors.ids)
        {
            const double moved = cf::length(bounds.reference.get(v) - prepared.reference.get(v));
            require(bounds.boundRadius(v) + moved <= prepared.boundRadius(v) + 1e-12,
                    "Moving a cloth bound's center enlarged its body clearance");
            ++checked;
        }
    };
    for (unsigned step = 0; step < 12; ++step)
        require(dbs_step(&s,1./120),s.message);
    require(checked > 0,"Body-bound reuse was not exercised");
}

static void sameBounds(const cf::ContactBatch& fresh, const cf::ContactBatch& retained)
{
    require(!fresh.candidates.empty() && retained.candidates.size() == fresh.candidates.size(),
            "The retained search missed a neighbor");
    for (size_t i = 0; i < fresh.candidates.size(); ++i)
    {
        const auto& a = fresh.candidates[i];
        const auto& b = retained.candidates[i];
        require(a.type == b.type && a.a == b.a && a.b == b.b && a.distance == b.distance && a.gap == b.gap,
                "The retained search changed a pair or its order");
        const auto& p = fresh.datPlanes[i];
        const auto& q = retained.datPlanes[i];
        require(p.normal == q.normal && p.supports == q.supports,
                "The retained search changed a separation plane");
    }
}

static void sewingAboveBody()
{
    // Both sides of the seam slide just outside the search radius.
    cf::MeshInput cloth, body;
    cloth.positions = {{0,0,.014},{.03,0,.014},{0,.03,.014},
                       {0,.09,.014},{.03,.09,.014},{0,.12,.014}};
    cloth.triangles = {{0,1,2},{3,4,5}};
    cloth.halfThickness = .0003;
    cloth.bodySkinOffset = .0025;
    body.solid = true;
    for (uint32_t j = 0; j <= 24; ++j)
        for (uint32_t i = 0; i <= 6; ++i)
        {
            body.positions.push_back({.005*i,.005*j,0});
            if (i && j)
            {
                const auto v = 7*j+i;
                body.triangles.push_back({v-8,v-7,v-1});
                body.triangles.push_back({v-1,v-7,v});
            }
        }
    cf::Topology t;
    cf::Soa3 x, rest;
    t.add(cloth,true,x,rest);
    t.add(body,false,x,rest);
    t.stitched = {{2,3},{3,2}};
    t.cook();
    cf::Bvh faces, edges;
    faces.build(t,x,false);
    edges.build(t,x,true);
    cf::CandidateCache cache;
    auto gather = [&](cf::CandidateCache& pairs) {
        return cf::detectContacts(t,x,faces,edges,.01273,.0005,false,{},false,&pairs,nullptr,.85,1e-7,nullptr,true);
    };
    require(gather(cache).candidates.empty(), "The body is already in range");
    for (uint32_t v = 0; v < 6; ++v) x.x[v] += .0002;
    require(gather(cache).candidates.empty(), "Sliding brought the body into range");
    for (const auto& bucket : cache.buckets)
        require(bucket.faces.ids.empty() && bucket.edges.ids.empty(),
                "Sewing kept the distant surface in the contact list");

    // The shorter list must be refreshed before half a radius of travel.
    for (uint32_t v = 0; v < 6; ++v) x.z[v] = .0085;
    auto retained = gather(cache);
    cf::CandidateCache fresh;
    sameBounds(gather(fresh),retained);
}

static void sewingNearAndFarSurfaces()
{
    // A near surface and two just beyond the radius. The wider list still
    // saves searches while sewing because the travel limit is four times larger.
    MovingCloth cloth;
    cloth.triangle(flat(0));
    cloth.triangle(flat(0,4));
    auto& t = cloth.topology;
    auto& x = cloth.positions;
    for (double z : {-.008,-.014,-.015})
    {
        cf::MeshInput surface;
        surface.positions = flat(z);
        surface.triangles = {{0,1,2}};
        surface.solid = true;
        t.add(surface,false,x,cloth.rest);
    }
    t.stitched = {{0,3},{3,0}};
    t.meshes[0].bodySkinOffset = .0025;
    t.cook();
    cf::Bvh faces, edges;
    faces.build(t,x,false);
    edges.build(t,x,true);
    cf::CandidateCache cache;
    auto gather = [&] {
        return cf::detectContacts(t,x,faces,edges,.01273,.0005,false,{},false,&cache,nullptr,.85);
    };
    require(!gather().candidates.empty(), "No close surface to sew against");
    for (uint32_t v = 0; v < 6; ++v) x.x[v] += .004;
    gather();
    require(cache.anchor.x[0] != x.x[0], "Ordinary body contact shortened the sewing margin");
}

static void partlyLockedFace()
{
    // A locked tip lies above a face, far from its one free corner.
    cf::MeshInput cloth;
    cloth.positions = {{0,.012,.0003},{-.01,.010,.008},{.01,.010,.008},
                       {-.05,0,0},{.05,0,0},{0,.06,0}};
    cloth.rest = {{0,-.001,0},{-.01,-.009,0},{.01,-.009,0},
                  {-.05,0,0},{.05,0,0},{0,.06,0}};
    cloth.triangles = {{0,1,2},{3,4,5}};
    cloth.locked = {1,1,1,1,1,0};
    cloth.halfThickness = .0003;
    cf::Topology t;
    cf::Soa3 x, rest;
    t.add(cloth,true,x,rest);
    t.cook();
    cf::Bvh faces, edges;
    faces.build(t,x,false);
    edges.build(t,x,true);
    auto direct = cf::detectContacts(t,x,faces,edges,.006);
    cf::appendRestNearSelfBounds(t,x,faces,edges,direct);
    require(direct.candidates.size() == 1 && direct.candidates[0].type == cf::PairType::VertexFace &&
            direct.candidates[0].a == 0 && direct.candidates[0].b == 1, "Missing the tip above the face");
    cf::ContactExecutor reverse = [](uint32_t begin,uint32_t end,const auto& work) {
        while (end > begin) work(--end);
    };
    for (bool combined : {false,true})
    {
        cf::CandidateCache cache;
        auto batch = cf::detectContacts(t,x,faces,edges,.006,.0005,false,reverse,false,&cache,nullptr,.85,1e-7,nullptr,combined);
        if (!combined) cf::appendRestNearSelfBounds(t,x,faces,edges,batch,reverse,&cache);
        sameBounds(direct,batch);
        cf::PreparedDat bounds;
        bounds.prepare(t,x,batch,.85);
        const double fraction = bounds.fraction(5,x.get(5),{0,0,.002});
        require(.0003 > .2*.002*fraction, "The free corner pulled the face through the locked tip");
    }
}

static void fusedRestSearch()
{
    cf::MeshInput input;
    input.positions=flat(0);auto upper=flat(.002);
    input.positions.insert(input.positions.end(),upper.begin(),upper.end());
    input.rest=flat(0);auto rest=flat(0);input.rest.insert(input.rest.end(),rest.begin(),rest.end());
    input.triangles={{0,1,2},{3,4,5}};
    cf::Topology t;cf::Soa3 x,r;t.add(input,true,x,r);t.cook();
    cf::Bvh faces,edges;faces.build(t,x,false);edges.build(t,x,true);
    cf::CandidateCache cache;
    auto reference=cf::detectContacts(t,x,faces,edges,.02,.0005,false,{},false,&cache);
    cf::appendRestNearSelfBounds(t,x,faces,edges,reference);
    auto fused=cf::detectContacts(t,x,faces,edges,.02,.0005,false,{},false,&cache,nullptr,0,cf::separationEpsilon,nullptr,true);
    sameBounds(reference,fused);

    // Two panels approach while a stitch closes. Their other corners still
    // need geometric bounds, even though there is no repulsion at rest.
    t.stitched={{0,3},{3,0}};
    for(uint32_t v=3;v<6;++v)x.z[v]=.035;
    cf::ContactExecutor reverse=[](uint32_t begin,uint32_t end,const auto& work){
        while(end>begin)work(--end);
    };
    auto gather=[&] {
        return cf::detectContacts(t,x,faces,edges,.02,.0005,false,reverse,false,&cache,nullptr,.85);
    };
    cf::CandidateCache combinedCache;
    auto combined=[&] {
        return cf::detectContacts(t,x,faces,edges,.02,.0005,false,reverse,false,&combinedCache,nullptr,.85,1e-7,nullptr,true);
    };
    require(gather().candidates.empty(),"The panels already touch");
    require(combined().candidates.empty(),"The combined search reported distant panels");
    const auto anchor=cache.anchor;
    for(uint32_t v=0;v<6;++v)x.z[v]+=v<3?.009:-.009;
    auto retained=gather();
    require(cache.anchor.z==anchor.z,"Rebuilt a sewing search inside its margin");
    const auto ordinary=retained.candidates.size();
    cf::appendRestNearSelfBounds(t,x,faces,edges,retained,reverse,&cache);
    auto fresh=cf::detectContacts(t,x,faces,edges,.02,.0005,false,reverse);
    cf::appendRestNearSelfBounds(t,x,faces,edges,fresh,reverse);
    require(fresh.candidates.size()>ordinary,"No approaching rest neighbors");
    sameBounds(fresh,retained);
    sameBounds(fresh,combined());
    require(combinedCache.anchor.z==anchor.z,"The combined search discarded its sewing margin");

    // A locked panel can still be a rest neighbor of a moving panel.
    // Check both directions, including a locked query against a moving face.
    t.stitched.clear();
    for(uint32_t v=0;v<3;++v)t.vertexLocked[v]=1;
    faces.build(t,x,false);edges.build(t,x,true);
    auto held=gather();
    cf::appendRestNearSelfBounds(t,x,faces,edges,held,reverse,&cache);
    auto direct=cf::detectContacts(t,x,faces,edges,.02,.0005,false,reverse);
    cf::appendRestNearSelfBounds(t,x,faces,edges,direct,reverse);
    sameBounds(direct,held);
}

static void animationRestSearch()
{
    if (!cf::speedProfileEnabled())
        return; // The core suite enables these counters.
    for(bool animation:{false,true})
    {
        dbs_session s(1);
        const double xyz[]={0,0,1,.1,0,1,0,.1,1};
        const double metric[]={0,0,.1,0,0,.1};
        const uint32_t ids[]={0,1,2}, fabricIds[]={0};
        const uint8_t locked[3]{};
        const dbs_fabric fabric{3000,3000,25,0,.15,0,.0006};
        require(dbs_set_cloth(&s,xyz,xyz,locked,3,ids,metric,1,fabricIds,&fabric,1),s.message);
        const auto& calls=cf::speedTotals.calls;
        const auto before=calls[size_t(cf::SpeedKernel::RestNearBounds)].load();
        const auto gathers=calls[size_t(cf::SpeedKernel::ContactGather)].load();
        require(animation?dbs_start_animation(&s,0,-INFINITY,.02):dbs_start(&s,0,-INFINITY,.02),s.message);
        require(dbs_step(&s,1./120),s.message);
        require(calls[size_t(cf::SpeedKernel::ContactGather)].load()>gathers,"No contact search ran");
        require(calls[size_t(cf::SpeedKernel::RestNearBounds)].load()==before,
                "Unlocked static or animated cloth repeated the rest-near search");
    }
}

static void cachedClothCarry()
{
    dbs_session s(1);
    const double xyz[]={0,0,0,.1,0,0,0,.1,0,0,0,.004,.1,0,.004,0,.1,.004};
    const double rest[]={0,0,0,.1,0,0,0,.1,0,1,0,0,1.1,0,0,1,.1,0};
    const double metric[]={0,0,.1,0,0,.1,0,0,.1,0,0,.1};
    const uint32_t ids[]={0,1,2,3,4,5}, fabrics[]={0,0};
    const uint8_t locked[]={1,1,1,0,0,0};
    const dbs_fabric fabric{3000,3000,25,0,.15,0,.0006};
    require(dbs_set_cloth(&s,xyz,rest,locked,6,ids,metric,2,fabrics,&fabric,1),s.message);
    require(dbs_set_outfit(&s)&&dbs_set_animation_obstacles(&s),s.message);
    require(dbs_start_animation(&s,0,-INFINITY,.02),s.message);
    auto targets=readPoints(xyz,6);
    for(uint32_t v=0;v<3;++v)targets[v].z+=.01;
    double frozen[18];
    for(uint32_t v=0;v<6;++v)for(unsigned k=0;k<3;++k)frozen[3*v+k]=targets[v][k];
    require(dbs_animation_pose(&s,nullptr,0,frozen),s.message);
    double result[18];require(dbs_positions(&s,result),s.message);
    for(uint32_t v=0;v<6;++v)
        require(std::abs(result[3*v+2]-(v<3?.01:.014))<1e-14,
                "Cached cloth must carry its upper garment even without a moving body.");
}

// A large triangle rests 3 microns above the middle of a cached tent. Its
// corners follow the tent's still hem while the peak rises.
static void cachedClothSeparation()
{
    const double xyz[]={-.05,-.05,0,.05,-.05,0,.05,.05,0,-.05,.05,0,0,0,.01,
                        -.04,-.04,.010003,.04,-.04,.010003,0,.05,.010003,
                        -.04,-.04,.010006,.04,-.04,.010006,0,.05,.010006};
    double rest[33];std::copy(xyz,xyz+33,rest);
    for(uint32_t v=5;v<11;++v){rest[3*v]+=v<8?1:2;rest[3*v+2]=0;}
    const uint32_t ids[]={0,1,4,1,2,4,2,3,4,3,0,4,5,6,7,8,9,10}, fabrics[6]{};
    const uint8_t locked[]={1,1,1,1,1,0,0,0,1,1,1};
    std::vector<double> metric;
    for(uint32_t f=0;f<6;++f)
        for(unsigned k=0;k<3;++k)for(unsigned a=0;a<2;++a)metric.push_back(rest[3*ids[3*f+k]+a]);
    const dbs_fabric fabric{3000,3000,25,0,.15,0,.0006};
    for(const bool trapped:{false,true})
    {
        dbs_session s(1);
        const uint32_t points=trapped?11:8, faces=trapped?6:5;
        require(dbs_set_cloth(&s,xyz,rest,locked,points,ids,metric.data(),faces,fabrics,&fabric,1),s.message);
        require(dbs_set_outfit(&s)&&dbs_set_animation_obstacles(&s),s.message);
        require(dbs_start_animation(&s,0,-INFINITY,.02),s.message);
        double pose[33];std::copy(xyz,xyz+33,pose);
        pose[14]+=.0001;
        const bool moved=dbs_animation_pose(&s,nullptr,0,pose);
        if(trapped)
        {
            require(!moved&&s.message.find("cannot move safely")!=std::string::npos,
                    "Cloth trapped between crossing cached garments must refuse.");
            continue;
        }
        require(moved,s.message);
        double result[33];require(dbs_positions(&s,result),s.message);
        std::string why;
        require(cf::validateSeed(s.scene.topology,s.scene.positions,why,1),why);
        const double above=.5*(.5*(result[17]+result[20])+result[23]); // near enough over the peak
        require(above>.0101&&above<.0103&&result[14]==pose[14],"The upper cloth did not stay on the rising cached cloth.");
    }
}

// A collar fold from the 15 mm jacket. Opening its layer gap used to
// fold two jacket triangles through each other.
static void cachedLayerStart()
{
    dbs_session s(1);
    const double xyz[]={-0.177636817098,0.052508447319,1.466247081757,
        -0.177336990833,0.067452616990,1.464577436447,
        -0.176589697599,0.081717886031,1.460097193718,
        -0.173763558269,0.094226755202,1.452398896217,
        -0.166040122509,0.069753646851,1.467549085617,
        -0.164866030216,0.094082206488,1.462692141533,
        -0.182794377208,0.064553968608,1.457596778870,
        -0.182086870074,0.098684959114,1.434176445007,
        -0.181305006146,0.080304011703,1.453063011169,
        -0.179406061769,0.095747873187,1.447528004646,
        -0.179147064686,0.109737336636,1.441707968712,
        -0.177635446191,0.111071094871,1.441523790359,
        -0.175911366940,0.059278786182,1.468766331673,
        -0.175389900804,0.075437121093,1.465240597725,
        -0.173988744617,0.090602263808,1.459911227226,
        -0.169642820954,0.107752114534,1.430463790894};
    const double rest[]={0.488236144185,0.230932861567,0.000000000000,
        0.487208873034,0.216062083840,0.000000000000,
        0.486437812448,0.201175823808,0.000000000000,
        0.485921949148,0.186278536916,0.000000000000,
        0.475304752588,0.216080576181,0.000000000000,
        0.472946107388,0.191600263119,0.000000000000,
        3.667500082403,0.172187380493,0.000000000000,
        3.660000078380,0.133216235787,0.000000000000,
        3.660000078380,0.159197006375,0.000000000000,
        3.652500074357,0.146206621081,0.000000000000,
        3.667500082403,0.120225861669,0.000000000000,
        3.645000081509,0.133216235787,0.000000000000,
        3.659485384822,0.184533778578,0.000000000000,
        3.652098659426,0.171477869153,0.000000000000,
        3.645201839507,0.158612675965,0.000000000000,
        3.652500074357,0.120225861669,0.000000000000};
    const uint32_t faces[]={3,2,5,1,0,4,10,7,15,9,11,7,14,9,8,13,14,8,12,13,6};
    const uint32_t fabrics[7]{};
    const uint8_t locked[]={1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0};
    const int32_t layers[]={-1000,-1000,-999,-999,-999,-999,-999};
    std::vector<double> metric;
    for(uint32_t f=0;f<7;++f)
        for(unsigned k=0;k<3;++k)for(unsigned a=0;a<2;++a)metric.push_back(rest[3*faces[3*f+k]+a]);
    const dbs_fabric fabric{3000,3000,25,.0000055,.12,.3,.0004};
    require(dbs_set_cloth(&s,xyz,rest,locked,16,faces,metric.data(),7,fabrics,&fabric,1),s.message);
    require(dbs_set_outfit(&s)&&dbs_set_animation_obstacles(&s)&&dbs_set_layers(&s,layers,7),s.message);
    const bool started=dbs_start_animation(&s,-9.81,-INFINITY,.0054);
    auto before=s.scene.positions;
    for(uint32_t v=0;v<16;++v)before.set(s.scene.particle(s.clothMesh,v),{xyz[3*v],xyz[3*v+1],xyz[3*v+2]});
    std::string why;
    require(cf::validateSeed(s.scene.topology,before,why,1),"The worn collar must start clear: "+why);
    require(started,s.message);
    require(cf::validateSeed(s.scene.topology,s.scene.positions,why,1),why);
    require(DesignBlender::validCarryPath(s.scene,before,s.scene.positions),"Opening the collar crossed its cloth");
    for(uint32_t v=0;v<6;++v)
        require(s.scene.positions.get(s.scene.particle(s.clothMesh,v))==before.get(s.scene.particle(s.clothMesh,v)),
                "Starting the jacket changed the cached shirt");
}

static void cachedLayerArrangement()
{
    dbs_session s(1);
    const double xyz[]={-.1,-.1,0,.1,-.1,0,0,.1,0,-.08,-.08,-.001,.08,-.08,-.001,0,.08,-.001};
    const double rest[]={-.1,-.1,0,.1,-.1,0,0,.1,0,.92,-.08,0,1.08,-.08,0,1,.08,0};
    const double metric[]={-.1,-.1,.1,-.1,0,.1,.92,-.08,1.08,-.08,1,.08};
    const uint32_t faces[]={0,1,2,3,4,5}, fabrics[2]{};
    const uint8_t locked[]={1,1,1,0,0,0};
    const int32_t layers[]={-1000,-999};
    const dbs_fabric fabric{3000,3000,25,.0000055,.12,.3,.0004};
    require(dbs_set_cloth(&s,xyz,rest,locked,6,faces,metric,2,fabrics,&fabric,1),s.message);
    require(dbs_set_outfit(&s)&&dbs_set_animation_obstacles(&s)&&dbs_set_layers(&s,layers,2),s.message);
    require(dbs_start_animation(&s,0,-INFINITY,.04),s.message);
    double result[18];require(dbs_positions(&s,result),s.message);
    for(uint32_t v=0;v<6;++v)
        require(v<3?result[3*v+2]==0:result[3*v+2]>0,
                "Arrange an unworn upper layer above the cached cloth before starting");
}

// Cloth riding on a cached garment at rest must not be held back in the world.
static void cachedClothSettling()
{
    dbs_session s(1);
    const double xyz[]={0,0,0,.1,0,0,0,.1,0,0,0,.05,.1,0,.05,0,.1,.05};
    const double rest[]={0,0,0,.1,0,0,0,.1,0,1,0,0,1.1,0,0,1,.1,0};
    const double metric[]={0,0,.1,0,0,.1,0,0,.1,0,0,.1};
    const uint32_t ids[]={0,1,2,3,4,5}, fabrics[]={0,0};
    const uint8_t locked[]={1,1,1,0,0,0};
    const dbs_fabric fabric{3000,3000,25,0,.15,0,.0006};
    require(dbs_set_cloth(&s,xyz,rest,locked,6,ids,metric,2,fabrics,&fabric,1),s.message);
    require(dbs_set_outfit(&s)&&dbs_set_animation_obstacles(&s),s.message);
    require(dbs_start_animation(&s,0,-INFINITY,.02),s.message);
    const auto v=s.scene.particle(s.clothMesh,3);
    for(auto k:s.scene.topology.colors.ids)s.scene.velocity.set(k,{.02,0,0});
    double pose[18];std::copy(xyz,xyz+18,pose);
    for(unsigned step=0;step<5;++step)
    {
        for(uint32_t k=0;k<3;++k)pose[3*k]+=.02/120;
        require(dbs_animation_pose(&s,nullptr,0,pose)&&dbs_step(&s,1./120),s.message);
    }
    require(s.scene.velocity.get(v).x>.0175,"Cloth over a moving cached garment was held back: "+std::to_string(s.scene.velocity.get(v).x));
}

static void retainedBroadMargin()
{
    MovingCloth cloth;
    cloth.triangle(flat(0));
    cloth.triangle(flat(.035));
    auto& t=cloth.topology;auto& x=cloth.positions;
    t.outfit=true;
    t.cook();cf::Bvh faces,edges;faces.build(t,x,false);edges.build(t,x,true);
    cf::CandidateCache cache;
    auto before=cf::detectContacts(t,x,faces,edges,.02,.0005,false,{},false,&cache);
    require(before.candidates.empty(),"The separated surfaces already own near pairs");
    auto anchor=cache.anchor;
    for(uint32_t v=0;v<6;++v)x.set(v,x.get(v)+cf::Vec3{0,0,v<3?.009:-.009});
    auto retained=cf::detectContacts(t,x,faces,edges,.02,.0005,false,{},false,&cache);
    require(cache.anchor.z==anchor.z,"A safe broad margin was rebuilt before being spent");
    auto fresh=cf::detectContacts(t,x,faces,edges,.02);
    require(!retained.candidates.empty()&&retained.candidates.size()==fresh.candidates.size(),
            "Two moving surfaces entered contact outside the retained broad search");
    for(size_t i=0;i<fresh.candidates.size();++i){const auto& a=retained.candidates[i];const auto& b=fresh.candidates[i];
        require(a.type==b.type&&a.a==b.a&&a.b==b.b&&a.distance==b.distance&&a.gap==b.gap,
                "Retained broad search changed a near pair");}
    t.outfit=false;
    cf::CandidateCache legacyCache;
    cf::detectContacts(t,x,faces,edges,.02,.0005,false,{},false,&legacyCache);
    auto legacyAnchor=legacyCache.anchor;
    for(uint32_t v=0;v<6;++v)x.set(v,x.get(v)+cf::Vec3{0,0,.003});
    cf::detectContacts(t,x,faces,edges,.02,.0005,false,{},false,&legacyCache);
    require(legacyCache.anchor.z!=legacyAnchor.z,"Single garments changed their retained search margin");
    MovingCloth fixed;
    fixed.triangle(flat(0));fixed.triangle(flat(.1),{0,0,-.2});
    for(uint32_t v=0;v<3;++v)fixed.topology.vertexLocked[v]=1;
    require(fixed.limit(),"A fast moving triangle missed locked cloth");
    require(fixed.fractions[3]<.5,"Fast collision checking let cloth through a locked triangle");
    cf::Bvh fixedEdges;fixedEdges.build(fixed.topology,fixed.positions,true);
    cf::CandidateCache fixedCache;
    cf::detectContacts(fixed.topology,fixed.positions,fixed.tree,fixedEdges,.02,.0005,false,{},false,&fixedCache,nullptr,.85);
    auto fixedAnchor=fixedCache.anchor;
    fixed.positions.set(0,fixed.positions.get(0)+cf::Vec3{0,0,.0001});
    cf::detectContacts(fixed.topology,fixed.positions,fixed.tree,fixedEdges,.02,.0005,false,{},false,&fixedCache,nullptr,.85);
    require(fixedCache.anchor.z!=fixedAnchor.z,"Moving frozen animation cloth reused a fixed-geometry proof");
}

static void steamOutfitRest()
{
    require(dbs_version()==44,"Expected solver library version 44");
    for(bool still : {false,true})
    {
        dbs_session s(1);
        const double xyz[]={-1,-1,0, 1,-1,0, 0,1,0, -1,-1,.026, 1,-1,.026, 0,1,.026};
        const double rest[]={-1,-1,0, 1,-1,0, 0,1,0, 3,-1,0, 5,-1,0, 4,1,0};
        const double metric[]={-1,-1, 1,-1, 0,1, -1,-1, 1,-1, 0,1};
        const uint32_t faces[]={0,1,2,3,4,5}, fabrics[]={0,0};
        const uint8_t locked[]={uint8_t(still),uint8_t(still),uint8_t(still),0,0,0};
        const dbs_fabric fabric={3000,3000,25,.000006,.1,.3,.0006};
        require(dbs_set_cloth(&s,xyz,rest,locked,6,faces,metric,2,fabrics,&fabric,1),s.message);
        require(dbs_set_outfit(&s)&&dbs_start(&s,0,-INFINITY,.02),s.message);
        auto& scene=s.scene;
        cf::Bvh faceBvh,edgeBvh;
        faceBvh.build(scene.topology,scene.positions,false);edgeBvh.build(scene.topology,scene.positions,true);
        cf::CandidateCache cache;
        cf::detectContacts(scene.topology,scene.positions,faceBvh,edgeBvh,.02,
                           .0005,false,{},false,&cache);
        require(cache.valid,"The outfit search was not cached");
        scene.dynamicWarmStartSteps=7;
        double scales[]={.9,.8};
        require(dbs_set_triangle_rest_scales(&s,scales,2,.025),s.message);
        require(scales[0]==(still?1:.999)&&scales[1]==.999,"Steam changed a locked triangle's rest size");
        require(scene.dynamicWarmStartSteps==0,"Steam retained settling state from the previous rest size");
        require(scene.topology.outfit&&scene.queryRadius==.015,"Steam lost the outfit search profile");
        if(still)
        {
            scales[0]=.9;scales[1]=.999;
            scene.dynamicWarmStartSteps=7;
            cf::detectContacts(scene.topology,scene.positions,faceBvh,edgeBvh,.015,
                               .0005,false,{},false,&cache);
            require(dbs_set_triangle_rest_scales(&s,scales,2,.025),s.message);
            require(scene.dynamicWarmStartSteps==7&&scales[0]==1,"Locked Steam rebuilt the solver's rest data");
            continue;
        }
        cf::detectContacts(scene.topology,scene.positions,faceBvh,edgeBvh,.015,
                           .0005,false,{},false,&cache);
        const auto anchor=cache.anchor;
        for(uint32_t v=0;v<6;++v)
            scene.positions.set(v,scene.positions.get(v)+cf::Vec3{0,0,v<3?.00675:-.00675});
        const auto retained=cf::detectContacts(scene.topology,scene.positions,faceBvh,edgeBvh,.015,
                                               .0005,false,{},false,&cache);
        const auto fresh=cf::detectContacts(scene.topology,scene.positions,faceBvh,edgeBvh,.015);
        require(cache.anchor.z==anchor.z,"Steam lost the 2q outfit search band");
        require(!retained.candidates.empty()&&retained.candidates.size()==fresh.candidates.size(),
                "The outfit search missed contacts after Steam changed rest sizes");
    }
}

static void contactReserve()
{
    MovingCloth cloth;
    cloth.triangle(flat(0));
    auto& t = cloth.topology;
    t.cook();
    cf::ContactBatch batch;
    for (auto type : {cf::PairType::VertexFace, cf::PairType::EdgeEdge})
    {
        cf::DatPair pair(t,batch,{type,0,0,0,0});
        double minus;
        const double gap = pair.gap({.006,.003,0,.001},minus);
        require(std::abs(gap-(type == cf::PairType::VertexFace ? .003 : .002)) < 1e-12,"Wrong support gap");
        require(pair.reserve(t,batch,gap)==0,"Same-sheet contact kept an inactive reserve");
        batch.keepZeroGapReserve = true;
        require(pair.reserve(t,batch,cf::separationEpsilon)==cf::separationEpsilon*.1,
                "A small gap lost its relative separation reserve");
        batch.keepZeroGapReserve = false;
    }
}

static void lockedContacts()
{
    cf::Topology t;
    cf::Soa3 x, rest;
    cf::MeshInput cloth;
    cloth.positions = flat(0);
    cloth.triangles = {{0,1,2}};
    cloth.locked = {1,1,1};
    t.add(cloth,true,x,rest);
    // An immutable crossing needs neither a search result nor a constraint.
    cloth.positions = {{0,-.5,-.1},{0,.5,-.1},{0,0,.1}};
    t.add(cloth,true,x,rest);
    t.cook();
    cf::Bvh faces, edges;
    faces.build(t,x,false);edges.build(t,x,true);
    uint32_t visits=0;
    cf::Aabb box;for(uint32_t v=0;v<x.size();++v)box.add(x.get(v));
    faces.query(box,[&](uint32_t){++visits;},true);
    require(visits==0,"Locked triangles were searched as moving cloth");
    auto batch=cf::detectContacts(t,x,faces,edges,.02);
    require(batch.candidates.empty()&&batch.contacts.empty(),"Locked pairs created constraints");
    cf::appendRestNearSelfBounds(t,x,faces,edges,batch);
    require(batch.candidates.empty(),"Locked pairs created rest-near constraints");
    std::string why;
    require(cf::validateRuntimeSurface(t,x,why),"Locked crossings failed validation: "+why);
    // Keep collisions on both sides of the fixed/moving boundary.
    cloth.positions = flat(.001);
    cloth.locked = {0,0,0};
    t.add(cloth,true,x,rest);t.cook();
    faces.build(t,x,false);edges.build(t,x,true);
    batch=cf::detectContacts(t,x,faces,edges,.02);
    require(!batch.contacts.empty(),"Moving cloth lost contacts with locked triangles");
    for(const auto& pair:batch.candidates)
        require(pair.type==cf::PairType::VertexFace?
            t.movingVertex(pair.a)||t.movingFace(pair.b):t.movingEdge(pair.a)||t.movingEdge(pair.b),
            "An all-locked candidate survived gathering");
}

int main()
{
    try
    {
        partlyLockedFace();
        sewingAboveBody();
        sewingNearAndFarSurfaces();
        fusedRestSearch();
        animationRestSearch();
        cachedClothCarry();
        cachedClothSeparation();
        cachedLayerStart();
        cachedLayerArrangement();
        cachedClothSettling();
        retainedBroadMargin();
        steamOutfitRest();
        lockedContacts();
        contactReserve();
        localImpactAndRecheck();
        edgeImpact();
        returnedInsideBound();
        clearMotion();
        contactChain(10);
        contactChain(24);
        translationScope();
        oneSolvePerStep();
        translatedBodyBound();
        std::cout << "Cloth motion bounds passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
