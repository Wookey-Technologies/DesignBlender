// SPDX-License-Identifier: Apache-2.0
// Changed for DesignBlender: see native/README.md.
// Own scheduling/state/execution. Attributed kernels in FabricModel/OgcContact.
#include "VbdScene.h"
#include "BodyContactField.h"
#include "BodyContactField.h"
#include "RecoveryWorkBudget.h"
#include "SpeedProfile.h"
#include "AnalyticCapsules.h"
#include "PlacementSize.h"
#include "../fast_cloth.h" // DesignBlender: guard travel beyond the cloth query ball.
#include "../cloth_translation.h"
#include <map>
#include <Eigen/SparseCholesky>
#include <Eigen/SVD>
#include <Eigen/LU>
namespace SansarClothFit {
struct VbdScene::StaticCache {
    Eigen::SparseMatrix<double> matrix;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>,Eigen::Lower> factor;
    std::vector<uint64_t> pattern;
    std::vector<int> contributionSlots;
    std::vector<std::pair<uint32_t,uint32_t>> entries;
    std::vector<uint32_t> active;
    Csr participation;
    unsigned reuse = 0;
};
static void floorContactBlock(Vec3 pos, Vec3 prev, double floorZ, double gap, double friction,
                              double supportArea, double dt, double k, Vec3& force, Mat3& h) {
    const double d = pos.z - floorZ;
    if (d >= gap) return;
    const double effective = std::max(d, separationEpsilon);
    const double tau = gap * .5;
    const double ks = k * supportArea;
    const double repulsion = effective >= tau ? ks * (gap - effective) : ks * tau * tau / effective;
    const double curvature = effective >= tau ? ks : ks * tau * tau / (effective * effective);
    force.z += repulsion;
    h.a[2][2] += curvature;
    if (friction > 0) {
        const Vec3 tangent{pos.x - prev.x, pos.y - prev.y, 0};
        const double eps = std::max(dt * .0001, 1e-9);
        const double den = std::sqrt(dot(tangent, tangent) + eps * eps);
        const double scale = friction * repulsion / den;
        force.x -= tangent.x * scale;
        force.y -= tangent.y * scale;
        const double invDen2 = scale / (den * den);
        h.a[0][0] += scale - tangent.x * tangent.x * invDen2;
        h.a[1][1] += scale - tangent.y * tangent.y * invDen2;
        const double off = -tangent.x * tangent.y * invDen2;
        h.a[0][1] += off;
        h.a[1][0] += off;
    }
}
static void validateTrajectoryShape(const BodyTrajectory& path,size_t n) {
    for(const auto* points:{&path.seed,&path.target,&path.nearestCore,&path.handoffPositions})
        if(!points->x.empty()||!points->y.empty()||!points->z.empty())points->validate(n);
    if(path.enabled){path.seed.validate(n);path.target.validate(n);}
}
std::vector<Vec3> VbdScene::expand(uint32_t mesh, const Soa3& values) const {
    values.validate(positions.size());std::vector<Vec3> result;
    const auto& mapping=particleMaps.at(mesh).originalToParticle;
    for(size_t i=0;i<mapping.size();++i)
        result.push_back(mapping[i]==invalidId?meshSources.at(mesh).positions[i]:values.get(mapping[i]));
    return result;
}
// Ordinary seams weld edge points together. Interior lines stay on their own sheets.
static bool weldable(const SeamChain& c) {return !c.permanent&&c.a.size()==c.b.size()&&!c.a.empty();}
// Whether an open line becomes a loop once `same` points are one, as around a cuff.
template<class Same>
static bool closesOnItself(const SeamChain& c,const Same& same) {
    return c.pairedSamples&&!c.closed&&c.a.size()==c.b.size()&&c.a.size()>3&&
        same(c.a.front(),c.a.back())&&same(c.b.front(),c.b.back());
}
static void markSewnEnds(std::vector<SeamChain>& chains,size_t points) {
    if(std::none_of(chains.begin(),chains.end(),[](const auto& c){return c.permanent&&!c.closed;}))return;
    std::vector<uint32_t> parent(points);
    for(uint32_t i=0;i<parent.size();++i)parent[i]=i;
    auto root=[&](uint32_t v){while(parent[v]!=v){parent[v]=parent[parent[v]];v=parent[v];}return v;};
    // Cooking refuses missing points afterwards, by name.
    for(const auto& c:chains)for(auto* side:{&c.a,&c.b})for(auto v:*side)if(v>=points)return;
    for(const auto& c:chains)if(weldable(c))for(size_t i=0;i<c.a.size();++i)parent[root(c.a[i])]=root(c.b[i]);
    for(auto& c:chains)c.endsSewn=c.permanent&&closesOnItself(c,[&](uint32_t a,uint32_t b){return root(a)==root(b);});
}
uint32_t VbdScene::addMesh(const MeshInput& input, bool active, bool closeLegacySeams) {
    auto source=input;
    if(!source.solid)markSewnEnds(source.seams,source.positions.size());
    if(!source.triangleFabrics.empty()) {
        if(source.triangleFabrics.size()!=source.triangles.size()||source.charts.empty()||!source.calibratedFabric)
            throw std::runtime_error("triangle fabrics require one grain chart per triangle");
        for(const auto& fabric:source.triangleFabrics)fabric.validate();
    }
    // Validate the authored topology before any compaction or scene mutation.
    Topology admittedTopology;Soa3 admittedPositions,admittedRest;
    bool surfaceConstruction=false;
    admittedTopology.add(source,active,admittedPositions,admittedRest);
    if(!source.seams.empty()) {SeamModel validation;validation.chains=source.seams;
        // Frozen garments are sewn with the same authored boundary contract.
        admittedTopology.meshes[0].active=1;validation.cook(admittedTopology,admittedRest,admittedPositions);
        for(const auto& stitch:validation.stitches)if(stitch.side!=0){double error=0;
            for(const auto& row:surfaceStitchRows(stitch,admittedPositions,1))error+=row.residual*row.residual;
            surfaceConstruction|=error>constructionWeldTolerance*constructionWeldTolerance;}
        source.seams=std::move(validation.chains);}
    MeshInput m=source;ParticleMap mapping;mapping.originalTriangles=source.triangles;
    std::vector<uint32_t> parent(source.positions.size());
    for(uint32_t i=0;i<parent.size();++i)parent[i]=i;
    auto root=[&](uint32_t v){while(parent[v]!=v){parent[v]=parent[parent[v]];v=parent[v];}return v;};
    bool construct=false;
    if(fitSewnSeams&&active&&!source.solid)for(const auto& chain:source.seams)if(weldable(chain))
        for(size_t i=0;i<chain.a.size();++i)
            construct|=length(source.positions[chain.a[i]]-source.positions[chain.b[i]])>coincidentSeamTolerance;
    if(fitSewnSeams&&active&&!source.solid)construct|=surfaceConstruction;
    const bool preclose=closeLegacySeams && construct &&
        std::all_of(source.seams.begin(),source.seams.end(),[&](const SeamChain& chain) {
            return chain.pairedSamples && chain.gap==0 && weldable(chain);
        });
    if(preclose)construct=false;
    if(fitSewnSeams&&!construct&&!source.solid)for(const auto& chain:source.seams)if(weldable(chain))
        for(size_t i=0;i<chain.a.size();++i){auto a=chain.a[i],b=chain.b[i];
            if(a>=parent.size()||b>=parent.size())throw std::runtime_error("weld outside garment");
            auto ra=root(a),rb=root(b);if(ra!=rb){parent[std::max(ra,rb)]=std::min(ra,rb);++mapping.weldedPairs;}}
    std::vector<uint32_t> compact(parent.size(),invalidId),counts;
    m.positions.clear();m.rest.clear();m.pins.clear();m.locked.clear();
    for(uint32_t i=0;i<parent.size();++i){auto r=root(i);if(compact[r]==invalidId){compact[r]=checkedIndex(m.positions.size());
            m.positions.push_back({});m.rest.push_back({});m.pins.push_back(0);m.locked.push_back(0);counts.push_back(0);}
        auto v=compact[r];mapping.originalToParticle.push_back(v);++counts[v];
        m.positions[v]+=source.positions[i];
        // Panels have unrelated rest charts. An average of them is no real place
        // and can collapse a whole seam, so a weld keeps its first panel's rest.
        if(counts[v]==1)m.rest[v]=source.rest.empty()?source.positions[i]:source.rest[i];
        m.pins[v]=std::max(m.pins[v],source.pins.empty()?0:source.pins[i]);
        m.locked[v]|=!source.locked.empty()&&source.locked[i];}
    for(uint32_t v=0;v<counts.size();++v)m.positions[v]=m.positions[v]/counts[v];
    for(auto& tri:m.triangles)for(auto& v:tri)v=mapping.originalToParticle[v];
    m.seams.clear();
    for(auto chain:source.seams){if(fitSewnSeams&&!construct&&!source.solid&&weldable(chain))continue;
        for(auto* side:{&chain.a,&chain.b})for(auto& v:*side){if(v>=parent.size())throw std::runtime_error("seam outside garment");v=mapping.originalToParticle[v];}
        // A sewn-on line, such as a cuff's, closes on itself once its ends are
        // welded. Keep their shared point once, as for a line drawn as a loop.
        if(mapping.weldedPairs&&closesOnItself(chain,[](uint32_t a,uint32_t b){return a==b;})){
            chain.closed=chain.closedByWeld=true;chain.a.pop_back();chain.b.pop_back();}
        m.seams.push_back(std::move(chain));}
    if(fitSewnSeams&&!construct&&!source.solid)for(const auto& chain:m.seams){
        if(chain.permanent)continue;
        // Place the gathered (more densely sampled) boundary on its authored
        // arclength targets before contact/recovery can observe the garment.
        const auto& gathered=chain.a.size()>=chain.b.size()?chain.a:chain.b;
        const auto& target=chain.a.size()>=chain.b.size()?chain.b:chain.a;
        auto parameters=[&](const auto& ids){std::vector<double> t(ids.size(),0);
            for(size_t i=1;i<ids.size();++i)t[i]=t[i-1]+length(m.rest[ids[i]]-m.rest[ids[i-1]]);
            if(ids.size()>1){if(t.back()<=1e-12)throw std::runtime_error("invalid gathered boundary");for(auto& u:t)u/=t.back();}return t;};
        auto a=gathered,b=target;if(chain.closed){a.push_back(a.front());b.push_back(b.front());}
        auto ta=parameters(a),tb=parameters(b);const auto before=m.positions;
        for(size_t i=0;i<gathered.size();++i){size_t j=b.size()==1?0:std::min<size_t>(std::upper_bound(tb.begin(),tb.end(),ta[i])-tb.begin(),tb.size()-1)-1;
            double u=b.size()==1?0:(ta[i]-tb[j])/(tb[j+1]-tb[j]);
            m.positions[gathered[i]]=b.size()==1?before[b[0]]:before[b[j]]*(1-u)+before[b[j+1]]*u;}
    }
    if(mapping.weldedPairs){
        std::map<std::pair<uint32_t,uint32_t>,double> angles;uint32_t e=0;
        std::map<std::pair<uint32_t,uint32_t>,std::vector<uint32_t>> originalEdges;
        for(auto t:source.triangles)for(unsigned k=0;k<3;++k)originalEdges[std::minmax(t[k],t[(k+1)%3])].push_back(t[(k+2)%3]);
        if(!source.foldAngles.empty()&&source.foldAngles.size()!=originalEdges.size())throw std::runtime_error("fold/edge count mismatch");
        for(auto edge:originalEdges){auto key=std::minmax(mapping.originalToParticle[edge.first.first],mapping.originalToParticle[edge.first.second]);
            // A newly joined boundary has no authored material fold. Sewing's
            // neutral hinge must survive the quotient; averaging disconnected
            // panel rest coordinates otherwise invents a crease at the weld.
            double angle=0;
            if(!source.foldAngles.empty())angle=source.foldAngles[e];
            else if(edge.second.size()==2){const auto& r=source.rest.empty()?source.positions:source.rest;
                angle=dihedral({r[edge.first.first],r[edge.first.second],r[edge.second[0]],r[edge.second[1]]});}
            ++e;
            if(mapping.originalToParticle[edge.first.first]>mapping.originalToParticle[edge.first.second])angle=-angle;
            auto inserted=angles.emplace(key,angle);
            if(!inserted.second&&std::abs(inserted.first->second-angle)>1e-8)throw std::runtime_error("conflicting welded fold angles");}
        m.foldAngles.clear();for(auto edge:angles)m.foldAngles.push_back(edge.second);
    }
    Diagnostic admitted{FitStatus::Preview,"","mesh admitted; cook required"};
    auto nextTopology=topology;auto nextPositions=positions,nextRest=rest;
    auto nextVelocity=velocity,nextTargets=pinTargets;
    auto young=meshYoung,density=meshDensity,strength=pinStrength;
    auto frames=pinFrames;
    auto buyerHard=pinBuyerHard;
    auto nextSeams=seams;
    auto fabrics=meshFabric;auto charts=faceCharts;auto present=chartPresent;auto folds=authoredFoldAngles;
    auto nextPanelRest=panelRest;auto maps=particleMaps;
    auto sources=meshSources;sources.push_back(source);
    uint32_t id;
    if(preclose) {
        // Check the welded opening before admitting a real body. Invalid
        // quotients still use ordinary constrained panel construction.
        try {
            id=nextTopology.add(m,active,nextPositions,nextRest);
            std::string reason;
            if(!validateSeed(nextTopology,nextPositions,reason,1,parallelFor))return addMesh(source,active);
        } catch(const std::runtime_error&) {
            return addMesh(source,active);
        }
    } else id=nextTopology.add(m,active,nextPositions,nextRest);
    const auto* arbitrary=nextTopology.arbitraryCollider(id);
    if(arbitrary) {
        mapping.originalTriangles.clear();
        for(auto f:arbitrary->faceOrdinals)mapping.originalTriangles.push_back(source.triangles[f]);
        std::fill(mapping.originalToParticle.begin(),mapping.originalToParticle.end(),invalidId);
        for(uint32_t i=0;i<arbitrary->vertexOrdinals.size();++i)
            mapping.originalToParticle[arbitrary->vertexOrdinals[i]]=nextTopology.meshes[id].vertexBegin+i;
    } else for(auto& v:mapping.originalToParticle)v+=nextTopology.meshes[id].vertexBegin;
    maps.push_back(std::move(mapping));
    if(!source.cornerRest.empty()&&source.cornerRest.size()!=source.triangles.size())throw std::runtime_error("corner rest count mismatch");
    size_t faces=arbitrary?arbitrary->faceOrdinals.size():source.triangles.size();
    for(size_t i=0;i<faces;++i){size_t f=arbitrary?arbitrary->faceOrdinals[i]:i;auto tri=source.triangles[f];std::array<Vec3,3> points;for(unsigned k=0;k<3;++k)
        points[k]=source.cornerRest.empty()?(source.rest.empty()?source.positions[tri[k]]:source.rest[tri[k]]):source.cornerRest[f][k];nextPanelRest.push_back(points);}
    fabrics.push_back(m.fabric);
    for(size_t i=0;i<faces;++i){size_t f=arbitrary?arbitrary->faceOrdinals[i]:i;charts.push_back(m.charts.empty()?TriangleChart{}:m.charts[f]);present.push_back(!m.charts.empty());}
    auto edgeCount=nextTopology.meshes[id].edgeEnd-nextTopology.meshes[id].edgeBegin;
    if(!m.foldAngles.empty()&&m.foldAngles.size()!=edgeCount)throw std::runtime_error("fold/edge count mismatch");
    for(uint32_t e=0;e<edgeCount;++e)folds.push_back(m.foldAngles.empty()?std::numeric_limits<double>::quiet_NaN():m.foldAngles[e]);
    if(active)for(auto chain:m.seams){for(auto* side:{&chain.a,&chain.b})for(auto& v:*side){
        if(v>=m.positions.size())throw std::runtime_error("seam vertex outside admitted mesh");v+=nextTopology.meshes[id].vertexBegin;}
        nextSeams.chains.push_back(std::move(chain));}
    young.push_back(m.calibratedFabric?std::sqrt(m.fabric.weft*m.fabric.warp):m.young);
    density.push_back(m.calibratedFabric?m.fabric.density:m.density);
    const auto range=nextTopology.meshes[id];
    for(uint32_t v=range.vertexBegin;v<range.vertexEnd;++v) {
        const auto i=arbitrary?arbitrary->vertexOrdinals[v-range.vertexBegin]:v-range.vertexBegin;
        nextVelocity.push({});nextTargets.push(m.positions[i]);
        strength.push_back(i < m.pins.size() ? m.pins[i] : 0);frames.push_back(PinFrame::Adjustable);buyerHard.push_back(0);
    }
    topology=std::move(nextTopology);positions=std::move(nextPositions);rest=std::move(nextRest);
    velocity=std::move(nextVelocity);pinTargets=std::move(nextTargets);pinStrength=std::move(strength);pinFrames=std::move(frames);pinBuyerHard=std::move(buyerHard);
    meshYoung=std::move(young);meshDensity=std::move(density);
    seams=std::move(nextSeams);
    meshFabric=std::move(fabrics);faceCharts=std::move(charts);chartPresent=std::move(present);authoredFoldAngles=std::move(folds);
    panelRest=std::move(nextPanelRest);particleMaps=std::move(maps);
    meshSources=std::move(sources);constructionPending_|=construct;topologyState.reset();
    quasiStatic=false;settleMetrics={};settleWindow.clear();frictionReference={};
    masses.clear();material.clear();trajectory={};captured=false;cooked=false;
    diagnostic=std::move(admitted);
    return id;
}
// Read each side in its own rest chart, even after the seam is welded.
BendMaterial VbdScene::sideMaterial(HingeSide side) const {
    auto [f,j]=side;
    const auto m=topology.faceMesh[f];
    if(!meshSources[m].calibratedFabric)return {meshSources[m].bending,0};
    const auto& fabrics=meshSources[m].triangleFabrics;
    const auto& fabric=fabrics.empty()?meshFabric[m]:fabrics[f-topology.meshes[m].faceBegin];
    const auto& chart=faceCharts[f].metric;
    return {fabric.rigidityAcross(chart[j]-chart[(j+1)%3]),fabric.buckling};
}
static std::array<HingeSide,2> hingeSides(const Topology& topology,uint32_t a,uint32_t b) {
    std::array<HingeSide,2> sides;
    unsigned count=0;
    for(uint32_t k=topology.faces.offsets[a];k<topology.faces.offsets[a+1];++k) {
        auto f=topology.faces.ids[k];auto tri=topology.face(f);
        for(unsigned j=0;j<3;++j)if(std::minmax(tri[j],tri[(j+1)%3])==std::minmax(a,b)){
            if(count==2)throw std::runtime_error("too many sides at bending hinge");
            sides[count++]={f,j};
        }
    }
    if(count!=2)throw std::runtime_error("missing face at bending hinge");
    return sides;
}
void VbdScene::rebuildMaterial() {
    cookElastics();
    material.resize(topology.faceA.size());
    masses.assign(positions.size(), 0);
    vertexAreas.assign(positions.size(), 0);
    for (uint32_t f = 0; f < topology.faceA.size(); ++f) {
        auto v = topology.face(f);
        uint32_t m = topology.faceMesh[f];
        if(topology.arbitraryCollider(m))continue; // Kinematic surfaces have no membrane or mass.
        auto rx=(particleMaps[m].weldedPairs||!meshSources[m].cornerRest.empty())?panelRest[f]:std::array<Vec3,3>{rest.get(v[0]),rest.get(v[1]),rest.get(v[2])};
        const auto& fabrics=meshSources[m].triangleFabrics;
        const auto& fabric=fabrics.empty()?meshFabric[m]:fabrics[f-topology.meshes[m].faceBegin];
        material[f] = chartPresent[f]?restTriangle(faceCharts[f],fabric):
            restTriangle(rx[0],rx[1],rx[2],meshYoung[m]);
        if(experimentalCollapseBarrier)material[f].collapseStiffness=.1*std::sqrt(material[f].c00*material[f].c11);
        for (auto i : v) {
            masses[i] += (fabrics.empty()?meshDensity[m]:fabric.density) * material[f].area / 3;
            vertexAreas[i] += material[f].area / 3;
        }
    }
    // Keep the uniform path's arithmetic; mixed density cannot recover area from mass.
    for(uint32_t v=0;v<masses.size();++v)if(meshSources[topology.vertexMesh[v]].triangleFabrics.empty())
        vertexAreas[v]=masses[v]/meshDensity[topology.vertexMesh[v]];
    rebuildPointMasses();
    for(auto mass:masses)if(!std::isfinite(mass))throw std::runtime_error("nonfinite accumulated mass");
    restAngles.assign(topology.edgeA.size(),0);bendWeights.assign(restAngles.size(),{});
    std::vector<std::pair<uint32_t,uint32_t>> participation;
    for(uint32_t e=0;e<topology.edgeA.size();++e) {
        if(topology.edgeOpp1[e]==invalidId||!topology.meshes[topology.edgeMesh[e]].active)continue;
        std::array<uint32_t,4> ids{topology.edgeA[e],topology.edgeB[e],topology.edgeOpp0[e],topology.edgeOpp1[e]};
        const auto m=topology.edgeMesh[e];
        std::array<Vec3,4> x{rest.get(ids[0]),rest.get(ids[1]),rest.get(ids[2]),rest.get(ids[3])};
        // Welded particles mix the rest of unrelated panels, which can make
        // this hinge degenerate, so it is only read where that cannot happen.
        const bool panels=particleMaps[m].weldedPairs||!meshSources[m].cornerRest.empty();
        const bool uniform=meshSources[m].triangleFabrics.empty()&&meshFabric[m].bendWarp==meshFabric[m].bendWeft;
        std::array<HingeSide,2> sides{};
        if(panels||!uniform)sides=hingeSides(topology,ids[0],ids[1]);
        BendMaterial fabric{meshSources[m].bending,0};
        if(meshSources[m].calibratedFabric)
            fabric=uniform?BendMaterial{meshFabric[m].bendWeft,meshFabric[m].buckling}:
                           joinedBend(sideMaterial(sides[0]),sideMaterial(sides[1]));
        double creaseLength=panels?0:length(x[1]-x[0]);
        if(std::isfinite(authoredFoldAngles[e]))restAngles[e]=authoredFoldAngles[e];
        else if(!panels||!meshSources[topology.edgeMesh[e]].foldAngles.empty())restAngles[e]=dihedral(x);
        double span,stiffness;
        if(!panels)stiffness=bendingWeight(x,fabric.rigidity,span);
        else {
            // Intrinsic edge lengths and dual areas belong to the two panels,
            // just like membrane rest. Quotient-coordinate averaging must not
            // change bending rigidity by shrinking either rest triangle.
            double area=0,lengthSquared=0;
            std::array<Vec3,4> panelHinge{};std::array<std::pair<uint32_t,uint32_t>,2> originalEdge{};
            std::array<Vec3,2> secondEdge{};
            for(unsigned side=0;side<2;++side) {
                auto [f,j]=sides[side];
                const auto tri=topology.face(f);
                const auto& r=panelRest[f];
                area+=.5*length(cross(r[1]-r[0],r[2]-r[0]));
                auto a=tri[j]==ids[0]?j:(j+1)%3,b=tri[j]==ids[0]?(j+1)%3:j;
                if(side==0){panelHinge[0]=r[a];panelHinge[1]=r[b];}else secondEdge={r[a],r[b]};
                panelHinge[2+side]=r[(j+2)%3];
                auto original=particleMaps[m].originalTriangles[f-topology.meshes[m].faceBegin];
                originalEdge[side]=std::minmax(original[a],original[b]);
                lengthSquared+=dot(r[j]-r[(j+1)%3],r[j]-r[(j+1)%3]);
            }
            if(area<=1e-16)throw std::runtime_error("invalid welded hinge panel support");
            stiffness=fabric.rigidity*(lengthSquared/2)/area;
            creaseLength=std::sqrt(lengthSquared/2);
            span=area/creaseLength;
            if(meshSources[topology.edgeMesh[e]].foldAngles.empty())
                restAngles[e]=originalEdge[0]==originalEdge[1]&&length(panelHinge[0]-secondEdge[0])<1e-7&&length(panelHinge[1]-secondEdge[1])<1e-7?dihedral(panelHinge):0;
        }
        bool pressed=std::isfinite(authoredFoldAngles[e])&&authoredFoldAngles[e]!=0;
        bendWeights[e]=BendWeight::fromRest(stiffness,span,fabric.buckling,pressed?creaseStiffness*creaseLength:0);
        for(auto v:ids)participation.emplace_back(v,e);
    }
    hinges=makeCsr(uint32_t(positions.size()),std::move(participation));
    for(auto& h:seams.bends) {
        const auto& source=meshSources[topology.faceMesh[h.sides[0].face]];
        if(source.calibratedFabric)h.material=joinedBend(sideMaterial(h.sides[0]),sideMaterial(h.sides[1]));
        auto angle=seams.chains[h.chain].restAngle;
        if(source.cornerRest.empty())h.reweight(rest,angle);
        else h.reweight(rest,angle,panelRest);
    }
    if(!seams.stitches.empty())seams.reweightStitches(topology,rest,panelRest);
}
void VbdScene::cook() {
    pushOutStaticCache.reset();
    dynamicEpochValid=false;dynamicEpochSteps=0;
    resetDynamicWarmStart();
    dynamicGoodPositions={};dynamicGoodVelocity={};
    surfaceWorkspace.reset();
    targetPinContact.reset();
    targetBvh={};targetBvhReference={};
    dynamicEndpoint={};dynamicBounds={};dynamicIntent={};
    cooked=false;
    candidateCache.valid=false;cacheCandidates=false;
    staticCache.reset();hasValidatedSnapshot=false;completedSteps=0;retryScale=1;recoveryIncrement=0;
    validateState();
    topology.cook();
    topology.stitched.clear();seams.cook(topology,rest,positions,fitSewnSeams&&!constructionPending_,panelRest);
    if(fitSewnSeams&&!constructionPending_){seams.progress=1;for(auto& stitch:seams.stitches){stitch.initialGap=0;stitch.initialDifference={};}}
    // Authored adjustable shoulder anchors remain compliant during sewing.
    // WorldLocked pins retain their exact target/publication contract.
    for(const auto& stitch:seams.stitches)for(unsigned i=0;i<4;++i)if(stitch.weights[i]!=0){auto v=stitch.vertices[i];
        if(!fitSewnSeams&&pinFrames[v]==PinFrame::Adjustable&&pinStrength[v]>=.999)pinStrength[v]=.25;}
    rebuildMaterial();
    faceBvh.build(topology, positions, false);
    edgeBvh.build(topology, positions, true);
    if(constructionPending_&&!animatedBody)seams.guideFolds(topology,positions,faceBvh);
    trajectory.capture(topology, positions,staticNonSolidColliders);
    if(constructionPending_&&!topologyState)
        topologyState=std::make_shared<SceneTopologyState>(SceneTopologyState{topology,particleMaps,seams,authoredFoldAngles});
    prePass = snapshot();
    captured = true;
    cooked=true;
}
SceneSnapshot VbdScene::snapshot(bool validate) const {
    SpeedScope profile(SpeedKernel::RollbackSnapshot);
    if(validate)validateState();
    std::vector<Vec3> differences;for(const auto& stitch:seams.stitches)differences.push_back(stitch.initialDifference);
    return {positions, rest, velocity, pinTargets, trajectory, pinStrength, pinFrames, diagnostic.status,attachments,capsules,seams.progress,std::move(differences),faceCharts,quasiStatic,frictionReference,panelRest,recoveryIncrement,topology.requireWornLayerOrder,topologyState,constructionPending_,constructionSeconds,constructionSteps,pinIssues,pinBuyerHard};
}
void VbdScene::validateState() const {
    auto n=topology.vertexMesh.size();positions.validate(n);rest.validate(n);velocity.validate(n);pinTargets.validate(n);
    validateTrajectoryShape(trajectory,n);
    if(pinStrength.size()!=n||pinFrames.size()!=n||pinBuyerHard.size()!=n||(!masses.empty()&&masses.size()!=n))
        throw std::runtime_error("scene companion shape mismatch");
}
void VbdScene::restore(const SceneSnapshot& s) {
    if(residualRequested || residualCompletedSteps)retireResidualEpoch();
    if(s.topologyState&&s.topologyState!=topologyState){
        topology=s.topologyState->topology;particleMaps=s.topologyState->maps;
        seams=s.topologyState->seams;authoredFoldAngles=s.topologyState->folds;
        topologyState=s.topologyState;masses.clear();
    }
    constructionPending_=s.constructionPending;
    if(!std::isfinite(s.constructionSeconds)||s.constructionSeconds<0)throw std::runtime_error("invalid construction snapshot clock");
    constructionSeconds=s.constructionSeconds;constructionSteps=s.constructionSteps;
    dynamicEpochValid=false;dynamicEpochSteps=0;
    resetDynamicWarmStart();
    dynamicGoodPositions={};dynamicGoodVelocity={};
    surfaceWorkspace.reset();
    targetPinContact.reset();
    targetBvh={};targetBvhReference={};
    dynamicEndpoint={};dynamicBounds={};dynamicIntent={};
    hasValidatedSnapshot=false;candidateCache.valid=false;cacheCandidates=false;
    recoveryGuess=nullptr;elasticLoading=1;recoveryGuidesFrozen.clear();trustScale=100;
    auto n=topology.vertexMesh.size();
    s.positions.validate(n);s.rest.validate(n);s.velocity.validate(n);s.pinTargets.validate(n);
    validateTrajectoryShape(s.trajectory,n);
    if(s.pinStrength.size()!=n||s.pinFrames.size()!=n||(!s.pinBuyerHard.empty()&&s.pinBuyerHard.size()!=n))throw std::runtime_error("snapshot companion shape mismatch");
    if(s.seamDifferences.size()!=seams.stitches.size()||!std::isfinite(s.seamProgress)||s.seamProgress<0||s.seamProgress>1)
        throw std::runtime_error("snapshot seam shape/progress mismatch");
    if(s.charts.size()!=faceCharts.size())throw std::runtime_error("snapshot chart shape mismatch");
    if(s.panelRest.size()!=panelRest.size())throw std::runtime_error("snapshot panel rest shape mismatch");
    if(s.quasiStatic)s.frictionReference.validate(n);
    for(auto d:s.seamDifferences)if(!finite(d))throw std::runtime_error("snapshot nonfinite seam frame");
    positions = s.positions;
    rest = s.rest;
    bool restChanged=topology.contactRest.x!=rest.x||topology.contactRest.y!=rest.y||topology.contactRest.z!=rest.z;
    topology.contactRest = rest;
    if(restChanged)topology.cookRestContacts();
    velocity = s.velocity;
    pinTargets = s.pinTargets;
    trajectory = s.trajectory;
    recoveryIncrement=s.recoveryIncrement;
    topology.requireWornLayerOrder=s.requireWornLayerOrder;
    pinStrength = s.pinStrength;
    pinFrames = s.pinFrames;
    if(s.pinBuyerHard.empty())pinBuyerHard.assign(n,0);
    else pinBuyerHard = s.pinBuyerHard;
    attachments=s.attachments;
    pinIssues=s.pinIssues;
    capsules=s.capsules;
    faceCharts=s.charts;quasiStatic=s.quasiStatic;frictionReference=s.frictionReference;
    panelRest=s.panelRest;
    settleWindow.clear();settleMetrics={};lastResidual=1e100;noProgressSeconds=0;
    seams.progress=s.seamProgress;
    seams.stiffnessScale=1;
    for(size_t i=0;i<seams.stitches.size();++i){seams.stitches[i].initialDifference=s.seamDifferences[i];seams.stitches[i].initialGap=length(s.seamDifferences[i]);}
    diagnostic.status = s.status;
    idleSteps = 0;
    rebuildMaterial();
}
void VbdScene::prepareTargetTree() {
    if(targetBvh.nodes.empty())targetBvh.build(topology,trajectory.target,false);
    else if(targetBvhReference.x==trajectory.target.x&&targetBvhReference.y==trajectory.target.y&&targetBvhReference.z==trajectory.target.z)return;
    else targetBvh.refit(topology,trajectory.target);
    targetPinContact.reset();
    targetBvhReference=trajectory.target;
}
void VbdScene::removeBodyAttachment(uint32_t v) {
    attachments.erase(std::remove_if(attachments.begin(),attachments.end(),
        [v](const auto& a){return a.vertex==v;}),attachments.end());
    dynamicEpochValid=false;
}
bool VbdScene::attachPinToBody(uint32_t v, bool locked) {
    if(v>=positions.size()||!topology.meshes[topology.vertexMesh[v]].active||pinStrength[v]<=0)
        return fail(FitStatus::InvalidSurface,"attachment requires an authored selected pin",v);
    pinIssues.erase(std::remove_if(pinIssues.begin(),pinIssues.end(),
        [v](const auto& issue){return issue.vertex==v && issue.code==FitWarningCode::DetachedPin;}),pinIssues.end());
    prepareTargetTree();Vec3 p=pinTargets.get(v);Aabb box;box.add(p);
    const auto& body=trajectory.target;
    const auto closest=[&](uint32_t f) {return closestSurfaceTriangle(topology,body,f,p);};
    // Float readback can round a point at the limit slightly outwards.
    constexpr double limit=.25, tolerance=1e-7;
    double best=std::numeric_limits<double>::infinity();
    BodyAttachment anchor{v,invalidId,{},0};
    targetBvh.query(box.expanded(limit+tolerance),[&](uint32_t f){if(!topology.meshes[topology.faceMesh[f]].solid)return;
        const auto c=closest(f);
        const double d=length(p-c.point);
        if(d<best){best=d;anchor.face=f;anchor.bary=c.bary;}});
    if(best>limit+tolerance){
        double distance=std::numeric_limits<double>::infinity();
        targetBvh.nearest(p,distance,[&](uint32_t f){if(!topology.meshes[topology.faceMesh[f]].solid)return;
            distance=std::min(distance,length(p-closest(f).point));},2);
        removeBodyAttachment(v);
        pinFrames[v]=locked?PinFrame::WorldLocked:PinFrame::Garment;
        pinBuyerHard[v]=0;
        pinIssues.push_back({v,FitWarningCode::DetachedPin,distance});
        return true;
    }
    const auto face=anchor.face, mesh=topology.faceMesh[face];
    const auto ids=topology.face(face);
    const auto raw=cross(body.get(ids[1])-body.get(ids[0]),body.get(ids[2])-body.get(ids[0]));
    auto n=unit(raw);
    const auto foot=closest(face).point;
    if(topology.arbitraryCollider(mesh)) {
        auto& cache = targetPinContact;
        if (!cache.field || cache.targetRevision != trajectory.requestedRevision ||
            cache.colliders != topology.arbitraryColliders) {
            cache.reset();
            cache.colliders = topology.arbitraryColliders;
            cache.targetRevision = trajectory.requestedRevision;
            cache.field = std::make_unique<BodyContactField>(topology,body,targetBvh);
        }
        const auto sample=cache.field->sampleFace(face,p);
        n=cache.field->faceNormal(face);
        if(sample.kind==BodyContactKind::Shell) {
            const double side=dot(n,p-foot);
            if(side<0 || (side==0 && dot(n,sample.normal)<0))n=-n;
        }
        anchor.normalSide=dot(n,raw)<0?-1:1;
    }
    anchor.normalOffset=std::max(dot(p-foot,n),topology.meshes[topology.vertexMesh[v]].halfThickness+
        topology.meshes[mesh].halfThickness+.008);
    dynamicEpochValid=false;
    pinBuyerHard[v]=0;
    for(auto& a:attachments)if(a.vertex==v){a=anchor;pinFrames[v]=PinFrame::BodyAttached;pinStrength[v]=.95;return true;}
    attachments.push_back(anchor);pinFrames[v]=PinFrame::BodyAttached;pinStrength[v]=.95;return true;
}
void VbdScene::reset() {
    if (captured)
        restore(prePass);
    diagnostic = {FitStatus::Preview, "", "reset to pre-pass snapshot"};
}
Soa3 VbdScene::onRequestedBody(const Soa3& selected) const {
    auto result=selected;
    if(trajectory.target.size()==selected.size())
        for(uint32_t v=0;v<selected.size();++v)
            if(!topology.meshes[topology.vertexMesh[v]].active)result.set(v,trajectory.target.get(v));
    return result;
}

void VbdScene::addPinWarnings(FitQuality& quality) const {
    for(const auto& issue:pinIssues)if(auto* w=quality.warning(issue.code)) {
        if(w->count!=UINT32_MAX)++w->count;
        if(std::isfinite(issue.distance))w->depth=std::max(w->depth,float(issue.distance));
        const auto p=pinTargets.get(issue.vertex);
        quality.witness(*w,issue.primitive==invalidId?issue.vertex:issue.primitive,p.x,p.y,p.z);
        if(issue.other!=invalidId)quality.witness(*w,issue.other,p.x,p.y,p.z);
        quality.qualityClean=false;
    }
}
SurfaceCheck VbdScene::auditFit(const Soa3& full) {
    fitCheckRecoveryDeadline();
    auto check=validator(topology,full,full,CheckPhase::FitAudit);
    fitCheckRecoveryDeadline();
    ++metrics.checks;
    auto& quality=check.quality;
    addPinWarnings(quality);
    auto onFace=[&](FitWarning& warning,uint32_t f) {
        for(auto v:topology.face(f)) {
            auto p=full.get(v);
            quality.witness(warning,f,p.x,p.y,p.z);
        }
    };
    bool uncertain=check.ambiguous || check.sweptAmbiguous;
    if(std::any_of(topology.arbitraryColliders.begin(),topology.arbitraryColliders.end(),
                   [](const auto& collider){return bool(collider);})) {
        if(!surfaceWorkspace)surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
        surfaceWorkspace->update(topology,full);
        const auto* field=surfaceWorkspace->winding(topology).contactField();
        if(field && field->diagnostics().shells) {
            for(uint32_t v=0;v<full.size();++v)if(topology.meshes[topology.vertexMesh[v]].active) {
                const auto p=full.get(v);
                const auto sample=field->query(p);
                if(sample.face==invalidId || sample.sign!=BodyContactSign::Uncertain)continue;
                const auto band=topology.contactBand(topology.vertexMesh[v],topology.faceMesh[sample.face]);
                if(sample.unsignedDistance>=band)continue;
                uncertain=true;
                if(auto* w=quality.warning(FitWarningCode::UncertainShellSign)) {
                    w->count=UINT32_MAX;
                    w->depth=std::max(w->depth,float(band-sample.unsignedDistance));
                    quality.witness(*w,v,p.x,p.y,p.z);
                }
            }
        }
    }
    if(uncertain)if(auto* w=quality.warning(FitWarningCode::UncertainShellSign))w->count=UINT32_MAX;
    // Read the existing intrinsic rest metric. Audit never changes solver
    // material, warm admission, or the step size / contact predicates.
    for(uint32_t f=0;f<material.size();++f)if(topology.meshes[topology.faceMesh[f]].active) {
        auto a=topology.face(f);Vec3 u{},v{};
        for(unsigned k=0;k<3;++k){u+=full.get(a[k])*material[f].g0[k];v+=full.get(a[k])*material[f].g1[k];}
        const double aa=dot(u,u),b=dot(u,v),c=dot(v,v);
        const double stretch=std::sqrt(std::max(0.,.5*(aa+c+std::hypot(aa-c,2*b))));
        if(!std::isfinite(stretch)) {
            check.markPending(FitMeasure::Stretch,FitWarningCode::Stretch);
        } else {
            if(stretch>2.5)++check.stretchResiduals;
            check.maxStretchResidual=std::max(check.maxStretchResidual,stretch);
        }
        if(stretch>2.5)if(auto* w=quality.warning(FitWarningCode::Stretch)){
            if(w->count!=UINT32_MAX)++w->count;w->depth=std::max(w->depth,float(stretch));onFace(*w,f);
        }
    }
    for(uint32_t v=0;v<full.size();++v)
        if(pinFrames[v]==PinFrame::WorldLocked&&pinStrength[v]>=.999) {
            const auto p=full.get(v);const double gap=length(p-pinTargets.get(v));
            if(!std::isfinite(gap)) {
                check.markPending(FitMeasure::Pin,FitWarningCode::ConflictingPin);
                continue;
            }
            check.maxPinResidual=std::max(check.maxPinResidual,gap);
            if(gap>1e-12)++check.pinResiduals;
            if(gap>1e-12)if(auto* w=quality.warning(FitWarningCode::ConflictingPin)){
                if(w->count!=UINT32_MAX)++w->count;w->depth=std::max(w->depth,float(gap));quality.witness(*w,v,p.x,p.y,p.z);
            }
        }
    for(const auto& stitch:seams.stitches) {
        Vec3 separation{};
        for(unsigned k=0;k<4;++k)if(stitch.vertices[k]!=invalidId)
            separation+=full.get(stitch.vertices[k])*stitch.weights[k];
        double gap=std::abs(length(separation)-stitch.gap);
        if(stitch.side!=0){gap=0;for(const auto& row:surfaceStitchRows(stitch,full,1))gap+=row.residual*row.residual;gap=std::sqrt(gap);}
        if(!std::isfinite(gap)) {
            check.markPending(FitMeasure::Seam,FitWarningCode::SeamResidual);
            continue;
        }
        check.maxSeamResidual=std::max(check.maxSeamResidual,gap);
        const bool residual=constructionPending_ || seams.progress!=1 || gap>.001;
        if(residual)++check.seamResiduals;
        if(residual)
            if(auto* w=quality.warning(FitWarningCode::SeamResidual)){
                if(w->count!=UINT32_MAX)++w->count;w->depth=std::max(w->depth,float(gap));
                for(auto id:stitch.vertices)if(id!=invalidId){
                    const auto p=full.get(id);quality.witness(*w,id,p.x,p.y,p.z);
                }
            }
    }
    if(uncertain) {
        check.markPending(FitMeasure::ShellSign,FitWarningCode::UncertainShellSign);
    }
    quality.auditComplete=check.auditComplete;
    if(!quality.auditComplete || (!check.acceptable() && !quality.warningCount))quality.pending();
    quality.qualityClean=quality.auditComplete && check.acceptable() && !quality.warningCount && !quality.truncated;
    fitCheckRecoveryDeadline();
    return check;
}

bool VbdScene::validateFinal(const Soa3* publication) {
    try {
        auto full=onRequestedBody(publication?*publication:positions);
        std::string why;
        if(!validateSeed(topology,full,why,2,parallelFor)) {
            finalCheck={};
            return fail(FitStatus::InvalidSurface,why);
        }
        finalCheck=auditFit(full);
        if(retainedWorkCap)finalCheck.quality.workCapped();
        return true;
    } catch(const std::exception& e) {
        finalCheck={};
        return fail(FitStatus::InvalidSurface,e.what());
    }
}
bool VbdScene::beginBodyTrajectory(const Soa3& target, uint64_t revision) {
    if(!cooked)return fail(FitStatus::InvalidSurface,"cook required after topology admission");
    auto before = snapshot();
    try {
        target.validate(positions.size());
        if (target.size() != positions.size() || revision == 0)
            return fail(FitStatus::SeedFailed, "registered target topology/revision mismatch");
        Soa3 full = positions;
        for (uint32_t v = 0; v < positions.size(); ++v)
            if (!topology.meshes[topology.vertexMesh[v]].active)
                full.set(v, target.get(v));
        validateElements(topology, full);
        auto check = validator(topology, full, full, CheckPhase::Target);
        ++metrics.checks;
        observations.push_back(check);std::string reason;
        if (!validateSeed(topology,full,reason,2))
            return fail(FitStatus::SeedFailed,"invalid evaluated target: "+reason);
        check = validator(topology, positions, positions, CheckPhase::Seed);
        ++metrics.checks;
        observations.push_back(check);
        if (!validateSeed(topology,positions,reason))
            return fail(FitStatus::SeedFailed,"invalid reference trajectory seed: "+reason);
        trajectory.capture(topology, full,staticNonSolidColliders);
        trajectory.initialize(positions);
        trajectory.requestedRevision = revision;
        if(constructionPending_) {
            // A changed target restarts open-panel clearance, not construction
            // on a smaller moving collider. Keep the seam ramp paused here.
            if(!pushOutRecoveryEnabled||!pushOutRecovery()) {
                auto why=pushOutMetrics.reason;restore(before);
                return fail(FitStatus::SeedFailed,"open-panel changed-target push-out refused: "+why);
            }
            trajectory.requestedRevision=revision;
        }
        hasValidatedSnapshot=false;completedSteps=0;retryScale=1;recoveryIncrement=0;
        diagnostic = {FitStatus::Ready, "", "registered reference-to-target body trajectory"};
        prePass = std::move(before);
        captured = true;
        return true;
    } catch (const std::exception& e) {
        restore(before);
        return fail(FitStatus::SeedFailed, e.what());
    }
}
bool VbdScene::fail(FitStatus s, const std::string& why, uint32_t v) {
    diagnostic.status = s;
    diagnostic.message = why;
    diagnostic.vertex = v;
    diagnostic.region =
        v < positions.size() ? approximateRegion(positions.get(v)) : "body/core or garment surface";
    return false;
}
bool VbdScene::transform(const Transform& tr) {
    return transformPlacement({}, &tr);
}
bool VbdScene::transformAffine(const Affine& affine) {
    return transformPlacement(affine, nullptr);
}
bool VbdScene::transformPlacement(const Affine& affine, const Transform* trs) {
    dynamicEpochValid=false;
    resetDynamicWarmStart();
    if(!cooked)return fail(FitStatus::InvalidSurface,"cook required after topology admission");
    auto old = snapshot();
    try {
        if (trs) {
            const auto& tr = *trs;
            double lo = std::min({tr.scale.x, tr.scale.y, tr.scale.z}),
                   hi = std::max({tr.scale.x, tr.scale.y, tr.scale.z});
            if (!finite(tr.scale) || !finite(tr.translation) || !finite(tr.pivot) || lo < cMinOpenPlacementScale || hi > 20 ||
                hi / lo > 100)
                return fail(FitStatus::InvalidTransform, "positive scale [.05,20], condition <=100 required");
            Vec3 rows[3];
            for (int k = 0; k < 3; ++k)
                rows[k] = {tr.rotation.a[k][0], tr.rotation.a[k][1], tr.rotation.a[k][2]};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    if (!finite(rows[i]) || std::abs(dot(rows[i], rows[j]) - (i == j ? 1 : 0)) > 1e-6)
                        return fail(FitStatus::InvalidTransform, "proper orthonormal rotation required");
            if (dot(rows[0], cross(rows[1], rows[2])) < .999999)
                return fail(FitStatus::InvalidTransform, "reflection refused");
        } else {
            Eigen::Matrix3d linear;
            for (unsigned row = 0; row < 3; ++row)
                for (unsigned col = 0; col < 3; ++col)
                    linear(row, col) = affine.linear.a[row][col];
            if (!finite(affine.translation) || !linear.allFinite() || !(linear.determinant() > 0))
                return fail(FitStatus::InvalidTransform, "finite orientation-preserving affine required");
            const auto singular = linear.jacobiSvd().singularValues();
            const double lo = singular[2], hi = singular[0];
            constexpr double tolerance = 1.e-12;
            if (!(lo >= cMinOpenPlacementScale * (1 - 1.e-6) && hi <= 20 + tolerance && hi <= (100 + tolerance) * lo))
                return fail(FitStatus::InvalidTransform, "affine singular values [.05,20], condition <=100 required");
        }
        auto linear = [&](Vec3 p) {
            if (!trs) return affine.linear * p;
            for (int k = 0; k < 3; ++k) p[k] *= trs->scale[k];
            return trs->rotation * p;
        };
        auto place = [&](Vec3 p) {
            if (!trs) return affine.point(p);
            return trs->pivot + linear(p - trs->pivot) + trs->translation;
        };
        for (uint32_t v = 0; v < positions.size(); ++v)
            if (topology.meshes[topology.vertexMesh[v]].active) {
                const bool holdPin = trs && pinStrength[v] >= .999 && pinBuyerHard[v] && pinFrames[v] == PinFrame::Garment;
                positions.set(v, holdPin ? positions.get(v) + trs->translation : place(positions.get(v)));
                velocity.set(v, {});
                // Metric override comes from stored rest, never strained fit triangles.
                // Transport the stored source frame as well as its metric;
                // subsequent world-axis non-uniform resize must include prior
                // placement rotations, without sampling the strained fit.
                rest.set(v, linear(rest.get(v)));
                topology.contactRest.set(v, rest.get(v));
                if (pinFrames[v] == PinFrame::Adjustable || pinFrames[v] == PinFrame::Garment)
                    pinTargets.set(v, holdPin ? pinTargets.get(v) + trs->translation : place(pinTargets.get(v)));
            }
        for(uint32_t f=0;f<faceCharts.size();++f)if(chartPresent[f]&&topology.meshes[topology.faceMesh[f]].active){
            auto& chart=faceCharts[f];
            Vec3 a=linear(chart.weft),b=linear(chart.warp),warp=unit(b),weft=unit(a-warp*dot(a,warp));
            for(auto& q:chart.metric){Vec3 p=a*q.x+b*q.y;q={dot(p,weft),dot(p,warp),0};}
            chart.weft=weft;chart.warp=warp;
        }
        for(uint32_t f=0;f<panelRest.size();++f)if(topology.meshes[topology.faceMesh[f]].active)
            for(auto& p:panelRest[f]) p=linear(p);
        topology.cookRestContacts();
        quasiStatic=false;settleMetrics={};settleWindow.clear();
        validateElements(topology, positions,old.trajectory.analytic());
        if (!validator)
            throw std::runtime_error("independent validator required");
        auto check = validator(topology, old.positions, positions, CheckPhase::Transformed);
        ++metrics.checks;
        observations.push_back(check);
        std::string reason;
        if (!validateSeed(topology,positions,reason,1)) {
            restore(old);
            return fail(FitStatus::InvalidSurface, reason);
        }
        rebuildMaterial();
        Soa3 fullTarget = positions;
        for (auto& stitch : seams.stitches) {
            stitch.initialDifference = linear(stitch.initialDifference);
            stitch.initialGap = length(stitch.initialDifference);
        }
        if (old.trajectory.target.size() == positions.size())
            for (uint32_t v = 0; v < positions.size(); ++v)
                if (!topology.meshes[topology.vertexMesh[v]].active)
                    fullTarget.set(v, old.trajectory.target.get(v));
        trajectory.capture(topology, fullTarget,staticNonSolidColliders);
        diagnostic = {FitStatus::Preview, "", "transformed preview; recovery required"};
        hasValidatedSnapshot=false;completedSteps=0;retryScale=1;recoveryIncrement=0;
        prePass = std::move(old);
        captured = true;
        return true;
    } catch (const std::exception& e) {
        restore(old);
        return fail(FitStatus::InvalidTransform, e.what());
    }
}
void VbdScene::primeRecoveryBounds() {
    if(!sweptRecoverySteps||!leanContactEpochs||boundMode!=BoundMode::Planar||trajectory.analytic()||trajectory.exact()||recoveryGuides)return;
    unsigned colliders=0;for(const auto& mesh:topology.meshes)if(!mesh.active){if(!mesh.solid)return;++colliders;}
    if(colliders!=1)return;
    dynamicIntent.resize(positions.size());
    auto batch=epoch();dynamicBounds.prepare(topology,positions,batch,.85,trajectory.vertices,nullptr,parallelFor);
    metrics.uncertified+=dynamicBounds.uncertified;dynamicEndpoint=positions;dynamicRadius=queryRadius;
}
double VbdScene::skinOffsetFraction(uint32_t v,Vec3 start,Vec3 move) const {
    const double offset=topology.meshes[topology.vertexMesh[v]].bodySkinOffset;
    if(offset<=0||!trajectory.exact()||length(move)<1e-12)return 1;
    SpeedScope skinProfile(SpeedKernel::SkinBounds);
    speedCount(SpeedCounter::SkinProposals);
    double floor=offset;
    auto safe=[&](double fraction) {
        speedCount(SpeedCounter::SkinQueries);
        BoneCapsule chord;chord.a=start;chord.b=start+move*fraction;
        Aabb box;box.add(chord.a);box.add(chord.b);bool valid=true;
        faceBvh.query(box.expanded(floor),[&](uint32_t f) {
            const auto& mesh=topology.meshes[topology.faceMesh[f]];
            if(!valid||mesh.active||!mesh.solid)return;
            speedCount(SpeedCounter::SkinTriangles);
            auto ids=topology.face(f);
            std::array<Vec3,3> tri{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])};
            double distance=length(chord.b-chord.a)<1e-12?length(start-closestTriangle(start,tri[0],tri[1],tri[2]).point):closestCapsuleTriangle(chord,tri).distance;
            if(distance<floor-1e-10)valid=false;
        });return valid;
    };
    if(safe(1))return 1;
    // Old saved/touching states may enter below the new offset. Preserve their
    // current separation while the private push-out/contact continuation exits.
    if(!safe(0)) {
        double best=offset;
        faceBvh.nearest(start,best,[&](uint32_t f) {
            const auto& mesh=topology.meshes[topology.faceMesh[f]];if(mesh.active||!mesh.solid)return;
            best=std::min(best,length(start-closestSurfaceTriangle(topology,positions,f,start).point));
        },2);floor=std::max(0.,best-1e-9);
        if(safe(1))return 1;
    }
    speedCount(SpeedCounter::SkinBisections);
    double lo=0,hi=1;for(unsigned i=0;i<12;++i){double mid=(lo+hi)*.5;if(safe(mid))lo=mid;else hi=mid;}
    return lo;
}
ContactBatch VbdScene::epoch(ContactBatch* recycle, const ContactBandPolicy* policy, double minimumRadius) {
    SpeedScope profile(SpeedKernel::Epoch);
    double required = 0;
    for (auto m : topology.meshes)
        required = std::max(required, m.halfThickness);
    double skin=0;for(auto m:topology.meshes)if(m.active)skin=std::max(skin,m.bodySkinOffset);
    if (queryRadius < 2 * required + .0005 + skin)
        throw std::runtime_error("query radius below pair activation range");
    if (!dynamicChecksSuppressed && validator && oracleEpochInterval && metrics.epochs % oracleEpochInterval == 0) {
        SpeedScope callbackProfile(SpeedKernel::Callbacks);
        SurfaceCheck checked;
        try{checked=validator(topology,positions,positions,CheckPhase::Epoch);}
        catch(const std::exception& e){checked.valid=false;checked.ambiguous=1;checked.reason=e.what();}
        checked.epoch=metrics.epochs;
        observations.push_back(checked); ++metrics.checks;
        metrics.crossings += checked.crossings;
    }
    candidateCache.shareFixedQueries=shareFixedContactQueries;
    candidateCache.pruneFixedBroadphase=pruneFixedContactBroadphase;
    // Rest neighbors need separation planes even without repulsion. Gather
    // them in the same pass unless static cloth needs the full locked search.
    const bool restBounds=trajectory.exact()&&!trajectory.analytic();
    const auto& locks=topology.vertexLocked;
    const bool combined=restBounds&&(topology.outfit||animatedBody||
        (cacheCandidates&&std::none_of(locks.begin(),locks.end(),[](uint8_t held){return held;})));
    auto b = detectContacts(topology, positions, faceBvh, edgeBvh, std::max(queryRadius,minimumRadius), .0005, !trajectory.exact(),parallelFor,trajectory.analytic(),cacheCandidates?&candidateCache:nullptr,recycle,
        (policy || (recycle&&trajectory.exact()&&leanContactEpochs&&boundMode==BoundMode::Planar&&!quasiStatic))?.85:0,1e-7,policy,combined);
    b.separationReserve=1e-7; // keep runtime chords outside the observer's 10 nm coplanar band
    b.keepZeroGapReserve=dynamicStrainLimiting&&trajectory.exact()&&!quasiStatic&&seams.progress==1;
    if(restBounds&&!combined)
        appendRestNearSelfBounds(topology,positions,faceBvh,edgeBvh,b,parallelFor,cacheCandidates?&candidateCache:nullptr);
    for(const auto& stitch:seams.stitches)if(seams.progress>0&&stitch.initialGap>1e-12){
        Vec3 d{};for(unsigned k=0;k<4;++k)if(stitch.weights[k]!=0)d+=positions.get(stitch.vertices[k])*stitch.weights[k];
        auto n=unit(d);b.sewingSupports.push_back({stitch.vertices,stitch.weights,n,dot(n,d)});}
    if(trajectory.analytic()) {SpeedScope capsuleProfile(SpeedKernel::CapsuleContacts);
        appendCapsuleContacts(topology,positions,trajectory.currentCapsules(),b);}
    SpeedScope weightsProfile(SpeedKernel::ContactWeights);
    metrics.capsuleSupportMargin=1e100;metrics.capsuleBlockingFace=metrics.capsuleBlockingRegion=invalidId;
    for(const auto& pair:b.capsulePairs)if(pair.supportGap-pair.reserve<metrics.capsuleSupportMargin){
        metrics.capsuleSupportMargin=pair.supportGap-pair.reserve;metrics.capsuleBlockingFace=pair.face;metrics.capsuleBlockingRegion=pair.region;}
    // Partition each active rest-area support over its current contact records.
    // Refining either side cannot multiply the entire penalty by feature count.
    // Symmetric active/active pairs integrate one interface, not two surfaces.
    auto& contactDegree=candidateCache.contactDegree;contactDegree.assign(positions.size(),0);
    for(const auto& c:b.contacts)for(unsigned k=0;k<4;++k)if(topology.movingVertex(c.vertices[k]))
        contactDegree[c.vertices[k]]+=std::abs(c.weights[k]);
    for(auto& c:b.contacts){c.supportArea=0;bool plus=false,minus=false;
        for(unsigned k=0;k<4;++k){auto v=c.vertices[k];if(!topology.movingVertex(v)||c.weights[k]==0)continue;
            plus|=c.weights[k]>0;minus|=c.weights[k]<0;
            c.supportArea+=vertexAreas[v]*std::abs(c.weights[k])/contactDegree[v];}
        if(plus&&minus)c.supportArea*=.5;
        // Recovery is a construction continuation, before the physical fabric
        // objective is restored. Retain its strong contact loading so a growing
        // collider can move cloth rather than stall against a weak area penalty.
        // At the exact target every contact returns to its physical area weight.
        if(!trajectory.exact())c.supportArea=1;}
    lagFriction(b,positions,contactStiffness);
    ++metrics.epochs;
    metrics.peakContacts = std::max(metrics.peakContacts, uint32_t(b.contacts.size()));
    metrics.peakCandidates = std::max(metrics.peakCandidates, uint32_t(b.candidates.size()));
    return b;
}
bool VbdScene::publish(const Soa3& next, CheckPhase phase) {
    SpeedScope profile(SpeedKernel::Publish);
    validateElements(topology, next,trajectory.analytic(),parallelFor);
    bool handoff=phase==CheckPhase::Body&&!trajectory.handoffCapsules.empty()&&
        trajectory.exact();
    if(!validElementPath(topology,positions,next,trajectory.analytic()||handoff,parallelFor))
        throw std::runtime_error("uncertified element path");
    // Prescribed collider self-crossings do not invalidate a cloth path.
    if(updateObserver){
        SpeedScope callbackProfile(SpeedKernel::Callbacks);
        SurfaceCheck check;
        try{check=updateObserver(topology,positions,next,phase);}
        catch(const std::exception& e){check.valid=false;check.ambiguous=1;check.reason=e.what();}
        observations.push_back(check);++metrics.checks;
    }
    {SpeedScope copiesProfile(SpeedKernel::SoaCopies);positions = next;}
    return true;
}
void VbdScene::validateStaticProfile() const {
    if(!std::isfinite(settleForceFloor)||settleForceFloor<=0||!std::isfinite(settleWorkSeconds)||settleWorkSeconds<=0||
       !std::isfinite(staticCurvatureDamping)||staticCurvatureDamping<0||staticCurvatureDamping>1||!std::isfinite(gravity)||
       !std::isfinite(contactStiffness)||contactStiffness<=0||!std::isfinite(adjustableAnchorStiffness)||adjustableAnchorStiffness<=0)
        throw std::runtime_error("invalid static profile");
}
bool VbdScene::beginSettle() {
    try{validateStaticProfile();}catch(const std::exception& e){return fail(FitStatus::NumericFailure,e.what());}
    if(!cooked||!trajectory.exact()||(!seams.stitches.empty()&&seams.progress!=1))
        return fail(FitStatus::QualityRefusal,"quasi-static settle requires exact target and completed construction");
    for(uint32_t v=0;v<positions.size();++v)if(pinFrames[v]==PinFrame::WorldLocked&&pinStrength[v]>=.999&&
       length(positions.get(v)-pinTargets.get(v))>1e-12)
        return fail(FitStatus::QualityRefusal,"quasi-static settle requires resolved locked pin targets",v);
    if(!safetyCheckpoint())return false;
    staticCache.reset();
    quasiStatic=true;frictionReference=positions;settleWindow.clear();settleMetrics={};
    settleMetrics.verdict=SettleVerdict::PendingWindow;lastResidual=1e100;noProgressSeconds=0;
    acceptedWork=stepWork=lastFrozenEnergy=0;energyScale=1e-9;
    double mass=0,area=0;
    for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active){mass+=masses[v];area+=vertexAreas[v];}
    energyScale+=mass*std::abs(gravity)*std::sqrt(area);
    for(uint32_t v=0;v<velocity.size();++v)velocity.set(v,{});
    validatedSnapshot=snapshot();hasValidatedSnapshot=true;
    return true;
}
bool VbdScene::safetyCheckpoint(bool exactHandoff) {
    // Animation permits intersecting prescribed shells. Cloth contacts and
    // finite/element bounds still run; frame diagnostics report penetration.
    if(animatedBody){hasValidatedSnapshot=true;return true;}
    SpeedScope profile(SpeedKernel::SafetyCheckpoint);
    ++metrics.safetyCheckpoints;
    std::string reason;
    bool valid=false;
    try {
    if(!surfaceWorkspace)surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
    if(exactHandoff){
        SpeedScope handoffProfile(SpeedKernel::ExactHandoff);
        // A mesh trajectory is continuous and every body/color chord has DAT.
        // Validate its exact outer endpoint once at the existing boundary
        // checkpoint, rather than scanning before AND after its cloth colors.
        valid=validateTargetExclusion(topology,positions,reason,parallelFor,surfaceWorkspace.get());
    } else valid=validateRuntimeSurface(topology,positions,reason,trajectory.analytic(),parallelFor,surfaceWorkspace.get());
    if(valid&&trajectory.analytic())for(uint32_t f=0;f<topology.faceA.size()&&valid;++f)
        if(topology.meshes[topology.faceMesh[f]].active){auto ids=topology.face(f);
            for(const auto& capsule:trajectory.currentCapsules()){
                auto pair=closestCapsuleTriangle(capsule,{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])});
                if(pair.distance<capsule.radius){valid=false;reason="runtime surface inside analytic capsule";break;}}}
    } catch(const std::exception& e){valid=false;reason=e.what();}
    if(valid){validatedSnapshot=snapshot();hasValidatedSnapshot=true;return true;}
    if(hasValidatedSnapshot){
        auto validated=validatedSnapshot;double scale=retryScale*.5;
        restore(validated);recoveryIncrement*=.5;validatedSnapshot=std::move(validated);hasValidatedSnapshot=true;retryScale=scale;++safetyRollbacks;
        diagnostic.message="sparse surface rollback; reduced step: "+reason;
        if(retryScale<1./64)diagnostic.status=FitStatus::Stalled;
        return false;
    }
    return fail(FitStatus::InvalidSurface,"surface checkpoint refused: "+reason);
}
bool VbdScene::resumeAtTarget() {
    if(!cooked)return fail(FitStatus::SeedFailed,"cook required before continuation");
    auto before=snapshot();try {
        std::string reason;
        if(!surfaceWorkspace)surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
        if(!validateSeed(topology,positions,reason,2,parallelFor,surfaceWorkspace.get())||!validatePushOutExclusion(topology,positions,reason,parallelFor,surfaceWorkspace.get()))
            return fail(FitStatus::SeedFailed,"invalid contact-band continuation: "+reason);
        const bool budgeted=fitRecoveryDeadline().check!=nullptr;
        for(auto v:trajectory.vertices) {
            if(budgeted)fitScanCheckpoint(v);
            if(length(positions.get(v)-trajectory.target.get(v))!=0)
                return fail(FitStatus::SeedFailed,"continuation requires existing exact requested collider geometry");
        }
        for(uint32_t v=0;v<positions.size();++v) {
            if(budgeted)fitScanCheckpoint(v);
            if(pinFrames[v]==PinFrame::WorldLocked&&pinStrength[v]>=.999&&length(positions.get(v)-pinTargets.get(v))>1e-12)
                return fail(FitStatus::SeedFailed,"continuation has pending locked pin",v);
            if(pinFrames[v]==PinFrame::BodyAttached&&pinStrength[v]>0&&
               std::none_of(attachments.begin(),attachments.end(),[&](const auto& a){return a.vertex==v;}))
                return fail(FitStatus::SeedFailed,"continuation has unregistered body attachment",v);
        }
        // Match recovery's existing reversible adjustable-handle policy. Raw
        // authored targets can penetrate the requested skin; they are not hard
        // world locks and must not be reintroduced as such during continuation.
        Bvh tree;bool hasAdjustable=false;
        auto adjustable=[&](uint32_t v) {
            return topology.meshes[topology.vertexMesh[v]].active&&pinStrength[v]>0&&pinFrames[v]==PinFrame::Adjustable;
        };
        for(uint32_t v=0;v<positions.size();++v) {
            if(budgeted)fitScanCheckpoint(v);
            if(adjustable(v)){hasAdjustable=true;break;}
        }
        if(hasAdjustable)tree.build(topology,trajectory.target,false);
        if(hasAdjustable)for(uint32_t v=0;v<positions.size();++v){
            if(budgeted)fitScanCheckpoint(v);
            if(!adjustable(v))continue;
            pinStrength[v]=std::min(pinStrength[v],.95);Vec3 p=pinTargets.get(v),foot{},normal{};double best=.25,band=0;Aabb box;box.add(p);
            tree.query(box.expanded(.25),[&](uint32_t face){if(!topology.meshes[topology.faceMesh[face]].solid)return;auto ids=topology.face(face);auto q=closestSurfaceTriangle(topology,trajectory.target,face,p).point;double d=length(p-q);
                if(d<best){best=d;foot=q;normal=unit(cross(trajectory.target.get(ids[1])-trajectory.target.get(ids[0]),trajectory.target.get(ids[2])-trajectory.target.get(ids[0])));
                    band=topology.meshes[topology.vertexMesh[v]].halfThickness+topology.meshes[topology.faceMesh[face]].halfThickness+.008;}});
            if(best<.25&&dot(p-foot,normal)<band)pinTargets.set(v,foot+normal*band);
        }
        // No geometry moves or fractional progress snaps: the requested mesh
        // arrays already equal the current arrays, certified above. Contact-band
        // states are legal runtime states (also used by exact model handoff).
        trajectory.initialize(positions);trajectory.acceptedProgress=trajectory.desiredProgress=1;
        if(!constructionPending_)seams.progress=1;quasiStatic=false;settleMetrics={};settleWindow.clear();
        diagnostic={FitStatus::TargetReached,"","owned-valid continuation at existing exact target"};
        hasValidatedSnapshot=false;completedSteps=0;retryScale=1;recoveryIncrement=0;
        if(recoveryContinuationForTesting)recoveryContinuationForTesting();
        prePass=std::move(before);captured=true;return true;
    }catch(const std::exception& e){restore(before);return fail(FitStatus::SeedFailed,e.what());}
}
double VbdScene::objective(const Soa3& x,const ContactBatch& batch,const Soa3& previous,double dt) const {
    SpeedScope profile(SpeedKernel::Objective);
    double e=seams.energy(x);
    if(!trianglePressures.empty()||!triangleLayers.empty())e+=pieceLoadEnergy(x);
    if(!elasticSegments.empty())e+=elasticEnergy(x);
    for(uint32_t face=0;face<material.size();++face)if(topology.meshes[topology.faceMesh[face]].active){auto ids=topology.face(face);
        e+=elasticLoading*membraneEnergy(material[face],{x.get(ids[0]),x.get(ids[1]),x.get(ids[2])});}
    for(uint32_t edge=0;edge<bendWeights.size();++edge)if(bendWeights[edge].stiffness>0)
        e+=bendingEnergy({x.get(topology.edgeA[edge]),x.get(topology.edgeB[edge]),x.get(topology.edgeOpp0[edge]),x.get(topology.edgeOpp1[edge])},restAngles[edge],bendWeights[edge].scaled(elasticLoading));
    for(uint32_t v=0;v<x.size();++v)if(topology.meshes[topology.vertexMesh[v]].active){if(!recoveryGuess)e-=masses[v]*gravity*x.get(v).z;
        if(pinStrength[v]>0&&pinStrength[v]<.999){Vec3 target=pinTargets.get(v);
            if(pinFrames[v]==PinFrame::BodyAttached)for(const auto& a:attachments)if(a.vertex==v){
                target=bodyAttachmentTarget(a,topology,trajectory.analytic()?trajectory.target:x);break;}
            double k=adjustableAnchorStiffness*pinStrength[v]*(pinFrames[v]==PinFrame::BodyAttached?10:1);Vec3 d=x.get(v)-target;e+=.5*k*dot(d,d);}}
    for(const auto& c:batch.contacts)e+=contactEnergy(c,x,previous,dt,contactStiffness);
    if(recoveryGuess)for(uint32_t v=0;v<x.size();++v)if(topology.meshes[topology.vertexMesh[v]].active){
        Vec3 inertia=x.get(v)-recoveryGuess->get(v),guide=x.get(v)-recoveryGoals.get(v);
        e+=.5*masses[v]/(dt*dt)*dot(inertia,inertia)+.5*recoveryGoalWeights[v]*dot(guide,guide);}
    if(recoveryGuess)for(const auto& guide:recoveryGuidesFrozen){Vec3 d=-guide.target;for(unsigned k=0;k<4;++k)if(guide.weights[k]!=0)d+=x.get(guide.ids[k])*guide.weights[k];
        e+=recoveryGuideSpring(guide.stiffness,guide.forceCap,length(d)).energy;}
    return e;
}
// The live drape needs a checked shape between batches, without advancing
// the clock or collecting the force history used by clamped samples.
void VbdScene::hangCloth(unsigned iterations) {
    std::vector<uint8_t> limited(positions.size());
    for(unsigned i=0;i<iterations;++i){
        if(updateSoftPins)updateSoftPins();
        preparePieceLoads();
        if(!quasiStaticIteration(1./120,limited,true))
            throw std::runtime_error("could not settle the cloth");
    }
    std::string reason;
    if(!validateRuntimeSurface(topology,positions,reason,false,parallelFor,surfaceWorkspace.get()))
        throw std::runtime_error(reason);
    if(std::isfinite(floorZ))for(auto v:topology.colors.ids)
        if(positions.z[v]<floorZ)throw std::runtime_error("cloth below floor");
}
bool VbdScene::quasiStaticIteration(double dt,std::vector<uint8_t>& limited,bool garment) {
    SpeedScope profile(SpeedKernel::StaticSolve);
    // Each row is a scalar energy Jacobian, H_GN = sum k J^T J.
    // Indexed records + CSR reads keep matrix products deterministic and free
    // of contact scatter writes; this is also expressible as device passes.
    struct Row { std::array<uint32_t,10> ids{};std::array<Vec3,10> jac{};unsigned count=0;double k=0; };
    auto batch=epoch();std::vector<Row> rows;std::vector<std::pair<uint32_t,uint32_t>> entries;
    SpeedScope rowProfile(SpeedKernel::StaticRows);
    const double cap=.425*queryRadius*retryScale;
    if(garment&&std::isfinite(floorZ)){
        // Include points that can reach the floor band in this move. These
        // contacts supply the energy and curvature only. Leave the force
        // lookup alone because physicalBlock already applies the floor.
        for(auto v:topology.colors.ids){
            const auto& mesh=topology.meshes[topology.vertexMesh[v]];
            double gap=mesh.halfThickness+.0005;
            if(positions.z[v]-floorZ>=gap+cap)continue;
            Contact floor{};
            floor.vertices.fill(v);floor.weights[0]=1;
            floor.normal={0,0,1};floor.offset={0,0,floorZ};
            floor.gap=gap;floor.supportArea=vertexAreas[v];
            floor.friction=std::sqrt(mesh.friction*.3);
            batch.contacts.push_back(floor);
        }
        lagFriction(batch,positions,contactStiffness);
    }
    lastFrozenEnergy=objective(positions,batch,frictionReference,dt);
    size_t activeFaces=0,activeVertices=0;for(auto m:topology.meshes)if(m.active){activeFaces+=m.faceEnd-m.faceBegin;activeVertices+=m.vertexEnd-m.vertexBegin;}
    size_t rowBudget=10*activeFaces+bendWeights.size()+7*seams.stitches.size()+seams.bends.size()+3*batch.contacts.size()+6*activeVertices+3*recoveryGuidesFrozen.size();
    if(rowBudget*sizeof(Row)>256*1024*1024||rowBudget>reverseEntryBudget/10)
        throw std::runtime_error("static row scratch budget exceeded");
    rows.reserve(rowBudget);entries.reserve(std::min(rowBudget*4,size_t(reverseEntryBudget)));
    auto add=[&](Row row){Row unique;unique.k=row.k;
        for(unsigned i=0;i<row.count;++i){unsigned j=0;for(;j<unique.count;++j)if(unique.ids[j]==row.ids[i])break;
            if(j==unique.count){unique.ids[j]=row.ids[i];++unique.count;}unique.jac[j]+=row.jac[i];}
        auto index=checkedIndex(rows.size());rows.push_back(unique);
        for(unsigned j=0;j<unique.count;++j)entries.emplace_back(unique.ids[j],index);};
    for(uint32_t face=0;face<material.size();++face)if(topology.meshes[topology.faceMesh[face]].active){auto ids=topology.face(face);auto r=material[face];Vec3 f0{},f1{};
        for(unsigned c=0;c<3;++c){f0+=positions.get(ids[c])*r.g0[c];f1+=positions.get(ids[c])*r.g1[c];}
        auto barrier=membraneAreaBarrier(r,{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])});
        if(barrier.second>0){Row row;row.k=r.area*elasticLoading*barrier.second;row.count=3;
            for(unsigned c=0;c<3;++c){row.ids[c]=ids[c];row.jac[c]=barrier.gradient[c];}add(row);}
        double c0=std::sqrt(r.c00),c1=std::sqrt(std::max(0.,r.c11-r.c01*r.c01/r.c00)),c2=std::sqrt(r.shear);
        for(unsigned a=0;a<3;++a){Row row;row.k=r.area*elasticLoading;row.count=3;
            for(unsigned c=0;c<3;++c){row.ids[c]=ids[c];row.jac[c]=a==0?f0*(c0*r.g0[c])+f1*(r.c01/c0*r.g1[c]):
                a==1?f1*(c1*r.g1[c]):(f1*r.g0[c]+f0*r.g1[c])*c2;}add(row);}
        // Positive spectral part of the 2x2 membrane prestress, repeated for
        // each spatial axis. Together with GN this is a symmetric PSD modified
        // Newton tangent; compressed modes never make ordinary PCG indefinite.
        double e0=.5*(dot(f0,f0)-1),e1=.5*(dot(f1,f1)-1),e2=dot(f0,f1);
        double s0=r.c00*e0+r.c01*e1,s1=r.c01*e0+r.c11*e1,s2=r.shear*e2;
        double angle=.5*std::atan2(2*s2,s0-s1),cs=std::cos(angle),sn=std::sin(angle);
        for(unsigned mode=0;mode<2;++mode){double u=mode?-sn:cs,w=mode?cs:sn;
            double stress=std::max(0.,s0*u*u+2*s2*u*w+s1*w*w);
            for(unsigned axis=0;axis<3;++axis){Row row;row.k=r.area*elasticLoading*stress;row.count=3;
                for(unsigned c=0;c<3;++c){row.ids[c]=ids[c];row.jac[c][axis]=u*r.g0[c]+w*r.g1[c];}add(row);}}}
    for(uint32_t e=0;e<bendWeights.size();++e)if(bendWeights[e].stiffness>0){Row row;row.count=4;
        row.ids={topology.edgeA[e],topology.edgeB[e],topology.edgeOpp0[e],topology.edgeOpp1[e]};std::array<Vec3,4> grad;
        double angle=dihedral({positions.get(row.ids[0]),positions.get(row.ids[1]),positions.get(row.ids[2]),positions.get(row.ids[3])},&grad);
        row.k=bendWeights[e].effective(std::remainder(angle-restAngles[e],2*3.14159265358979323846))*elasticLoading;
        for(unsigned c=0;c<4;++c)row.jac[c]=grad[c];add(row);}
    for(const auto& s:seams.stitches){
        if(s.side!=0){for(const auto& r:surfaceStitchRows(s,positions,seams.progress)){Row row;row.k=s.stiffness*(.01+.99*seams.progress)*seams.stiffnessScale;row.count=8;
                for(unsigned c=0;c<8;++c){row.ids[c]=r.vertices[c];row.jac[c]=r.gradient[c];}add(row);}continue;}
        Vec3 difference{};for(unsigned c=0;c<4;++c)if(s.weights[c]!=0)difference+=positions.get(s.vertices[c])*s.weights[c];
        auto normal=unit(difference);for(unsigned a=0;a<4;++a){Row row;row.k=s.stiffness*(.01+.99*seams.progress)*seams.stiffnessScale*(a==0?seams.progress:1-seams.progress);row.count=4;
            Vec3 direction=normal;if(a>0){direction={};direction[a-1]=1;}
            for(unsigned c=0;c<4;++c){row.ids[c]=s.weights[c]!=0?s.vertices[c]:s.vertices[0];row.jac[c]=direction*s.weights[c];}add(row);}
        double gap=s.targetGap(seams.progress);
        double tangent=s.stiffness*(.01+.99*seams.progress)*seams.stiffnessScale*seams.progress*
            std::max(0.,1-gap/std::max(length(difference),1e-15));
        for(unsigned a=0;a<3;++a){Row row;row.k=tangent;row.count=4;Vec3 direction{};direction[a]=1;direction=direction-normal*normal[a];
            for(unsigned c=0;c<4;++c){row.ids[c]=s.weights[c]!=0?s.vertices[c]:s.vertices[0];row.jac[c]=direction*s.weights[c];}add(row);}}
    for(const auto& b:seams.bends){std::array<Vec3,4> x,grad;if(!seamHingeGeometry(b,positions,x))continue;
        double delta=std::remainder(dihedral(x,&grad)-seams.chains[b.chain].restAngle,2*3.14159265358979323846);
        Row row;row.k=b.bend.effective(delta)*seams.progress*seams.stiffnessScale;row.count=10;row.ids=b.vertices;
        for(unsigned v=0;v<10;++v)for(unsigned c=0;c<4;++c)row.jac[v]+=grad[c]*b.weights[c][v];add(row);}
    for(const auto& c:batch.contacts){Vec3 diff=-c.offset,slip{};for(unsigned j=0;j<4;++j){diff+=positions.get(c.vertices[j])*c.weights[j];slip+=(positions.get(c.vertices[j])-frictionReference.get(c.vertices[j]))*c.weights[j];}
        double d=std::max(dot(diff,c.normal),separationEpsilon),tau=c.gap*.5;
        slip=slip-c.normal*dot(slip,c.normal);double eps=std::max(dt*.0001,1e-9),den2=dot(slip,slip)+eps*eps;
        double scale=c.friction*c.laggedNormalLoad/std::sqrt(den2);Vec3 t=unit(slip);
        if(length(t)<.5)t=unit(cross(c.normal,std::abs(c.normal.x)<.8?Vec3{1,0,0}:Vec3{0,1,0}));
        for(unsigned a=0;a<3;++a){Row row;row.count=4;
            Vec3 direction=a==0?c.normal:a==1?t:cross(c.normal,t);
            row.k=a==0?(d>=c.gap?0:c.supportArea*c.mollifier*contactStiffness*(d>=tau?1:tau*tau/(d*d))):a==1?scale*eps*eps/den2:scale;
            for(unsigned j=0;j<4;++j){row.ids[j]=c.vertices[j];row.jac[j]=direction*c.weights[j];}add(row);}}
    for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active&&pinStrength[v]>0&&pinStrength[v]<.999)
        for(unsigned a=0;a<3;++a){Row row;row.ids[0]=v;row.jac[0][a]=1;row.count=1;row.k=adjustableAnchorStiffness*pinStrength[v]*(pinFrames[v]==PinFrame::BodyAttached?10:1);add(row);}
    if(recoveryGuess)for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active)
        for(unsigned a=0;a<3;++a){Row row;row.ids[0]=v;row.jac[0][a]=1;row.count=1;row.k=masses[v]/(dt*dt)+recoveryGoalWeights[v];add(row);}
    if(recoveryGuess)for(const auto& guide:recoveryGuidesFrozen){Vec3 d=-guide.target;
        for(unsigned k=0;k<4;++k)if(guide.weights[k]!=0)d+=positions.get(guide.ids[k])*guide.weights[k];
        double stiffness=recoveryGuideSpring(guide.stiffness,guide.forceCap,length(d)).stiffness;
        for(unsigned a=0;a<3;++a){Row row;row.count=4;row.k=stiffness;
            for(unsigned k=0;k<4;++k){row.ids[k]=guide.ids[k];row.jac[k][a]=guide.weights[k];}add(row);}}
    if(!cacheStaticStructure||!staticCache||staticCache.use_count()!=1)staticCache=std::make_shared<StaticCache>();
    auto& cache=*staticCache;
    if(cache.entries!=entries||cache.participation.offsets.size()!=positions.size()+1){
        cache.entries=entries;cache.participation=makeCsr(checkedIndex(positions.size()),std::move(entries));}
    const auto& participation=cache.participation;
    rowProfile.stop();
    auto free=[&](uint32_t v){return topology.meshes[topology.vertexMesh[v]].active&&!(pinStrength[v]>=.999&&pinFrames[v]!=PinFrame::BodyAttached);};
    std::vector<uint32_t> active;for(uint32_t v=0;v<positions.size();++v)if(free(v))active.push_back(v);
    Soa3 gradient;gradient.resize(positions.size());std::vector<Mat3> blocks(positions.size());
    auto kernel=[&](uint32_t v){if(!topology.meshes[topology.vertexMesh[v]].active||(pinStrength[v]>=.999&&pinFrames[v]!=PinFrame::BodyAttached))return;
        Vec3 f{};Mat3 ignored;physicalBlock(v,batch,frictionReference,dt,f,ignored);
        if(recoveryGuess){f.z-=masses[v]*gravity; // Gravity is already in the inertial guess.
            f+=(recoveryGuess->get(v)-positions.get(v))*(masses[v]/(dt*dt))+
                (recoveryGoals.get(v)-positions.get(v))*recoveryGoalWeights[v];}gradient.set(v,-f);
        blocks[v]=Mat3::identity(std::max(masses[v]*100,1e-8));
        for(uint32_t j=participation.offsets[v];j<participation.offsets[v+1];++j){const auto& row=rows[participation.ids[j]];
            for(unsigned c=0;c<row.count;++c)if(row.ids[c]==v)blocks[v].addOuter(row.jac[c],row.jac[c],row.k);}};
    if(parallelFor)parallelFor(0,checkedIndex(positions.size()),kernel);else for(uint32_t v=0;v<positions.size();++v)kernel(v);
    if(recoveryGuess)for(const auto& guide:recoveryGuidesFrozen){Vec3 d=-guide.target;for(unsigned k=0;k<4;++k)if(guide.weights[k]!=0)d+=positions.get(guide.ids[k])*guide.weights[k];
        double stiffness=recoveryGuideSpring(guide.stiffness,guide.forceCap,length(d)).stiffness;
        for(unsigned k=0;k<4;++k)if(guide.weights[k]!=0){auto v=guide.ids[k];gradient.set(v,gradient.get(v)+d*(stiffness*guide.weights[k]));}}
    if(!std::isfinite(staticCurvatureDamping)||staticCurvatureDamping<0||staticCurvatureDamping>1)throw std::runtime_error("invalid static trust damping");
    settleMetrics.trustScale=trustScale;
    std::vector<double> regularization(positions.size());for(auto v:active){regularization[v]=std::max(masses[v]*trustScale,1e-8)*(1+staticCurvatureDamping);
        for(unsigned a=0;a<3;++a)blocks[v].a[a][a]+=regularization[v]-std::max(masses[v]*100,1e-8);}
    std::vector<Mat3> inverse(blocks.size());for(auto v:active)for(unsigned a=0;a<3;++a){Vec3 axis{};axis[a]=1;auto column=solvePositive(blocks[v],axis,true);
        for(unsigned b=0;b<3;++b)inverse[v].a[b][a]=column[b];}
    // Sparse Cholesky patch preconditioning captures seam/common and long
    // cloth modes that diagonal blocks cannot. Keep the matrix-free operator
    // and verify its linear residual independently. Large previews fall back
    // to the bounded block profile; this is a CPU profile, not a GPU layout.
    std::vector<int> dof(positions.size(),-1);for(size_t i=0;i<active.size();++i)dof[active[i]]=int(3*i);
    auto& factor=cache.factor;
    bool factored=false;
    size_t nonzeros=active.size()*3;
    for(const auto& row:rows){size_t count=0;for(unsigned c=0;c<row.count;++c)if(dof[row.ids[c]]>=0)
        for(unsigned a=0;a<3;++a)count+=row.jac[c][a]!=0;nonzeros+=count*(count+1)/2;}
    settleMetrics.matrixContributions=nonzeros;
    // On a resting garment reuse the factor for two more directions. Only
    // the preconditioner lags. Forces, contacts and products use current rows.
    const bool reuse=garment&&cache.reuse&&cache.active==active;
    if(reuse){
        --cache.reuse;
        factored=true;
    } else if(!active.empty()&&active.size()<=10000&&nonzeros<=6000000){
        SpeedScope setupProfile(SpeedKernel::StaticMatrix);
        std::vector<uint64_t> pattern;std::vector<double> values;
        pattern.reserve(nonzeros);values.reserve(nonzeros);
        auto append=[&](int ri,int cj,double value){pattern.push_back((uint64_t(uint32_t(cj))<<32)|uint32_t(ri));values.push_back(value);};
        for(auto v:active)for(unsigned a=0;a<3;++a)append(dof[v]+a,dof[v]+a,regularization[v]);
        for(const auto& row:rows)for(unsigned i=0;i<row.count;++i)if(dof[row.ids[i]]>=0)
            for(unsigned j=0;j<row.count;++j)if(dof[row.ids[j]]>=0)for(unsigned a=0;a<3;++a)for(unsigned b=0;b<3;++b){
                double k=row.k*row.jac[i][a]*row.jac[j][b];
                int ri=dof[row.ids[i]]+a,cj=dof[row.ids[j]]+b;
                if(k!=0&&ri>=cj)append(ri,cj,k);}
        if(cache.pattern!=pattern||cache.active!=active){
            bool rebuild=cache.active!=active||cache.matrix.rows()!=int(active.size()*3);
            if(!rebuild)for(auto key:pattern){int col=int(key>>32),row=int(uint32_t(key));
                auto begin=cache.matrix.innerIndexPtr()+cache.matrix.outerIndexPtr()[col];
                auto end=cache.matrix.innerIndexPtr()+cache.matrix.outerIndexPtr()[col+1];
                auto found=std::lower_bound(begin,end,row);if(found==end||*found!=row){rebuild=true;break;}}
            if(rebuild){
                std::vector<Eigen::Triplet<double>> triplets;triplets.reserve(pattern.size()+cache.matrix.nonZeros());
                // Keep a conservative union when contacts disappear. Ordering
                // changes only for new graph edges or a changed free-DoF set.
                if(cache.active==active)for(int col=0;col<cache.matrix.outerSize();++col)
                    for(Eigen::SparseMatrix<double>::InnerIterator it(cache.matrix,col);it;++it)triplets.emplace_back(int(it.row()),int(it.col()),0.);
                for(auto key:pattern)triplets.emplace_back(int(uint32_t(key)),int(key>>32),0.);
                cache.matrix.resize(int(active.size()*3),int(active.size()*3));
                cache.matrix.setFromTriplets(triplets.begin(),triplets.end());cache.matrix.makeCompressed();
                {SpeedScope symbolicProfile(SpeedKernel::StaticOrdering);factor.analyzePattern(cache.matrix);}
            }
            cache.contributionSlots.clear();cache.contributionSlots.reserve(pattern.size());
            for(auto key:pattern){int col=int(key>>32),row=int(uint32_t(key));
                auto begin=cache.matrix.innerIndexPtr()+cache.matrix.outerIndexPtr()[col];
                auto end=cache.matrix.innerIndexPtr()+cache.matrix.outerIndexPtr()[col+1];
                cache.contributionSlots.push_back(int(std::lower_bound(begin,end,row)-cache.matrix.innerIndexPtr()));}
            cache.pattern=std::move(pattern);cache.active=active;
        }
        std::fill(cache.matrix.valuePtr(),cache.matrix.valuePtr()+cache.matrix.nonZeros(),0.);
        for(size_t i=0;i<values.size();++i)cache.matrix.valuePtr()[cache.contributionSlots[i]]+=values[i];
        {SpeedScope factorProfile(SpeedKernel::StaticFactor);factor.factorize(cache.matrix);}
        factored=factor.info()==Eigen::Success&&factor.vectorD().minCoeff()>0;
        cache.reuse=garment&&factored?2:0;
    }
    settleMetrics.sparsePreconditioner=factored;
    Eigen::VectorXd rhs(active.size()*3);
    auto precondition=[&](const Soa3& input,Soa3& output){
        if(factored){for(auto v:active)for(unsigned a=0;a<3;++a)rhs[dof[v]+a]=input.get(v)[a];
            Eigen::VectorXd solved=factor.solve(rhs);
            if(!solved.allFinite())throw std::runtime_error("nonfinite sparse preconditioner");
            for(auto v:active)output.set(v,{solved[dof[v]],solved[dof[v]+1],solved[dof[v]+2]});}
        else for(auto v:active)output.set(v,inverse[v]*input.get(v));};
    auto inner=[&](const Soa3& a,const Soa3& b){double d=0;for(auto v:active)d+=dot(a.get(v),b.get(v));return d;};
    std::vector<double> contractions(rows.size());
    auto product=[&](const Soa3& input,Soa3& output){output.resize(positions.size());std::fill(contractions.begin(),contractions.end(),0);
        for(uint32_t j=0;j<rows.size();++j){const auto& row=rows[j];for(unsigned c=0;c<row.count;++c)contractions[j]+=dot(row.jac[c],input.get(row.ids[c]))*row.k;}
        for(auto v:active){Vec3 result=input.get(v)*regularization[v];
            for(uint32_t j=participation.offsets[v];j<participation.offsets[v+1];++j){auto index=participation.ids[j];const auto& row=rows[index];
                for(unsigned c=0;c<row.count;++c)if(row.ids[c]==v)result+=row.jac[c]*contractions[index];}
            output.set(v,result);}};
    Soa3 direction;direction.resize(positions.size());
    Soa3 residual=gradient,z,p,ap;z.resize(positions.size());p.resize(positions.size());
    for(auto v:active)residual.set(v,-gradient.get(v));precondition(residual,z);p=z;
    double rz=inner(residual,z),initialNorm=inner(residual,residual);
    settleMetrics.linearStatus="iteration cap";settleMetrics.pcgIterations=0;
    {
    SpeedScope linearProfile(SpeedKernel::LinearSolve);
    // Bound work between updates, including on meshes too large to factor.
    const unsigned iterations=garment?(reuse?5:48):512;
    for(unsigned iteration=0;iteration<iterations&&rz>1e-30;++iteration){++settleMetrics.pcgIterations;product(p,ap);double pap=inner(p,ap);if(!(pap>0&&std::isfinite(pap))){settleMetrics.linearStatus="nonpositive curvature";break;}
        double alpha=rz/pap;for(auto v:active){direction.set(v,direction.get(v)+p.get(v)*alpha);residual.set(v,residual.get(v)-ap.get(v)*alpha);}
        if(inner(residual,residual)<=std::max(1e-24,initialNorm*1e-8)){settleMetrics.linearStatus="converged";break;}
        precondition(residual,z);
        double next=inner(residual,z),beta=next/rz;for(auto v:active)p.set(v,z.get(v)+p.get(v)*beta);rz=next;}
    }
    if(inner(gradient,direction)>=0)for(uint32_t v=0;v<direction.size();++v)direction.set(v,-gradient.get(v)*1e-5);
    settleMetrics.linearRelativeResidual=std::sqrt(inner(residual,residual)/std::max(initialNorm,1e-30));
    auto attempt=[&](Soa3& intent,bool common,bool allowTiny=false){SpeedScope lineProfile(SpeedKernel::LineSearch);double longest=0;for(auto v:active)longest=std::max(longest,length(intent.get(v)));
        if(longest>cap)for(auto v:active)intent.set(v,intent.get(v)*(cap/longest));
        // Leave the same clearance as ordinary steps before checking the
        // resulting direction against the cloth and body.
        if(garment&&std::isfinite(floorZ))for(auto v:active)
            intent.z[v]=std::max(intent.z[v],-.85*std::max(0.,positions.z[v]-floorZ));
        auto bounds=truncate(topology,positions,intent,batch,boundMode,.85,common,parallelFor,&datWorkspace);metrics.limited+=bounds.limited;metrics.uncertified+=bounds.uncertified;
        std::vector<uint8_t> proposedLimited(positions.size(),0);
        for(auto v:active){bounds.fractions[v]*=skinOffsetFraction(v,positions.get(v),intent.get(v)*bounds.fractions[v]);if(bounds.fractions[v]<.999&&length(intent.get(v))>1e-12)proposedLimited[v]=1;intent.set(v,intent.get(v)*bounds.fractions[v]);}
        double slope=inner(gradient,intent);if(slope>=0){for(auto v:active)settleMetrics.rejectedDatLimits+=proposedLimited[v];return false;}
        double e=objective(positions,batch,frictionReference,dt),fraction=1;Soa3 next=positions;
        for(unsigned trial=0;trial<32;++trial){for(auto v:active)next.set(v,positions.get(v)+intent.get(v)*fraction);
            double after=objective(next,batch,frictionReference,dt);
            if(std::isfinite(after)&&after<=e+1e-4*slope*fraction){
                // One almost blocked vertex must not make a tiny common step
                // preempt useful independent/local proposals. Keep it as the
                // final certified descent fallback if those alternatives fail.
                // If independent clipping needs more than two halvings,
                // try preserving the coupled direction instead.
                if(!allowTiny&&(common?fraction*bounds.fractions.front()<.01:garment&&fraction<.25)){
                    for(auto v:active)settleMetrics.rejectedDatLimits+=proposedLimited[v];return false;}
                // A common line-search reduction preserves the independently
                // certified support bounds; owned element publication still gates.
                for(auto v:active)metrics.maxStep=std::max(metrics.maxStep,length(next.get(v)-positions.get(v)));
                if(!publish(next,CheckPhase::Color))return false;
                for(auto v:active)limited[v]|=proposedLimited[v];
                settleMetrics.acceptedFraction=fraction*(common?bounds.fractions.front():1);
                Soa3 hi;product(intent,hi);double predicted=-fraction*slope-.5*fraction*fraction*inner(intent,hi);
                double ratio=predicted>0?(e-after)/predicted:0;
                if(ratio>.75&&fraction>=.99)trustScale=std::max(.001,trustScale*.5);
                else if(ratio<.25||fraction<.25)trustScale=std::min(1e6,trustScale*4);
                stepWork+=after-e;lastFrozenEnergy=after;return true;}
            ++settleMetrics.backtracks;fraction*=.5;}
        for(auto v:active)settleMetrics.rejectedDatLimits+=proposedLimited[v];return false;};
    auto original=direction;
    if(recoveryGuess&&!batch.capsulePairs.empty()){
        // Solve a small feasible-direction projection at capsule bottlenecks.
        // It changes only the proposal: fresh DAT and the same frozen objective
        // still certify the resulting chord. No positional projection occurs.
        for(unsigned sweep=0;sweep<12;++sweep)for(const auto& pair:batch.capsulePairs)
            if(pair.supportGap-pair.reserve<.001)for(auto v:topology.face(pair.face))if(free(v)){
                auto d=direction.get(v);double approach=dot(d,pair.normal);
                if(approach<1e-7)direction.set(v,d+pair.normal*(1e-7-approach));}
        if(attempt(direction,false))return true;
        direction=original;
    }
    // A tight contact at a cuff need not slow down a free hem.
    if(attempt(direction,!garment))return true;
    direction=original;if(attempt(direction,garment))return true;
    // Independent DAT fractions can turn a globally descending coupled step
    // into ascent. Per-vertex SPD-preconditioned gradient descent remains a
    // descent direction under any nonnegative independent fractions. Rebuild
    // DAT for this changed intent; never reuse the coupled-step certificate.
    for(auto v:active)direction.set(v,-(inverse[v]*gradient.get(v)));
    ++settleMetrics.fallbacks;
    if(attempt(direction,false,true))return true;
    direction=original;if(attempt(direction,true,true))return true;
    ++settleMetrics.noOps;settleMetrics.acceptedFraction=0;settleMetrics.linearStatus+="; numerical no progress";trustScale=std::min(1e6,trustScale*4);
    return true;
}
void VbdScene::physicalBlock(uint32_t v,const ContactBatch& batch,const Soa3& previous,double dt,Vec3& f,Mat3& h) const {
    f.z+=masses[v]*gravity;seams.block(v,positions,f,h);
    if(!elasticSegments.empty())elasticBlock(v,f,h);
    if(!trianglePressures.empty()||!triangleLayers.empty())pieceLoadBlock(v,f,h);
    for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){auto face=topology.faces.ids[j];auto ids=topology.face(face);
        Vec3 force{};Mat3 block;membraneBlock(material[face],{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])},ids[0]==v?0:ids[1]==v?1:2,force,block);
        f+=force*elasticLoading;for(unsigned a=0;a<3;++a)for(unsigned b=0;b<3;++b)h.a[a][b]+=block.a[a][b]*elasticLoading;}
    for(uint32_t j=hinges.offsets[v];j<hinges.offsets[v+1];++j){auto e=hinges.ids[j];
        std::array<uint32_t,4> ids{topology.edgeA[e],topology.edgeB[e],topology.edgeOpp0[e],topology.edgeOpp1[e]};unsigned corner=0;while(ids[corner]!=v)++corner;
        bendingBlock({positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2]),positions.get(ids[3])},restAngles[e],bendWeights[e].scaled(elasticLoading),corner,f,h);}
    for(uint32_t j=batch.participation.offsets[v];j<batch.participation.offsets[v+1];++j)
        contactBlock(batch.contacts[batch.participation.ids[j]],v,positions,previous,dt,contactStiffness,f,h);
    if(std::isfinite(floorZ)){const auto vm=topology.vertexMesh[v];const auto& mesh=topology.meshes[vm];
        floorContactBlock(positions.get(v),previous.get(v),floorZ,mesh.halfThickness+.0005,
            std::sqrt(mesh.friction*.3),vertexAreas[v],dt,contactStiffness,f,h);}
    if(pinStrength[v]>0&&pinStrength[v]<.999){Vec3 target=pinTargets.get(v);
        if(pinFrames[v]==PinFrame::BodyAttached)for(const auto& a:attachments)if(a.vertex==v){
                target=bodyAttachmentTarget(a,topology,trajectory.analytic()?trajectory.target:positions);break;}
        double k=adjustableAnchorStiffness*pinStrength[v]*(pinFrames[v]==PinFrame::BodyAttached?10:1);
        f+=(target-positions.get(v))*k;for(unsigned a=0;a<3;++a)h.a[a][a]+=k;}
}
void VbdScene::measureSettle(double dt,const std::vector<uint8_t>& limited) {
    SpeedScope profile(SpeedKernel::SettleMeasure);
    auto batch=epoch();std::vector<double> residuals;settleMetrics.forceMax=settleMetrics.reactionMax=0;
    settleMetrics.forceMaxN=settleMetrics.forceL2N=settleMetrics.forceDensityMax=0;settleMetrics.forceComponentL2N={};
    settleMetrics.datLimitedVertices=settleMetrics.freeVertices=0;
    for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active){Vec3 f{};Mat3 h;
        physicalBlock(v,batch,frictionReference,dt,f,h);
        if(!finite(f)||!std::isfinite(length(f)))throw std::runtime_error("nonfinite measured force or norm");
        if(pinStrength[v]>=.999&&pinFrames[v]!=PinFrame::BodyAttached){settleMetrics.reactionMax=std::max(settleMetrics.reactionMax,length(f));continue;}
        ++settleMetrics.freeVertices;settleMetrics.datLimitedVertices+=limited[v]!=0;
        settleMetrics.forceMaxN=std::max(settleMetrics.forceMaxN,length(f));settleMetrics.forceL2N+=dot(f,f);
        double area=vertexAreas[v];
        settleMetrics.forceDensityMax=std::max(settleMetrics.forceDensityMax,length(f)/std::max(area,1e-15));
        std::array<Vec3,7> components{};Mat3 ignored;
        seams.block(v,positions,components[1],ignored);
        for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){auto face=topology.faces.ids[j];auto ids=topology.face(face);
            membraneBlock(material[face],{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])},ids[0]==v?0:ids[1]==v?1:2,components[0],ignored);}
        for(uint32_t j=hinges.offsets[v];j<hinges.offsets[v+1];++j){auto e=hinges.ids[j];std::array<uint32_t,4> ids{topology.edgeA[e],topology.edgeB[e],topology.edgeOpp0[e],topology.edgeOpp1[e]};
            unsigned corner=0;while(ids[corner]!=v)++corner;bendingBlock({positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2]),positions.get(ids[3])},restAngles[e],bendWeights[e],corner,components[2],ignored);}
        for(uint32_t j=batch.participation.offsets[v];j<batch.participation.offsets[v+1];++j){auto c=batch.contacts[batch.participation.ids[j]];Vec3 all{},normal{};
            contactBlock(c,v,positions,frictionReference,dt,contactStiffness,all,ignored);c.friction=0;
            contactBlock(c,v,positions,frictionReference,dt,contactStiffness,normal,ignored);components[3]+=normal;components[4]+=all-normal;}
        components[6]={0,0,masses[v]*gravity};Vec3 sum{};for(unsigned c=0;c<7;++c)if(c!=5)sum+=components[c];components[5]=f-sum;
        for(unsigned c=0;c<7;++c)settleMetrics.forceComponentL2N[c]+=dot(components[c],components[c]);
        double r=length(f)/std::max(masses[v]*std::abs(gravity),settleForceFloor);residuals.push_back(r);settleMetrics.forceMax=std::max(settleMetrics.forceMax,r);}
    std::sort(residuals.begin(),residuals.end());settleMetrics.forceP95=residuals.empty()?0:residuals[size_t(std::ceil(.95*residuals.size()))-1];
    settleMetrics.forceL2N=std::sqrt(settleMetrics.forceL2N);for(auto& n:settleMetrics.forceComponentL2N)n=std::sqrt(n);
    for(auto value:{settleMetrics.forceP95,settleMetrics.forceMax,settleMetrics.forceL2N,settleMetrics.forceDensityMax})
        if(!std::isfinite(value))throw std::runtime_error("nonfinite aggregate force or normalized residual");
    for(auto value:settleMetrics.forceComponentL2N)
        if(!std::isfinite(value))throw std::runtime_error("nonfinite force component norm");
    double e=objective(positions,batch,frictionReference,dt);
    if(!std::isfinite(e))throw std::runtime_error("nonfinite measured objective");
    settleMetrics.contactRefreshEnergy=e-lastFrozenEnergy;
    acceptedWork+=stepWork;settleMetrics.frozenWork=stepWork;
    ++settleMetrics.steps;settleMetrics.seconds+=dt;
    settleWindow.push_back({positions,acceptedWork,metrics.maxSpeed,settleMetrics.seconds,settleMetrics.forceP95,settleMetrics.forceMax});
    while(settleWindow.size()>31&&settleWindow.back().time-settleWindow[1].time>=.25)settleWindow.pop_front();
    settleMetrics.windowMaxSpeed=settleMetrics.windowPositionChange=0;
    const auto& first=settleWindow.front();
    double windowForceP95=0,windowForceMax=0;settleMetrics.energyRelativeChange=0;
    for(const auto& sample:settleWindow){settleMetrics.windowMaxSpeed=std::max(settleMetrics.windowMaxSpeed,sample.speed);
        windowForceP95=std::max(windowForceP95,sample.forceP95);windowForceMax=std::max(windowForceMax,sample.forceMax);
        settleMetrics.energyRelativeChange=std::max(settleMetrics.energyRelativeChange,std::abs(sample.energy-first.energy)/energyScale);
        for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active)
            settleMetrics.windowPositionChange=std::max(settleMetrics.windowPositionChange,length(sample.positions.get(v)-first.positions.get(v)));}
    bool closure=true;for(auto gap:seams.gaps(positions))if(gap.errorP95>.001||gap.errorMax>.002)closure=false;
    bool ready=settleWindow.size()>=31&&settleWindow.back().time-first.time+dt*1e-9>=.25;
    bool equilibrated=windowForceP95<=1e-3&&windowForceMax<=1e-2&&settleMetrics.windowMaxSpeed<=.002&&
        settleMetrics.windowPositionChange<=.0001&&settleMetrics.energyRelativeChange<=1e-4;
    if(ready&&equilibrated&&trajectory.exact()&&closure)settleMetrics.verdict=SettleVerdict::Settled;
    else {double r=settleMetrics.forceP95;
        if(r<lastResidual*.99){lastResidual=r;noProgressSeconds=0;}else noProgressSeconds+=dt;
        settleMetrics.verdict=!ready?SettleVerdict::PendingWindow:noProgressSeconds>=1?
            (settleMetrics.datLimitedVertices&&settleMetrics.windowPositionChange<=.0001&&settleMetrics.windowMaxSpeed<=.002?
                SettleVerdict::DatLocked:SettleVerdict::Slow):SettleVerdict::PendingWindow;
        // Accumulated binary64 time can land just below an exact step budget.
        // This rounds only the work clock, never geometry or target progress.
        if(settleMetrics.seconds+dt*1e-9>=settleWorkSeconds)settleMetrics.verdict=SettleVerdict::WorkCap;}
}
static double weldFloor(const PreparedDat& bounds,uint32_t v){
    double z=bounds.reference.z[v];
    return z-bounds.floorGamma*std::max(0.,z-bounds.floorZ);
}
// Project the contact bounds on the joined points, so moving one side of
// a seam also moves its other side. This is only a proposal for truncate().
static void projectWeld(const Topology& t, const Soa3& x, const ContactBatch& batch,
                        const PreparedDat& bounds, const std::vector<uint32_t>& group,
                        std::vector<uint8_t> fixed, Soa3& joined) {
    for(uint32_t v=0;v<x.size();++v)
        if(!t.movingVertex(v)||bounds.frozen[v])fixed[group[v]]=1;
    struct Row {
        uint32_t a,b;
        Vec3 normal;
        double slack;
    };
    std::vector<Row> rows;
    for(size_t i=0;i<batch.candidates.size();++i){
        const auto& pair=batch.candidates[i];
        const auto& plane=batch.datPlanes[i];
        DatPair corners(t,batch,pair);
        const auto& ids=corners.ids;
        auto split=corners.positive;
        double minus,gap=corners.gap(plane.supports,minus);
        double reserve=corners.reserve(t,batch,gap);
        // truncate() bounds the fastest closing corners by the smallest
        // support gap. Stay just inside its .85 limit during projection.
        double slack=.84*std::max(0.,gap-reserve);
        if(slack>=2*bounds.radius)continue;
        for(unsigned j=0;j<split;++j)for(unsigned k=split;k<4;++k){
            auto a=ids[j],b=ids[k];
            if(fixed[group[a]]&&fixed[group[b]])continue;
            rows.push_back({a,b,plane.normal,slack});
        }
    }
    for(unsigned sweep=0;sweep<64;++sweep){
        double worst=0;
        for(const auto& row:rows){
            auto u=group[row.a],v=group[row.b];
            Vec3 relative=(joined.get(v)-x.get(row.b))-(joined.get(u)-x.get(row.a));
            double excess=dot(row.normal,relative)-row.slack;
            if(excess<=0)continue;
            worst=std::max(worst,excess);
            auto correction=row.normal*(excess/(2-fixed[u]-fixed[v]));
            if(!fixed[u])joined.set(u,joined.get(u)+correction);
            if(!fixed[v])joined.set(v,joined.get(v)-correction);
        }
        for(uint32_t v=0;v<x.size();++v){
            auto w=group[v];
            if(fixed[w])continue;
            auto d=joined.get(w)-x.get(v);
            double distance=length(d),radius=.999*bounds.radius;
            if(distance>radius){
                worst=std::max(worst,distance-radius);
                joined.set(w,x.get(v)+d*(radius/distance));
            }
            if(std::isfinite(bounds.floorZ)){
                double low=weldFloor(bounds,v);
                worst=std::max(worst,low-joined.z[w]);
                joined.z[w]=std::max(joined.z[w],low);
            }
        }
        if(worst<1e-12)break;
    }
}
bool VbdScene::weldConstructedSeams(double finishGap) {
    auto wait=[&](const std::string& reason){diagnostic.message="construction weld pending: "+reason;return true;};
    if(!trajectory.exact())return wait("requested exact body required");
    if(trajectory.target.size()==positions.size())for(uint32_t v=0;v<positions.size();++v)
        if(!topology.meshes[topology.vertexMesh[v]].active&&length(positions.get(v)-trajectory.target.get(v))!=0)
            return wait("requested collider coordinates differ");
    // Once springs enter the existing near-coincident admission band, try a
    // coupled closure chord. Stiff per-vertex springs otherwise converge very
    // slowly when both ends must slide together along the body. The proposal
    // below must close to <=1 mm and retain every original path certificate.
    double widest=0;
    for(const auto& gap:seams.gaps(positions)){
        if(gap.errorMax>coincidentSeamTolerance||(finishGap&&gap.errorMax>finishGap))
            return wait(gap.name+" gap_m="+std::to_string(gap.errorMax));
        widest=std::max(widest,gap.errorMax);
    }
    // The normal step just tried the same weld at its usual radius.
    const double radius=finishGap?2.5*widest:0;
    if(finishGap&&radius<=queryRadius)return true;
    if(constructionWeldAllowed&&!constructionWeldAllowed())return wait("release active cloth manipulation");
    VbdScene next;
    next.topology.requireWornLayerOrder=topology.requireWornLayerOrder;
    next.topology.outfit=topology.outfit;
    next.topology.scaledSewnRestGap=topology.scaledSewnRestGap;
    for(uint32_t m=0;m<meshSources.size();++m){auto source=meshSources[m];
        source.positions=expand(m,!topology.meshes[m].active&&trajectory.target.size()==positions.size()?trajectory.target:positions);
        source.rest.resize(source.positions.size());
        source.pins.resize(source.positions.size());
        const auto range=topology.meshes[m];
        if(source.cornerRest.empty()) {
            for(uint32_t f=range.faceBegin;f<range.faceEnd;++f)for(unsigned k=0;k<3;++k)
                source.rest[particleMaps[m].originalTriangles[f-range.faceBegin][k]]=panelRest[f][k];
        } else {
            source.cornerRest.assign(panelRest.begin()+range.faceBegin,panelRest.begin()+range.faceEnd);
            if(range.active)for(auto& point:source.rest)point=point*elasticRestScale;
        }
        for(uint32_t i=0;i<source.pins.size();++i)if(particle(m,i)!=invalidId)source.pins[i]=pinStrength[particle(m,i)];
        if(!source.charts.empty()&&!topology.arbitraryCollider(m))source.charts.assign(faceCharts.begin()+range.faceBegin,faceCharts.begin()+range.faceEnd);
        next.addMesh(source,range.active!=0);
    }
    next.cook();
    if(next.constructionPending_)return wait("remaining separated seam chain");
    std::vector<uint32_t> remap(positions.size(),invalidId),count(next.positions.size(),0);
    for(uint32_t m=0;m<particleMaps.size();++m)for(uint32_t i=0;i<particleMaps[m].originalToParticle.size();++i)
        if(particle(m,i)!=invalidId)remap[particle(m,i)]=next.particle(m,i);
    for(uint32_t v=0;v<positions.size();++v)if(!topology.meshes[topology.vertexMesh[v]].active)
        next.positions.set(remap[v],positions.get(v));
    Soa3 expanded=positions,displacement;displacement.resize(positions.size());
    for(uint32_t v=0;v<positions.size();++v){expanded.set(v,next.positions.get(remap[v]));
        displacement.set(v,expanded.get(v)-positions.get(v));}
    // At the quotient boundary, only features that become actually incident
    // lose a separation plane. Every other self/body chord keeps ordinary DAT.
    // A fine panel can have a smaller search ball than the last gap.
    // Search far enough for one side to travel the whole gap (.425 of
    // the search radius), without changing the radius for normal steps.
    auto batch=epoch(nullptr,nullptr,radius);
    std::vector<Candidate> retained;std::vector<ContactBatch::DatPlane> retainedPlanes;
    const bool prepared=batch.datPlanes.size()==batch.candidates.size();
    for(uint32_t index=0;index<batch.candidates.size();++index){const auto& pair=batch.candidates[index];bool incident=false;
        if(pair.type==PairType::VertexFace){for(auto v:topology.face(pair.b))incident|=remap[pair.a]==remap[v];}
        else if(pair.type==PairType::EdgeEdge)for(auto a:{topology.edgeA[pair.a],topology.edgeB[pair.a]})
            for(auto b:{topology.edgeA[pair.b],topology.edgeB[pair.b]})incident|=remap[a]==remap[b];
        if(!incident){retained.push_back(pair);if(prepared)retainedPlanes.push_back(batch.datPlanes[index]);}
    }
    batch.candidates=std::move(retained);batch.datPlanes=std::move(retainedPlanes);batch.sewingSupports.clear();
    // The arithmetic midpoint can cut into a convex body corner even though
    // both seam ends are outside. Find ONE quotient position inside every
    // participant's ORIGINAL DAT half-spaces and query ball. Projection only
    // proposes a point: the unchanged chord/element and full exclusion gates
    // below remain authoritative.
    PreparedDat quotientBounds;quotientBounds.prepare(topology,positions,batch,.85,{},&displacement,parallelFor);
    quotientBounds.floorZ=floorZ;
    std::vector<uint32_t> groupSize(next.positions.size(),0);
    for(auto w:remap)++groupSize[w];
    std::vector<uint8_t> groupLocked(next.positions.size(),0);
    std::vector<uint32_t> winners(next.positions.size(),invalidId);
    auto priority=[&](uint32_t v){
        return pinFrames[v]==PinFrame::WorldLocked?2:pinFrames[v]==PinFrame::BodyAttached?1:0;
    };
    for(uint32_t v=0;v<positions.size();++v)if(pinStrength[v]>0) {
        auto& winner=winners[remap[v]];
        if(winner==invalidId || priority(v)>priority(winner))winner=v;
    }
    auto weldIssues=pinIssues;
    for(auto& issue:weldIssues)issue.vertex=remap[issue.vertex];
    for(uint32_t v=0;v<positions.size();++v)if(pinStrength[v]>0) {
        const auto w=remap[v], winner=winners[w];
        if(v==winner) {
            if(pinFrames[v]==PinFrame::WorldLocked && pinStrength[v]>=.999) {
                if(length(positions.get(v)-pinTargets.get(v))>1e-12)return wait("pending WorldLocked intent");
                groupLocked[w]=1;next.positions.set(w,positions.get(v));
            }
        } else {
            const auto gap=length(pinTargets.get(v)-pinTargets.get(winner));
            if(gap>1e-12 || pinFrames[v]!=pinFrames[winner] || pinStrength[v]!=pinStrength[winner]) {
                weldIssues.push_back({w,FitWarningCode::ConflictingPin,gap,winner,v});
                // Keep the intent witness even when the strict geometric weld must wait.
                if(std::none_of(pinIssues.begin(),pinIssues.end(),[&](const auto& issue) {
                    return issue.code==FitWarningCode::ConflictingPin && issue.primitive==winner && issue.other==v;
                }))pinIssues.push_back({winner,FitWarningCode::ConflictingPin,gap,winner,v});
            }
        }
    }
    for(unsigned sweep=0;sweep<64;++sweep)for(uint32_t v=0;v<positions.size();++v){auto w=remap[v];
        if(groupSize[w]<2||groupLocked[w]||!topology.meshes[topology.vertexMesh[v]].active)continue;
        auto y=next.positions.get(w),origin=positions.get(v);
        if(quotientBounds.frozen[v]||(pinFrames[v]==PinFrame::WorldLocked&&pinStrength[v]>=.999))y=origin;
        else {
            for(uint32_t p=quotientBounds.offsets[v];p<quotientBounds.offsets[v+1];++p){const auto& plane=quotientBounds.planes[p];
                double reserve=0;if(plane.pairIndex<batch.candidates.size()){const auto& pair=batch.candidates[plane.pairIndex];
                    bool body=pair.type==PairType::VertexFace?topology.meshes[topology.vertexMesh[pair.a]].solid||topology.meshes[topology.faceMesh[pair.b]].solid:
                        topology.meshes[topology.edgeMesh[pair.a]].solid||topology.meshes[topology.edgeMesh[pair.b]].solid;
                    if(body)reserve=2e-6;}
                double n2=dot(plane.normal,plane.normal),deficit=reserve-plane.slack-dot(plane.normal,y-origin);
                if(deficit>0&&n2>0)y+=plane.normal*(deficit/n2);
            }
            auto d=y-origin;double distance=length(d);if(distance>quotientBounds.radius)y=origin+d*(quotientBounds.radius/distance);
        }
        next.positions.set(w,y);
    }
    for(unsigned attempt=0;;++attempt){
        for(uint32_t v=0;v<positions.size();++v){expanded.set(v,next.positions.get(remap[v]));displacement.set(v,expanded.get(v)-positions.get(v));}
        for(const auto& gap:seams.gaps(expanded))if(gap.errorMax>constructionWeldTolerance)return wait("projected seam closure");
        for(uint32_t f=0;f<next.material.size();++f)if(next.topology.meshes[next.topology.faceMesh[f]].active){auto ids=next.topology.face(f);
            if(maximumStretch(next.material[f],{next.positions.get(ids[0]),next.positions.get(ids[1]),next.positions.get(ids[2])})>4.)return wait("projected closure stretch cap");}
        if(!validElementPath(topology,positions,expanded,trajectory.analytic(),parallelFor))return wait("element path");
        auto bounds=truncate(topology,positions,displacement,batch,boundMode,.85,true,parallelFor);
        double fraction=1;
        for(uint32_t v=0;v<positions.size();++v)if(length(displacement.get(v))>1e-12)
            fraction=std::min(fraction,bounds.fractions[v]);
        // Check both proposals against every original cloth point,
        // including neighbors moved by the coupled projection.
        if(std::isfinite(floorZ))for(auto v:topology.colors.ids)
            if(expanded.z[v]<weldFloor(quotientBounds,v))fraction=0;
        if(fraction>=1-1e-12)break;
        // Let the ordinary springs finish first. A prompt weld should
        // leave all the cloth away from the seam where it was.
        if(attempt||boundMode!=BoundMode::Planar||constructionSeconds<seams.duration+.025){
            if(constructionWeldBlockedObserver)constructionWeldBlockedObserver(batch,displacement);
            return wait("contact certificate fraction="+std::to_string(fraction));
        }
        projectWeld(topology,positions,batch,quotientBounds,remap,groupLocked,next.positions);
    }
    std::string reason;
    // Construction already uses runtime contact clearance on the exact body;
    // retain that positive DAT reserve and full crossing/inside exclusion.
    if(!validateRuntimeSurface(next.topology,next.positions,reason,trajectory.analytic(),parallelFor))return wait(reason);
    if(trajectory.analytic())for(uint32_t f=0;f<next.topology.faceA.size();++f)
        if(next.topology.meshes[next.topology.faceMesh[f]].active){auto ids=next.topology.face(f);
            for(const auto& capsule:trajectory.currentCapsules()){
                auto pair=closestCapsuleTriangle(capsule,{next.positions.get(ids[0]),next.positions.get(ids[1]),next.positions.get(ids[2])});
                if(pair.distance-capsule.radius<1e-6)return wait("analytic capsule geometric separation face="+std::to_string(f));}}
    auto checked=validator(next.topology,next.positions,next.positions,CheckPhase::Seed);
    if(!checked.acceptable())return wait("independent surface: "+checked.reason);
    next.velocity={};next.pinTargets={};next.velocity.resize(next.positions.size());next.pinTargets.resize(next.positions.size());
    next.pinStrength.assign(next.positions.size(),0);next.pinFrames.assign(next.positions.size(),PinFrame::Adjustable);
    next.pinBuyerHard.assign(next.positions.size(),0);
    std::vector<double> velocityWeights(next.positions.size(),0);
    for(uint32_t v=0;v<positions.size();++v){auto w=remap[v];++count[w];
        // Mixed cloth joins conserve momentum; retain the uniform path's arithmetic.
        const auto& source=meshSources[topology.vertexMesh[v]];
        double weight=groupSize[w]>1&&(!source.triangleFabrics.empty()||!source.pointMasses.empty())?masses[v]:1;
        next.velocity.set(w,next.velocity.get(w)+velocity.get(v)*weight);velocityWeights[w]+=weight;
        if(winners[w]==invalidId)next.pinTargets.set(w,next.pinTargets.get(w)+pinTargets.get(v));
    }
    for(uint32_t w=0;w<count.size();++w) {
        next.velocity.set(w,next.velocity.get(w)/velocityWeights[w]);
        const auto winner=winners[w];
        if(winner==invalidId)next.pinTargets.set(w,next.pinTargets.get(w)/count[w]);
        else {
            next.pinTargets.set(w,pinTargets.get(winner));
            next.pinFrames[w]=pinFrames[winner];
            next.pinStrength[w]=pinStrength[winner];
            next.pinBuyerHard[w]=pinBuyerHard[winner];
        }
    }
    auto originalPrePass=prePass;auto continued=trajectory;
    auto remapPoints=[&](Soa3& values){if(values.size()==0)return;Soa3 result;result.resize(next.positions.size());
        std::vector<uint32_t> samples(next.positions.size(),0);
        for(uint32_t v=0;v<positions.size();++v){auto w=remap[v];result.set(w,result.get(w)+values.get(v));++samples[w];}
        for(uint32_t w=0;w<samples.size();++w)result.set(w,result.get(w)/samples[w]);values=std::move(result);};
    for(auto* values:{&continued.seed,&continued.target,&continued.nearestCore,&continued.handoffPositions})remapPoints(*values);
    for(auto& v:continued.vertices)v=remap[v];
    auto remapOwners=[&](auto& values){if(values.empty())return;auto old=values;values.resize(next.positions.size());
        for(uint32_t v=0;v<old.size();++v)values[remap[v]]=old[v];};
    remapOwners(continued.owner);remapOwners(continued.secondary);remapOwners(continued.blend);
    topology=std::move(next.topology);particleMaps=std::move(next.particleMaps);positions=std::move(next.positions);
    rest=std::move(next.rest);velocity=std::move(next.velocity);pinTargets=std::move(next.pinTargets);
    pinStrength=std::move(next.pinStrength);pinFrames=std::move(next.pinFrames);pinBuyerHard=std::move(next.pinBuyerHard);authoredFoldAngles=std::move(next.authoredFoldAngles);
    bool guided=seams.balanceLift;
    seams=std::move(next.seams);attachments.clear();pinIssues=std::move(weldIssues);constructionPending_=false;trajectory={};
    topologyState.reset();masses.clear();cook();
    seams.balanceLift=guided;
    trajectory=std::move(continued);
    for(uint32_t v=0;v<positions.size();++v)if(pinFrames[v]==PinFrame::BodyAttached){double strength=pinStrength[v];
        if(!attachPinToBody(v))throw std::runtime_error(diagnostic.message);pinStrength[v]=strength;}
    topologyState=std::make_shared<SceneTopologyState>(SceneTopologyState{topology,particleMaps,seams,authoredFoldAngles});
    if(constructionWeldObserver)constructionWeldObserver();
    prePass=originalPrePass;diagnostic={trajectory.exact()?FitStatus::TargetReached:FitStatus::Running,"","physical construction closed and welded; normal fitting continues"};
    validatedSnapshot=snapshot();hasValidatedSnapshot=true;
    if(!trajectory.exact()){bool admitted=recover();prePass=std::move(originalPrePass);return admitted;}
    return true;
}
bool VbdScene::step(double dt, uint32_t iterations, double increment) {
    SpeedScope profile(SpeedKernel::Step);
    if(residualRequested&&trajectory.exact())return stepResidual(dt,iterations);
    RecoveryWorkScope recoveryWork{*this,recoveryWorkUsed_,recoveryBudgetActive_&&!trajectory.exact()};
    seams.stiffnessScale=1;
    if(!cooked)return fail(FitStatus::InvalidSurface,"cook required after topology admission");
    if (diagnostic.status != FitStatus::Ready && diagnostic.status != FitStatus::Running &&
        diagnostic.status != FitStatus::TargetReached)
        return false;
    if(!trajectory.exact()&&!recoveryBudgetAvailable())return false;
    preparePieceLoads();
    if(constructionPending_&&!trajectory.exact())
        return fail(FitStatus::SeedFailed,"open-panel construction requires certified exact-body clearance");
    unsigned dynamicColliders=0;bool dynamicSolid=true;
    for(const auto& mesh:topology.meshes)if(!mesh.active){++dynamicColliders;dynamicSolid&=mesh.solid!=0;}
    const bool cheapDynamic=!dynamicSafetyChecks&&leanContactEpochs&&boundMode==BoundMode::Planar&&
        !quasiStatic&&trajectory.exact()&&!trajectory.analytic()&&fitSewnSeams&&!constructionPending_&&
        dynamicColliders>0&&(dynamicSolid||staticNonSolidColliders);
    const bool cheapRecovery=!recoverySafetyChecks&&leanContactEpochs&&boundMode==BoundMode::Planar&&
        !quasiStatic&&!trajectory.exact()&&!trajectory.analytic()&&fitSewnSeams&&!recoveryGuides&&
        dynamicColliders==1&&dynamicSolid;
    dynamicChecksSuppressed=cheapDynamic||cheapRecovery;
    struct ObservationReset {bool& flag;~ObservationReset(){flag=false;}} observationReset{dynamicChecksSuppressed};
    const bool wasExact=trajectory.exact(),wasAnalytic=trajectory.analytic(),wasCageHandoff=trajectory.cageHandoff;
    const double wasSeamProgress=seams.progress;
    const auto oldProgress=trajectory.progress;
    SceneSnapshot old;
    if(cheapRecovery){
        if(completedSteps%10==0||recoveryBackup.positions.size()!=positions.size())recoveryBackup=snapshot(false);
        dynamicGoodPositions={};dynamicGoodVelocity={};
    }
    else if(!cheapDynamic){old=snapshot();dynamicGoodPositions={};dynamicGoodVelocity={};}
    else if(dynamicGoodPositions.size()!=positions.size()||completedSteps%10==0){
        SpeedScope backupProfile(SpeedKernel::RollbackSnapshot);
        dynamicGoodPositions=positions;dynamicGoodVelocity=velocity;
    }
    try {
        if (!(dt > 0 && std::isfinite(dt) && dt <= .05) || iterations == 0 || iterations > 100 ||
            !std::isfinite(increment) || increment <= 0 || increment > 1 ||
            !std::isfinite(contactEpochThreshold)||contactEpochThreshold<=0||contactEpochThreshold>1||
            !std::isfinite(dynamicDetectionThreshold)||dynamicDetectionThreshold<=0||dynamicDetectionThreshold>1||
            !std::isfinite(wornDetectionThreshold)||wornDetectionThreshold<=0||wornDetectionThreshold>1||
            !std::isfinite(recoveryBodyRetryRatio)||recoveryBodyRetryRatio<0||recoveryBodyRetryRatio>1||
            !std::isfinite(recoveryClothRatio)||recoveryClothRatio<0||recoveryClothRatio>1)
            throw std::runtime_error("invalid step configuration");
        SpeedScope setupProfile(SpeedKernel::StepSetup);
        if(quasiStatic&&dt<.001)throw std::runtime_error("static window profile requires dt >= 1 ms");
        if(quasiStatic)validateStaticProfile();
        if(!cheapDynamic&&!cheapRecovery&&!hasValidatedSnapshot&&!safetyCheckpoint())return false;
        // Retaining the core parameterization must not enlarge physical body
        // proposals. Keep the caller floor and adaptive cap in the original
        // admitted-cage units, including on checkpoint retries.
        const double pathScale=trajectory.cageProgressFromCore?1-trajectory.cageRetainedFraction:1;
        dt*=retryScale;increment*=retryScale*pathScale;
        const double incrementFloor=increment,incrementCap=std::max(incrementFloor,.01*retryScale*pathScale);
        if(adaptiveRecovery) {
            recoveryIncrement=std::clamp(recoveryIncrement,incrementFloor,incrementCap);
            increment=recoveryIncrement;
        }
        double recoveryWanted=0,recoveryAccepted=0,clothWanted=0,clothAccepted=0;
        bool recoveryLocked=false;
        auto copy=[&](const auto& value){SpeedScope copiesProfile(SpeedKernel::SoaCopies);return value;};
        cacheCandidates=true;
        // The displacement certificate is relative to the gather anchor, not
        // to an outer-step number. Retain it until its actual margin is spent.
        struct CacheReset { bool& enabled;~CacheReset(){enabled=false;} } cacheReset{cacheCandidates};
        stepWork=0;
        auto& previous=stepPrevious;auto& guess=stepGuess;
        {SpeedScope copiesProfile(SpeedKernel::SoaCopies);previous=positions;guess=positions;}
        std::vector<uint8_t> stepLimited(positions.size(),0);
        const bool sewingRecovery=((!fitSewnSeams&&!seams.stitches.empty())||recoveryGuides)&&!trajectory.exact();
        const bool lean=leanContactEpochs&&boundMode==BoundMode::Planar&&!quasiStatic&&!sewingRecovery&&!trajectory.analytic();
        unsigned colliders=0;bool solidBody=true;
        for(const auto& mesh:topology.meshes)if(!mesh.active){++colliders;solidBody&=mesh.solid!=0;}
        const bool recovery=lean&&sweptRecoverySteps&&!trajectory.exact()&&colliders==1&&solidBody;
        double bodyStepScale=1;
        if(recovery){
            if(!std::isfinite(recoveryDtScale)||recoveryDtScale<1||dt*recoveryDtScale>.05||
               !std::isfinite(recoveryVelocityRetention)||recoveryVelocityRetention<0||recoveryVelocityRetention>1||
               recoveryIterations>100)throw std::runtime_error("invalid recovery step profile");
            auto callerIterations=iterations;dt*=recoveryDtScale;
            if(recoveryIterations)iterations=std::min(iterations,recoveryIterations);
            bodyStepScale=double(callerIterations)*recoveryDtScale/iterations;
        }
        // Frozen worn shells use the same query-ball/plane certificate and
        // admission/handoff/final safety policy as the exact solid body.
        const uint32_t detectionStepLimit=dynamicSolid?dynamicDetectionSteps:std::min(dynamicDetectionSteps,wornDetectionSteps);
        const double detectionPressure=dynamicSolid?dynamicDetectionThreshold:std::min(dynamicDetectionThreshold,wornDetectionThreshold);
        const bool reuseDetection=cheapDynamic&&lean&&wasExact&&fitSewnSeams&&
            lazyDynamicDetection&&detectionStepLimit>1;
        const bool unchangedEndpoint=dynamicEndpoint.x==positions.x&&dynamicEndpoint.y==positions.y&&dynamicEndpoint.z==positions.z;
        // Direct geometry changes are a new simulation start, not certified
        // ordinary motion. Retain the full gate and actual-failure rollback.
        if(cheapDynamic&&(!hasValidatedSnapshot||(!unchangedEndpoint&&dynamicEndpoint.size()))&&!safetyCheckpoint())return false;
        const bool unchangedPins=epochPinStrength==pinStrength&&epochPinFrames==pinFrames&&
            epochPinTargets.x==pinTargets.x&&epochPinTargets.y==pinTargets.y&&epochPinTargets.z==pinTargets.z;
        bool pendingPinMotion=false;
        bool hasAdjustableHardPin=false;
        bool freeCloth=false;
        bool pendingSoftPull=false;
        // A held tool target beyond the 1 cm interaction budget keeps fresh
        // forces/bounds. Locked pins retain their exact endpoint contract.
        for(const auto& mesh:topology.meshes)if(mesh.active)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v){
            freeCloth|=pinStrength[v]==0||pinFrames[v]==PinFrame::BodyAttached;
            pendingSoftPull|=pinStrength[v]>0&&pinFrames[v]==PinFrame::Adjustable&&length(pinTargets.get(v)-positions.get(v))>.01;
            if(pinStrength[v]>=.999&&pinFrames[v]==PinFrame::Adjustable)hasAdjustableHardPin=true;
            if(reuseDetection&&pinStrength[v]>=.999&&pinFrames[v]!=PinFrame::BodyAttached&&
               length(positions.get(v)-pinTargets.get(v))>(pinFrames[v]==PinFrame::WorldLocked?1e-12:.01))
                pendingPinMotion=true;}
        const bool settleDamp=dynamicSettleDamping&&wasExact&&!quasiStatic&&!constructionPending_&&
            fitSewnSeams&&!pendingPinMotion&&!hasAdjustableHardPin;
        // The rest thresholds and filters measure motion over a 120 Hz step.
        // A short wind solve sees only part of that motion.
        const double settleStep=windActive?120*dt:1.;
        if(dynamicSettleDamping&&(pendingPinMotion||hasAdjustableHardPin))resetDynamicWarmStart();
        const uint32_t effectiveDetectionStepLimit=(settleDamp&&dynamicWarmStartSteps>0&&dynamicWarmStartScale<=0.05)?1u:detectionStepLimit;
        auto& dynamicBatch=dynamicContactStorage;
        bool epochReady=reuseDetection&&dynamicEpochValid&&dynamicEpochSteps<effectiveDetectionStepLimit&&
            unchangedEndpoint&&unchangedPins&&!pendingPinMotion&&dynamicRadius==queryRadius,bodyFinished=false;
        if(detectionObserver&&dynamicBounds.reference.size()==positions.size())
            detectionObserver(dynamicBounds,dynamicBatch,dynamicEpochValid,epochReady);
        if(epochReady){bool valid=true;for(const auto& mesh:topology.meshes)if(mesh.active&&valid)
            for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)if(!dynamicBounds.contains(v,positions.get(v))){valid=false;break;}
            if(!valid){++metrics.invalidBoundEpochs;epochReady=false;}}
        if(epochReady)++metrics.detectionReuses;
        else dynamicEpochValid=false;
        auto& colorDisplacement=stepColorDisplacement;auto& colorFractions=stepColorFractions;
        auto& colorBoundCause=stepColorBoundCause;
        if(lean){colorDisplacement.resize(positions.size());colorFractions.assign(positions.size(),1);}
        if(lean)colorBoundCause.resize(positions.size());
        uint32_t activeVertices=0;
        for(const auto& mesh:topology.meshes)if(mesh.active)activeVertices+=mesh.vertexEnd-mesh.vertexBegin;
        uint32_t movableVertices=activeVertices+(!trajectory.exact()?uint32_t(trajectory.vertices.size()):0);
        if(dynamicIntent.size()!=positions.size())dynamicIntent.resize(positions.size());
        bool touching=!dynamicBatch.contacts.empty()||!freeCloth;
        auto refresh=[&](){dynamicBatch=epoch(&dynamicBatch);dynamicBounds.prepare(topology,positions,dynamicBatch,.85,
                trajectory.exact()||bodyFinished?std::vector<uint32_t>{}:trajectory.vertices,&dynamicIntent,parallelFor);
            if(std::isfinite(floorZ))dynamicBounds.floorZ=floorZ;
            if(wasExact&&!quasiStatic&&!constructionPending_&&lazyDynamicDetection&&!pendingPinMotion){
                dynamicBounds.vertexRadius.assign(positions.size(),dynamicBounds.radius);
                auto expandFree=[&](uint32_t v){
                    if(dynamicBounds.frozen[v]||dynamicBounds.offsets[v]!=dynamicBounds.offsets[v+1]||dynamicBounds.hasCandidate[v]||pinStrength[v]>=.999)return;
                    if(colliders==0){dynamicBounds.vertexRadius[v]=std::numeric_limits<double>::infinity();return;}
                    const Vec3 p=positions.get(v);
                    const double intended=std::max(length(guess.get(v)-p),length(dynamicIntent.get(v)));
                    double best=std::max(1.,intended*3.);
                    faceBvh.nearest(p,best,[&](uint32_t f){
                        if(topology.meshes[topology.faceMesh[f]].active)return;
                        best=std::min(best,length(p-closestSurfaceTriangle(topology,positions,f,p).point));
                    },6);
                    if(best>queryRadius){
                        const auto& mesh=topology.meshes[topology.vertexMesh[v]];
                        const double margin=mesh.bodySkinOffset+mesh.halfThickness+.002;
                        dynamicBounds.vertexRadius[v]=std::max(dynamicBounds.radius,.5*.85*std::max(0.,best-margin));
                    }
                };
                for(const auto& mesh:topology.meshes)if(mesh.active){
                    if(parallelFor&&colliders>0)parallelFor(mesh.vertexBegin,mesh.vertexEnd,expandFree);
                    else for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)expandFree(v);
                }
            }
            touching=!dynamicBatch.contacts.empty()||!freeCloth;
            metrics.currentContacts=checkedIndex(dynamicBatch.contacts.size());metrics.currentCandidates=checkedIndex(dynamicBatch.candidates.size());
            metrics.preparedPlanes=checkedIndex(dynamicBounds.planes.size());
            metrics.uncertified+=dynamicBounds.uncertified;dynamicRadius=queryRadius;epochReady=true;
            if(preparedObserver)preparedObserver(dynamicBounds,dynamicBatch);
            if(reuseDetection){epochPinTargets=pinTargets;epochPinStrength=pinStrength;epochPinFrames=pinFrames;
                epochHitVertices.assign(positions.size(),0);metrics.epochBoundHits=0;dynamicEpochSteps=0;dynamicEpochValid=true;}};
        auto hitBound=[&](uint32_t v){if(reuseDetection&&!epochHitVertices[v]){
            epochHitVertices[v]=1;++metrics.epochBoundHits;
            metrics.peakEpochBoundHits=std::max(metrics.peakEpochBoundHits,metrics.epochBoundHits);}};
        // Keep the existing one-certificate color solve. When pressure fires,
        // mark epochReady false so the upcoming sweeps refresh instead of clipping to zero.
        auto refreshPressure=[&](){if(reuseDetection&&dynamicEpochValid&&metrics.epochBoundHits>0&&
            double(metrics.epochBoundHits)>=detectionPressure*activeVertices){
            if(pressureObserver)pressureObserver(epochHitVertices,dynamicBounds,dynamicBatch);
            ++metrics.boundRefreshes;dynamicEpochValid=false;epochReady=false;}};
        auto bodyBounds=[&](const Soa3& dx){SpeedScope boundProfile(SpeedKernel::Dat);DatResult result;
            result.fractions.assign(positions.size(),1);
            auto bound=[&](uint32_t i){auto v=trajectory.vertices[i];
                result.fractions[v]=dynamicBounds.fraction(v,positions.get(v),dx.get(v));};
            if(parallelFor)parallelFor(0,checkedIndex(trajectory.vertices.size()),bound);
            else for(uint32_t i=0;i<trajectory.vertices.size();++i)bound(i);
            for(auto v:trajectory.vertices)if(result.fractions[v]<1-1e-12&&length(dx.get(v))>1e-12)++result.limited;
            return result;};
        auto observe=[&](const Soa3& next,CheckPhase phase){if(updateObserver){
            SpeedScope callbacks(SpeedKernel::Callbacks);SurfaceCheck check;
            try{check=updateObserver(topology,positions,next,phase);}
            catch(const std::exception& e){check.valid=false;check.ambiguous=1;check.reason=e.what();}
            observations.push_back(check);++metrics.checks;
        }};
        if(sewingRecovery)prepareTargetTree();
        const bool limitStrain=dynamicStrainLimiting&&!quasiStatic&&((wasExact&&seams.progress==1)||constructionPending_);
        const bool recoverStrain=limitStrain&&dynamicFabricRecovery&&(fitSewnSeams||seams.stitches.empty());
        if(recoverStrain&&!(fabricRecoveryStretch>=1&&std::isfinite(fabricRecoveryStretch)))throw std::runtime_error("invalid fabric recovery stretch");
        std::vector<double> strainCaps;
        std::vector<double> strainRequestedMoves;
        if(limitStrain)strainRequestedMoves.resize(positions.size());
        if(limitStrain){if(!(dynamicStretchLimit>=1&&std::isfinite(dynamicStretchLimit)))throw std::runtime_error("invalid dynamic stretch limit");
            strainCaps.resize(material.size());auto capFace=[&](uint32_t f){if(topology.meshes[topology.faceMesh[f]].active){auto ids=topology.face(f);
                strainCaps[f]=constructionPending_?4.*(1-1e-9):std::max(recoverStrain?fabricRecoveryStretch:dynamicStretchLimit,maximumStretch(material[f],{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])}));}};
            for(const auto& mesh:topology.meshes)if(mesh.active){if(parallelFor)parallelFor(mesh.faceBegin,mesh.faceEnd,capFace);else for(uint32_t f=mesh.faceBegin;f<mesh.faceEnd;++f)capFace(f);}}
        auto strainFraction=[&](uint32_t v,Vec3 d){double fraction=1;
            if(limitStrain&&topology.meshes[topology.vertexMesh[v]].active)for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){auto f=topology.faces.ids[j];auto ids=topology.face(f);
                auto corner=ids[0]==v?0u:ids[1]==v?1u:2u;
                fraction=std::min(fraction,stretchPathFraction(material[f],{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])},corner,d,strainCaps[f]));}
            return fraction;};
        for (uint32_t v = 0; v < positions.size(); ++v)
            if (topology.meshes[topology.vertexMesh[v]].active) {
                // Construction loading: keep sewn open panels in their
                // arrangement while restoring the collider; ramp gravity with
                // closure so free sleeve pieces cannot fall off before sewing.
                double load=(fitSewnSeams&&!constructionPending_)||seams.stitches.empty()?1:seams.progress;
                Vec3 y = quasiStatic?positions.get(v):positions.get(v) + velocity.get(v) * dt + Vec3{0, 0, gravity * load * dt * dt};
                if (pinStrength[v] >= .999 && pinFrames[v] != PinFrame::BodyAttached)
                    y = pinTargets.get(v);
                guess.set(v, y);
            }
        if(constructionPending_&&!animatedBody&&seams.watchFolds){
            // A closing stitch can slip behind a previously clear flap.
            // Keep the old guide set available for snapshot rollback.
            if(!surfaceWorkspace)surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
            surfaceWorkspace->update(topology,positions);
            if(seams.guideFolds(topology,positions,surfaceWorkspace->tree))
                topologyState=std::make_shared<SceneTopologyState>(SceneTopologyState{topology,particleMaps,seams,authoredFoldAngles});
        }
        const bool guidedSewing=constructionPending_&&!animatedBody&&!seams.folds.empty();
        // A free fold or competing pulls at a junction need a common
        // allowance. Independent seams landing on a surface need fresh
        // contact planes as soon as a point runs out of room to slide.
        const bool shareBounds=guidedSewing&&(!seams.guidedJunctions.empty()||
                                             (colliders==0&&!std::isfinite(floorZ)));
        if(constructionPending_&&colliders&&!animatedBody&&seams.progress<1)
            seams.balanceGuess(pinStrength,guess);
        if(guidedSewing)
            seams.guideGuess(trajectory.seed,positions,pinStrength,guess);
        // Inertial guess is itself a DAT update, including hard tool/pin targets.
        setupProfile.stop();
        if(!quasiStatic) {
            SpeedScope guessProfile(SpeedKernel::StepGuess);
            ContactBatch b;
            if(!lean)b=epoch();
            else if(((reuseDetection||(lazyDynamicDetection&&wasExact&&!constructionPending_&&colliders==0))&&!epochReady)||!unchangedEndpoint||dynamicRadius!=queryRadius)
                refresh(); // Bootstrap/changed scene: no prior certificate for the guess.
            Soa3 dx;
            dx.resize(positions.size());
            // Inertial guesses move active cloth only. Resized inactive rows
            // are already zero; avoid subtracting every frozen collider row.
            // Keep guess (the implicit-Euler inertial target y) unchanged while
            // tapering the initial iterate x^(0) toward x^n as the drape settles
            // so hanging equilibrium is not kicked downward by g*dt^2 every step.
            if(settleDamp) {
                if(dynamicEmaDisplacement.size()!=positions.size()) {
                    const double interval=windActive?1./120:dt;
                    dynamicEmaDisplacement.assign(positions.size(),Vec3{0,0,gravity*interval*interval});
                    dynamicWarmStartScale=1.0;
                    dynamicWarmStartSteps=0;
                }
                const double load=(fitSewnSeams&&!constructionPending_)||seams.stitches.empty()?1:seams.progress;
                for(const auto& mesh:topology.meshes)if(mesh.active)
                    for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v) {
                        if(pinStrength[v]>=.999&&pinFrames[v]!=PinFrame::BodyAttached)
                            dx.set(v,guess.get(v)-positions.get(v));
                        else
                            dx.set(v,(velocity.get(v)*dt+Vec3{0,0,gravity*load*dt*dt})*dynamicWarmStartScale);
                    }
            } else {
                for(const auto& mesh:topology.meshes)if(mesh.active)
                    for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)dx.set(v,guess.get(v)-positions.get(v));
            }
            DatResult r;
            if(lean){SpeedScope boundProfile(SpeedKernel::Dat);r.fractions.assign(positions.size(),1);
                for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active){
                    uint32_t cause=0;
                    const bool tool=pinStrength[v]>=.999&&pinFrames[v]==PinFrame::Adjustable;
                    r.fractions[v]=dynamicBounds.fraction(v,positions.get(v),dx.get(v),&cause);
                    if(cause&&length(dx.get(v))>1e-12)hitBound(v);
                    if(tool){metrics.toolPlaneHits+=cause==1;metrics.toolRadiusHits+=cause==2;}
                    if(r.fractions[v]<1-1e-12)++r.limited;}}
            else r=truncate(topology, positions, dx, b, boundMode,.85,false,parallelFor,&datWorkspace);
            metrics.limited += r.limited;
            metrics.uncertified += r.uncertified;
            // Three independent corner chords form a convex combination of
            // spectral-norm-bounded faces, even for the simultaneous guess.
            // Skip faces whose actual simultaneous guess already stays within
            // strainCaps[f] so rigid free-fall translation is never clamped,
            // and iterate until clamping one corner cannot overstretch a neighbor.
            if(limitStrain){
                std::vector<double> guessStrainScale(positions.size(),1.);
                for(unsigned pass=0;pass<8;++pass){
                    bool anyViolated=false;
                    auto boundGuess=[&](uint32_t v){
                        // An adjustable target drives the membrane; its contact and
                        // element certificates still own every kinematic move.
                        if(recoverStrain&&!constructionPending_&&pinStrength[v]>=.999&&pinFrames[v]==PinFrame::Adjustable){guessStrainScale[v]=1.;return;}
                        double scale=1;
                        for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){
                            auto f=topology.faces.ids[j];auto ids=topology.face(f);
                            std::array<Vec3,3> x{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])};
                            std::array<Vec3,3> x1{x[0]+dx.get(ids[0])*r.fractions[ids[0]],
                                                  x[1]+dx.get(ids[1])*r.fractions[ids[1]],
                                                  x[2]+dx.get(ids[2])*r.fractions[ids[2]]};
                            if(maximumStretch(material[f],x1)<=strainCaps[f])continue;
                            auto corner=ids[0]==v?0u:ids[1]==v?1u:2u;
                            scale=std::min(scale,stretchPathFraction(material[f],x,corner,dx.get(v)*(3*r.fractions[v]),strainCaps[f]));
                        }
                        guessStrainScale[v]=scale;};
                    for(const auto& mesh:topology.meshes)if(mesh.active){if(parallelFor)parallelFor(mesh.vertexBegin,mesh.vertexEnd,boundGuess);else for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)boundGuess(v);}
                    for(const auto& mesh:topology.meshes)if(mesh.active)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
                        if(guessStrainScale[v]<1.){r.fractions[v]*=guessStrainScale[v];anyViolated=true;}
                    if(!anyViolated)break;
                }}
            Soa3 next = copy(positions);
            const bool skinCertified=lean&&trajectory.exact()&&dynamicBounds.bodySkinCertified;
            auto skinGuess=[&](uint32_t v){if(!skinCertified)r.fractions[v]*=skinOffsetFraction(v,positions.get(v),dx.get(v)*r.fractions[v]);next.set(v,positions.get(v)+dx.get(v)*r.fractions[v]);};
            for(const auto& mesh:topology.meshes)if(mesh.active){
                if(parallelFor&&!skinCertified&&mesh.bodySkinOffset>0)parallelFor(mesh.vertexBegin,mesh.vertexEnd,skinGuess);
                else for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)skinGuess(v);}
            if(lean&&wasExact){ // DesignBlender: lazy free-point bounds exclude distant cloth.
                const bool limited=DesignBlender::limitFastCloth(topology,positions,dx,r.fractions,dynamicBounds.radius,dynamicBounds.reference,faceBvh,candidateCache.anchor,parallelFor,0,checkedIndex(topology.colors.ids.size()));
                if(limited){touching=true;epochReady=false;dynamicEpochValid=false;
                    for(const auto& mesh:topology.meshes)if(mesh.active)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v){
                        next.set(v,positions.get(v)+dx.get(v)*r.fractions[v]);}}}
            // Reduce only corners of an invalid face. Different fractions
            // also change contact motion, so certify the revised guess again.
            if(lean||recovery||cheapRecovery||cheapDynamic)for(unsigned retry=0;retry<48&&!validElementPath(topology,previous,next,true,parallelFor);++retry) {
                ++metrics.guessBacktracks;
                std::vector<uint8_t> invalid(positions.size());
                for(auto v:topology.colors.ids)invalid[v]=elementPathFraction(topology,previous,next,v,{})==0;
                for(auto v:topology.colors.ids)if(invalid[v])r.fractions[v]*=retry<24?.5:0;
                if(lean&&wasExact&&DesignBlender::limitFastCloth(topology,positions,dx,r.fractions,dynamicBounds.radius,dynamicBounds.reference,faceBvh,candidateCache.anchor,parallelFor,0,checkedIndex(topology.colors.ids.size()))){
                    epochReady=false;dynamicEpochValid=false;}
                for(auto v:topology.colors.ids)next.set(v,positions.get(v)+dx.get(v)*r.fractions[v]);
            }
            if((lean||recovery||cheapRecovery||cheapDynamic)&&!validElementPath(topology,previous,next,true,parallelFor)){
                next=positions;epochReady=false;dynamicEpochValid=false;}
            if(lean){observe(next,CheckPhase::Guess);positions=std::move(next);}
            else if (!publish(next, CheckPhase::Guess)) {
                auto d = diagnostic;
                restore(old);
                diagnostic = d;
                return false;
            }
        }
        // Lazy startup/changed geometry reuses its just-built certificate for
        // both guess and colors; steady steps detect after the clipped guess.
        if(lean&&wasExact){ // DesignBlender: refresh after travel outside the original ball.
            bool translated=colliders==0&&dynamicBatch.candidates.empty()&&dynamicBounds.planes.empty();
            Vec3 common{};bool first=true;
            if(translated)for(const auto& mesh:topology.meshes)if(mesh.active)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v){
                const Vec3 move=positions.get(v)-previous.get(v);
                if(first){common=move;first=false;}else translated&=length(move-common)<=1e-12;}
            if(translated)dynamicBounds.reference=positions; // All cloth distances are unchanged.
            for(const auto& mesh:topology.meshes)if(mesh.active)for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v)
                if(dynamicBounds.hasCandidate[v]&&length(positions.get(v)-dynamicBounds.reference.get(v))>.9*dynamicBounds.radius){epochReady=false;dynamicEpochValid=false;}
        }
        refreshPressure();
        if(lean&&!(((lazyDynamicDetection&&wasExact)||cheapRecovery)&&epochReady))refresh();
        double startProgress = trajectory.acceptedProgress;
        bool checkedCorrections=true;
        for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
            if(quasiStatic){if(!quasiStaticIteration(dt,stepLimited))throw std::runtime_error("quasi-static publication refused");continue;}
            ++metrics.dynamicIterations;
            double iterationResidual=0;
            const double recoveryScale=sewingRecovery&&!trajectory.exact()?.02+.06*std::pow(trajectory.acceptedProgress,3):1;
            bool seamClosed=!constructionPending_&&(seams.stitches.empty()||seams.progress==1);
            if(seamClosed)for(const auto& gap:seams.gaps(positions))
                if(gap.errorP95>.001||gap.errorMax>.002)seamClosed=false;
            const bool guideReady=sewingRecovery&&!trajectory.exact()&&seamClosed;
            // Once the geometric ramp ends, finish the seam constraint with a
            // bounded penalty continuation. Contact/element/fabric bounds still
            // certify every move; only <=1 mm plus exclusion can authorize weld.
            const double closureScale=constructionPending_&&seams.progress==1?
                std::min(16.,1.+8.*std::max(0.,constructionSeconds-seams.duration)):1.;
            seams.stiffnessScale=recoveryScale*closureScale;
            // Construction holds the certified exact requested collider fixed.
            // Legacy growth applies only after construction is complete.
            if (!trajectory.exact() && seamClosed) {
                SpeedScope bodyProfile(SpeedKernel::StepBody);
                ContactBatch bodyBatch;
                if(lean){if(!epochReady)refresh();}else bodyBatch=epoch();
                auto& b=lean?dynamicBatch:bodyBatch;
                Soa3 dx;
                dx.resize(positions.size());
                trajectory.intend(positions, increment*bodyStepScale, dx);
                if(lean)for(auto v:trajectory.vertices)dynamicIntent.set(v,dx.get(v));
                if(trajectory.analytic())for(unsigned i=0;i<b.capsuleGrowth.size();++i)
                    b.capsuleGrowth[i]=(trajectory.capsuleTargetRadius[i]-trajectory.capsuleSeed[i].radius)*(trajectory.desired[i]-trajectory.progress[i]);
                auto r = lean?bodyBounds(dx):truncate(topology, positions, dx, b, boundMode,.85,false,parallelFor,&datWorkspace);
                // Cloth colors can spend a previous body epoch's slack. Judge
                // growth against current geometry before calling it pressure.
                double bodyRatio=1;
                for(auto v:trajectory.vertices)if(length(dx.get(v))>1e-12)bodyRatio=std::min(bodyRatio,r.fractions[v]);
                if(lean&&r.limited&&(!recovery||iteration>0)&&
                   (!cheapRecovery||bodyRatio<recoveryBodyRetryRatio)){refresh();r=bodyBounds(dx);}
                if(bodyObserver)bodyObserver(b,dx,r);
                metrics.limited += r.limited;
                metrics.uncertified += r.uncertified;
                auto saved = copy(trajectory);
                Soa3 next = copy(positions);
                if (trajectory.progress.empty()) {
                    double fraction=1;
                    for(auto v:trajectory.vertices)fraction=std::min(fraction,r.fractions[v]);
                    trajectory.accept(fraction,next);
                    bool certified=false;
                    for(unsigned retry=0;retry<24;++retry){
                        for(auto v:trajectory.vertices)dx.set(v,next.get(v)-positions.get(v));
                        auto actual=lean?bodyBounds(dx):truncate(topology,positions,dx,b,boundMode,.85,false,parallelFor,&datWorkspace);double reduction=1;
                        for(auto v:trajectory.vertices)if(length(dx.get(v))>0)reduction=std::min(reduction,actual.fractions[v]);
                        if(!cheapRecovery&&!saved.analytic()&&!validPrescribedSelfPath(topology,positions,next,&lastPathRefusal))reduction=std::min(reduction,.5);
                        if(reduction==1){certified=true;break;}
                        fraction*=reduction*.95;trajectory=saved;next=positions;trajectory.accept(fraction,next);
                    }
                    if(!certified){trajectory=saved;next=positions;}
                } else {
                    std::vector<double> fractions(trajectory.progress.size(),1);
                    if(trajectory.analytic())fractions=r.regionFractions;
                    for(auto v:trajectory.vertices) {
                        if(trajectory.analytic())continue;
                        fractions[trajectory.owner[v]]=std::min(fractions[trajectory.owner[v]],r.fractions[v]);
                        if(trajectory.blend[v]<1)
                            fractions[trajectory.secondary[v]]=std::min(fractions[trajectory.secondary[v]],r.fractions[v]);
                    }
                    // Different regional fractions can change the direction at
                    // joints. Re-certify the actual blended intent with DAT;
                    // never reuse the first direction's certificate.
                    bool certified=false;
                    for(unsigned retry=0;retry<16;++retry) {
                        trajectory=saved;next=positions;trajectory.acceptRegions(fractions,next);
                        for(auto v:trajectory.vertices)dx.set(v,next.get(v)-positions.get(v));
                        if(saved.analytic())for(unsigned i=0;i<b.capsuleGrowth.size();++i)
                            b.capsuleGrowth[i]=(saved.capsuleTargetRadius[i]-saved.capsuleSeed[i].radius)*(trajectory.progress[i]-saved.progress[i]);
                        const bool sameChord=(recovery||cheapRecovery)&&retry==0&&std::all_of(fractions.begin(),fractions.end(),[](double f){return f==1;});
                        auto verify=sameChord?r:lean?bodyBounds(dx):truncate(topology,positions,dx,b,boundMode,.85,false,parallelFor,&datWorkspace);
                        certified=true;
                        std::vector<double> reductions(fractions.size(),1);
                        if(!saved.analytic()&&((!cheapRecovery&&!validPrescribedSelfPath(topology,positions,next,&lastPathRefusal))||
                           (recovery&&!validElementPath(topology,positions,next,false,parallelFor)))){
                            certified=false;std::fill(reductions.begin(),reductions.end(),.5);}
                        if(saved.analytic())for(unsigned i=0;i<reductions.size();++i)
                            if(verify.regionFractions[i]<1){certified=false;reductions[i]=verify.regionFractions[i]*.95;}
                        for(auto v:trajectory.vertices)if(verify.fractions[v]<1&&length(dx.get(v))>0) {
                            if(saved.analytic())continue;
                            certified=false;
                            reductions[trajectory.owner[v]]=std::min(reductions[trajectory.owner[v]],verify.fractions[v]*.95);
                            if(trajectory.blend[v]<1)reductions[trajectory.secondary[v]]=std::min(reductions[trajectory.secondary[v]],verify.fractions[v]*.95);
                        }
                        for(unsigned i=0;i<fractions.size();++i)fractions[i]*=reductions[i];
                        if(certified)break;
                    }
                    if(!certified){trajectory=saved;next=positions;}
                }
                if(trajectory.exact()&&saved.analytic()) {
                    trajectory.handoffCapsules=trajectory.currentCapsules();trajectory.handoffFromProgress=1;
                    std::string why;
                    if(!validateSeed(topology,next,why,0,parallelFor)) {
                        if(!saved.targetContainedCapsules) {
                            trajectory=saved;
                            return fail(FitStatus::Stalled,"analytic-to-exact handoff refused: "+why);
                        }
                        if(validateTargetExclusion(topology,next,why,parallelFor)) {
                            trajectory.handoffByExclusion=true;trajectory.handoffPositions=positions;
                        } else {
                            // Contained capsules need not cover concave skin.
                            // Refuse only this body proposal and let certified
                            // cloth dynamics continue to clear the exact target.
                            lastPathRefusal="analytic-to-exact handoff pending: "+why;
                            trajectory=saved;next=positions;
                        }
                    }
                }
                if(trajectory.analytic()&&iteration==0&&completedSteps%std::max(1u,safetyStepInterval)==0&&
                   (trajectory.acceptedProgress>.9||idleSteps>=30)&&
                   capsuleCoversTarget(topology,trajectory.target,trajectory.currentCapsules())) {
                    // Coverage, not approximate-progress tolerance, certifies
                    // the physical representation handoff. The remaining padding
                    // need not grow: the exact collider is already a subset of
                    // the current union. No selected cloth point is relocated.
                    auto exact=copy(next);
                    for(auto v:trajectory.vertices)exact.set(v,trajectory.target.get(v));
                    std::string why;
                    if(validateSeed(topology,exact,why,0,parallelFor)) {
                        trajectory.handoffCapsules=trajectory.currentCapsules();trajectory.handoffFromProgress=trajectory.acceptedProgress;
                        trajectory.desired.assign(trajectory.progress.size(),1);
                        trajectory.acceptRegions(std::vector<double>(trajectory.progress.size(),1),next);
                    }
                }
                // Prefer the exact surface as soon as owned whole-surface
                // exclusion holds; don't keep inflating an oversized circular
                // envelope into already cleared anatomical voids.
                if(trajectory.analytic()&&iteration==0&&(completedSteps%std::max(1u,safetyStepInterval)==0)&&
                   (!seams.stitches.empty()||idleSteps>=30)) {
                    auto exact=copy(next);
                    for(auto v:trajectory.vertices)exact.set(v,trajectory.target.get(v));
                    std::string why;
                    if(validateTargetExclusion(topology,exact,why,parallelFor)) {
                        // Current union and exact target BOTH exclude unchanged
                        // cloth. Their set union therefore certifies a safe
                        // model handoff without growing an oversized envelope
                        // into an anatomical void. This is a runtime contact
                        // state, not full-thickness seed/quality acceptance.
                        trajectory.handoffCapsules=trajectory.currentCapsules();
                        trajectory.handoffFromProgress=trajectory.acceptedProgress;
                        trajectory.handoffByExclusion=true;trajectory.handoffPositions=next;
                        trajectory.desired.assign(trajectory.progress.size(),1);
                        trajectory.acceptRegions(std::vector<double>(trajectory.progress.size(),1),next);
                    }
                }
                bool bodyMoved=false;
                if(lean)for(auto v:trajectory.vertices)if(next.x[v]!=positions.x[v]||next.y[v]!=positions.y[v]||next.z[v]!=positions.z[v]){bodyMoved=true;break;}
                if(lean){observe(next,CheckPhase::Body);positions=std::move(next);}
                else if (!publish(next, CheckPhase::Body)) {
                    auto d = diagnostic;
                    trajectory = saved;
                    restore(old);
                    diagnostic = d;
                    return false;
                }
                if(lean){metrics.boundHits+=r.limited;
                    bodyFinished=recovery&&iteration+1==iterations;
                    // The body is stationary during cloth colors. Its previous
                    // growth request must not reserve the next cloth epoch's
                    // separating slack. A later body request is checked again.
                    for(auto v:trajectory.vertices)dynamicIntent.set(v,{});
                    if(!cheapRecovery&&(bodyMoved||(r.limited>0&&double(r.limited)>=contactEpochThreshold*movableVertices))){
                        ++metrics.boundRefreshes;epochReady=false;}}
                else epochReady=false;
                auto progressAccepted=[&](double before,double desired,double after) {
                    double wanted=desired-before,accepted=std::max(0.,after-before);
                    if(wanted<=0)return;
                    recoveryWanted+=wanted;recoveryAccepted+=std::min(wanted,accepted);
                    recoveryLocked|=accepted<wanted*.5;
                };
                if(saved.progress.empty())progressAccepted(saved.acceptedProgress,saved.desiredProgress,trajectory.acceptedProgress);
                else for(unsigned i=0;i<saved.progress.size();++i)
                    progressAccepted(saved.progress[i],saved.desired[i],trajectory.progress[i]);
            }
            if(guideReady&&!trajectory.exact()) {
                SpeedScope guidesProfile(SpeedKernel::StepGuides);
                // Frozen per-vertex exterior goals are explicit construction
                // energies. Coupled inertial relaxation moves sewn panels
                // together; every changed intent obtains fresh DAT and Armijo.
                recoveryGoals=positions;recoveryGoalWeights.assign(positions.size(),0);recoveryGuidesFrozen.clear();
                std::vector<RecoveryGuideBudget> budgets(positions.size());
                std::vector<uint8_t> bodyInside(positions.size(),0);
                for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active)
                    for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){auto face=topology.faces.ids[j];auto ids=topology.face(face);
                        unsigned corner=ids[0]==v?0:ids[1]==v?1:2;
                        auto budget=recoveryGuideBudget(material[face],corner,recoveryScale,trajectory.acceptedProgress);
                        budgets[v].stiffness+=budget.stiffness;budgets[v].force+=budget.force;}
                // Every vertex, seam, face and capsule assist spends the SAME
                // per-vertex budget. More samples cannot multiply guide strength.
                auto cappedGuide=[&](std::array<uint32_t,4> ids,std::array<double,4> weights,Vec3 goal,double requested,bool bodyGuide=true){
                    if(bodyGuide)for(unsigned i=0;i<4;++i)if(weights[i]!=0&&!bodyInside[ids[i]])return;
                    Vec3 p{};for(unsigned i=0;i<4;++i)p+=positions.get(ids[i])*weights[i];
                    double k=spendRecoveryGuideBudget(budgets,ids,weights,length(goal-p),requested);
                    if(k<=0)return;
                    recoveryGuidesFrozen.push_back({ids,weights,goal,k,k*length(goal-p)});};
                const auto recoveryCores=trajectory.currentCapsules();
                auto exteriorGoal=[&](Vec3 p,Vec3& goal){double best=.15;Aabb box;box.add(p);
                    targetBvh.query(box.expanded(.15),[&](uint32_t face){if(!topology.meshes[topology.faceMesh[face]].solid)return;auto ids=topology.face(face);auto q=closestSurfaceTriangle(topology,trajectory.target,face,p).point;double distance=length(p-q);
                        if(distance>=best)return;best=distance;Vec3 normal=unit(cross(trajectory.target.get(ids[1])-trajectory.target.get(ids[0]),trajectory.target.get(ids[2])-trajectory.target.get(ids[0])));
                        double signedGap=dot(p-q,normal);
                        // Unilateral normal relief only; an exterior point in
                        // the contact band gets no attraction or tangential pull.
                        goal=signedGap<0?p+normal*(.002-signedGap):p;});return best<.15&&length(goal-p)>1e-8;};
                for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active){Vec3 goal{};
                    bodyInside[v]=exteriorGoal(positions.get(v),goal);}
                auto guidePoint=[&](std::array<uint32_t,4> ids,std::array<double,4> weights){Vec3 p{},goal{};
                    for(unsigned k=0;k<4;++k)if(weights[k]!=0)p+=positions.get(ids[k])*weights[k];
                    if(exteriorGoal(p,goal)){
                        // Do not pull a joint/face through a current capsule to
                        // reach the nearest point on the future avatar. Relief
                        // against that capsule supplies the intermediate route.
                        for(const auto& capsule:recoveryCores){auto chord=closestEdges(p,goal,capsule.a,capsule.b);
                            if(length(chord.a-chord.b)<capsule.radius+.0005)return;}
                        cappedGuide(ids,weights,goal,contactStiffness*100);}};
                for(const auto& st:seams.stitches){auto weights=st.weights;for(auto& w:weights)w=.5*std::abs(w);auto ids=st.vertices;
                    for(unsigned k=0;k<4;++k)if(weights[k]==0)ids[k]=ids[0];guidePoint(ids,weights);}
                for(uint32_t f=0;f<topology.faceA.size();++f)if(topology.meshes[topology.faceMesh[f]].active){auto ids=topology.face(f);
                    guidePoint({ids[0],ids[1],ids[2],ids[0]},{1./3,1./3,1./3,0});}
                if(recoveryGuides){
                    // The optional outfit profile must guide against frozen
                    // lower shells as well as the solid avatar. A body-only
                    // objective cannot relieve an outer/lower bottleneck.
                    const auto cores=trajectory.currentCapsules();
                    auto lowerPoint=[&](std::array<uint32_t,4> ids,std::array<double,4> weights){Vec3 p{};
                        for(unsigned k=0;k<4;++k)if(weights[k]!=0)p+=positions.get(ids[k])*weights[k];
                        for(uint32_t mesh=0;mesh<topology.meshes.size();++mesh){if(topology.meshes[mesh].active||topology.meshes[mesh].solid)continue;
                            Vec3 q{},normal{};double best=.4;
                            targetBvh.nearest(p,best,[&](uint32_t face){if(topology.faceMesh[face]!=mesh)return;auto fv=topology.face(face);auto foot=closestSurfaceTriangle(topology,trajectory.target,face,p).point;
                                double distance=length(p-foot);if(distance>=best)return;best=distance;q=foot;
                                normal=unit(cross(trajectory.target.get(fv[1])-trajectory.target.get(fv[0]),trajectory.target.get(fv[2])-trajectory.target.get(fv[0])));});
                            if(best>=.4)continue;
                            // An open lower hem has no infinite face plane:
                            // do not pull cape shoulders down to its rim.
                            Vec3 offset=p-q;if(length(offset-normal*dot(offset,normal))>.002)continue;
                            double bodyDistance=2;Vec3 bodyPoint{};
                            targetBvh.nearest(q,bodyDistance,[&](uint32_t bf){if(!topology.meshes[topology.faceMesh[bf]].solid)return;auto foot=closestSurfaceTriangle(topology,trajectory.target,bf,q).point;
                                double d=length(q-foot);if(d<bodyDistance){bodyDistance=d;bodyPoint=foot;}});
                            if(bodyDistance<2&&dot(normal,q-bodyPoint)<0)normal=-normal;
                            double signedGap=dot(p-q,normal);
                            Vec3 goal=signedGap<0?p+normal*(.002-signedGap):p;
                            if(length(goal-p)<=1e-8)continue;
                            bool accessible=true;for(const auto& capsule:cores){auto chord=closestEdges(p,goal,capsule.a,capsule.b);
                                if(length(chord.a-chord.b)<capsule.radius+.0005){accessible=false;break;}}
                            for(unsigned i=0;i<4;++i)if(weights[i]!=0&&dot(positions.get(ids[i])-q,normal)>=0)accessible=false;
                            if(accessible)cappedGuide(ids,weights,goal,contactStiffness*100,false);}};
                    for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active)
                        lowerPoint({v,v,v,v},{1,0,0,0});
                    for(uint32_t f=0;f<topology.faceA.size();++f)if(topology.meshes[topology.faceMesh[f]].active){auto ids=topology.face(f);
                        lowerPoint({ids[0],ids[1],ids[2],ids[0]},{1./3,1./3,1./3,0});}
                }
                for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active){Vec3 p=positions.get(v),goal{};double best=.15;Aabb box;box.add(p);
                    targetBvh.query(box.expanded(.15),[&](uint32_t face){if(!topology.meshes[topology.faceMesh[face]].solid)return;auto ids=topology.face(face);auto q=closestSurfaceTriangle(topology,trajectory.target,face,p).point;double distance=length(p-q);
                        if(distance>=best)return;best=distance;Vec3 normal=unit(cross(trajectory.target.get(ids[1])-trajectory.target.get(ids[0]),trajectory.target.get(ids[2])-trajectory.target.get(ids[0])));
                        double gap=topology.meshes[topology.vertexMesh[v]].halfThickness+topology.meshes[topology.faceMesh[face]].halfThickness+.008;
                        double signedGap=dot(p-q,normal);goal=signedGap<0?p+normal*(gap-signedGap):p;});
                    if(best<.15&&length(goal-p)>1e-8)cappedGuide({v,v,v,v},{1,0,0,0},goal,contactStiffness);}
                if(trajectory.analytic()){
                    auto guideBatch=epoch();
                    for(const auto& pair:guideBatch.capsulePairs)if(pair.supportGap-pair.reserve<.004){
                        double urgency=std::clamp((.004-(pair.supportGap-pair.reserve))/.004,0.,1.);
                        for(auto v:topology.face(pair.face)){Vec3 exterior{};if(!exteriorGoal(positions.get(v),exterior))continue;
                            double k=contactStiffness*(10+990*urgency*urgency);
                            Vec3 goal=positions.get(v)+pair.normal*.008;
                            cappedGuide({v,v,v,v},{1,0,0,0},goal,k);}}
                }
                elasticLoading=recoveryScale;recoveryGuess=&guess;frictionReference=previous;
                quasiStaticIteration(dt,stepLimited);recoveryGuess=nullptr;elasticLoading=1;
                recoveryGuidesFrozen.clear();
                continue;
            }
            bool renewAfterSweep=false;
            for (uint32_t c = 0; c + 1 < topology.colors.offsets.size(); ++c) {
                if(updateSoftPins)updateSoftPins();
                SpeedScope colorsProfile(SpeedKernel::StepColors);
                ContactBatch legacyBatch;
                if(lean){if(!epochReady)refresh();}else legacyBatch=epoch();
                const auto& b=lean?dynamicBatch:legacyBatch;
                const auto guideCapsules=sewingRecovery&&trajectory.analytic()?trajectory.currentCapsules():std::vector<BoneCapsule>{};
                Soa3 legacyDisplacement;
                auto& dx=lean?colorDisplacement:legacyDisplacement;
                if(!lean)dx.resize(positions.size());
                std::vector<BlockTrace> blockTraces;
                if(blockObserver)blockTraces.resize(positions.size());
                auto kernel = [&](uint32_t k) {
                    uint32_t v = topology.colors.ids[k];
                    dx.set(v,{}); // Reused color storage; hard pins also own a zero proposal.
                    if(limitStrain)strainRequestedMoves[v]=0;
                    if(lean){colorFractions[v]=1;colorBoundCause[v]=0;}
                    // A DAT-clipped adjustable grab needs contact response to
                    // slide around its blocking feature. World locks and reached
                    // grabs keep their hard endpoint; every proposal stays certified.
                    const bool blockedTool=wasExact && pinStrength[v]>=.999 && pinFrames[v]==PinFrame::Adjustable &&
                        length(positions.get(v)-pinTargets.get(v))>.01;
                    if (pinStrength[v] >= .999 && pinFrames[v] != PinFrame::BodyAttached && !blockedTool)
                        return;
                    double inertia = masses[v] / (dt * dt);
                    if(!std::isfinite(inertia))throw std::runtime_error("nonfinite inertial scale");
                    Vec3 f = (guess.get(v) - positions.get(v)) * inertia;
                    Mat3 h = Mat3::identity(inertia);
                    std::array<Vec3,7> components{};
                    if(blockObserver)components[0]=f;
                    Vec3 prior=f;
                    seams.block(v,positions,f,h);
                    if(guidedSewing)
                        seams.guideBlock(v,trajectory.seed,previous,positions.get(v),f,h);
                    if(!elasticSegments.empty())elasticBlock(v,f,h);
                    if(!trianglePressures.empty()||!triangleLayers.empty())pieceLoadBlock(v,f,h);
                    if(blockObserver)components[1]=f-prior;
                    std::vector<RecoveryGuideBudget> coloredBudget;
                    if(guideReady)coloredBudget.resize(1);
                    if(guideReady)for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){auto face=topology.faces.ids[j];auto ids=topology.face(face);
                        unsigned corner=ids[0]==v?0:ids[1]==v?1:2;
                        auto local=recoveryGuideBudget(material[face],corner,recoveryScale,trajectory.acceptedProgress);
                        coloredBudget[0].stiffness+=local.stiffness;coloredBudget[0].force+=local.force;}
                    auto recoveryGuide=[&](Vec3 p,double weight) {if(guideReady&&!trajectory.exact()) {
                        // Soft construction guide toward the future body's
                        // exterior. It is an energy, NOT a collider or a
                        // projection; its intended move receives the same DAT
                        // limits against the current valid physical scene.
                        for(uint32_t guideMesh=0;guideMesh<topology.meshes.size();++guideMesh){
                        if(topology.meshes[guideMesh].active||(!topology.meshes[guideMesh].solid&&!recoveryGuides))continue;
                        double range=topology.meshes[guideMesh].solid?.08:.4;
                        auto targetNormal=[&](uint32_t face,Vec3 q){auto ids=topology.face(face);
                            Vec3 n=unit(cross(trajectory.target.get(ids[1])-trajectory.target.get(ids[0]),trajectory.target.get(ids[2])-trajectory.target.get(ids[0])));
                            if(!topology.meshes[guideMesh].solid){double bodyDistance=2;Vec3 bodyPoint{};
                                targetBvh.nearest(q,bodyDistance,[&](uint32_t bodyFace){if(!topology.meshes[topology.faceMesh[bodyFace]].solid)return;
                                    auto foot=closestSurfaceTriangle(topology,trajectory.target,bodyFace,q).point;
                                    double d=length(q-foot);if(d<bodyDistance){bodyDistance=d;bodyPoint=foot;}});
                                if(bodyDistance<2&&dot(n,q-bodyPoint)<0)n=-n;}
                            return n;};
                        Vec3 foot{},normal{},goal{};double best=range;
                        targetBvh.nearest(p,best,[&](uint32_t face){
                            if(topology.faceMesh[face]!=guideMesh)return;
                            auto q=closestSurfaceTriangle(topology,trajectory.target,face,p).point;
                            double d=length(p-q);if(d>=best)return;
                            Vec3 n=targetNormal(face,q);
                            best=d;foot=q;normal=n;});
                        double band=topology.meshes[topology.vertexMesh[v]].halfThickness+.002;
                        double error=band-dot(p-foot,normal);
                        if(best>=range||dot(p-foot,normal)>=0)continue;
                        auto accessible=[&](Vec3 destination){
                            if(length(destination-p)>1e-12)for(const auto& capsule:guideCapsules){
                                Vec3 axis=capsule.b-capsule.a;
                                Vec3 startAxis=capsule.a+axis*std::clamp(dot(p-capsule.a,axis)/dot(axis,axis),0.,1.);
                                double margin=std::min(.002,std::max(0.,length(p-startAxis)-capsule.radius)*.5);
                                auto chord=closestEdges(p,destination,capsule.a,capsule.b);
                                if(length(chord.a-chord.b)<capsule.radius+margin)return false;
                            }
                            return true;
                        };
                        goal=p+normal*error;
                        if(!accessible(goal)) {double search=range;bool found=false;
                            targetBvh.nearest(p,search,[&](uint32_t face){
                                if(topology.faceMesh[face]!=guideMesh)return;
                                auto q=closestSurfaceTriangle(topology,trajectory.target,face,p).point;
                                double d=length(p-q);if(d>=search)return;
                                Vec3 n=targetNormal(face,q);
                                Vec3 candidate=q+n*band;if(!accessible(candidate))return;
                                search=d;goal=candidate;found=true;
                            });
                            if(!found)continue;
                        }
                        // Post-closure recovery takes the coupled path above;
                        // this fallback shares the same fabric-relative cap.
                        double kGuide=spendRecoveryGuideBudget(coloredBudget,{0,0,0,0},{weight,0,0,0},length(goal-p),contactStiffness*100);
                        Vec3 guideForce=(goal-p)*(weight*kGuide);
                        f+=guideForce;if(blockObserver)components[2]+=guideForce;
                        for(unsigned a=0;a<3;++a)h.a[a][a]+=weight*weight*kGuide;
                        }
                    }};
                    recoveryGuide(positions.get(v),1);
                    if(sewingRecovery&&!trajectory.exact())for(uint32_t j=seams.participation.offsets[v];j<seams.participation.offsets[v+1];++j){
                        const auto& stitch=seams.stitches[seams.participation.ids[j]];Vec3 midpoint{};double weight=0;
                        for(unsigned i=0;i<4;++i)if(stitch.weights[i]!=0){double w=.5*std::abs(stitch.weights[i]);
                            midpoint+=positions.get(stitch.vertices[i])*w;if(stitch.vertices[i]==v)weight+=w;}
                        // A sewn joint must choose one exterior location. This
                        // common-mode guide avoids opposing front/back guides
                        // pinning a stitch on two sides of the future body.
                        recoveryGuide(midpoint,weight);
                    }
                    for (uint32_t j = topology.faces.offsets[v]; j < topology.faces.offsets[v + 1]; ++j) {
                        uint32_t face = topology.faces.ids[j];
                        auto ids = topology.face(face);
                        std::array<Vec3, 3> x{positions.get(ids[0]), positions.get(ids[1]),
                                              positions.get(ids[2])};
                        unsigned corner = ids[0] == v ? 0 : ids[1] == v ? 1 : 2;
                        if(!seams.stitches.empty()&&sewingRecovery&&!trajectory.exact())for(const auto& bary:{std::array<double,3>{1./3,1./3,1./3},
                            std::array<double,3>{.5,.5,0},std::array<double,3>{0,.5,.5},std::array<double,3>{.5,0,.5}})
                            if(bary[corner]>0){Vec3 point{};for(unsigned i=0;i<3;++i)point+=x[i]*bary[i];recoveryGuide(point,bary[corner]);}
                        Vec3 elastic{};Mat3 curvature{};membraneBlock(material[face],x,corner,elastic,curvature);
                        f+=elastic*recoveryScale;
                        if(blockObserver)components[3]+=elastic*recoveryScale;
                        for(unsigned a=0;a<3;++a)for(unsigned b=0;b<3;++b)h.a[a][b]+=curvature.a[a][b]*recoveryScale;
                    }
                    prior=f;
                    for (uint32_t j = b.participation.offsets[v]; j < b.participation.offsets[v + 1]; ++j)
                        contactBlock(b.contacts[b.participation.ids[j]], v, positions, previous, dt,
                                     contactStiffness, f, h);
                    if(std::isfinite(floorZ)){const auto vm=topology.vertexMesh[v];const auto& mesh=topology.meshes[vm];
                        floorContactBlock(positions.get(v),previous.get(v),floorZ,mesh.halfThickness+.0005,
                            std::sqrt(mesh.friction*.3),vertexAreas[v],dt,contactStiffness,f,h);}
                    if(blockObserver)components[4]=f-prior;
                    prior=f;
                    // The line search starts at this pose. Keep individual terms
                    // so it can add them in the same order, even on a fold.
                    std::array<double,32> hingeEnergy;
                    const bool keepEnergy=settleDamp&&hinges.offsets[v+1]-hinges.offsets[v]<=hingeEnergy.size();
                    for(uint32_t j=hinges.offsets[v];j<hinges.offsets[v+1];++j) {
                        auto e=hinges.ids[j];std::array<uint32_t,4> ids{topology.edgeA[e],topology.edgeB[e],topology.edgeOpp0[e],topology.edgeOpp1[e]};
                        std::array<Vec3,4> x{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2]),positions.get(ids[3])};
                        unsigned corner=0;while(ids[corner]!=v)++corner;
                        bendingBlock(x,restAngles[e],bendWeights[e].scaled(recoveryScale),corner,f,h,false,
                            keepEnergy?&hingeEnergy[j-hinges.offsets[v]]:nullptr);
                    }
                    if(blockObserver)components[5]=f-prior;
                    prior=f;
                    if (pinStrength[v] > 0 && (pinStrength[v] < .999 || blockedTool)) {
                        Vec3 target=pinTargets.get(v);
                        if(pinFrames[v]==PinFrame::BodyAttached)for(const auto& a:attachments)if(a.vertex==v){
                            const auto& body=!trajectory.capsuleSeed.empty()&&!trajectory.exact()?trajectory.target:positions;
                            target=bodyAttachmentTarget(a,topology,body);break;}
                        // Suspension/ramp: while the union is physical, the
                        // fitting handle follows its exterior. At handoff the
                        // registered body frame becomes the actual attachment.
                        if(trajectory.analytic()) {
                            auto cores=trajectory.currentCapsules();
                            for(unsigned retry=0;retry<64;++retry){double violation=0;Vec3 moved=target;
                                for(auto& b:cores){Vec3 axis=b.b-b.a,q=b.a+axis*std::clamp(dot(target-b.a,axis)/dot(axis,axis),0.,1.);
                                    Vec3 d=target-q;double gap=b.radius+topology.meshes[topology.vertexMesh[v]].halfThickness+.006;
                                    if(gap-length(d)>violation){violation=gap-length(d);Vec3 n=length(d)>1e-12?unit(d):Vec3{0,1,0};moved=q+n*gap;}}
                                if(violation<=0)break;target=moved;
                            }
                        }
                        double kPin = adjustableAnchorStiffness * pinStrength[v]*(pinFrames[v]==PinFrame::BodyAttached?10:1);
                        f += (target - positions.get(v)) * kPin;
                        for (int a = 0; a < 3; ++a)
                            h.a[a][a] += kPin;
                    }
                    if(blockObserver)components[6]=f-prior;
                    if(recoverStrain){Vec3 priorRecovery=f;
                        for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){auto face=topology.faces.ids[j];auto ids=topology.face(face);
                            unsigned corner=ids[0]==v?0u:ids[1]==v?1u:2u;
                            stretchRecoveryBlock(material[face],{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])},corner,fabricRecoveryStretch,f,h);}
                        if(blockObserver)components[3]+=f-priorRecovery;}
                    Vec3 d = solvePositive(h, f, recoverStrain);
                    double l = length(d);
                    double maxMove=.01*retryScale;
                    double cap=l>maxMove?maxMove/l:1;
                    if (l > maxMove)
                        d = d * (maxMove / l);
                    if(limitStrain){strainRequestedMoves[v]=length(d);if(!recoverStrain||constructionPending_){double strainScale=strainFraction(v,d);d=d*strainScale;cap*=strainScale;}}
                    if(blockObserver){auto& trace=blockTraces[v];trace.vertex=v;trace.iteration=iteration;trace.color=c;
                        trace.before=positions.get(v);trace.intended=d;trace.forces=components;
                        for(unsigned term=0;term<components.size();++term)trace.moves[term]=solvePositive(h,components[term],recoverStrain)*cap;
                        trace.contacts.clear();
                        if(std::find(contactTraceVertices.begin(),contactTraceVertices.end(),v)!=contactTraceVertices.end())
                            for(uint32_t j=b.participation.offsets[v];j<b.participation.offsets[v+1];++j){
                                const auto& contact=b.contacts[b.participation.ids[j]];Vec3 force{},difference=-contact.offset;Mat3 ignored{};
                                contactBlock(contact,v,positions,previous,dt,contactStiffness,force,ignored);
                                for(unsigned i=0;i<4;++i)difference+=positions.get(contact.vertices[i])*contact.weights[i];
                                trace.contacts.push_back({contact,force,solvePositive(h,force,recoverStrain)*cap,dot(difference,contact.normal)});}}
                    dx.set(v, d);
                    if(lean){dynamicIntent.set(v,d);uint32_t cause=0;
                        if(blockObserver){auto& trace=blockTraces[v];trace.rawDatFraction=dynamicBounds.fraction(v,positions.get(v),d,&trace.datCause);
                            trace.datPlaneCount=dynamicBounds.offsets[v+1]-dynamicBounds.offsets[v];double smallest=1;
                            Vec3 consumed=positions.get(v)-dynamicBounds.reference.get(v);
                            for(uint32_t p=dynamicBounds.offsets[v];p<dynamicBounds.offsets[v+1];++p){const auto& plane=dynamicBounds.planes[p];
                                double approach=dot(plane.normal,d),remaining=plane.slack+dot(plane.normal,consumed);
                                if(approach<0&&remaining/(-approach)<smallest){smallest=remaining/(-approach);trace.datSlack=plane.slack;
                                    trace.datRemaining=remaining;trace.datApproach=approach;trace.datNormal=plane.normal;
                                    trace.datSource=3;
                                    if(plane.pairIndex!=invalidId){const auto& pair=b.candidates[plane.pairIndex];const auto& support=b.datPlanes[plane.pairIndex];
                                        std::array<uint32_t,4> ids;unsigned positive=1;
                                        if(pair.type==PairType::VertexFace){auto tri=topology.face(pair.b);ids={pair.a,tri[0],tri[1],tri[2]};}
                                        else{ids={topology.edgeA[pair.a],topology.edgeB[pair.a],topology.edgeA[pair.b],topology.edgeB[pair.b]};positive=2;}
                                        double plus=1e100,minus=-1e100;for(unsigned k=0;k<4;++k)if(k<positive)plus=std::min(plus,support.supports[k]);else minus=std::max(minus,support.supports[k]);
                                        trace.datSupportGap=plus-minus;trace.datReserve=b.separationReserve==separationEpsilon?std::min(separationEpsilon,trace.datSupportGap*.1):b.separationReserve;
                                        bool self=topology.vertexMesh[ids[0]]==topology.vertexMesh[ids[positive]];
                                        if(self&&!topology.meshes[topology.vertexMesh[ids[0]]].solid&&!(pair.gap==0&&b.keepZeroGapReserve))trace.datReserve=std::min(trace.datReserve,pair.gap*.1);
                                        auto other=topology.vertexMesh[ids[0]]==topology.vertexMesh[v]?ids[positive]:ids[0];
                                        trace.datSource=self?0:topology.meshes[topology.vertexMesh[other]].solid?1:2;}}}}
                        if(recoverStrain)d=dynamicBounds.project(v,positions.get(v),d,&cause,&h);
                        // Sewing may dominate the recovery energy. Bound its
                        // actual contact-projected chord as well as its guess;
                        // an energy alone is not a construction stretch cap.
                        if(constructionPending_&&limitStrain)d=d*strainFraction(v,d);
                        else if(recoverStrain&&limitStrain){
                            double ceiling=1;
                            for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){
                                auto faceId=topology.faces.ids[j];auto ids=topology.face(faceId);
                                auto corner=ids[0]==v?0u:ids[1]==v?1u:2u;
                                ceiling=std::min(ceiling,stretchPathFraction(material[faceId],{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])},corner,d,std::max(2.,strainCaps[faceId])));
                            }
                            d=d*ceiling;
                        }
                        if(settleDamp&&length(d)>1e-6) {
                            auto localEnergy=[&](Vec3 xv,bool start=false) {
                                double e=.5*inertia*dot(xv-guess.get(v),xv-guess.get(v));
                                e+=seams.surfaceEnergy(v,positions,xv);
                                if(!trianglePressures.empty()||!triangleLayers.empty())e+=pieceLoadEnergy(v,xv);
                                if(!elasticNeighbors.empty())for(const auto& spring:elasticNeighbors[v]) {
                                    const double extension=std::max(0.,length(xv-positions.get(spring.vertex))-spring.relaxed);
                                    e+=.5*spring.stiffness*extension*extension;
                                }
                                for(uint32_t lsJ=topology.faces.offsets[v];lsJ<topology.faces.offsets[v+1];++lsJ) {
                                    const uint32_t lsFace=topology.faces.ids[lsJ];
                                    const auto lsIds=topology.face(lsFace);
                                    const std::array<Vec3,3> lsTx{lsIds[0]==v?xv:positions.get(lsIds[0]),
                                        lsIds[1]==v?xv:positions.get(lsIds[1]),lsIds[2]==v?xv:positions.get(lsIds[2])};
                                    e+=membraneEnergy(material[lsFace],lsTx)*recoveryScale;
                                    if(recoverStrain) {
                                        const auto& lsMat=material[lsFace];
                                        Vec3 lsU{},lsV{};
                                        for(unsigned lsC=0;lsC<3;++lsC){lsU+=lsTx[lsC]*lsMat.g0[lsC];lsV+=lsTx[lsC]*lsMat.g1[lsC];}
                                        if(withinStretch(lsU,lsV,fabricRecoveryStretch))continue;
                                        const double lsAng=.5*std::atan2(2*dot(lsU,lsV),dot(lsU,lsU)-dot(lsV,lsV));
                                        const double lsStf=10*lsMat.area*std::max(lsMat.c00,lsMat.c11);
                                        for(unsigned lsM=0;lsM<2;++lsM) {
                                            const double q0=lsM?-std::sin(lsAng):std::cos(lsAng),q1=lsM?std::cos(lsAng):std::sin(lsAng);
                                            const double sig=length(lsU*q0+lsV*q1);
                                            if(sig>fabricRecoveryStretch)e+=.5*lsStf*(sig-fabricRecoveryStretch)*(sig-fabricRecoveryStretch);
                                        }
                                    }
                                }
                                for(uint32_t lsJ=hinges.offsets[v];lsJ<hinges.offsets[v+1];++lsJ) {
                                    if(start&&keepEnergy){e+=hingeEnergy[lsJ-hinges.offsets[v]];continue;}
                                    const uint32_t lsEd=hinges.ids[lsJ];
                                    const std::array<uint32_t,4> lsIds{topology.edgeA[lsEd],topology.edgeB[lsEd],topology.edgeOpp0[lsEd],topology.edgeOpp1[lsEd]};
                                    const std::array<Vec3,4> lsTx{lsIds[0]==v?xv:positions.get(lsIds[0]),lsIds[1]==v?xv:positions.get(lsIds[1]),
                                        lsIds[2]==v?xv:positions.get(lsIds[2]),lsIds[3]==v?xv:positions.get(lsIds[3])};
                                    e+=bendingEnergy(lsTx,restAngles[lsEd],bendWeights[lsEd].scaled(recoveryScale));
                                }
                                for(uint32_t lsJ=b.participation.offsets[v];lsJ<b.participation.offsets[v+1];++lsJ) {
                                    const auto& lsCt=b.contacts[b.participation.ids[lsJ]];
                                    const double lsKc=contactStiffness*lsCt.supportArea;
                                    Vec3 lsDiff=-lsCt.offset,lsRel{};
                                    for(int lsI=0;lsI<4;++lsI) {
                                        const Vec3 lsPi=lsCt.vertices[lsI]==v?xv:positions.get(lsCt.vertices[lsI]);
                                        lsDiff+=lsPi*lsCt.weights[lsI];
                                        lsRel+=(lsPi-previous.get(lsCt.vertices[lsI]))*lsCt.weights[lsI];
                                    }
                                    const double lsGap=std::max(dot(lsDiff,lsCt.normal),separationEpsilon),lsTau=lsCt.gap*.5;
                                    double lsNorm=0,lsLoad=lsCt.laggedNormalLoad;
                                    if(lsGap<lsCt.gap) {
                                        lsNorm=lsCt.mollifier*lsKc*(lsGap>=lsTau?.5*(lsCt.gap-lsGap)*(lsCt.gap-lsGap):lsTau*lsTau*(.5-std::log(lsGap/lsTau)));
                                        if(lsLoad<0)lsLoad=lsCt.mollifier*lsKc*(lsGap>=lsTau?lsCt.gap-lsGap:lsTau*lsTau/lsGap);
                                    }
                                    if(lsLoad<0)lsLoad=0;
                                    const Vec3 lsTang=lsRel-lsCt.normal*dot(lsRel,lsCt.normal);
                                    const double lsEps=std::max(dt*.0001,1e-9);
                                    e+=lsNorm+lsCt.friction*lsLoad*(std::sqrt(dot(lsTang,lsTang)+lsEps*lsEps)-lsEps);
                                }
                                if(std::isfinite(floorZ)) {
                                    const auto lsVm=topology.vertexMesh[v];const auto& lsMesh=topology.meshes[lsVm];
                                    const double lsBand=lsMesh.halfThickness+.0005,lsGap=std::max(xv.z-floorZ,separationEpsilon),lsTau=lsBand*.5;
                                    const double lsKc=contactStiffness*vertexAreas[v];
                                    if(lsGap<lsBand) {
                                        const double lsNorm=lsKc*(lsGap>=lsTau?.5*(lsBand-lsGap)*(lsBand-lsGap):lsTau*lsTau*(.5-std::log(lsGap/lsTau)));
                                        const double lsLoad=lsKc*(lsGap>=lsTau?lsBand-lsGap:lsTau*lsTau/lsGap);
                                        const Vec3 lsRel=xv-previous.get(v);
                                        const double lsEps=std::max(dt*.0001,1e-9);
                                        e+=lsNorm+std::sqrt(lsMesh.friction*.3)*lsLoad*(std::sqrt(lsRel.x*lsRel.x+lsRel.y*lsRel.y+lsEps*lsEps)-lsEps);
                                    }
                                }
                                if(pinStrength[v]>0&&(pinStrength[v]<.999||blockedTool)) {
                                    Vec3 lsTgt=pinTargets.get(v);
                                    if(pinFrames[v]==PinFrame::BodyAttached)for(const auto& lsA:attachments)if(lsA.vertex==v){lsTgt=bodyAttachmentTarget(lsA,topology,positions);break;}
                                    const double lsKPin=adjustableAnchorStiffness*pinStrength[v]*(pinFrames[v]==PinFrame::BodyAttached?10:1);
                                    e+=.5*lsKPin*dot(xv-lsTgt,xv-lsTgt);
                                }
                                return e;
                            };
                            const Vec3 lsX0=positions.get(v);
                            const double lsE0=localEnergy(lsX0,true);
                            bool lsAccepted=false;
                            for(int lsStep=0;lsStep<8;++lsStep) {
                                if(localEnergy(lsX0+d)<=lsE0+1e-12){lsAccepted=true;break;}
                                d=d*.5;
                            }
                            if(!lsAccepted)d={};
                        }
                        dx.set(v,d);
                        colorFractions[v]=recoverStrain?1:dynamicBounds.fraction(v,positions.get(v),d,&cause);
                        colorBoundCause[v]=uint8_t(cause);
                        if(recovery||wasExact)
                            colorFractions[v]*=elementPathFraction(topology,previous,positions,v,d*colorFractions[v]);}
                };
                uint32_t begin = topology.colors.offsets[c], end = topology.colors.offsets[c + 1];
                {
                SpeedScope sweepProfile(SpeedKernel::Sweeps);
                if (parallelFor)
                    parallelFor(begin, end, kernel);
                else
                    for (uint32_t k = begin; k < end; ++k)
                        kernel(k);
                }
                DatResult r;
                if(lean){SpeedScope boundProfile(SpeedKernel::Dat);r.fractions.swap(colorFractions);
                    // Fractions are independent of other proposals in this color.
                    // Fuse their evaluation into the solve; reduce after its join.
                    for(uint32_t k=begin;k<end;++k){auto v=topology.colors.ids[k];
                        if(colorBoundCause[v]&&length(dynamicIntent.get(v))>1e-12)hitBound(v);
                        if((colorBoundCause[v]||r.fractions[v]<1-1e-12)&&length(dynamicIntent.get(v))>1e-12){++r.limited;
                            metrics.planeHits+=colorBoundCause[v]==1;metrics.radiusHits+=colorBoundCause[v]==2;}}
                    metrics.boundHits+=r.limited;
                }else r=truncate(topology, positions, dx, b, boundMode,.85,false,parallelFor,&datWorkspace);
                metrics.limited += r.limited;
                metrics.uncertified += r.uncertified;
                touching|=r.limited>0;
                Soa3 next;
                if(!lean||updateObserver)next=copy(positions);
                // Each check reads only this particle and immutable solid body
                // coordinates. Join all checks before publishing this color.
                auto skinColor=[&](uint32_t k){auto v=topology.colors.ids[k];
                    r.fractions[v]*=skinOffsetFraction(v,positions.get(v),dx.get(v)*r.fractions[v]);};
                if(!(lean&&trajectory.exact()&&dynamicBounds.bodySkinCertified)){
                    if(parallelFor)parallelFor(begin,end,skinColor);
                    else for(uint32_t k=begin;k<end;++k)skinColor(k);}
                const bool checkCorrection=touching&&lean&&wasExact;
                checkedCorrections&=checkCorrection;
                if(checkCorrection){
                    const bool limited=DesignBlender::limitFastCloth(topology,positions,dx,r.fractions,dynamicBounds.radius,dynamicBounds.reference,faceBvh,candidateCache.anchor,parallelFor,begin,end);
                    if(limited){touching=true;epochReady=false;dynamicEpochValid=false;}}
                for (uint32_t k = begin; k < end; ++k) {
                    uint32_t v = topology.colors.ids[k];
                    Vec3 d = dx.get(v) * r.fractions[v];
                    if(lean&&!wasExact){double wanted=length(dx.get(v));clothWanted+=wanted;clothAccepted+=wanted*r.fractions[v];}
                    // A strain-truncated move does not establish convergence.
                    iterationResidual=std::max(iterationResidual,limitStrain?strainRequestedMoves[v]:length(dx.get(v)));
                    if(r.fractions[v]<.999&&length(dx.get(v))>1e-12)stepLimited[v]=1;
                    if(lean&&!updateObserver)positions.set(v,positions.get(v)+d);
                    else next.set(v, positions.get(v) + d);
                    metrics.maxStep = std::max(metrics.maxStep, length(d));
                }
                if(lean){if(updateObserver){observe(next,CheckPhase::Color);positions=std::move(next);}}
                else if (!publish(next, CheckPhase::Color)) {
                    auto d = diagnostic;
                    restore(old);
                    diagnostic = d;
                    return false;
                }
                if(touching&&lean&&wasExact)for(uint32_t k=begin;k<end;++k){auto v=topology.colors.ids[k];
                    if(dynamicBounds.hasCandidate[v]&&length(positions.get(v)-dynamicBounds.reference.get(v))>.9*dynamicBounds.radius){
                        if(shareBounds)renewAfterSweep=true;
                        else {epochReady=false;dynamicEpochValid=false;}}}
                if(blockObserver)for(uint32_t k=begin;k<end;++k){auto v=topology.colors.ids[k];auto& trace=blockTraces[v];
                    if(trace.vertex==invalidId)continue;trace.datFraction=r.fractions[v];trace.accepted=dx.get(v)*r.fractions[v];
                    for(auto& move:trace.moves)move=move*r.fractions[v];
                    for(auto& pair:trace.contacts)pair.move=pair.move*r.fractions[v];blockObserver(trace);}
                if(lean&&!(lazyDynamicDetection&&wasExact)&&r.limited>0&&double(r.limited)>=contactEpochThreshold*activeVertices){
                    ++metrics.boundRefreshes;epochReady=false;
                }
                refreshPressure();
                if(lean)colorFractions.swap(r.fractions);
            }
            if(renewAfterSweep){epochReady=false;dynamicEpochValid=false;}
            // Small intended Newton moves, rather than DAT-truncated moves,
            // establish convergence. Keep at least two certified iterations.
            if(iterationObserver)iterationObserver(iteration,iterationResidual);
            if(adaptiveRecovery&&iteration>=1&&trajectory.exact()&&iterationResidual<1e-5)break;
        }
        std::vector<uint8_t> freeMotion;
        const bool freeTranslation=windActive||(colliders==0&&!std::isfinite(floorZ)&&(gravity!=0||seams.balanceLift));
        if(lean&&wasExact&&!quasiStatic&&(pendingSoftPull||freeTranslation||!elasticSegments.empty()||!trianglePressures.empty())){
            auto dx=DesignBlender::clothTranslation(*this,guess,previous,dynamicBatch,dt,windActive?&freeMotion:nullptr);
            bool moving=false;
            for(auto v:topology.colors.ids)moving|=length(dx.get(v))>1e-12;
            if(moving){
                auto batch=epoch();
                dx=DesignBlender::clothTranslation(*this,guess,previous,batch,dt,windActive?&freeMotion:nullptr);
                std::vector<double> fractions(positions.size(),1);
                if(colliders||std::isfinite(floorZ)){
                    PreparedDat guard;guard.prepare(topology,positions,batch,.85,{},nullptr,parallelFor);guard.floorZ=floorZ;
                    for(auto v:topology.colors.ids)if(length(dx.get(v))>1e-12)
                        fractions[v]=guard.fraction(v,positions.get(v),dx.get(v));
                }
                DesignBlender::limitFastCloth(topology,positions,dx,fractions,0,positions,faceBvh,candidateCache.anchor,parallelFor,0,checkedIndex(topology.colors.ids.size()));
                auto next=positions;
                for(unsigned retry=0;retry<48;++retry){
                    for(auto v:topology.colors.ids)next.set(v,positions.get(v)+dx.get(v)*fractions[v]);
                    if(validElementPath(topology,previous,next,true,parallelFor))break;
                    std::vector<uint8_t> invalid(positions.size());
                    for(auto v:topology.colors.ids)invalid[v]=elementPathFraction(topology,previous,next,v,{})==0;
                    for(auto v:topology.colors.ids)if(invalid[v])fractions[v]*=retry<24?.5:0;
                    DesignBlender::limitFastCloth(topology,positions,dx,fractions,0,positions,faceBvh,candidateCache.anchor,parallelFor,0,checkedIndex(topology.colors.ids.size()));
                }
                if(validElementPath(topology,previous,next,true,parallelFor))positions=std::move(next);
                epochReady=false;dynamicEpochValid=false;candidateCache.valid=false;
            }
        }
        if(!checkedCorrections&&lean&&wasExact&&!quasiStatic){
            Soa3 dx;dx.resize(positions.size());
            std::vector<double> fractions(positions.size(),1);
            for(auto v:topology.colors.ids)dx.set(v,positions.get(v)-previous.get(v));
            if(DesignBlender::limitFastCloth(topology,previous,dx,fractions,.425*queryRadius,previous,faceBvh,candidateCache.anchor,parallelFor,0,checkedIndex(topology.colors.ids.size()))){
                auto next=positions;
                for(unsigned retry=0;retry<48;++retry){
                    for(auto v:topology.colors.ids)next.set(v,previous.get(v)+dx.get(v)*fractions[v]);
                    if(validElementPath(topology,previous,next,true,parallelFor))break;
                    std::vector<uint8_t> invalid(positions.size());
                    for(auto v:topology.colors.ids)invalid[v]=elementPathFraction(topology,previous,next,v,{})==0;
                    for(auto v:topology.colors.ids)if(invalid[v])fractions[v]*=retry<24?.5:0;
                    DesignBlender::limitFastCloth(topology,previous,dx,fractions,.425*queryRadius,previous,faceBvh,candidateCache.anchor,parallelFor,0,checkedIndex(topology.colors.ids.size()));
                }
                positions=validElementPath(topology,previous,next,true,parallelFor)?std::move(next):previous;
                epochReady=false;dynamicEpochValid=false;candidateCache.valid=false;
            }
        }
        // Stacked openings can snag between the sparse surface checks.
        // Retry just that step inside one fresh contact epoch. The two
        // sides are still distinct here, so retain ALL contacts and stitches.
        if(guidedSewing&&lean&&wasExact){
            std::string reason;
            if(!surfaceWorkspace)surfaceWorkspace=std::make_unique<SurfaceWorkspace>();
            if(!validateRuntimeSurface(topology,positions,reason,true,parallelFor,surfaceWorkspace.get())){
                Soa3 dx;dx.resize(positions.size());
                for(auto v:topology.colors.ids)dx.set(v,positions.get(v)-previous.get(v));
                positions=previous;
                epochReady=false;dynamicEpochValid=false;candidateCache.valid=false;
                auto batch=epoch();
                batch.keepZeroGapReserve=true;
                PreparedDat guard;
                guard.prepare(topology,previous,batch,.85,{},&dx,parallelFor);
                guard.floorZ=floorZ;
                for(auto v:topology.colors.ids)
                    dx.set(v,dx.get(v)*guard.fraction(v,previous.get(v),dx.get(v)));
                auto bounds=truncate(topology,previous,dx,batch,boundMode,.85,false,parallelFor);
                auto trial=previous;
                for(auto v:topology.colors.ids)trial.set(v,previous.get(v)+dx.get(v)*bounds.fractions[v]);
                bool safe=validElementPath(topology,previous,trial,trajectory.analytic(),parallelFor);
                if(limitStrain)for(uint32_t i=0;i<material.size()&&safe;++i)if(topology.meshes[topology.faceMesh[i]].active){
                    auto ids=topology.face(i);
                    safe=maximumStretch(material[i],{trial.get(ids[0]),trial.get(ids[1]),trial.get(ids[2])})<=4.;
                }
                if(safe&&validateRuntimeSurface(topology,trial,reason,false,parallelFor,surfaceWorkspace.get()))
                    positions=std::move(trial);
            }
        }
        if(lean){SpeedScope publicationProfile(SpeedKernel::Publish);
            validateElements(topology,positions,cheapDynamic||trajectory.analytic(),parallelFor);
            if(!validElementPath(topology,previous,positions,cheapDynamic||trajectory.analytic()||wasAnalytic,parallelFor))
                throw std::runtime_error("uncertified outer-step element path");
        }
        SpeedScope finishProfile(SpeedKernel::StepFinish);
        metrics.maxSpeed = 0;
        if((!fitSewnSeams||constructionPending_)&&(!std::isfinite(seams.duration)||seams.duration<=0))throw std::runtime_error("invalid sewing duration");
        // Construction closes against the validated seed before prescribed
        // growth. Every closing solve still runs contact and mesh/capsule DAT.
        if(constructionPending_){seams.progress=std::min(1.,seams.progress+dt/seams.duration);
            ++constructionSteps;constructionSeconds+=dt;}
        else seams.progress=fitSewnSeams?1:std::min(1.,seams.progress+dt/seams.duration);
        const bool recovering = recovery || !trajectory.exact() || constructionPending_ ||
                                (!fitSewnSeams && !seams.stitches.empty());
        const double stepVelocityRetention = recovering ? recoveryVelocityRetention : velocityRetention;
        double effVelRet = stepVelocityRetention;
        if(settleDamp&&dynamicEmaDisplacement.size()==positions.size()) {
            ++dynamicWarmStartSteps;
            const double memory=windActive?std::pow(.90,settleStep):.90;
            const double sample=windActive?(1-memory)/settleStep:.10;
            std::vector<double> emaMags;
            emaMags.reserve(activeVertices);
            for(const auto& mesh:topology.meshes)if(mesh.active)
                for(uint32_t v=mesh.vertexBegin;v<mesh.vertexEnd;++v) {
                    const Vec3 disp=positions.get(v)-previous.get(v);
                    dynamicEmaDisplacement[v]=dynamicEmaDisplacement[v]*memory+disp*sample;
                    // Held points cannot settle free cloth; an entirely held panel still damps at contact.
                    if(!(pinStrength[v]>=.999&&pinFrames[v]==PinFrame::WorldLocked)&&
                       (!freeCloth||pinStrength[v]==0||pinFrames[v]==PinFrame::BodyAttached))
                        emaMags.push_back(length(dynamicEmaDisplacement[v]));
                }
            if(!emaMags.empty()) {
                const size_t idx=size_t((emaMags.size()-1)*.90);
                std::nth_element(emaMags.begin(),emaMags.begin()+idx,emaMags.end());
                const double target=std::clamp((emaMags[idx]-.00025)/.00040,0.,1.);
                const bool rising=target>dynamicWarmStartScale;
                double keep=rising?.5:.85, blend=rising?.5:.15;
                if(windActive){
                    keep=std::pow(keep,settleStep);
                    blend=1-keep;
                }
                dynamicWarmStartScale=keep*dynamicWarmStartScale+blend*target;
                if(dynamicWarmStartScale<.02)dynamicWarmStartScale=0.;
                effVelRet=std::min(stepVelocityRetention,.60+(stepVelocityRetention-.60)*dynamicWarmStartScale);
            }
        }
        // Free motion retains the same fraction of speed per second at every quality.
        // Sewing and recovery still limit motion per step.
        if ((animatedBody || !recovering) && dt != 1. / 120)
            effVelRet = std::pow(effVelRet, 120 * dt);
        const double freeRetention=std::pow(stepVelocityRetention,120*dt);
        lastStepMaxDisplacement=0.;
        for (uint32_t v = 0; v < positions.size(); ++v)
            if (topology.meshes[topology.vertexMesh[v]].active) {
                const Vec3 disp = positions.get(v) - previous.get(v);
                lastStepMaxDisplacement = std::max(lastStepMaxDisplacement, length(disp));
                Vec3 speed = disp / dt, kept = speed * effVelRet;
                if (animatedBody && animationDisplacement.size() == positions.size()) {
                    const Vec3 carry = animationDisplacement.get(v) / dt;
                    speed += carry;
                    // For live and cached layers, settle only motion relative to the carry.
                    kept = (animatedCloth || topology.outfit)
                        ? kept + carry * freeRetention
                        : speed * effVelRet;
                }
                // A loose panel has no support to settle against. Keep its
                // world momentum even if a nearby pose carried it first.
                if(!freeMotion.empty()&&freeMotion[v]&&!recovering)
                    kept=speed*freeRetention;
                velocity.set(v, quasiStatic?Vec3{}:kept);
                metrics.maxSpeed = std::max(metrics.maxSpeed, length(speed));
            }
        double regionalAdvance=trajectory.acceptedProgress-startProgress;
        for(unsigned i=0;i<trajectory.progress.size();++i)
            regionalAdvance=std::max(regionalAdvance,trajectory.progress[i]-oldProgress[i]);
        seams.stiffnessScale=1; // Authored material is always restored on return.
        bool hardPin=false;for(uint32_t v=0;v<positions.size();++v)if(topology.meshes[topology.vertexMesh[v]].active&&
            pinStrength[v]>=.999&&pinFrames[v]!=PinFrame::BodyAttached)hardPin=true;
        if (!trajectory.exact() && (seams.stitches.empty()||wasSeamProgress==1) && regionalAdvance < 1e-6&&(hardPin||metrics.maxSpeed*dt<1e-5))
            ++idleSteps;
        else
            idleSteps = 0;
        if (idleSteps >= uint32_t(std::ceil((hardPin?1.:4.) / dt))) {
            uint32_t worst = invalidId;
            double residual = 0;
            for (auto v : trajectory.vertices) {
                double r = length(positions.get(v) - trajectory.target.get(v));
                if (r > residual) {
                    residual = r;
                    worst = v;
                }
            }
            bool locked = false;
            auto contacts = epoch();
            for (const auto& contact : contacts.contacts)
                for (auto v : contact.vertices)
                    if (topology.meshes[topology.vertexMesh[v]].active && pinStrength[v] >= .999) {
                        locked = true;
                        worst = v;
                        break;
                    }
            if (!locked)
                for (const auto& candidate : contacts.candidates) {
                    if (candidate.type != PairType::VertexFace)
                        continue;
                    auto vertex = candidate.a;
                    auto vm = topology.vertexMesh[vertex], fm = topology.faceMesh[candidate.b];
                    double gap =
                        topology.meshes[vm].halfThickness + topology.meshes[fm].halfThickness + .0005;
                    if (topology.meshes[vm].active && pinStrength[vertex] >= .999 &&
                        candidate.distance < gap) {
                        locked = true;
                        worst = vertex;
                        break;
                    }
                }
            fail(FitStatus::Stalled,
                        locked ? "target motion blocked at pin " + std::to_string(worst) +
                                     "; release removable pin or enlarge/translate; reset available"
                               : "target motion stalled; enlarge/translate/rotate; reset available",
                        worst);
            if(!locked&&!trajectory.progress.empty()) {
                auto region=uint32_t(std::min_element(trajectory.progress.begin(),trajectory.progress.end())-trajectory.progress.begin());
                diagnostic.region=trajectory.regionNames[region];
            }
            return false;
        }
        bool pinsResolved=true;
        for(uint32_t v=0;v<positions.size();++v)if(pinFrames[v]==PinFrame::WorldLocked&&pinStrength[v]>=.999&&
           length(positions.get(v)-pinTargets.get(v))>1e-12)pinsResolved=false;
        diagnostic.status = trajectory.exact()&&pinsResolved&&!constructionPending_ ? FitStatus::TargetReached : FitStatus::Running;
        ++completedSteps;cacheCandidates=false;
        bool boundary=wasAnalytic!=trajectory.analytic()||wasCageHandoff!=trajectory.cageHandoff||
            wasExact!=trajectory.exact()||(wasSeamProgress!=1&&seams.progress==1);
        metrics.recoveryAcceptedFraction=recoveryWanted>0?recoveryAccepted/recoveryWanted:1;
        metrics.clothAcceptedFraction=clothWanted>0?clothAccepted/clothWanted:1;
        // Certified exact dynamics shares the body policy: boundary/final
        // gates remain synchronous; ordinary proposals retain OGC truncation.
        if(boundary||(!cheapDynamic&&!dynamicSolid&&trajectory.exact())||
           (!cheapDynamic&&!cheapRecovery&&completedSteps%std::max(1u,safetyStepInterval)==0)){
            if(!safetyCheckpoint(lean&&trajectory.exact()&&!wasExact))return hasValidatedSnapshot&&retryScale>=1./64;
        }
        if(adaptiveRecovery&&!quasiStatic&&!trajectory.exact()) {
            SpeedScope adaptiveProfile(SpeedKernel::AdaptiveIncrement);
            bool littleLimiting=recoveryWanted>0&&recoveryAccepted>=.9*recoveryWanted&&!recoveryLocked;
            if(lean)littleLimiting&=clothWanted<=1e-12||clothAccepted>=(cheapRecovery?recoveryClothRatio:.9)*clothWanted;
            recoveryIncrement=std::clamp(increment*(littleLimiting?1.5:.5),incrementFloor,incrementCap);
        }
        if(quasiStatic)measureSettle(dt,stepLimited);
        lastDatLimited=stepLimited;
        if(lean)dynamicEndpoint=positions;
        else dynamicEndpoint={};
        if(reuseDetection&&epochReady)++dynamicEpochSteps;
        else dynamicEpochValid=false;
        if(constructionPending_&&seams.progress==1&&!animatedBody)return weldConstructedSeams();
        if(!trajectory.exact()&&!recoveryBudgetAvailable(recoveryWork.elapsed()))return false;
        return true;
    } catch (const std::exception& e) {
        dynamicEpochValid=false;
        if(cheapDynamic){positions=dynamicGoodPositions;velocity=dynamicGoodVelocity;
            dynamicEndpoint={};dynamicBounds={};dynamicIntent={};candidateCache.valid=false;
            hasValidatedSnapshot=false;cacheCandidates=false;seams.stiffnessScale=1;}
        else if(cheapRecovery){auto backup=recoveryBackup;restore(backup);}
        else restore(old);
        return fail(FitStatus::NumericFailure, e.what());
    }
}
bool VbdScene::moveTool(uint32_t v, Vec3 target) {
    dynamicEpochValid=false;
    if (diagnostic.status != FitStatus::Ready && diagnostic.status != FitStatus::Running &&
        diagnostic.status != FitStatus::TargetReached)
        return false;
    if (v >= positions.size() || !finite(target) || !topology.meshes[topology.vertexMesh[v]].active)
        return fail(FitStatus::InvalidSurface, "invalid tool target");
    if(pinFrames[v]==PinFrame::WorldLocked&&pinStrength[v]>=.999)
        return fail(FitStatus::InvalidSurface,"tool cannot move a locked pin",v);
    auto old = snapshot();
    try {
        auto b = epoch();
        Soa3 dx;
        dx.resize(positions.size());
        dx.set(v, target - positions.get(v));
        auto r = truncate(topology, positions, dx, b, boundMode,.85,false,parallelFor,&datWorkspace);
        const bool fabricTool=dynamicFabricRecovery&&!quasiStatic&&(fitSewnSeams||seams.stitches.empty());
        r.fractions[v]*=skinOffsetFraction(v,positions.get(v),dx.get(v)*r.fractions[v]);
        if(dynamicStrainLimiting&&!fabricTool&&trajectory.exact()&&seams.progress==1)for(uint32_t j=topology.faces.offsets[v];j<topology.faces.offsets[v+1];++j){auto f=topology.faces.ids[j];auto ids=topology.face(f);
            std::array<Vec3,3> x{positions.get(ids[0]),positions.get(ids[1]),positions.get(ids[2])};auto corner=ids[0]==v?0u:ids[1]==v?1u:2u;
            r.fractions[v]*=stretchPathFraction(material[f],x,corner,dx.get(v)*r.fractions[v],std::max(dynamicStretchLimit,maximumStretch(material[f],x)));}
        Soa3 next = positions;
        next.set(v, positions.get(v) + dx.get(v) * r.fractions[v]);
        if (!publish(next, CheckPhase::Tool))
            return false;
        return true;
    } catch (const std::exception& e) {
        restore(old);
        return fail(FitStatus::NumericFailure, e.what(), v);
    }
}
double VbdScene::energy() const {
    double e = 0;
    for (uint32_t f = 0; f < material.size(); ++f)
        if (topology.meshes[topology.faceMesh[f]].active) {
            auto ids = topology.face(f);
            e += membraneEnergy(material[f],
                                {positions.get(ids[0]), positions.get(ids[1]), positions.get(ids[2])});
        }
    for(uint32_t edge=0;edge<bendWeights.size();++edge)if(bendWeights[edge].stiffness>0) {
        double angle=dihedral({positions.get(topology.edgeA[edge]),positions.get(topology.edgeB[edge]),positions.get(topology.edgeOpp0[edge]),positions.get(topology.edgeOpp1[edge])});
        double d=std::remainder(angle-restAngles[edge],2*3.14159265358979323846);
        e+=bendWeights[edge].energy(d);
    }
    if(!elasticSegments.empty())e+=elasticEnergy(positions);
    if(!trianglePressures.empty()||!triangleLayers.empty())e+=pieceLoadEnergy(positions);
    return e+seams.energy(positions);
}
} // namespace SansarClothFit
