// SPDX-License-Identifier: Apache-2.0
// Own C++ DAT implementation guided by Newton particle_vbd_kernels.py:
// create_{vertex_triangle,edge_edge}_division_plane_closest_pt,
// apply_planar_truncation_parallel_by_collision, apply_truncation_ts;
// rigid_vbd_kernels.py::place_dat_division_plane, planar_truncation_t.
// Pinned 1a7c55167183dca71b3ad3b33c3d5ab8354b54b3, Copyright (c) 2025
// The Newton Developers, Apache-2.0. Unlike reference's invalid-plane bypass, uncertified
// pairs FREEZE and are diagnosed; invalid starts never acquire a guarantee.
#include "PlanarDat.h"
#include "SpeedProfile.h"
#include "SurfaceValidation.h"
namespace SansarClothFit {
void PreparedDat::prepare(const Topology& t,const Soa3& ref,const ContactBatch& batch,double gamma,
                          const std::vector<uint32_t>& movingColliders,const Soa3* intent,const ContactExecutor& executor) {
    SpeedScope profile(SpeedKernel::DatPrepare);
    if(!(gamma>0&&gamma<1)||batch.datPlanes.size()!=batch.candidates.size())
        throw std::runtime_error("invalid prepared DAT epoch");
    ref.validate(t.vertexMesh.size());
    if(batch.datReference.x!=ref.x||batch.datReference.y!=ref.y||batch.datReference.z!=ref.z)
        throw std::runtime_error("prepared DAT reference differs from detection");
    if(intent&&intent->size()!=ref.size())throw std::runtime_error("prepared DAT intent shape mismatch");
    reference=ref;radius=.5*gamma*batch.queryRadius;uncertified=0;
    vertexRadius.clear();floorZ=-std::numeric_limits<double>::infinity();floorGamma=gamma;
    bodySkinCertified=batch.bodySkinCoverage&&movingColliders.empty();
    // A missing body face starts beyond q. The retained ball can spend at most
    // radius, so q-radius must still cover the entire requested particle floor.
    for(const auto& mesh:t.meshes)if(mesh.active&&mesh.bodySkinOffset>0)
        bodySkinCertified&=batch.queryRadius-radius>=mesh.bodySkinOffset+1e-9;
    frozen.assign(ref.size(),0);
    hasCandidate.assign(ref.size(),0);
    offsets.assign(ref.size()+1,0);
    const uint32_t count=executor&&batch.candidates.size()>1024?16:1;
    partitions.resize(count);
    for(auto& part:partitions){part.entries.clear();part.frozen.clear();part.uncertified=0;part.counts.assign(ref.size()+1,0);}
    std::vector<uint8_t> movable(ref.size(),0);
    for(uint32_t v=0;v<ref.size();++v)movable[v]=t.meshes[t.vertexMesh[v]].active!=0;
    for(auto v:movingColliders)movable.at(v)=1;
    auto active=[&](uint32_t v){return movable[v]!=0;};
    auto add=[&](Partition& part,uint32_t v,Vec3 n,double slack,uint32_t pairIndex=invalidId){if(active(v)){
        // The query-band ball is retained by fraction(). A half-space whose
        // slack exceeds its maximum dot product over that ball is redundant.
        // Keep a binary64 margin; this removes no reachable constraint.
        if(pruneBallPlanes&&slack>radius&&slack>radius*length(n)+1e-10)return;
        if(part.entries.size()>=reverseEntryBudget)throw std::runtime_error("prepared DAT plane budget exceeded");
        part.entries.push_back({v,{n,std::max(0.,slack),pairIndex}});++part.counts[v+1];}};
    auto preparePartition=[&](uint32_t partition){auto& part=partitions[partition];
    for(size_t p=batch.candidates.size()*partition/count;p<batch.candidates.size()*(partition+1)/count;++p){
        const auto& pair=batch.candidates[p];const auto& prepared=batch.datPlanes[p];
        std::array<uint32_t,4> ids;unsigned positive=1;
        if(pair.type==PairType::VertexFace){auto f=t.face(pair.b);ids={pair.a,f[0],f[1],f[2]};}
        else {ids={t.edgeA[pair.a],t.edgeB[pair.a],t.edgeA[pair.b],t.edgeB[pair.b]};positive=2;}
        double plus=1e100,minus=-1e100,approachPlus=0,approachMinus=0;bool movingPlus=false,movingMinus=false;
        for(unsigned k=0;k<4;++k)if(k<positive){plus=std::min(plus,prepared.supports[k]);movingPlus|=active(ids[k]);
            if(intent&&active(ids[k]))approachPlus=std::max(approachPlus,-dot(prepared.normal,intent->get(ids[k])));}
            else {minus=std::max(minus,prepared.supports[k]);movingMinus|=active(ids[k]);
                if(intent&&active(ids[k]))approachMinus=std::max(approachMinus,dot(prepared.normal,intent->get(ids[k])));}
        double gap=plus-minus;
        if(!(gap>0)||length(prepared.normal)<.5){++part.uncertified;for(auto v:ids)if(active(v))part.frozen.push_back(v);continue;}
        double reserve=batch.separationReserve==separationEpsilon?std::min(separationEpsilon,gap*.1):batch.separationReserve;
        // Retain the skin offset after reaching it; near-skin admission keeps
        // its existing geometric certificate and advances under contact force.
        reserve=std::max(reserve,std::min(t.skinOffset(t.vertexMesh[ids[0]],t.vertexMesh[ids[positive]]),gap*(bodySkinCertified?1.:.9)));
        double activation=pair.gap;
        if(activation<0){double band=t.meshes[t.vertexMesh[ids[0]]].halfThickness+t.meshes[t.vertexMesh[ids[positive]]].halfThickness+batch.clearance;
            activation=pair.type==PairType::VertexFace?t.vertexFaceContactGap(pair.a,t.face(pair.b),band):t.edgeContactGap(ids[0],ids[1],ids[2],ids[3],band);}
        if(t.vertexMesh[ids[0]]==t.vertexMesh[ids[positive]]&&!t.meshes[t.vertexMesh[ids[0]]].solid&&
           !(activation==0&&batch.keepZeroGapReserve))reserve=std::min(reserve,activation*.1);
        // Static features retain their full side; two movable sides split slack.
        double lambda=movingPlus&&movingMinus?.5:movingPlus?0:1;
        if(movingPlus&&movingMinus&&approachPlus+approachMinus>0){
            double margin=std::min(.5,std::max(.05,reserve/gap));
            lambda=std::clamp(approachMinus/(approachPlus+approachMinus),margin,1-margin);}
        double plane=minus+lambda*gap;
        for(unsigned k=0;k<4;++k){double sign=k<positive?1:-1;
            add(part,ids[k],prepared.normal*sign,gamma*(sign*(prepared.supports[k]-plane)-reserve),checkedIndex(p));}
    }
    };
    if(count>1)executor(0,count,preparePartition);else preparePartition(0);
    auto& tail=partitions.back();
    for(const auto& support:batch.sewingSupports){
        double weight=0;for(unsigned k=0;k<4;++k)if(active(support.vertices[k]))weight+=std::abs(support.weights[k]);
        if(weight==0)continue;
        for(unsigned k=0;k<4;++k)if(support.weights[k]!=0)
            add(tail,support.vertices[k],support.normal*(support.weights[k]>0?1:-1),gamma*(support.gap-separationEpsilon)/weight);
    }
    for(const auto& pair:batch.capsulePairs){
        if(!(pair.supportGap>0)){++tail.uncertified;for(auto v:t.face(pair.face))tail.frozen.push_back(v);}
        else for(auto v:t.face(pair.face))add(tail,v,pair.normal,gamma*(pair.supportGap-pair.reserve));
    }
    size_t entries=0;
    for(const auto& part:partitions){entries+=part.entries.size();uncertified+=part.uncertified;
        for(auto v:part.frozen)frozen[v]=1;}
    auto countVertex=[&](uint32_t v){for(const auto& part:partitions)offsets[v+1]+=part.counts[v+1];};
    if(count>1)executor(0,checkedIndex(ref.size()),countVertex);
    else for(uint32_t v=0;v<ref.size();++v)countVertex(v);
    if(entries>reverseEntryBudget)throw std::runtime_error("prepared DAT plane budget exceeded");
    for(uint32_t v=0;v<ref.size();++v)offsets[v+1]+=offsets[v];
    planes.resize(entries);
    // Prefix each task's disjoint range per vertex in canonical pair order.
    // Joined workers scatter without atomics or a shared insertion cursor.
    auto prefixVertex=[&](uint32_t v){auto cursor=offsets[v];
        for(auto& part:partitions){auto n=part.counts[v+1];part.counts[v+1]=cursor;cursor+=n;}};
    if(count>1)executor(0,checkedIndex(ref.size()),prefixVertex);
    else for(uint32_t v=0;v<ref.size();++v)prefixVertex(v);
    auto scatter=[&](uint32_t partition){auto& part=partitions[partition];
        for(const auto& entry:part.entries)planes[part.counts[entry.vertex+1]++]=entry.plane;};
    if(count>1)executor(0,count,scatter);else scatter(0);
    for(const auto& pair:batch.candidates) {
        if(pair.type==PairType::VertexFace) {
            auto f=t.face(pair.b);
            if(active(pair.a))hasCandidate[pair.a]=1;
            for(auto v:f)if(active(v))hasCandidate[v]=1;
        } else {
            for(auto v:{t.edgeA[pair.a],t.edgeB[pair.a],t.edgeA[pair.b],t.edgeB[pair.b]})
                if(active(v))hasCandidate[v]=1;
        }
    }
    for(const auto& support:batch.sewingSupports)
        for(unsigned k=0;k<4;++k)if(support.weights[k]!=0&&active(support.vertices[k]))hasCandidate[support.vertices[k]]=1;
    for(const auto& pair:batch.capsulePairs)
        for(auto v:t.face(pair.face))if(active(v))hasCandidate[v]=1;
}
bool PreparedDat::contains(uint32_t v,Vec3 current) const {
    if(!finite(current)||v>=reference.size()||v+1>=offsets.size())return false;
    Vec3 consumed=current-reference.get(v);
    if(frozen[v])return dot(consumed,consumed)==0;
    // Epoch reuse across steps always requires staying within the detection
    // query ball (radius) so newly approaching cloth folds cannot be missed.
    // Only arithmetic rounding slack, never a physical clearance allowance.
    // Subtracting world-space endpoints also spends rounding error at their
    // original coordinate scale, not only at the small displacement scale.
    double tolerance=64*std::numeric_limits<double>::epsilon()*(length(current)+length(reference.get(v))+radius);
    if(length(consumed)>radius+tolerance)return false;
    if(std::isfinite(floorZ)) {
        double refHeight=reference.get(v).z-floorZ;
        if(refHeight>0) {
            double floorSlack=floorGamma*refHeight;
            double rounding=tolerance+64*std::numeric_limits<double>::epsilon()*(std::abs(floorSlack)+std::abs(consumed.z));
            if(floorSlack+consumed.z < -rounding)return false;
        }
    }
    for(uint32_t p=offsets[v];p<offsets[v+1];++p){const auto& plane=planes[p];
        double used=dot(plane.normal,consumed);
        double rounding=tolerance*(std::abs(plane.normal.x)+std::abs(plane.normal.y)+std::abs(plane.normal.z))+
            64*std::numeric_limits<double>::epsilon()*(std::abs(plane.slack)+std::abs(used));
        if(plane.slack+used < -rounding)return false;
    }
    return true;
}
double PreparedDat::fraction(uint32_t v,Vec3 current,Vec3 proposal,uint32_t* cause) const {
    if(!finite(current)||!finite(proposal))throw std::runtime_error("nonfinite prepared DAT intent");
    if(cause)*cause=0;
    if(frozen[v]){if(cause)*cause=3;return 0;}
    Vec3 consumed=current-reference.get(v);double result=1;
    for(uint32_t p=offsets[v];p<offsets[v+1];++p){const auto& plane=planes[p];
        double approach=dot(plane.normal,proposal);
        if(approach<0){double remaining=plane.slack+dot(plane.normal,consumed);
            result=std::min(result,std::clamp(remaining/(-approach),0.,1.));}}
    if(std::isfinite(floorZ)) {
        double refHeight=reference.get(v).z-floorZ;
        if(refHeight>0&&proposal.z<0) {
            double remaining=floorGamma*refHeight+consumed.z;
            result=std::min(result,std::clamp(remaining/(-proposal.z),0.,1.));
        }
    }
    if(cause&&result<1)*cause=1;
    const double bound=boundRadius(v);
    if(std::isfinite(bound)) {
        Vec3 endpoint=consumed+proposal;
        if(dot(endpoint,endpoint)>bound*bound){
            double a=dot(proposal,proposal),b=dot(consumed,proposal),c=dot(consumed,consumed)-bound*bound;
            if(a>0){double radial=std::clamp((-b+std::sqrt(std::max(0.,b*b-a*c)))/a,0.,1.);
                if(radial<result){result=radial;if(cause)*cause=2;}}
        }
    }
    // Leave rounding slack at a hit, without moving the epoch anchor.
    return result<1?result*(1-1e-10):1;
}
Vec3 PreparedDat::project(uint32_t v,Vec3 current,Vec3 proposal,uint32_t* cause,const Mat3* newtonMetric) const {
    if(!finite(current)||!finite(proposal))throw std::runtime_error("nonfinite prepared DAT projection");
    double raw=fraction(v,current,proposal,cause);
    if(raw==1)return proposal;
    if(frozen[v])return {};
    Mat3 inverse;const Mat3* inverseMetric=nullptr;
    if(newtonMetric){for(unsigned axis=0;axis<3;++axis){Vec3 e{};e[axis]=1;auto column=solvePositive(*newtonMetric,e,true);
            for(unsigned row=0;row<3;++row)inverse.a[row][axis]=column[row];}inverseMetric=&inverse;}
    Vec3 consumed=current-reference.get(v),d=proposal;
    const double bound=boundRadius(v);
    // Alternating projections shape a useful direction, not a new certificate.
    // Nonparallel planes may reintroduce a violation; fraction() below always
    // checks ALL planes and the original query ball, including residual error.
    for(unsigned sweep=0;sweep<8;++sweep){bool changed=false;
        for(uint32_t p=offsets[v];p<offsets[v+1];++p){const auto& plane=planes[p];
            double remaining=std::max(0.,plane.slack+dot(plane.normal,consumed));
            Vec3 direction=inverseMetric?(*inverseMetric)*plane.normal:plane.normal;
            double violation=-remaining+1e-13-dot(plane.normal,d),n2=dot(plane.normal,direction);
            if(violation>1e-14&&n2>0){d+=direction*(violation/n2);changed=true;}}
        if(std::isfinite(floorZ)) {
            double refHeight=reference.get(v).z-floorZ;
            if(refHeight>0) {
                const Vec3 n{0,0,1};
                double remaining=std::max(0.,floorGamma*refHeight+consumed.z);
                Vec3 direction=inverseMetric?(*inverseMetric)*n:n;
                double violation=-remaining+1e-13-d.z,n2=direction.z;
                if(violation>1e-14&&n2>0){d+=direction*(violation/n2);changed=true;}
            }
        }
        if(std::isfinite(bound)) {
            Vec3 endpoint=consumed+d;double distance=length(endpoint);
            if(distance>bound){d=endpoint*(bound/distance)-consumed;changed=true;}
        }
        if(!changed)break;
    }
    return d*fraction(v,current,d);
}
DatResult truncate(const Topology& t, const Soa3& ref, const Soa3& dx, const ContactBatch& batch,
                   BoundMode mode, double gamma, bool commonFraction,const ContactExecutor& executor,DatWorkspace* workspace) {
    SpeedScope profile(SpeedKernel::Dat);
    if (!(gamma > 0 && gamma < 1))
        throw std::runtime_error("DAT relaxation outside (0,1)");
    ref.validate(t.vertexMesh.size());dx.validate(t.vertexMesh.size());
    DatResult out;
    out.fractions.assign(ref.size(), 1);
    out.regionFractions.assign(batch.capsuleGrowth.size(),1);
    std::vector<double> radius;
    if(mode==BoundMode::Spherical)radius.assign(ref.size(),batch.queryRadius);
    DatWorkspace ownedWorkspace;
    auto& scratch=workspace?*workspace:ownedWorkspace;
    uint32_t partitions=executor&&batch.candidates.size()>1024?16:1;
    scratch.partitions.resize(partitions);
    bool prepared=batch.datPlanes.size()==batch.candidates.size()&&batch.datReference.x==ref.x&&
        batch.datReference.y==ref.y&&batch.datReference.z==ref.z;
    std::vector<uint8_t> moving(ref.size());
    for(uint32_t v=0;v<ref.size();++v){auto d=dx.get(v);moving[v]=d.x!=0||d.y!=0||d.z!=0;}
    // Local virtual sewing incidence still owns a signed support certificate.
    // Ignore separating contributions: independently reduced participant
    // fractions cannot invalidate this bound, just like mesh DAT planes.
    for(const auto& support:batch.sewingSupports){double approach=0;
        for(unsigned k=0;k<4;++k)if(support.weights[k]!=0)
            approach+=commonFraction?-support.weights[k]*dot(support.normal,dx.get(support.vertices[k])):
                std::max(0.,-support.weights[k]*dot(support.normal,dx.get(support.vertices[k])));
        double fraction=approach>0?std::clamp(gamma*(support.gap-separationEpsilon)/approach,0.,1.):1;
        for(unsigned k=0;k<4;++k)if(support.weights[k]!=0){auto v=support.vertices[k];out.fractions[v]=std::min(out.fractions[v],fraction);}}
    auto process=[&](uint32_t partition) {
    SpeedScope pairProfile(SpeedKernel::DatPairs);
    auto& result=scratch.partitions[partition];
    if(result.fractions.size()!=ref.size())result.fractions.assign(ref.size(),1);
    else for(auto v:result.touched)result.fractions[v]=1;
    result.touched.clear();result.uncertified=0;
    auto limit=[&](uint32_t v,double fraction){if(fraction<result.fractions[v]){
        if(result.fractions[v]==1)result.touched.push_back(v);result.fractions[v]=fraction;}};
    if(mode==BoundMode::Spherical)result.radius.assign(ref.size(),batch.queryRadius);
    uint64_t stationary=0;
    size_t first=batch.candidates.size()*partition/partitions,last=batch.candidates.size()*(partition+1)/partitions;
    for (size_t pairIndex=first;pairIndex<last;++pairIndex) {
        const auto& pair=batch.candidates[pairIndex];
        std::array<uint32_t, 4> ids;
        int positive = 1;
        Vec3 cp, cn;
        double activationGap;
        if (pair.type == PairType::VertexFace) {
            auto f = t.face(pair.b);
            double gap=t.meshes[t.vertexMesh[pair.a]].halfThickness+t.meshes[t.faceMesh[pair.b]].halfThickness+batch.clearance;
            activationGap=pair.gap>=0?pair.gap:t.vertexFaceContactGap(pair.a,f,gap);
            if(!prepared){bool sewn=false,incident=false;for(auto v:f){sewn|=t.isStitched(pair.a,v);incident|=v==pair.a;}
                if(incident||(activationGap==0&&t.vertexMesh[pair.a]==t.faceMesh[pair.b]&&!t.meshes[t.vertexMesh[pair.a]].solid&&!sewn))continue;}
            ids = {pair.a, f[0], f[1], f[2]};
            if(!prepared){cp = ref.get(pair.a);
                cn = closestSurfaceTriangle(t,ref,pair.b,cp).point;}
        } else {
            ids = {t.edgeA[pair.a], t.edgeB[pair.a], t.edgeA[pair.b], t.edgeB[pair.b]};
            double gap=t.meshes[t.edgeMesh[pair.a]].halfThickness+t.meshes[t.edgeMesh[pair.b]].halfThickness+batch.clearance;
            activationGap=pair.gap>=0?pair.gap:t.edgeContactGap(ids[0],ids[1],ids[2],ids[3],gap);
            if(!prepared){bool sewn=false,incident=false;for(unsigned a=0;a<2;++a)for(unsigned b=2;b<4;++b){
                sewn|=t.isStitched(ids[a],ids[b]);incident|=ids[a]==ids[b];}
            if(incident||(activationGap==0&&t.edgeMesh[pair.a]==t.edgeMesh[pair.b]&&!t.meshes[t.edgeMesh[pair.a]].solid&&!sewn))continue;
            auto c = closestSurfaceEdges(ref.get(ids[0]), ref.get(ids[1]), ref.get(ids[2]), ref.get(ids[3]),
                t.arbitraryCollider(t.edgeMesh[pair.a])||t.arbitraryCollider(t.edgeMesh[pair.b]));
            cp = c.a;
            cn = c.b;}
            positive = 2;
        }
        if (mode == BoundMode::Spherical) {
            for (auto id : ids)result.radius[id] = std::min(result.radius[id], pair.distance);
            continue;
        }
        Vec3 n = prepared?batch.datPlanes[pairIndex].normal:unit(cp - cn);
        double plus = 1e100, minus = -1e100, approachPlus = 0, approachMinus = 0;
        bool pairMoving=false;for(auto id:ids)pairMoving|=moving[id]!=0;
        if(commonFraction)approachPlus=approachMinus=-1e100;
        for (int k = 0; k < 4; ++k) {
            // Translate supports to the closest feature. Avoid subtracting
            // metre-scale projections to decide a sub-nanometre gap.
            double support = prepared?batch.datPlanes[pairIndex].supports[k]:dot(n, ref.get(ids[k])-cp);
            if (k < positive) {
                plus = std::min(plus, support);
                if(pairMoving)approachPlus = std::max(approachPlus, -dot(n, dx.get(ids[k])));
            } else {
                minus = std::max(minus, support);
                if(pairMoving)approachMinus = std::max(approachMinus, dot(n, dx.get(ids[k])));
            }
        }
        double gap = plus - minus;
        if (gap <= 0 || length(n) < .5) {
            ++result.uncertified;
            for (auto id : ids)
                limit(id,0);
            continue;
        }
        if(!pairMoving){++stationary;continue;}
        // Binary64 oracle can certify much smaller gaps than Warp's FP32
        // profile. Keep a relative reserve instead of freezing separating
        // motion when a valid positive gap falls below the nominal band.
        double reserve = batch.separationReserve==separationEpsilon?std::min(separationEpsilon,gap*.1):batch.separationReserve;
        reserve=std::max(reserve,std::min(t.skinOffset(t.vertexMesh[ids[0]],t.vertexMesh[ids[positive]]),gap*.9));
        if(t.vertexMesh[ids[0]]==t.vertexMesh[ids[positive]]&&!t.meshes[t.vertexMesh[ids[0]]].solid&&
           !(activationGap==0&&batch.keepZeroGapReserve))reserve=std::min(reserve,activationGap*.1);
        if(commonFraction){double approach=approachPlus+approachMinus;
            double fraction=approach>0?std::clamp(gamma*(gap-reserve)/approach,0.,1.):1;
            for(auto id:ids)limit(id,fraction);
            continue;}
        double sum = approachPlus + approachMinus, lambda = sum > 0 ? approachMinus / sum : .5,
               margin = std::min(.5, std::max(.05, reserve / gap));
        lambda = std::clamp(lambda, margin, 1 - margin);
        double plane = minus + lambda * gap;
        for (int k = 0; k < 4; ++k) {
            double support=prepared?batch.datPlanes[pairIndex].supports[k]:dot(n,ref.get(ids[k])-cp);
            double sign = k < positive ? 1 : -1, s0 = sign * (support - plane) - reserve,
                   d = sign * dot(n, dx.get(ids[k]));
            double f = 1;
            if (s0 < 0)
                f = d >= 0 ? 1 : 0;
            else if (s0 + d < 0)
                f = std::clamp(gamma * s0 / (-d), 0., 1.);
            limit(ids[k],f);
        }
    }
    speedCount(SpeedCounter::DatStationaryPairs,stationary);
    };
    if(partitions>1)executor(0,partitions,process);else process(0);
    for(const auto& result:scratch.partitions){out.uncertified+=result.uncertified;
        for(auto v:result.touched)out.fractions[v]=std::min(out.fractions[v],result.fractions[v]);
        if(mode==BoundMode::Spherical)for(uint32_t v=0;v<ref.size();++v)radius[v]=std::min(radius[v],result.radius[v]);}
    speedCount(SpeedCounter::DatPairs,batch.candidates.size());
    for(const auto& pair:batch.capsulePairs) {
        auto ids=t.face(pair.face);double approach=0;
        for(auto v:ids)approach=std::max(approach,-dot(pair.normal,dx.get(v)));
        double growth=batch.capsuleGrowth[pair.region],gap=pair.supportGap-pair.reserve;
        double fraction=1;
        if(!(pair.supportGap>0)){fraction=0;++out.uncertified;}
        else if(gap<=0)fraction=approach+growth>0?0:1;
        else if(approach+growth>gap*.85)fraction=std::clamp(gamma*gap/(approach+growth),0.,1.);
        for(auto v:ids)out.fractions[v]=std::min(out.fractions[v],fraction);
        if(growth>0)out.regionFractions[pair.region]=std::min(out.regionFractions[pair.region],fraction);
    }
    // No undiscovered pair can cross the query band: cap analytic radial motion
    // as well as triangle displacement. Drivers are not collider geometry.
    for(unsigned i=0;i<batch.capsuleGrowth.size();++i)if(batch.capsuleGrowth[i]>.25*gamma*batch.queryRadius)
        out.regionFractions[i]=std::min(out.regionFractions[i],.25*gamma*batch.queryRadius/batch.capsuleGrowth[i]);
    for (uint32_t i = 0; i < ref.size(); ++i) {
        if(!batch.capsuleGrowth.empty()&&!t.meshes[t.vertexMesh[i]].active)continue;
        if (!finite(dx.get(i)))
            throw std::runtime_error("nonfinite DAT intent");
        double l = length(dx.get(i)),
               bound = mode == BoundMode::Spherical ? .45 * radius[i] : .5 * gamma * batch.queryRadius;
        if (l > bound)
            out.fractions[i] = std::min(out.fractions[i], bound / l);
        if (out.fractions[i] < 1 - 1e-12)
            ++out.limited;
    }
    if(commonFraction){double fraction=*std::min_element(out.fractions.begin(),out.fractions.end());
        std::fill(out.fractions.begin(),out.fractions.end(),fraction);}
    // Independent fractions change the chord. Certify that actual chord, then
    // reduce all participants together; a prefix of the same chord stays valid.
    Soa3 endpoint=ref;double elementFraction=1;
    for(unsigned retry=0;retry<48;++retry){
        for(uint32_t v=0;v<ref.size();++v)endpoint.set(v,ref.get(v)+dx.get(v)*(out.fractions[v]*elementFraction));
        if(validElementPath(t,ref,endpoint,!batch.capsuleGrowth.empty(),executor))break;
        elementFraction*=.5;
    }
    for(auto& fraction:out.fractions)fraction*=elementFraction;
    for(auto& fraction:out.regionFractions)fraction*=elementFraction;
    if(speedProfileEnabled()){std::array<uint64_t,6> histogram{};
        for(uint32_t v=0;v<ref.size();++v)if(moving[v]){double motion=length(dx.get(v))*out.fractions[v];
            unsigned bin=motion<=1e-6?0:motion<=1e-5?1:motion<=1e-4?2:motion<=.001?3:motion<=.005?4:5;++histogram[bin];}
        for(unsigned bin=0;bin<6;++bin)speedCount(SpeedCounter(size_t(SpeedCounter::Motion1um)+bin),histogram[bin]);}
    return out;
}
} // namespace SansarClothFit
