// SPDX-License-Identifier: Apache-2.0
// Changed for DesignBlender: see native/README.md.
#include "SeamModel.h"
#include "SpeedProfile.h"
#include "Topology.h"
#include "FabricModel.h"
#include <map>
#include <set>
namespace SansarClothFit {
static Vec3 difference(const Stitch& s,const Soa3& x) {
    Vec3 d{};for(unsigned i=0;i<4;++i)if(s.weights[i]!=0)d+=x.get(s.vertices[i])*s.weights[i];return d;
}
double stitchEnergy(const Stitch& s,const Soa3& x,double gap,double k) {
    double e=length(difference(s,x))-gap;return .5*k*e*e;
}
void stitchBlock(const Stitch& s,uint32_t v,const Soa3& x,double gap,double k,Vec3& f,Mat3& h) {
    double w=0;for(unsigned i=0;i<4;++i)if(s.vertices[i]==v)w+=s.weights[i];
    Vec3 d=difference(s,x);double r=length(d);
    if(gap==0){f+=d*(-k*w);for(unsigned a=0;a<3;++a)h.a[a][a]+=k*w*w;return;}
    // Exact radial energy derivatives away from coincident nonzero-gap points.
    // A coincident nonzero-gap stitch is refused in cooking, rather than
    // inventing a direction. Zero-gap uses its regular quadratic limit above.
    if(r<1e-15)return;
    double tangent=k*(1-gap/r);f+=d*(-w*tangent);
    for(unsigned a=0;a<3;++a)h.a[a][a]+=w*w*tangent;
    h.addOuter(d,d,w*w*k*gap/(r*r*r));
}
// Where a line's ends are welded, the shared point keeps the rest position of
// only one of them. Between the rest positions of its last two points lies the
// whole panel, so measure each segment inside a triangle that has it as an edge.
static double segmentLength(const SeamChain& chain,const Topology& t,const Soa3& rest,
                            const std::vector<std::array<Vec3,3>>& panels,uint32_t a,uint32_t b) {
    if(chain.closedByWeld&&!panels.empty())
        for(uint32_t i=t.faces.offsets[a];i<t.faces.offsets[a+1];++i){auto f=t.faces.ids[i];auto tri=t.face(f);
            for(unsigned k=0;k<3;++k)if(std::minmax(tri[k],tri[(k+1)%3])==std::minmax(a,b))
                return length(panels[f][k]-panels[f][(k+1)%3]);}
    return length(rest.get(b)-rest.get(a));
}
template<class Length>
static std::vector<double> parameters(const std::vector<uint32_t>& ids,const Length& segment) {
    std::vector<double> t(ids.size(),0);
    for(size_t i=1;i<ids.size();++i){double d=segment(ids[i-1],ids[i]);
        if(!std::isfinite(d)||d<=1e-12)throw std::runtime_error("zero/invalid seam arclength");t[i]=t[i-1]+d;}
    if(ids.size()>1)for(auto& p:t)p/=t.back();return t;
}
static void sample(const std::vector<uint32_t>& ids,const std::vector<double>& t,double u,
                   std::array<uint32_t,4>& v,std::array<double,4>& w,unsigned offset,double sign) {
    if(ids.size()==1){v[offset]=ids[0];w[offset]=sign;return;}
    size_t i=std::min<size_t>(std::upper_bound(t.begin(),t.end(),u)-t.begin(),t.size()-1)-1;
    double b=(u-t[i])/(t[i+1]-t[i]);v[offset]=ids[i];v[offset+1]=ids[i+1];
    w[offset]=sign*(1-b);w[offset+1]=sign*b;
}
// The two sides lie in unrelated rest charts, so lengths and areas are measured
// on each side and then combined. Averaging rest positions across the seam
// would depend on how the panels happen to be laid out.
void SeamHinge::reweight(const Soa3& rest,double angle,const std::vector<std::array<Vec3,3>>& panels) {
    double rigidity=material.rigidity;
    if(material.buckling>0&&!panels.empty()) {
        // Match the welded hinge even when the two panels shrank differently.
        double area=0,lengthSquared=0;
        for(unsigned side=0;side<2;++side) {
            auto [f,j]=sides[side];
            const auto& r=panels[f];
            const auto edge=(r[j]-r[(j+1)%3])*fractions[side];
            lengthSquared+=.5*dot(edge,edge);
            area+=.5*length(cross(r[1]-r[0],r[2]-r[0]))*fractions[side];
        }
        if(!(area>0&&lengthSquared>0))throw std::runtime_error("invalid seam panel support");
        double edge=std::sqrt(lengthSquared);
        bend=BendWeight::fromRest(rigidity*lengthSquared/area,area/edge,material.buckling,
                                  angle!=0?creaseStiffness*edge:0);
        return;
    }
    // Keep the original arithmetic for round bends and unresized cloth.
    double lengths=1,area2=0;
    for(unsigned side=0;side<2;++side){std::array<Vec3,2> end{};
        for(unsigned c=0;c<2;++c)for(unsigned k=4*c+2*side;k<4*c+2*side+2;++k)
            end[c]+=rest.get(vertices[k])*(2*weights[c][k]); // each side holds half of the weight
        Vec3 edge=end[1]-end[0];
        lengths*=length(edge);
        area2+=length(cross(edge,rest.get(vertices[8+side])-end[0]));}
    if(!std::isfinite(area2)||area2<1e-16||!std::isfinite(rigidity)||rigidity<0)
        throw std::runtime_error("invalid seam bending weight");
    double edge=std::sqrt(lengths);
    bend=BendWeight::fromRest(rigidity*2*lengths/area2,.5*area2/edge,material.buckling,
                              angle!=0?creaseStiffness*edge:0);
}
void SeamModel::cook(Topology& topology,const Soa3& rest,const Soa3& arrangement,bool preclosedFit,
                     const std::vector<std::array<Vec3,3>>& panels) {
    auto n=topology.vertexMesh.size();rest.validate(n);arrangement.validate(n);
    stitches.clear();bends.clear();folds.clear();lifted={};
    guidedChains.clear();guidedJunctions.clear();watchFolds=false;progress=0;
    size_t knotsBudget=0;for(const auto& c:chains)knotsBudget+=c.a.size()+c.b.size()+2;
    // Worst case includes a ten-participant virtual hinge clique per knot.
    if(knotsBudget>reverseEntryBudget/110)throw std::runtime_error("seam scratch budget exceeded");
    std::vector<std::pair<uint32_t,uint32_t>> participationEntries,bendEntries,links;
    std::map<std::pair<uint32_t,uint32_t>,uint32_t> boundary,edges;
    std::map<std::pair<uint32_t,uint32_t>,HingeSide> faces;
    std::map<uint32_t,uint32_t> surfaceEdges;
    for(uint32_t e=0;e<topology.edgeA.size();++e){auto key=std::minmax(topology.edgeA[e],topology.edgeB[e]);
        edges.emplace(key,e);if(topology.edgeOpp1[e]==invalidId)boundary.emplace(key,e);}
    for(uint32_t f=0;f<topology.faceA.size();++f){auto tri=topology.face(f);
        for(unsigned k=0;k<3;++k){faces.emplace(std::minmax(tri[k],tri[(k+1)%3]),HingeSide{f,k});}}
    for(uint32_t c=0;c<chains.size();++c){auto& chain=chains[c];
        if(chain.a.empty()||chain.b.empty()||!std::isfinite(chain.gap)||chain.gap<0||chain.gap>1||
           !std::isfinite(chain.stiffness)||chain.stiffness<=0||chain.stiffness>1e10||
           !std::isfinite(chain.compliance)||chain.compliance<0||!std::isfinite(chain.bending)||chain.bending<0||
           !std::isfinite(chain.restAngle)||std::abs(chain.restAngle)>3.14159265358979323846)
            throw std::runtime_error("invalid seam chain/material");
        bool interior[2]={};unsigned sideIndex=0;
        for(const auto* side:{&chain.a,&chain.b}){
            std::set<uint32_t> seen;
            for(auto v:*side)if(v>=n||!topology.meshes[topology.vertexMesh[v]].active||!seen.insert(v).second)
                throw std::runtime_error("A sewing line needs distinct points on active cloth.");
            for(size_t i=1;i<side->size()+(chain.closed?1:0);++i){auto key=std::minmax((*side)[i-1],(*side)[i%side->size()]);
                if(!edges.count(key))throw std::runtime_error("A sewing line does not follow the cloth mesh.");
                interior[sideIndex]|=!boundary.count(key);}
            if(chain.closed&&side->size()<3)throw std::runtime_error("A closed sewing line needs at least three points.");
            ++sideIndex;
        }
        chain.permanent|=interior[0]||interior[1];
        if(chain.permanent){if(chain.surfaceSide>1)chain.surfaceSide=interior[1]?1:0;
            chain.gap=std::max(chain.gap,2*topology.meshes[topology.vertexMesh[chain.a[0]]].halfThickness+.0015);}
        std::set<uint32_t> a(chain.a.begin(),chain.a.end());for(auto v:chain.b)if(a.count(v)){
            bool joinedEnd=chain.permanent&&!chain.closed&&
                ((v==chain.a.front()&&v==chain.b.front())||(v==chain.a.back()&&v==chain.b.back()));
            if(!joinedEnd)throw std::runtime_error("seam sides share physical particles");}
        auto sideA=chain.a,sideB=chain.b;
        if(chain.closed){sideA.push_back(sideA.front());sideB.push_back(sideB.front());}
        auto segment=[&](uint32_t p,uint32_t q){return segmentLength(chain,topology,rest,panels,p,q);};
        auto ta=parameters(sideA,segment),tb=parameters(sideB,segment);
        if(chain.pairedSamples){if(chain.a.size()!=chain.b.size())throw std::runtime_error("paired seam sample count mismatch");tb=ta;}
        std::vector<double> knots=ta;knots.insert(knots.end(),tb.begin(),tb.end());
        std::sort(knots.begin(),knots.end());knots.erase(std::unique(knots.begin(),knots.end(),
            [](double a,double b){return std::abs(a-b)<1e-10;}),knots.end());
        double boundaryLength=0;for(size_t i=1;i<chain.a.size();++i)boundaryLength+=segment(chain.a[i-1],chain.a[i]);
        // Fit constrains each gathered vertex to its sparse-side barycentric
        // target. Extra sparse knots would overconstrain a gathered edge that
        // straddles an authored corner, despite its endpoints starting closed.
        const auto& stitchKnots=preclosedFit?(chain.a.size()>=chain.b.size()?ta:tb):knots;
        if(chain.permanent){const auto& ids=chain.surfaceSide==0?sideA:sideB;
            for(size_t k=1;k<ids.size();++k){auto e=edges.at(std::minmax(ids[k-1],ids[k]));
                surfaceEdges.emplace(ids[k-1],e);surfaceEdges.emplace(ids[k],e);}}
        // A cuff that is already sewn starts with its ends in one place. Both
        // end stitches then use the first edge's frame, as the closed line does.
        // Two frames would pull that place toward two different normals.
        auto together=[&](const auto& ids){return length(arrangement.get(ids.front())-arrangement.get(ids.back()))<=2e-7;};
        const bool oneEnd=chain.endsSewn&&!chain.closed&&together(chain.a)&&together(chain.b);
        auto surface=[&](double u){if(oneEnd&&std::abs(1-u)<1e-10)u=0;
            const auto& ids=chain.surfaceSide==0?sideA:sideB;const auto& t=chain.surfaceSide==0?ta:tb;
            if(ids.size()<2)throw std::runtime_error("An interior sewing line needs at least two points.");
            size_t k=std::min<size_t>(std::upper_bound(t.begin(),t.end(),u)-t.begin(),t.size()-1)-1;
            auto e=edges.at(std::minmax(ids[k],ids[k+1]));
            // Meeting seams use one supporting frame at their shared corner.
            if(std::abs(t[k]-u)<1e-10)e=surfaceEdges.at(ids[k]);
            if(std::abs(t[k+1]-u)<1e-10)e=surfaceEdges.at(ids[k+1]);
            Stitch frame;frame.surface={topology.edgeA[e],topology.edgeB[e],topology.edgeOpp0[e],topology.edgeOpp1[e]};
            auto tri=topology.face(faces.at(std::minmax(frame.surface[0],frame.surface[1])).face);
            for(unsigned j=0;j<3;++j)if(tri[j]==frame.surface[0])frame.surfaceSign=tri[(j+1)%3]==frame.surface[1]?1:-1;
            return frame;};
        if(chain.permanent&&chain.side==0){double side=0;
            for(double u:stitchKnots){Stitch point;sample(sideA,ta,u,point.vertices,point.weights,0,1);sample(sideB,tb,u,point.vertices,point.weights,2,-1);
                auto n=surfaceStitchNormal(surface(u),arrangement);
                side+=dot(difference(point,arrangement),n);}
            chain.side=std::abs(side)>1e-8?(side>0?1:-1):(chain.surfaceSide==1?1:-1);}
        for(size_t ki=0;ki<stitchKnots.size()-(chain.closed?1:0);++ki){auto u=stitchKnots[ki];
            // Ordinary sewing already holds these corners together.
            if(chain.permanent&&!chain.closed&&((u==0&&sideA.front()==sideB.front())||(u==1&&sideA.back()==sideB.back())))continue;
            Stitch s;s.chain=c;s.gap=chain.gap;
            double dual=.5*((ki?u-stitchKnots[ki-1]:0)+(ki+1<stitchKnots.size()?stitchKnots[ki+1]-u:0));
            double k=chain.stiffness*(chain.distributed?std::max(dual*boundaryLength,1e-6):1);
            s.stiffness=1/(1/k+chain.compliance);
            sample(sideA,ta,u,s.vertices,s.weights,0,1);sample(sideB,tb,u,s.vertices,s.weights,2,-1);
            s.initialGap=length(difference(s,arrangement));
            s.initialDifference=difference(s,arrangement);
            if(chain.permanent){auto frame=surface(u);s.surface=frame.surface;s.surfaceSign=frame.surfaceSign;s.side=chain.side;}
            if(!chain.permanent&&chain.gap>0&&s.initialGap<1e-12)throw std::runtime_error("coincident nonzero-gap seam");
            auto id=checkedIndex(stitches.size());stitches.push_back(s);
            for(unsigned i=0;i<4;++i)if(s.weights[i]!=0){participationEntries.emplace_back(s.vertices[i],id);
                for(unsigned j=0;j<4;++j)if(i!=j&&s.weights[j]!=0)links.emplace_back(s.vertices[i],s.vertices[j]);
                for(unsigned j=0;j<4;++j)if(!chain.permanent&&s.weights[i]*s.weights[j]<0)
                    topology.stitched.emplace_back(s.vertices[i],s.vertices[j]);}
            if(chain.permanent){std::set<uint32_t> ids;for(auto v:s.surface)if(v!=invalidId)ids.insert(v);
                for(unsigned k=0;k<4;++k)if(s.weights[k]!=0)ids.insert(s.vertices[k]);
                for(auto v:ids){bool participates=false;for(unsigned k=0;k<4;++k)participates|=s.vertices[k]==v&&s.weights[k]!=0;
                    if(!participates)participationEntries.emplace_back(v,id);
                    for(auto w:ids)if(v!=w)links.emplace_back(v,w);}}
        }
        if(chain.permanent)continue;
        // Integrate each interval of the union of arclength knots. Each side
        // stays within one real boundary edge; virtual endpoints use matching
        // barycentrics on both sides, including gathers and unequal sampling.
        for(size_t i=1;i<knots.size();++i){SeamHinge h;h.chain=c;h.designedGap=chain.gap;
            for(unsigned end=0;end<2;++end){Stitch point;
                sample(sideA,ta,knots[i-1+end],point.vertices,point.weights,0,1);
                sample(sideB,tb,knots[i-1+end],point.vertices,point.weights,2,-1);
                for(unsigned k=0;k<4;++k){h.vertices[4*end+k]=point.weights[k]!=0?point.vertices[k]:point.vertices[k-k%2];
                    h.weights[end][4*end+k]=.5*std::abs(point.weights[k]);}}
            double mid=(knots[i-1]+knots[i])*.5;
            auto boundaryEdge=[&](unsigned side,const auto& ids,const auto& t){
                size_t k=std::min<size_t>(std::upper_bound(t.begin(),t.end(),mid)-t.begin(),t.size()-1)-1;
                auto key=std::minmax(ids[k],ids[k+1]);
                h.sides[side]=faces.at(key);
                h.fractions[side]=(knots[i]-knots[i-1])/(t[k+1]-t[k]);
                h.vertices[8+side]=topology.edgeOpp0[boundary.at(key)];};
            if(chain.a.size()<2||chain.b.size()<2)continue;
            boundaryEdge(0,sideA,ta);boundaryEdge(1,sideB,tb);
            h.material.rigidity=chain.bending;
            h.weights[2][8]=1;h.weights[3][9]=1;
            auto id=checkedIndex(bends.size());bends.push_back(h);
            std::set<uint32_t> ids(h.vertices.begin(),h.vertices.end());
            for(auto v:ids){bendEntries.emplace_back(v,id);for(auto w:ids)if(v!=w)links.emplace_back(v,w);}
        }
    }
    std::sort(topology.stitched.begin(),topology.stitched.end());
    topology.stitched.erase(std::unique(topology.stitched.begin(),topology.stitched.end()),topology.stitched.end());
    participation=makeCsr(checkedIndex(n),std::move(participationEntries));
    findStraightStitches(arrangement);
    bendParticipation=makeCsr(checkedIndex(n),std::move(bendEntries));
    topology.seamNeighbors=makeCsr(checkedIndex(n),std::move(links));topology.cook();
    topology.cookRestContacts();
    reweightStitches(topology,rest,panels);
    for(auto& h:bends)h.reweight(rest,chains[h.chain].restAngle);
}
void SeamModel::reweightStitches(const Topology& t,const Soa3& rest,const std::vector<std::array<Vec3,3>>& panels) {
    std::vector<double> boundarySupport(rest.size(),0);
    for(uint32_t e=0;e<t.edgeA.size();++e)if(t.edgeOpp1[e]==invalidId){double dual=.25*length(rest.get(t.edgeA[e])-rest.get(t.edgeB[e]));
        boundarySupport[t.edgeA[e]]+=dual;boundarySupport[t.edgeB[e]]+=dual;}
    auto point=[&](const Stitch& s,unsigned side){Vec3 p{};for(unsigned k=side*2;k<side*2+2;++k)
        if(s.weights[k]!=0)p+=rest.get(s.vertices[k])*std::abs(s.weights[k]);return p;};
    std::vector<std::vector<uint32_t>> chainStitches(chains.size());
    for(uint32_t i=0;i<stitches.size();++i)chainStitches.at(stitches[i].chain).push_back(i);
    for(uint32_t c=0;c<chains.size();++c){const auto& chain=chains[c];const auto& ids=chainStitches[c];
        for(size_t j=0;j<ids.size();++j){auto& s=stitches[ids[j]];double dual=0;
            if(chain.closedByWeld){ // Paired samples: one stitch at each point of the line.
                const size_t count=ids.size(),before=(j+count-1)%count,after=(j+1)%count;
                for(auto* side:{&chain.a,&chain.b})for(auto k:{before,after})
                    dual+=.25*segmentLength(chain,t,rest,panels,(*side)[j],(*side)[k]);
            } else if(ids.size()>1)for(int neighbor:{-1,1}){int k=int(j)+neighbor;
                if(chain.closed)k=(k+int(ids.size()))%int(ids.size());
                if(k>=0&&k<int(ids.size()))for(unsigned side=0;side<2;++side)
                    dual+=.25*length(point(s,side)-point(stitches[ids[k]],side));}
            else { // Point/branch stitches integrate their actual boundary support.
                for(unsigned side=0;side<2;++side){auto v=s.vertices[side*2];
                    dual+=boundarySupport[v];}}
            if(chain.distributed&&!(dual>0))throw std::runtime_error("point seam has no physical boundary support");
            double k=chain.stiffness*(chain.distributed?dual:1);s.stiffness=1/(1/k+chain.compliance);
        }
    }
}
static std::array<Vec3,4> hingePoints(const SeamHinge& h,const Soa3& x){
    std::array<Vec3,4> result{};
    for(unsigned c=0;c<4;++c)for(unsigned k=0;k<10;++k)if(h.weights[c][k]!=0)result[c]+=x.get(h.vertices[k])*h.weights[c][k];return result;
}
bool seamHingeGeometry(const SeamHinge& b,const Soa3& x,std::array<Vec3,4>& points){
    if(b.bend.stiffness==0)return false;points=hingePoints(b,x);
    if(length(cross(points[1]-points[0],points[2]-points[0]))<1e-14||
       length(cross(points[3]-points[0],points[1]-points[0]))<1e-14)
        return false; // Sides that cross have no fold angle where they meet. Stitches still pull.
    return true; // Loading is explicit progress, never a geometry-dependent switch.
}
void SeamModel::block(uint32_t v,const Soa3& x,Vec3& f,Mat3& h) const {
    SpeedScope profile(SpeedKernel::Seam);
    for(uint32_t j=participation.offsets[v];j<participation.offsets[v+1];++j){const auto& s=stitches[participation.ids[j]];
        if(s.side!=0){double k=s.stiffness*(.01+.99*progress)*stiffnessScale;
            for(const auto& row:surfaceStitchRows(s,x,progress)){Vec3 g{};for(unsigned i=0;i<8;++i)if(row.vertices[i]==v)g+=row.gradient[i];
                f+=g*(-k*row.residual);h.addOuter(g,g,k);}continue;}
        double k=s.stiffness*(.01+.99*progress)*stiffnessScale;
        double gap=s.targetGap(progress);
        stitchBlock(s,v,x,gap,k*progress,f,h);
        double w=0;for(unsigned i=0;i<4;++i)if(s.vertices[i]==v)w+=s.weights[i];
        Vec3 d=difference(s,x)-unit(s.initialDifference)*gap;
        f+=d*(-k*(1-progress)*w);for(unsigned a=0;a<3;++a)h.a[a][a]+=k*(1-progress)*w*w;}
    for(uint32_t j=bendParticipation.offsets[v];j<bendParticipation.offsets[v+1];++j){const auto& b=bends[bendParticipation.ids[j]];
        auto ids=b.vertices;std::array<Vec3,4> points;
        if(!seamHingeGeometry(b,x,points))continue;
        std::array<Vec3,4> grad;double angle=std::remainder(dihedral(points,&grad)-chains[b.chain].restAngle,2*3.14159265358979323846);Vec3 g{};
        for(unsigned k=0;k<10;++k)if(ids[k]==v)for(unsigned c=0;c<4;++c)g+=grad[c]*b.weights[c][k];
        double stiffness=b.bend.effective(angle)*progress*stiffnessScale;f+=g*(-stiffness*angle);h.addOuter(g,g,stiffness);
    }
}
double SeamModel::energy(const Soa3& x) const {
    double e=0;for(const auto& s:stitches){double k=s.stiffness*(.01+.99*progress)*stiffnessScale;
        if(s.side!=0){for(const auto& row:surfaceStitchRows(s,x,progress))e+=.5*k*row.residual*row.residual;continue;}
        double gap=s.targetGap(progress);
        Vec3 d=difference(s,x)-unit(s.initialDifference)*gap;
        e+=stitchEnergy(s,x,gap,k*progress)+.5*k*(1-progress)*dot(d,d);}
    for(const auto& b:bends){
        std::array<Vec3,4> points;
        if(seamHingeGeometry(b,x,points))
            e+=bendingEnergy(points,chains[b.chain].restAngle,b.bend.scaled(progress).scaled(stiffnessScale));
    }
    return e;
}
double SeamModel::surfaceEnergy(uint32_t v,const Soa3& x,Vec3 target) const {
    double e=0;
    for(uint32_t j=participation.offsets[v];j<participation.offsets[v+1];++j){const auto& s=stitches[participation.ids[j]];
        if(s.side!=0)for(const auto& row:surfaceStitchRows(s,x,progress,v,target))
            e+=.5*s.stiffness*(.01+.99*progress)*stiffnessScale*row.residual*row.residual;}
    return e;
}
std::vector<SeamGap> SeamModel::gaps(const Soa3& x) const {
    std::vector<SeamGap> result;
    for(uint32_t c=0;c<chains.size();++c){std::vector<double> actual,error;
        for(const auto& s:stitches)if(s.chain==c){double d=length(difference(s,x));actual.push_back(d);
            double e=std::abs(d-s.gap);if(s.side!=0){e=0;for(const auto& row:surfaceStitchRows(s,x,1))e+=row.residual*row.residual;e=std::sqrt(e);}
            error.push_back(e);}
        std::sort(actual.begin(),actual.end());std::sort(error.begin(),error.end());
        if(!actual.empty()){size_t p=size_t(std::ceil(.95*actual.size()))-1;
            result.push_back({chains[c].name,chains[c].gap,actual[p],actual.back(),error[p],error.back(),checkedIndex(actual.size())});}}
    return result;
}
Soa3 SeamModel::normals(const Topology& t,const Soa3& x) const {
    Soa3 raw;raw.resize(x.size());
    for(uint32_t f=0;f<t.faceA.size();++f){auto v=t.face(f);Vec3 n=cross(x.get(v[1])-x.get(v[0]),x.get(v[2])-x.get(v[0]));
        for(auto i:v)raw.set(i,raw.get(i)+n);}
    Soa3 result=raw;
    std::vector<std::pair<std::pair<uint32_t,uint32_t>,double>> contributions;
    for(const auto& s:stitches)if(s.side==0&&length(difference(s,x))<=s.gap+.002){
        for(unsigned k=0;k<4;++k)if(s.weights[k]!=0)for(unsigned j=0;j<4;++j)if(s.weights[j]!=0)
            contributions.push_back({{s.vertices[k],s.vertices[j]},std::abs(s.weights[k]*s.weights[j])});}
    std::sort(contributions.begin(),contributions.end());
    for(const auto& c:contributions){auto v=c.first.first;result.set(v,result.get(v)+raw.get(c.first.second)*c.second);}
    for(uint32_t v=0;v<x.size();++v)result.set(v,unit(result.get(v)));return result;
}
} // namespace SansarClothFit
