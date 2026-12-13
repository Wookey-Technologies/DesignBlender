// SPDX-License-Identifier: Apache-2.0
// DesignBlender construction guides. These only affect the guess and the
// forces during sewing. Ordinary path, strain and contact limits still apply.
#include "SeamModel.h"
#include "Bvh.h"
#include "Geometry.h"
#include <map>
#include <set>
namespace SansarClothFit {
// A free return fold can cover a second seam before its panels meet.
// Only guide it if a stitch actually goes through the flap.
static bool stitchThrough(const Topology& t, const Soa3& x, const Bvh& faces, const Stitch& s,
                          const std::vector<uint8_t>& flap) {
    Vec3 a{},b{};
    for(unsigned i=0;i<4;++i)if(s.weights[i]){
        if(flap[s.vertices[i]])return false;
        (i<2?a:b)+=x.get(s.vertices[i])*std::abs(s.weights[i]);
    }
    Aabb box;box.add(a);box.add(b);
    bool hit=false;
    faces.query(box,[&](uint32_t f){
        auto ids=t.face(f);
        if(hit||!flap[ids[0]])return;
        Vec3 p=x.get(ids[0]),q=x.get(ids[1]),r=x.get(ids[2]);
        auto n=unit(cross(q-p,r-p));
        double from=dot(n,a-p),to=dot(n,b-p);
        if(from*to>=0)return;
        Vec3 point=a+(b-a)*(from/(from-to));
        hit=length(closestTriangle(point,p,q,r).point-point)<1e-9;
    },true);
    return hit;
}
// The flap needs a common axis to draw back toward, even if its seam
// is split. A single row of triangles can only swing about the hinge.
static bool canRetract(const Topology& t,const Soa3& x,const std::vector<uint32_t>& panel,
                       const std::vector<uint8_t>& hinge,Vec3 origin,Vec3 axis) {
    double first=0,last=0;
    for(auto v:panel)if(hinge[v]){
        auto d=x.get(v)-origin;
        double along=dot(axis,d);
        if(std::abs(along)<(1-1e-6)*length(d))return false;
        first=std::min(first,along);
        last=std::max(last,along);
    }
    // Only measure depth across the sewn span. An unsewn tab can
    // have corners with no hinge neighbor even on a single row.
    // A corner level with the end of the hinge still counts if its
    // thickness overlaps the span, even when placement moves it just past.
    double margin=std::max(1e-6*(last-first),t.meshes[t.vertexMesh[panel.front()]].halfThickness);
    for(auto v:panel)if(!hinge[v]){
        double along=dot(axis,x.get(v)-origin);
        if(along<first-margin||along>last+margin)continue;
        auto start=t.neighbors.ids.begin()+t.neighbors.offsets[v];
        auto end=t.neighbors.ids.begin()+t.neighbors.offsets[v+1];
        if(std::none_of(start,end,[&](auto u){return hinge[u];}))return true;
    }
    return false;
}
bool SeamModel::guideFolds(const Topology& t,const Soa3& x,const Bvh& faces) {
    auto folded=[](const SeamChain& c){return !c.permanent&&std::abs(c.restAngle)>.5*std::acos(-1.);};
    watchFolds=false;
    if(std::none_of(chains.begin(),chains.end(),folded))return false;
    // Flood the panel without following stitches to other panels.
    auto grow=[&](std::vector<uint32_t>& panel,std::vector<uint8_t>& member,bool sewn=false){
        for(auto v:panel)member[v]=1;
        for(size_t i=0;i<panel.size();++i){
            auto v=panel[i];
            auto visit=[&](const Csr& edges){
                for(auto k=edges.offsets[v];k<edges.offsets[v+1];++k){
                    auto u=edges.ids[k];
                    if(!member[u]){member[u]=1;panel.push_back(u);}
                }
            };
            visit(t.neighbors);
            if(sewn)visit(t.seamNeighbors);
        }
    };
    std::vector<uint8_t> fixed(x.size()),hinge(x.size()),seen(x.size()),member(x.size()),support(x.size());
    for(const auto& c:chains)for(auto* edge:{&c.a,&c.b})for(auto v:*edge)
        (folded(c)?hinge:fixed)[v]=1;
    std::vector<uint32_t> anchors;
    for(uint32_t seed=0;seed<x.size();++seed)if(hinge[seed]&&!seen[seed]){
        std::vector<uint32_t> panel{seed};
        grow(panel,seen);
        if(std::any_of(panel.begin(),panel.end(),[&](auto v){return fixed[v]||(!folds.empty()&&folds[v].anchor!=invalidId);}))continue;
        for(auto v:panel)member[v]=1;
        std::set<uint32_t> blocked;
        for(const auto& s:stitches)
            if(!s.side&&!folded(chains[s.chain])&&!blocked.count(s.chain)&&stitchThrough(t,x,faces,s,member))
                blocked.insert(s.chain);
        bool retract=false;
        auto before=anchors.size();
        if(!blocked.empty())for(const auto& h:bends){
            if(!folded(chains[h.chain]))continue;
            bool first=member[h.vertices[8]];
            if(first==bool(member[h.vertices[9]]))continue;
            auto endpoint=[&](unsigned end){
                unsigned i=4*end+(first?0:2);
                return h.vertices[h.weights[end][i]>h.weights[end][i+1]?i:i+1];
            };
            auto a=endpoint(0),b=endpoint(1);
            if(a==b)continue;
            // Open away from the support face, regardless of seam winding.
            auto axis=unit(x.get(b)-x.get(a));
            auto other=x.get(h.vertices[first?9:8])-x.get(a);
            auto near=x.get(h.vertices[first?8:9])-x.get(a);
            // An extended flap needs no opening. Leave its direction
            // to the signed crease, including when both spans reverse.
            if(dot(cross(axis,other),cross(axis,near))<=0)continue;
            if(anchors.size()==before)retract=canRetract(t,x,panel,hinge,x.get(a),axis);
            if(folds.empty())folds.resize(x.size());
            anchors.push_back(h.vertices[first?9:8]);
            double side=dot(cross(axis,other),near);
            if(std::abs(side)<=1e-10*length(other)*length(near))
                side=(first?-1:1)*chains[h.chain].restAngle;
            if(side<0)axis=-axis;
            for(auto v:panel)if(!hinge[v]){
                auto& g=folds[v];
                auto anchor=length(x.get(a)-x.get(v))<length(x.get(b)-x.get(v))?a:b;
                auto r=x.get(v)-x.get(anchor);
                if(g.anchor!=invalidId&&length(r)>=length(x.get(v)-x.get(g.anchor)))continue;
                auto along=axis*dot(axis,r);
                g={anchor,along,r-along,cross(axis,r),{},0,retract};
            }
        }
        // A short seam one row from the hinge can twist the stand into
        // the returning flap. Carry the cloth on both sides of that seam.
        if(retract)for(auto i=before;i<anchors.size();++i){
            auto alone=[&](auto v){return participation.offsets[v+1]-participation.offsets[v]==1;};
            auto v=anchors[i];
            if(!alone(v))continue;
            const auto& stitch=stitches[participation.ids[participation.offsets[v]]];
            if(!blocked.erase(stitch.chain))continue;
            const auto& c=chains[stitch.chain];
            if(c.restAngle||c.gap||c.permanent||c.closed||c.a.size()!=2||c.b.size()!=2)continue;
            if(!alone(c.a[0])||!alone(c.a[1])||!alone(c.b[0])||!alone(c.b[1]))continue;
            // Use a fraction of the stitch stiffness so longer spans get
            // the same help. Each spring pulls equally on its two ends.
            auto carry=[&](auto a,auto b){
                auto& g=folds[b];
                auto offset=x.get(b)-x.get(a);
                if(g.anchor==invalidId||length(offset)<length(g.along))
                    g={a,offset,{},{},{},0,false,.004*stitch.stiffness};
            };
            for(auto* edge:{&c.a,&c.b}){
                carry(edge->front(),edge->back());
                for(auto a:*edge)for(auto k=t.neighbors.offsets[a];k<t.neighbors.offsets[a+1];++k){
                    auto b=t.neighbors.ids[k];
                    if(!fixed[b])carry(a,b);
                }
            }
        }
        if(anchors.size()==before)watchFolds=true;
        for(auto v:panel)member[v]=0;
    }
    if(anchors.empty())return false;
    balanceLift=true;
    grow(anchors,support);

    // Two overlapping open ends can catch one another under the flap.
    // Draw each back along its own seam, moving both sides together.
    // Limit this to a quarter of the span, at most 26 mm per end.
    for(const auto& c:chains)if(!c.permanent&&!c.closed&&c.a.size()==c.b.size()&&c.a.size()>1){
        for(unsigned j=0;j<c.a.size();++j){
            auto v=c.a[j],w=c.b[j];
            if(!support[v])std::swap(v,w);
            if(!support[v]||support[w]||length(x.get(v)-x.get(w))<.01)continue;
            bool overlap=false;
            for(const auto& d:chains)if(&c!=&d&&!d.permanent)
                for(auto side:{&d.a,&d.b})for(unsigned k=1;k<side->size();++k){
                    auto a=(*side)[k-1],b=(*side)[k];
                    if(!support[a]||a==v||b==v||t.isStitched(v,a)||t.isStitched(v,b))continue;
                    Vec3 ab=x.get(b)-x.get(a),delta=x.get(v)-x.get(a);
                    if(dot(ab,ab)<1e-20)continue;
                    double u=dot(ab,delta)/dot(ab,ab);
                    if(u>=0&&u<=1&&length(delta-ab*u)<.003)overlap=true;
                }
            if(!overlap)continue;
            const auto& edge=c.a[j]==v?c.a:c.b;
            auto next=j<edge.size()/2?j+1:j-1;
            folds[v].slide=folds[w].slide=unit(x.get(edge[next])-x.get(v));
            folds[v].travel=folds[w].travel=std::min(.026,.25*length(x.get(edge.front())-x.get(edge.back())));
        }
    }
    // Follow cloth and stitches, never contacts, to find the runs that
    // belong to this garment. An outfit may share one active mesh.
    std::fill(support.begin(),support.end(),0);
    grow(anchors,support,true);
    guidedChains.resize(chains.size());
    // Splitting a seam repeats the same stitch at both ends of the
    // split. Only a point sewn to different partners joins several runs.
    std::map<uint32_t,uint32_t> partners;
    auto note=[&](uint32_t v,uint32_t w){
        auto [it,added]=partners.emplace(v,w);
        if(!added&&it->second!=w)it->second=invalidId;
    };
    for(size_t i=0;i<chains.size();++i){
        const auto& c=chains[i];
        if(support[c.a.front()]&&!c.permanent)guidedChains[i]=1;
        if(!guidedChains[i]||c.closed)continue;
        note(c.a.front(),c.b.front());note(c.b.front(),c.a.front());
        note(c.a.back(),c.b.back());note(c.b.back(),c.a.back());
    }
    guidedJunctions.clear();
    for(auto [v,w]:partners)if(w==invalidId)guidedJunctions.push_back(v);
    std::vector<std::pair<uint32_t,uint32_t>> links;
    for(uint32_t v=0;v<folds.size();++v)
        if(folds[v].anchor!=invalidId)links.emplace_back(folds[v].anchor,v);
    lifted=makeCsr(checkedIndex(folds.size()),std::move(links));
    return true;
}
// Paired samples have one nonzero weight on each side.
static auto pairedEnds(const Stitch& s) {
    return std::pair{s.vertices[s.weights[0]?0:1],s.vertices[s.weights[2]?2:3]};
}
struct StraightRun {
    bool balance=false,narrow=false,balanceInterior=false;
    double span=0,widest=0,rate=1;
};
// A side seam can draw the loose lining through the gap between a band
// and its panel. Follow the side from the layer attachment to that gap.
static void guideLinedJoins(SeamModel& model,const Soa3& x,
                            std::vector<StraightRun>& runs,std::vector<uint8_t>& close) {
    const auto& chains=model.chains;
    struct Pull { double gap=0; uint32_t other=invalidId,across=invalidId,chain=invalidId; };
    std::vector<Pull> pull(x.size());
    for(size_t i=0;i<chains.size();++i){
        const auto& c=chains[i];
        if(!runs[i].balance||runs[i].narrow||c.joinsLayers)continue;
        auto note=[&](size_t from,size_t to){
            double gap=length(x.get(c.a[from])-x.get(c.b[from]));
            auto record=[&](const auto& edge,const auto& opposite){
                auto& p=pull[edge[from]];
                if(gap>p.gap)p={gap,edge[to],opposite[from],uint32_t(i)};
            };
            record(c.a,c.b);
            record(c.b,c.a);
        };
        note(0,c.a.size()-1);
        note(c.a.size()-1,0);
    }
    std::vector<double> travel(x.size());
    for(size_t i=0;i<chains.size();++i){
        const auto& c=chains[i];
        if(!runs[i].narrow||!c.joinsLayers)continue;
        double a=std::max(pull[c.a.front()].gap,pull[c.b.front()].gap);
        double b=std::max(pull[c.a.back()].gap,pull[c.b.back()].gap);
        // If the sides start farther apart than the width of the panel,
        // let the two sheets slide while they come together.
        if(std::max(a,b)>runs[i].span)continue;
        for(auto v:{c.a.front(),c.a.back(),c.b.front(),c.b.back()}){
            const auto& p=pull[v];
            if(p.other==invalidId)continue;
            // With one end open, as at a partly closed zipper, only
            // count this edge's half of the pull.
            double distance=(a>0&&b>0)?std::min(a+b,runs[i].span):.5*p.gap;
            travel[p.other]=std::max(travel[p.other],distance);
        }
    }
    for(size_t i=0;i<chains.size();++i){
        const auto& c=chains[i];
        auto& run=runs[i];
        if(!run.narrow||c.joinsLayers||run.widest<=.0002)continue;
        double a=std::min(travel[c.a.front()],travel[c.b.front()]);
        double b=std::min(travel[c.a.back()],travel[c.b.back()]);
        if(std::max(a,b)<=run.widest)continue;
        // Both corners must be moving. Give the whole join the same
        // duration, at least 5% of sewing even for a very small gap.
        run.rate=std::min(20.,std::max(a,b)/run.widest);
        run.balance=false;
        for(auto v:{c.a.front(),c.a.back(),c.b.front(),c.b.back()}){
            close[v]=1;
            if(pull[v].chain!=invalidId)runs[pull[v].chain].balanceInterior=true;
        }
        // A loose lining has no side stitches beside the zipper. Carry
        // both free corners along the pull at the other end of the join.
        const auto& offsets=model.participation.offsets;
        auto free=[&](uint32_t v){return offsets[v+1]-offsets[v]==1;};
        const size_t last=c.a.size()-1,loose=a>b?last:0;
        if(!free(c.a[loose])||!free(c.b[loose]))continue;
        for(auto* edge:{&c.a,&c.b}){
            auto v=(*edge)[loose],anchor=(*edge)[last-loose];
            const auto& p=pull[anchor];
            if(p.across==invalidId)continue;
            auto direction=unit(x.get(p.across)-x.get(anchor));
            model.liningGuides.push_back({v,anchor,uint32_t(i),x.get(v),direction,.5*p.gap});
        }
    }
}
void SeamModel::findStraightStitches(const Soa3& x) {
    straightStitches.clear();
    liningGuides.clear();
    if(stitches.empty())return;
    auto straightSpacing=[&](const auto& edge){
        if(edge.size()<2)return 0.;
        double arc=0;
        for(size_t i=1;i<edge.size();++i)arc+=length(x.get(edge[i])-x.get(edge[i-1]));
        // Compare chord and arc in the starting pose, allowing for placement roundoff.
        if(length(x.get(edge.back())-x.get(edge.front()))<(1-1e-6)*arc)return 0.;
        return arc/(edge.size()-1);
    };
    std::vector<uint8_t> shaped(x.size()),close(x.size());
    std::vector<StraightRun> runs(chains.size());
    bool lined=false;
    for(size_t i=0;i<chains.size();++i){
        const auto& c=chains[i];
        double a=straightSpacing(c.a),b=straightSpacing(c.b);
        if(!c.pairedSamples||c.permanent||c.closed||c.gap||c.restAngle||a==0||b==0){
            for(auto* side:{&c.a,&c.b})for(auto v:*side)shaped[v]=1;
            continue;
        }
        // Leave close layers free to slide. Use one rule along the whole
        // run, even when only the narrow end of a tapered join is close.
        auto& run=runs[i];
        run.balance=c.a.size()>=3;
        for(size_t j=0;j<c.a.size();++j){
            auto v=c.a[j],w=c.b[j];
            double gap=length(x.get(v)-x.get(w));
            run.widest=std::max(run.widest,gap);
            if(gap>.5*std::max(a,b))continue;
            close[v]=close[w]=1;
            run.balance=false;
        }
        // Judge a narrow opening against the whole join so that adding
        // samples does not change the sewing order.
        run.span=std::min(length(x.get(c.a.back())-x.get(c.a.front())),
                          length(x.get(c.b.back())-x.get(c.b.front())));
        run.narrow=run.widest<=.1*run.span;
        if(run.narrow&&c.joinsLayers)lined=true;
    }
    // A shared corner must still follow its shaped seam, as at an armhole.
    for(size_t i=0;i<chains.size();++i)if(runs[i].balance||runs[i].narrow){
        const auto& c=chains[i];
        for(auto* side:{&c.a,&c.b})for(auto v:*side)if(shaped[v])runs[i]={};
    }
    if(lined)guideLinedJoins(*this,x,runs,close);
    // A run between close joins can slide with its lining. A side pulling
    // a band still shares the pull at the stitches between its corners.
    for(size_t i=0;i<chains.size();++i)if(runs[i].balance){
        const auto& c=chains[i];
        if((close[c.a.front()]||close[c.b.front()])&&(close[c.a.back()]||close[c.b.back()]))runs[i].balance=false;
    }
    // Consecutive spans can share a stitch, even with the sides reversed.
    std::set<std::pair<uint32_t,uint32_t>> seen;
    for(uint32_t i=0;i<stitches.size();++i){
        const auto& run=runs[stitches[i].chain];
        stitches[i].closingRate=run.rate;
        if(!run.balance&&!run.balanceInterior)continue;
        auto [a,b]=pairedEnds(stitches[i]);
        const auto& c=chains[stitches[i].chain];
        if(!run.balance&&(a==c.a.front()||a==c.a.back()))continue;
        if(seen.insert(std::minmax(a,b)).second)straightStitches.push_back(i);
    }
}
// A stiff stitch can take most of its step at whichever end moves first.
// If the next stitch starts on the other panel, a straight edge can double
// back over the thread. Share the pull before the individual vertex solves.
void SeamModel::balanceGuess(const std::vector<double>& pins,Soa3& guess) const {
    constexpr double limit=.001; // Per end, so a stitch held back by contact can catch up gradually.
    for(const auto& g:liningGuides){
        if(pins[g.vertex]||pins[g.anchor]||(!guidedChains.empty()&&guidedChains[g.chain]))continue;
        // Take up half the lag along the pull, leaving sideways motion
        // free. Ease off as the sides meet so the lining can settle.
        auto point=guess.get(g.vertex);
        double lag=progress*g.travel-dot(point-g.start,g.direction);
        guess.set(g.vertex,point+g.direction*std::clamp(.5*lag,0.,limit*(1-progress)));
    }
    for(auto id:straightStitches){
        const auto& s=stitches[id];
        if(!guidedChains.empty()&&guidedChains[s.chain])continue;
        // When a band holds both sides at one end, let it steer the run.
        const auto& c=chains[s.chain];
        if((pins[c.a.front()]&&pins[c.b.front()])||(pins[c.a.back()]&&pins[c.b.back()]))continue;
        auto [a,b]=pairedEnds(s);
        if(pins[a]||pins[b])continue;
        auto d=guess.get(b)-guess.get(a);
        auto correction=unit(d)*(length(d)-s.targetGap(progress));
        double distance=length(correction);
        auto move=correction*(distance>2*limit ? limit/distance : .5);
        guess.set(a,guess.get(a)+move);
        guess.set(b,guess.get(b)-move);
    }
}
void SeamModel::guideGuess(const Soa3& seed,const Soa3& x,const std::vector<double>& pins,Soa3& guess) const {
    double opening=std::min(1.,3*progress);
    for(uint32_t v=0;v<folds.size();++v)if(folds[v].travel>0&&pins[v]==0){
        const auto& g=folds[v];
        double d=dot(seed.get(v)-guess.get(v),g.slide)+g.travel*opening;
        guess.set(v,guess.get(v)+g.slide*std::clamp(.5*d,-.001,.001));
    }
    // Keep initially smooth runs from doubling back as long stitches
    // shorten. At a free end the two corners can curl into the next
    // stitch. Carry a straight edge with its attached end during sewing.
    auto corner=[&](uint32_t v){
        return pins[v]==0&&std::binary_search(guidedJunctions.begin(),guidedJunctions.end(),v);
    };
    for(size_t i=0;i<chains.size();++i)if(guidedChains[i])for(auto* side:{&chains[i].a,&chains[i].b}){
        const auto& c=chains[i];
        const auto& edge=*side;
        auto freeEnd=[&](auto v){return participation.offsets[v+1]-participation.offsets[v]==1;};
        auto direction=[&](const auto& e){return unit(seed.get(e.back())-seed.get(e.front()));};
        if(edge.size()>2&&freeEnd(edge.front())!=freeEnd(edge.back())&&dot(direction(c.a),direction(c.b))>.96){
            auto anchor=freeEnd(edge.front())?edge.back():edge.front();
            double arc=0;
            for(unsigned j=1;j<edge.size();++j)arc+=length(seed.get(edge[j])-seed.get(edge[j-1]));
            if(length(seed.get(edge.front())-seed.get(edge.back()))>.98*arc){
                Vec3 shift=x.get(anchor)-seed.get(anchor);
                for(auto v:edge)if(v!=anchor&&pins[v]==0&&folds[v].travel==0){
                    Vec3 d=seed.get(v)+shift-x.get(v);
                    guess.set(v,guess.get(v)+d*std::min(.25,.001/std::max(1e-10,length(d))));
                }
                continue;
            }
        }
        for(unsigned j=1;j+1<edge.size();++j){
            auto a=edge[j-1],v=edge[j],b=edge[j+1];
            if(pins[v]>0)continue;
            double la=length(seed.get(v)-seed.get(a)),lb=length(seed.get(b)-seed.get(v));
            if(length(seed.get(a)-seed.get(b))<=.96*(la+lb))continue;
            Vec3 d=(x.get(a)*lb+x.get(b)*la)/(la+lb)-x.get(v);
            Vec3 move=d*std::min(.2,.001/std::max(1e-10,length(d)));
            guess.set(v,guess.get(v)+move);
            // On a three-point run both corners share one correction.
            bool left=j==1&&corner(a),right=j+2==edge.size()&&corner(b);
            if(left&&right)move=move*.5;
            if(left)guess.set(a,guess.get(a)-move);
            if(right)guess.set(b,guess.get(b)-move);
        }
    }
}
void SeamModel::guideBlock(uint32_t v,const Soa3& seed,const Soa3& previous,Vec3 point,Vec3& f,Mat3& h) const {
    const auto& g=folds[v];
    const double opening=std::min(1.,3*progress);
    if(g.travel>0){
        double deficit=g.travel*opening-dot(g.slide,point-seed.get(v));
        if(deficit>0){
            constexpr double stiffness=20000;
            f+=g.slide*(deficit*stiffness);
            h.addOuter(g.slide,g.slide,stiffness);
        }
    }
    // Pull the flap and its hinge together. Use the same snapshot for
    // neighbors in parallel colors. Ease off before the crease takes over.
    if(g.anchor==invalidId&&lifted.offsets[v]==lifted.offsets[v+1])return;
    double release=std::min(1.,3*(1-progress));
    auto spring=[&](uint32_t u){
        const auto& fold=folds[u];
        Vec3 offset;
        double stiffness;
        if(fold.bandStiffness){
            offset=fold.along;
            stiffness=fold.bandStiffness*std::min(1.,4*release);
        }else if(!fold.retract){
            double lift=1.25*opening;
            offset=fold.along+fold.radius*std::cos(lift)+fold.tangent*std::sin(lift);
            stiffness=150*release*release;
        }else{
            // Draw back twice as fast as a single row swings so the
            // incoming panel has room before its stitches shorten.
            double retract=std::min(1.,6*progress);
            double back=1-retract,weight=retract*retract;
            double lift=1.25*(release*release*release);
            // Lead the measured lift by at most a fifth of the radius.
            // If contact stops the tip, turn the remaining pull outward.
            auto r=previous.get(u)-previous.get(fold.anchor);
            double up=dot(r,fold.tangent)/std::max(1e-20,dot(fold.radius,fold.radius));
            double rise=std::min(weight*std::sin(lift),std::max(0.,up)+.2);
            double out=back*back+.5*back*retract+std::sqrt(weight*weight-rise*rise);
            offset=fold.along+fold.radius*out+fold.tangent*rise;
            // Ease the target back to the current offset. The spring
            // damps motion at the join without pulling the flap upright.
            double hold=std::min(1.,4*release);
            offset=offset*hold+r*(1-hold);
            stiffness=150;
        }
        auto goal=v==u?previous.get(fold.anchor)+offset:previous.get(u)-offset;
        f+=(goal-point)*stiffness;
        for(unsigned axis=0;axis<3;++axis)h.a[axis][axis]+=stiffness;
    };
    if(g.anchor!=invalidId)spring(v);
    for(auto k=lifted.offsets[v];k<lifted.offsets[v+1];++k)spring(lifted.ids[k]);
}
} // namespace SansarClothFit
