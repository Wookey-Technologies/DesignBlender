// SPDX-License-Identifier: Apache-2.0
// DesignBlender construction guides. These only affect the guess and the
// forces during sewing. Ordinary path, strain and contact limits still apply.
#include "SeamModel.h"
#include "Bvh.h"
#include "Geometry.h"
namespace SansarClothFit {
// A free return fold can cover a second seam before its panels meet.
// Only guide it if the initial stitch actually goes through the flap.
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
void SeamModel::guideFolds(const Topology& t,const Soa3& x,const Bvh& faces) {
    auto folded=[](const SeamChain& c){return !c.permanent&&std::abs(c.restAngle)>.5*std::acos(-1.);};
    if(std::none_of(chains.begin(),chains.end(),folded))return;
    // Flood the panel without following stitches to other panels.
    auto grow=[&](std::vector<uint32_t>& panel,std::vector<uint8_t>& member){
        for(auto v:panel)member[v]=1;
        for(size_t i=0;i<panel.size();++i){
            auto v=panel[i];
            for(auto k=t.neighbors.offsets[v];k<t.neighbors.offsets[v+1];++k){
                auto u=t.neighbors.ids[k];
                if(!member[u]){member[u]=1;panel.push_back(u);}
            }
        }
    };
    std::vector<uint8_t> fixed(x.size()),hinge(x.size()),seen(x.size()),member(x.size()),support(x.size());
    for(const auto& c:chains)for(auto* edge:{&c.a,&c.b})for(auto v:*edge)
        (folded(c)?hinge:fixed)[v]=1;
    std::vector<uint32_t> anchors;
    for(uint32_t seed=0;seed<x.size();++seed)if(hinge[seed]&&!seen[seed]){
        std::vector<uint32_t> panel{seed};
        grow(panel,seen);
        if(std::any_of(panel.begin(),panel.end(),[&](auto v){return fixed[v];}))continue;
        for(auto v:panel)member[v]=1;
        bool blocked=std::any_of(stitches.begin(),stitches.end(),[&](const auto& s){
            return !s.side && !folded(chains[s.chain]) && stitchThrough(t,x,faces,s,member);
        });
        if(blocked)for(const auto& h:bends){
            if(!folded(chains[h.chain]))continue;
            bool first=member[h.vertices[8]];
            if(first==bool(member[h.vertices[9]]))continue;
            auto endpoint=[&](unsigned end){
                unsigned i=4*end+(first?0:2);
                return h.vertices[h.weights[end][i]>h.weights[end][i+1]?i:i+1];
            };
            auto a=endpoint(0),b=endpoint(1);
            if(a==b)continue;
            if(folds.empty())folds.resize(x.size());
            anchors.push_back(h.vertices[first?9:8]);
            // Open away from the support face, regardless of seam winding.
            auto axis=unit(x.get(b)-x.get(a));
            auto other=x.get(h.vertices[first?9:8])-x.get(a);
            auto near=x.get(h.vertices[first?8:9])-x.get(a);
            if(dot(cross(axis,other),near)<0)axis=-axis;
            for(auto v:panel)if(!hinge[v]){
                auto& g=folds[v];
                auto anchor=length(x.get(a)-x.get(v))<length(x.get(b)-x.get(v))?a:b;
                auto r=x.get(v)-x.get(anchor);
                if(g.anchor!=invalidId&&length(r)>=length(x.get(v)-x.get(g.anchor)))continue;
                auto along=axis*dot(axis,r);
                g={anchor,along,r-along,cross(axis,r),{},0};
            }
        }
        for(auto v:panel)member[v]=0;
    }
    if(folds.empty())return;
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
    for(const auto& c:chains)if(!c.permanent)for(auto* side:{&c.a,&c.b}){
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
            guess.set(v,guess.get(v)+d*std::min(.2,.001/std::max(1e-10,length(d))));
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
    if(g.anchor!=invalidId){
        // Rotate the free part about the closest hinge in the arrangement.
        // The previous anchor position is common to all parallel colors.
        const double lift=1.25*opening;
        Vec3 goal=previous.get(g.anchor)+g.along+g.radius*std::cos(lift)+g.tangent*std::sin(lift);
        constexpr double stiffness=150;
        f+=(goal-point)*stiffness;
        for(unsigned axis=0;axis<3;++axis)h.a[axis][axis]+=stiffness;
    }
}
} // namespace SansarClothFit
