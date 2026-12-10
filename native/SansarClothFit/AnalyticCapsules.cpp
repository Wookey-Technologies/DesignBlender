// SPDX-License-Identifier: Apache-2.0
#include "AnalyticCapsules.h"
#include "SurfaceValidation.h"
namespace SansarClothFit {
static double colliderHalfThickness(const Topology& t) {
    double maximum=.0015; // conservative S1.1c default skin band
    for(auto mesh:t.meshes)if(!mesh.active)maximum=std::max(maximum,mesh.halfThickness);
    return maximum;
}
CapsuleTriangle closestCapsuleTriangle(const BoneCapsule& b,const std::array<Vec3,3>& x) {
    CapsuleTriangle out;out.distance=1e100;
    auto keep=[&](Vec3 p,Vec3 q,std::array<double,3> w){double d=length(p-q);
        if(d<out.distance)out={p,q,w,d};};
    for(auto q:{b.a,b.b}){auto c=closestTriangle(q,x[0],x[1],x[2]);keep(c.point,q,c.bary);}
    for(unsigned k=0;k<3;++k){auto c=closestEdges(x[k],x[(k+1)%3],b.a,b.b);
        std::array<double,3> w{};w[k]=1-c.s;w[(k+1)%3]=c.s;keep(c.a,c.b,w);}
    Vec3 n=cross(x[1]-x[0],x[2]-x[0]),d=b.b-b.a;
    double den=dot(n,d);
    if(std::abs(den)>1e-24){double u=dot(n,x[0]-b.a)/den;
        if(u>=0&&u<=1){Vec3 p=b.a+d*u;auto c=closestTriangle(p,x[0],x[1],x[2]);
            if(length(c.point-p)<1e-12)keep(c.point,p,c.bary);}}
    return out;
}
void appendCapsuleContacts(const Topology& t,const Soa3& x,const std::vector<BoneCapsule>& bones,ContactBatch& out) {
    out.capsuleGrowth.assign(bones.size(),0);
    for(uint32_t f=0;f<t.faceA.size();++f){auto m=t.faceMesh[f];if(!t.meshes[m].active)continue;
        auto ids=t.face(f);std::array<Vec3,3> tri{x.get(ids[0]),x.get(ids[1]),x.get(ids[2])};
        Aabb box;for(auto p:tri)box.add(p);
        for(uint32_t i=0;i<bones.size();++i){const auto& b=bones[i];Aabb cb;cb.add(b.a);cb.add(b.b);
            if(!box.overlaps(cb.expanded(b.radius+out.queryRadius)))continue;
            auto c=closestCapsuleTriangle(b,tri);double dis=c.distance-b.radius;
            if(dis>out.queryRadius)continue;
            Vec3 n=unit(c.cloth-c.axis);
            double plus=1e100;for(auto p:tri)plus=std::min(plus,dot(n,p-c.axis));
            double minus=std::max(dot(n,b.a-c.axis),dot(n,b.b-c.axis))+b.radius;
            double gap=t.meshes[m].halfThickness+colliderHalfThickness(t)+.0005;
            // Retain a finite barrier band during inflation, rather than spend
            // the entire geometric gap before the elastic solve can react.
            checkedIndex(out.capsulePairs.size()+1);checkedIndex(out.contacts.size()+1);
            if(out.contacts.size()>=1000000)throw std::runtime_error("analytic contact budget exceeded");
            double skin=t.meshes[m].bodySkinOffset;
            out.capsulePairs.push_back({f,i,n,plus-minus,std::max(gap*.5,std::min(skin,(plus-minus)*.9))});
            if(dis>=gap+skin||dis<=0)continue;
            Contact ct;ct.type=PairType::CapsuleTriangle;ct.vertices={ids[0],ids[1],ids[2],ids[0]};
            ct.weights={c.bary[0],c.bary[1],c.bary[2],0};ct.normal=n;
            double inset=std::min(skin,dis*.5);
            ct.offset=c.axis+n*(b.radius+inset);ct.gap=gap+skin-inset;ct.friction=0;
            ct.meshA=m;ct.meshB=invalidId;ct.primitiveA=f;ct.primitiveB=i;
            out.contacts.push_back(ct);
        }
    }
    checkedIndex(out.contacts.size()*4);
    std::vector<std::pair<uint32_t,uint32_t>> participation;
    for(uint32_t i=0;i<out.contacts.size();++i)for(unsigned k=0;k<4;++k)
        if(out.contacts[i].weights[k]!=0)participation.emplace_back(out.contacts[i].vertices[k],i);
    out.participation=makeCsr(uint32_t(x.size()),std::move(participation));
}
std::vector<double> capsuleInscribedRadii(const Topology& t,const Soa3& x,const std::vector<BoneCapsule>& bones) {
    Bvh tree;tree.build(t,x,false);BodyWinding winding(t,x,tree);
    std::vector<double> radii;
    for(const auto& b:bones) {
        double len=length(b.b-b.a),radius=10;
        unsigned intervals=std::max(1u,unsigned(std::ceil(len/.004)));
        for(unsigned k=0;k<=intervals;++k) {
            Vec3 p=b.a+(b.b-b.a)*(double(k)/intervals);
            if(!winding.insideAny(p))throw CapsuleRecoveryUnavailable("capsule axis outside target: "+b.name);
            double distance=10;tree.nearest(p,distance,[&](uint32_t f){if(!t.meshes[t.faceMesh[f]].solid)return;
                auto ids=t.face(f);distance=std::min(distance,length(p-closestTriangle(p,x.get(ids[0]),x.get(ids[1]),x.get(ids[2])).point));});
            radius=std::min(radius,distance);
        }
        // Distance to a closed boundary is 1-Lipschitz. Half the axis sample
        // spacing bounds unsampled minima, including both spherical end caps.
        radius-=len/(2*intervals)+1e-8;
        if(radius<b.radius)throw CapsuleRecoveryUnavailable("inscribed radius below certified seed: "+b.name);
        radii.push_back(radius);
    }
    return radii;
}
std::vector<double> capsuleEnvelope(const Topology& t,const Soa3& x,const std::vector<BoneCapsule>& bones,const ContactExecutor& executor) {
    std::vector<double> radii;for(auto& b:bones)radii.push_back(b.radius);
    uint32_t partitions=executor?32:1;std::array<std::vector<double>,32> partial;
    for(uint32_t p=0;p<partitions;++p)partial[p]=radii;
    auto envelope=[&](uint32_t p){auto& radii=partial[p];
    for(uint32_t f=p;f<t.faceA.size();f+=partitions){if(t.meshes[t.faceMesh[f]].active)continue;
        double best=1e100;uint32_t owner=0;
        for(uint32_t i=0;i<bones.size();++i){double r=0;auto& b=bones[i];Vec3 d=b.b-b.a;
            for(auto v:t.face(f)){Vec3 p=x.get(v),q=b.a+d*std::clamp(dot(p-b.a,d)/dot(d,d),0.,1.);
                r=std::max(r,length(p-q));}
            if(r<best){best=r;owner=i;}}
        radii[owner]=std::max(radii[owner],best+.004);
    }};
    if(executor)executor(0,partitions,envelope);else envelope(0);
    for(uint32_t p=0;p<partitions;++p)for(uint32_t i=0;i<radii.size();++i)radii[i]=std::max(radii[i],partial[p][i]);
    return radii;
}
bool validateCapsuleSeed(const Topology& t,const Soa3& x,const std::vector<BoneCapsule>& bones,std::string& why,
                         const ContactExecutor& executor,SurfaceWorkspace* workspace) {
    if(!validateSeed(t,x,why,1,executor,workspace))return false;
    uint32_t partitions=executor?32:1;std::array<uint32_t,32> refused;refused.fill(invalidId);
    std::array<std::string,32> reasons;
    auto check=[&](uint32_t p){
    for(uint32_t f=p;f<t.faceA.size();f+=partitions)if(t.meshes[t.faceMesh[f]].active){auto ids=t.face(f);
        for(auto& b:bones){auto c=closestCapsuleTriangle(b,{x.get(ids[0]),x.get(ids[1]),x.get(ids[2])});
            if(c.distance-b.radius<t.meshes[t.faceMesh[f]].halfThickness+(colliderHalfThickness(t)+.0005)){
                refused[p]=f;reasons[p]="analytic capsule clearance: "+b.name+" cloth face "+std::to_string(f);return;}}}
    };
    if(executor)executor(0,partitions,check);else check(0);
    auto first=std::min_element(refused.begin(),refused.end());
    if(*first!=invalidId){why=reasons[size_t(first-refused.begin())];return false;}
    return true;
}
bool capsuleCoversTarget(const Topology& t,const Soa3& x,const std::vector<BoneCapsule>& bones) {
    for(uint32_t f=0;f<t.faceA.size();++f)if(!t.meshes[t.faceMesh[f]].active){bool covered=false;
        for(const auto& b:bones){bool contains=true;Vec3 d=b.b-b.a;
            for(auto v:t.face(f)){Vec3 p=x.get(v),q=b.a+d*std::clamp(dot(p-b.a,d)/dot(d,d),0.,1.);
                if(length(p-q)>b.radius-.0005){contains=false;break;}}
            if(contains){covered=true;break;}}
        if(!covered)return false;}
    return true;
}
} // namespace SansarClothFit
