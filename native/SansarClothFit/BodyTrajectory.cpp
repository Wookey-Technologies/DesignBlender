// SPDX-License-Identifier: Apache-2.0
#include "BodyTrajectory.h"
#include "Bvh.h"
#include "Geometry.h"
#include "SurfaceValidation.h"
#include <map>
#include <numeric>
namespace SansarClothFit {
void BodyTrajectory::capture(const Topology& t, const Soa3& x, bool solidOnly) {
    target = x;
    seed = x;
    vertices.clear();
    for (uint32_t i = 0; i < x.size(); ++i)
        if (!t.meshes[t.vertexMesh[i]].active && (!solidOnly || t.meshes[t.vertexMesh[i]].solid))
            vertices.push_back(i);
    acceptedProgress = desiredProgress = 0;
    enabled = false;
    owner.clear(); secondary.clear(); blend.clear(); progress.clear(); desired.clear(); regionNames.clear();nearestCore={};
    capsuleSeed.clear();capsuleTargetRadius.clear();handoffCapsules.clear();handoffFromProgress=0;
    targetContainedCapsules=false;
    cageHandoff=false;cageRetainedFraction=0;
    cageProgressFromCore=false;
    handoffByExclusion=false;handoffPositions={};
}
std::vector<BoneCapsule> BodyTrajectory::currentCapsules() const {
    auto result=capsuleSeed;
    for(unsigned i=0;i<result.size();++i)result[i].radius+=(capsuleTargetRadius[i]-result[i].radius)*progress[i];
    return result;
}
void BodyTrajectory::initialize(const Soa3& proxy) {
    seed = proxy;
    acceptedProgress = desiredProgress = 0;
    enabled = true;
    if (!regionNames.empty()) {
        progress.assign(regionNames.size(), 0);
        desired = progress;
    }
}
void BodyTrajectory::intend(const Soa3& current, double inc, Soa3& d) {
    desiredProgress = std::min(1., acceptedProgress + inc);
    if (!progress.empty()) {
        for (uint32_t i = 0; i < progress.size(); ++i) desired[i] = std::min(1., progress[i] + inc);
        for (auto v : vertices) {
            double p = desired[owner[v]] * blend[v] + desired[secondary[v]] * (1 - blend[v]);
            d.set(v, seed.get(v) * (1 - p) + target.get(v) * p - current.get(v));
        }
        return;
    }
    for (auto v : vertices)
        d.set(v, seed.get(v) * (1 - desiredProgress) + target.get(v) * desiredProgress - current.get(v));
}
void BodyTrajectory::accept(double f, Soa3& x) {
    if(!std::isfinite(f)||f<0||f>1)throw std::runtime_error("invalid trajectory fraction");
    if(f==0)return; // zero certificate authorizes no position reconstruction
    if (!progress.empty()) { acceptRegions(std::vector<double>(progress.size(), f), x); return; }
    acceptedProgress += f * (desiredProgress - acceptedProgress);
    if(f<1&&acceptedProgress==1)acceptedProgress=std::nextafter(1.,0.);
    for (auto v : vertices)
        x.set(v, acceptedProgress == 1
                     ? target.get(v)
                     : seed.get(v) * (1 - acceptedProgress) + target.get(v) * acceptedProgress);
}
void BodyTrajectory::acceptRegions(const std::vector<double>& f, Soa3& x) {
    if(f.size()!=progress.size()||progress.empty())throw std::runtime_error("regional fraction shape mismatch");
    for(auto fraction:f)if(!std::isfinite(fraction)||fraction<0||fraction>1)throw std::runtime_error("invalid regional fraction");
    if(std::all_of(f.begin(),f.end(),[](double fraction){return fraction==0;}))return;
    for (uint32_t i = 0; i < progress.size(); ++i) {
        progress[i] += f[i] * (desired[i] - progress[i]);
        if(f[i]<1&&progress[i]==1)progress[i]=std::nextafter(1.,0.);
    }
    acceptedProgress = *std::min_element(progress.begin(), progress.end());
    desiredProgress = *std::min_element(desired.begin(), desired.end());
    for (auto v : vertices) {
        double p = progress[owner[v]] * blend[v] + progress[secondary[v]] * (1 - blend[v]);
        x.set(v, p == 1 ? target.get(v) : seed.get(v) * (1 - p) + target.get(v) * p);
    }
}
double BodyTrajectory::residual(const Soa3& x) const {
    double r = 0;
    for (auto v : vertices)
        r = std::max(r, length(target.get(v) - x.get(v)));
    return r;
}
Soa3 deriveCapsuleCore(const Topology& t, const Soa3& x, std::vector<BoneCapsule>& bones,
                      BodyTrajectory& path,bool jointProfile,
                      const std::function<void(uint32_t,uint32_t,const std::function<void(uint32_t)>&)>& executor,
                      SurfaceWorkspace* workspace) {
    if (bones.empty()) throw std::runtime_error("no registered bone capsules");
    SurfaceWorkspace local;auto& stage=workspace?*workspace:local;stage.update(t,x);
    const auto& tree=stage.tree;const auto& winding=stage.winding(t);
    double selectedHalf=0,colliderHalf=.0015;
    for(auto mesh:t.meshes)if(mesh.active)selectedHalf=std::max(selectedHalf,mesh.halfThickness);
        else colliderHalf=std::max(colliderHalf,mesh.halfThickness);
    // Keep the nominal 5 mm core margin stable across v1 FP32 thickness
    // round trips. Thick garments still retain their full pair gap plus a
    // 1 mm initialization margin; owned seed validation checks the actual gap.
    double clothReserve=std::max(.005,selectedHalf+colliderHalf+.0015);
    // An axis sample's nearest-boundary distance minus half the spacing is a
    // Lipschitz lower bound for the entire intervening axis segment. Together
    // with body winding classification this retains the capsule clearance
    // certificate without requiring the render body to be a manifold solid.
    auto clearBone=[&](uint32_t id) {auto& bone=bones[id];
        if(!finite(bone.a)||!finite(bone.b)||!std::isfinite(bone.radius)||bone.radius<=0||
           std::max({std::abs(bone.a.x),std::abs(bone.a.y),std::abs(bone.a.z),std::abs(bone.b.x),std::abs(bone.b.y),std::abs(bone.b.z)})>10000||
           !std::isfinite(length(bone.b-bone.a))||length(bone.b-bone.a)<1e-8)
            throw std::runtime_error("invalid capsule axis/radius: "+bone.name);
        Vec3 originalA=bone.a,originalB=bone.b;
        bool cleared=false;
        for(unsigned retry=0;retry<36&&!cleared;++retry) {
            double trim=std::min(.45,.04*retry);
            bone.a=originalA+(originalB-originalA)*trim;
            bone.b=originalB+(originalA-originalB)*trim;
            if(retry>=12) {
                double span=retry<24?.4:.2;
                double begin=(1-span)*double((retry-12)%12)/11;
                bone.a=originalA+(originalB-originalA)*begin;
                bone.b=originalA+(originalB-originalA)*(begin+span);
            }
            double len=length(bone.b-bone.a);unsigned samples=std::max(1u,unsigned(std::ceil(len/.004)));
            double radius=.02; bool within=true;
            for(unsigned k=0;k<=samples;++k) {
                Vec3 p=bone.a+(bone.b-bone.a)*(double(k)/samples);
                if(!winding.insideAny(p)){within=false;break;}
                double bodyDistance=.1,clothDistance=.1;Aabb box;box.add(p);
                tree.nearest(p,bodyDistance,[&](uint32_t f){if(!t.meshes[t.faceMesh[f]].solid)return;auto ids=t.face(f);
                    bodyDistance=std::min(bodyDistance,length(p-closestTriangle(p,x.get(ids[0]),x.get(ids[1]),x.get(ids[2])).point));});
                tree.nearest(p,clothDistance,[&](uint32_t f){if(!t.meshes[t.faceMesh[f]].active)return;auto ids=t.face(f);
                    clothDistance=std::min(clothDistance,length(p-closestTriangle(p,x.get(ids[0]),x.get(ids[1]),x.get(ids[2])).point));});
                radius=std::min(radius,std::min(bodyDistance-.001,clothDistance-clothReserve)-len/(2*samples));
            }
            if(within&&radius>.0005){bone.radius=radius;cleared=true;}
        }
        if(!cleared)throw CapsuleRecoveryUnavailable("capsule cannot clear body/cloth: "+bone.name);
    };
    if(executor)executor(0,checkedIndex(bones.size()),clearBone);
    else for(uint32_t id=0;id<bones.size();++id)clearBone(id);
    auto axisPoint=[](Vec3 p,const BoneCapsule& b){Vec3 d=b.b-b.a;return b.a+d*std::clamp(dot(p-b.a,d)/dot(d,d),0.,1.);};
    path.owner.assign(x.size(),0);path.secondary.assign(x.size(),0);path.blend.assign(x.size(),1);
    path.regionNames.clear();for(auto& b:bones)path.regionNames.push_back(b.name);
    // Closest-bone skin weights, smoothed over the source mesh. Retain only
    // locally significant influences, so distant blocked regions cannot freeze
    // the whole body. Lower shells use this same registered body envelope.
    std::vector<std::vector<double>> weights(x.size());
    auto boneDistance=[&](Vec3 p,const BoneCapsule& b){
        double distance=length(p-axisPoint(p,b));if(!jointProfile)return distance;
        auto smooth=[](double a){a=std::clamp(a,0.,1.);return a*a*(3-2*a);};
        // Registered Avatar 2.0 joint fallback: nearest-axis alone assigns the
        // inner armpit to the descending upper arm and trapezius to the shoulder.
        // Bias these bridge vertices toward the connected shoulder/neck axes.
        if(b.name=="spine3/L_shoulder"||b.name=="spine3/R_shoulder") {
            bool side=(p.x>0)==(b.name=="spine3/L_shoulder");
            double w=side?smooth((std::abs(p.x)-.05)/.05)*smooth((.27-std::abs(p.x))/.06)*smooth((p.z-1.2)/.1)*smooth((1.5-p.z)/.08):0;
            distance*=1-.8*w;
        }
        if(b.name=="spine3/neck"||b.name=="neck/head") {
            double w=smooth((p.z-1.47)/.08)*smooth((.26-std::abs(p.x))/.08);
            distance*=1-.8*w;
        }
        return distance;
    };
    auto vertices=[&](const std::function<void(uint32_t)>& kernel){
        auto job=[&](uint32_t i){kernel(path.vertices[i]);};
        if(executor)executor(0,checkedIndex(path.vertices.size()),job);
        else for(auto v:path.vertices)kernel(v);
    };
    vertices([&](uint32_t v) {
        weights[v].resize(bones.size());double best=1e100;
        for(auto& b:bones)best=std::min(best,boneDistance(x.get(v),b));
        double sum=0;for(unsigned i=0;i<bones.size();++i) {
            double d=boneDistance(x.get(v),bones[i]);
            double w=std::max(0.,1-(d-best)/.025);weights[v][i]=w*w;sum+=w*w;
        }
        for(auto& w:weights[v])w/=sum;
    });
    for(unsigned pass=0;pass<4;++pass) {
        auto next=weights;
        vertices([&](uint32_t v) {
            unsigned begin=t.neighbors.offsets[v],end=t.neighbors.offsets[v+1];
            if(end==begin)return;
            for(unsigned i=0;i<bones.size();++i){double avg=0;
                for(unsigned k=begin;k<end;++k)avg+=weights[t.neighbors.ids[k]][i];
                next[v][i]=.75*weights[v][i]+.25*avg/(end-begin);
            }
        });
        weights=std::move(next);
    }
    Soa3 result=x;path.nearestCore=x;
    vertices([&](uint32_t v) {
        unsigned first=0,second=0;
        for(unsigned i=1;i<bones.size();++i)if(weights[v][i]>weights[v][first])first=i;
        for(unsigned i=0;i<bones.size();++i)if(i!=first&&(second==first||weights[v][i]>weights[v][second]))second=i;
        double w=weights[v][second]>.05?weights[v][first]/(weights[v][first]+weights[v][second]):1;
        if(w==1)second=first;
        path.owner[v]=first;path.secondary[v]=second;path.blend[v]=w;
        auto project=[&](unsigned i){auto& b=bones[i];Vec3 q=axisPoint(x.get(v),b),d=x.get(v)-q;
            double layerOffset=t.meshes[t.vertexMesh[v]].solid?0:.008;
            return q+unit(d)*std::min(length(d),b.radius+layerOffset);
        };
        result.set(v,project(first)*w+project(second)*(1-w));
        path.nearestCore.set(v,project(first));
    });
    vertices([&](uint32_t v) {if(t.meshes[t.vertexMesh[v]].solid) {
        // Cage candidates retain detailed endpoints. They are not collision
        // primitives until whole-surface injectivity and separation are checked.
        Vec3 p=x.get(v);
        auto smooth=[](double a){a=std::clamp(a,0.,1.);return a*a*(3-2*a);};
        double amount=smooth((p.z-.035)/.055)*smooth((.46-std::abs(p.x))/.06);
        result.set(v,p*(1-amount)+result.get(v)*amount);
        path.nearestCore.set(v,p*(1-amount)+path.nearestCore.get(v)*amount);
    }});
    return result;
}
Soa3 deriveAxialCore(const Topology& t, const Soa3& target, double height) {
    Soa3 core = target;
    std::vector<uint32_t> parent(target.size());
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](uint32_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    // Each component in each Z-up band gets its own centre: left/right legs,
    // arms, torso, loose shell components are not globally shrunk to a point.
    auto bin = [&](uint32_t v) { return int64_t(std::floor(target.get(v).z / height)); };
    for (uint32_t e = 0; e < t.edgeA.size(); ++e) {
        uint32_t a = t.edgeA[e], b = t.edgeB[e];
        if (!t.meshes[t.edgeMesh[e]].active && bin(a) == bin(b)) {
            auto ra = root(a), rb = root(b);
            parent[std::max(ra, rb)] = std::min(ra, rb);
        }
    }
    std::map<uint32_t, std::pair<Vec3, uint32_t>> groups;
    for (uint32_t v = 0; v < target.size(); ++v)
        if (!t.meshes[t.vertexMesh[v]].active) {
            auto& g = groups[root(v)];
            g.first += target.get(v);
            ++g.second;
        }
    for (uint32_t v = 0; v < target.size(); ++v)
        if (!t.meshes[t.vertexMesh[v]].active) {
            auto g = groups[root(v)];
            core.set(v, g.first / double(g.second));
        }
    for (int iteration = 0; iteration < 16; ++iteration) {
        Soa3 next = core;
        for (uint32_t v = 0; v < target.size(); ++v)
            if (!t.meshes[t.vertexMesh[v]].active) {
                Vec3 avg{};
                uint32_t begin = t.neighbors.offsets[v], end = t.neighbors.offsets[v + 1];
                for (uint32_t k = begin; k < end; ++k)
                    avg += core.get(t.neighbors.ids[k]);
                if (end > begin)
                    next.set(v, core.get(v) * .5 + avg * (.5 / (end - begin)));
            }
        core = std::move(next);
    }
    // Frozen lower shells contract to the actual envelope's local axial core,
    // preserving their topology and exact target. Independent nesting checks
    // can refuse this approximation for a loose cape/skirt.
    return core;
}
Soa3 deriveInnerOffsetCore(const Topology& t, const Soa3& x, double offset) {
    Soa3 result = x;
    Bvh tree;
    tree.build(t, x, false);
    BodyWinding winding(t,x,tree);
    for (uint32_t v = 0; v < x.size(); ++v) {
        const auto& range = t.meshes[t.vertexMesh[v]];
        if (range.active)
            continue;
        Vec3 origin = x.get(v), normal{};
        double clothDistance = .15;
        Aabb local;
        local.add(origin);
        local = local.expanded(.15);
        tree.query(
            local,
            [&](uint32_t f) {
                if (!t.meshes[t.faceMesh[f]].active)
                    return;
                auto tri = t.face(f);
                clothDistance = std::min(
                    clothDistance,
                    length(origin -
                           closestTriangle(origin, x.get(tri[0]), x.get(tri[1]), x.get(tri[2])).point));
            },
            true);
        double regionalWeight = std::max(0., 1 - clothDistance / .15);
        if (regionalWeight == 0)
            continue;
        for (uint32_t k = t.faces.offsets[v]; k < t.faces.offsets[v + 1]; ++k) {
            auto f = t.face(t.faces.ids[k]);
            normal += cross(x.get(f[1]) - x.get(f[0]), x.get(f[2]) - x.get(f[0]));
        }
        normal = unit(normal);
        if (range.solid) {
            Vec3 direction = -normal;
            double reach = .5;
            Aabb query;
            query.add(origin);
            query.add(origin + direction * .5);
            tree.query(query.expanded(1e-8), [&](uint32_t f) {
                if (t.faceMesh[f] != t.vertexMesh[v])
                    return;
                auto tri = t.face(f);
                for (auto id : tri)
                    if (id == v)
                        return;
                Vec3 a = x.get(tri[0]), e = x.get(tri[1]) - a, g = x.get(tri[2]) - a, h = cross(direction, g);
                double determinant = dot(e, h);
                if (std::abs(determinant) < 1e-15)
                    return;
                Vec3 s = origin - a;
                double u = dot(s, h) / determinant;
                Vec3 q = cross(s, e);
                double w = dot(direction, q) / determinant, d = dot(g, q) / determinant;
                if (u >= -1e-9 && w >= -1e-9 && u + w <= 1 + 1e-9 && d > 1e-6)
                    reach = std::min(reach, d);
            });
            // Adaptive thickness clamp per vertex; full-surface validation can
            // still reject concave offsets. Never assume manifoldness from it.
            double distance = std::min(offset * regionalWeight, reach * .35);
            Vec3 proposed = origin + direction * distance;
            // A concave vertex's averaged normal can point outside the solid.
            // Reduce its local proposal; unchanged distant boundary is allowed.
            // This is a construction heuristic; owned full-surface/containment
            // checks accept the complete proxy, and independent checks observe.
            for (uint32_t retry = 0; retry < 10 && !winding.inside(proposed, t.vertexMesh[v]); ++retry) {
                distance *= .5;
                proposed = origin + direction * distance;
            }
            if (!winding.inside(proposed, t.vertexMesh[v]))
                proposed = origin;
            result.set(v, proposed);
        } else {
            // Frozen shell uses its actual envelope -> nearest body surface
            // correspondence. This is a private mesh cage approximation, not
            // an index-wise interpolation between unrelated body meshes.
            double best = 1e100;
            Vec3 core = origin;
            Aabb query;
            query.add(origin);
            query = query.expanded(.5);
            tree.query(query, [&](uint32_t f) {
                if (!t.meshes[t.faceMesh[f]].solid)
                    return;
                auto ids = t.face(f);
                auto cp = closestTriangle(origin, x.get(ids[0]), x.get(ids[1]), x.get(ids[2]));
                double d = length(origin - cp.point);
                if (d < best) {
                    best = d;
                    Vec3 n = unit(cross(x.get(ids[1]) - x.get(ids[0]), x.get(ids[2]) - x.get(ids[0])));
                    core = cp.point - n * offset;
                }
            });
            result.set(v, core);
        }
    }
    return result;
}
} // namespace SansarClothFit
