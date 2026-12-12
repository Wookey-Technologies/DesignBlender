// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Topology.h"
#include <iomanip>
#include <map>
#include <sstream>

namespace SansarClothFit {
// Diagnostic only, after refusal. A planar authored opening supplies the plane;
// no anatomy, global up axis, alignment, collider change or admission decision.
inline std::string placementSizeHint(const Topology& t,const Soa3& placed,const Soa3& rest,
    const std::vector<std::array<Vec3,3>>& panels={},const std::vector<TriangleChart>& charts={}) {
    std::vector<std::vector<uint32_t>> boundary(placed.size());
    for(uint32_t e=0;e<t.edgeA.size();++e)if(t.meshes[t.edgeMesh[e]].active&&t.edgeOpp1[e]==invalidId){
        boundary[t.edgeA[e]].push_back(t.edgeB[e]);boundary[t.edgeB[e]].push_back(t.edgeA[e]);}
    std::vector<uint8_t> seen(placed.size());double largestDeficit=0,openingLength=0,sectionLength=0;uint64_t cutWork=0;
    for(uint32_t start=0;start<boundary.size();++start)if(!seen[start]&&boundary[start].size()==2){
        std::vector<uint32_t> loop;uint32_t previous=invalidId,v=start;
        do{if(seen[v]||boundary[v].size()!=2)break;seen[v]=1;loop.push_back(v);
            auto next=boundary[v][0]==previous?boundary[v][1]:boundary[v][0];previous=v;v=next;
        }while(v!=start);
        if(v!=start||loop.size()<3)continue;
        Vec3 center{},normal{};double materialLength=0,radius=0;
        for(auto id:loop)center+=placed.get(id)/double(loop.size());
        for(size_t i=0;i<loop.size();++i){auto a=loop[i],b=loop[(i+1)%loop.size()];
            normal+=cross(placed.get(a)-center,placed.get(b)-center);radius=std::max(radius,length(placed.get(a)-center));
            double edgeLength=length(rest.get(a)-rest.get(b));
            for(uint32_t j=t.faces.offsets[a];j<t.faces.offsets[a+1];++j){auto f=t.faces.ids[j];auto face=t.face(f);unsigned ca=0,cb=0;
                while(ca<3&&face[ca]!=a)++ca;while(cb<3&&face[cb]!=b)++cb;if(ca==3||cb==3)continue;
                if(f<charts.size()&&length(charts[f].metric[1]-charts[f].metric[0])>0)edgeLength=length(charts[f].metric[ca]-charts[f].metric[cb]);
                else if(f<panels.size())edgeLength=length(panels[f][ca]-panels[f][cb]);break;}
            materialLength+=edgeLength;}
        if(length(normal)<1e-10||radius<1e-5)continue;normal=unit(normal);
        bool planar=true;for(auto id:loop)if(std::abs(dot(placed.get(id)-center,normal))>.02*radius)planar=false;
        if(!planar)continue;
        // Bound optional diagnostic work even for garments with many openings.
        if(cutWork+t.faceA.size()>8000000)break;cutWork+=t.faceA.size();
        Vec3 axis=unit(placed.get(loop[0])-center),other=unit(cross(normal,axis));
        // Cut the exact body, joining segments by body-edge identity. Detached
        // regions stay separate; only a closed section containing this opening
        // center can supply a circumference comparison.
        using Edge=std::pair<uint32_t,uint32_t>;
        std::map<Edge,uint32_t> nodes;std::vector<Vec3> points;std::vector<std::vector<uint32_t>> adjacent;
        auto node=[&](uint32_t a,uint32_t b,Vec3 p){Edge key=std::minmax(a,b);auto found=nodes.find(key);
            if(found!=nodes.end())return found->second;auto id=uint32_t(points.size());nodes.emplace(key,id);points.push_back(p);adjacent.emplace_back();return id;};
        for(uint32_t f=0;f<t.faceA.size();++f)if(!t.meshes[t.faceMesh[f]].active&&t.meshes[t.faceMesh[f]].solid){auto face=t.face(f);
            std::vector<uint32_t> cuts;
            for(unsigned k=0;k<3;++k){auto a=face[k],b=face[(k+1)%3];auto pa=placed.get(a),pb=placed.get(b);
                double da=dot(pa-center,normal)-1e-8,db=dot(pb-center,normal)-1e-8;
                if((da<=0&&db>0)||(db<=0&&da>0))cuts.push_back(node(a,b,pa+(pb-pa)*(da/(da-db))));}
            if(cuts.size()==2){adjacent[cuts[0]].push_back(cuts[1]);adjacent[cuts[1]].push_back(cuts[0]);}}
        std::vector<uint8_t> visited(points.size());
        for(uint32_t first=0;first<points.size();++first)if(!visited[first]&&adjacent[first].size()==2){
            uint32_t prior=invalidId,current=first;double circumference=0;bool contains=false,closed=true;
            do{if(visited[current]||adjacent[current].size()!=2){closed=false;break;}visited[current]=1;
                auto next=adjacent[current][0]==prior?adjacent[current][1]:adjacent[current][0];
                auto a=points[current]-center,b=points[next]-center;circumference+=length(b-a);
                double ay=dot(a,other),by=dot(b,other);
                if((ay>0)!=(by>0)){double x=dot(a,axis)+(dot(b-a,axis))*(-ay)/(by-ay);if(x>0)contains=!contains;}
                prior=current;current=next;
            }while(current!=first);
            const double deficit=circumference-materialLength;
            if(closed&&contains&&circumference>materialLength*1.25&&deficit>.05&&deficit>largestDeficit){
                largestDeficit=deficit;openingLength=materialLength;sectionLength=circumference;}
        }
    }
    if(largestDeficit==0)return {};
    std::ostringstream out;out<<std::fixed<<std::setprecision(1)
        <<"At this placement, a garment opening has "<<openingLength*100<<" cm rest circumference versus "
        <<sectionLength*100<<" cm around the exact body section (~"<<largestDeficit*100
        <<" cm smaller before ease). Scale it up or choose a larger size. ";return out.str();
}
} // namespace SansarClothFit
