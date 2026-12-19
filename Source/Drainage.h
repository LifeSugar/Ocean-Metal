#pragma once
#include "Shared.h"
#include <algorithm>
#include <vector>
#include <stdexcept>
namespace ocean {
// Route water between barycentric dual cells on the limestone mesh. Store
// the transpose of the graph, so the GPU only gathers and never races.
// A high power of slope concentrates the flow into natural channels.
struct Drainage {
    std::vector<DrainCell> cells{DrainCell{}};
    std::vector<Inflow> links;
    struct Edge { unsigned high,low; float weight; };
    Drainage(LandVertex* v,unsigned n,const unsigned* index,unsigned count,const float4* bed){
        for(unsigned j=0;j<n;j++){
            float3 p=v[j].p.xyz;
            v[j].n.w=0;
            if(p.y < -2.8f || p.y>5.f || fabsf(p.x)>39.f || fabsf(p.z)>39.f)continue;
            int x=int(p.x/DX+GRID*.5f),z=int(p.z/DX+GRID*.5f);
            float d=bed[x+GRID*z].y;
            if(d< -3.6f || d>2.4f)continue;
            v[j].n.w=float(cells.size());
            cells.push_back({simd::make_float4(p,0),simd::make_float4(v[j].n.xyz,0),{}});
        }
        std::vector<Edge> downhill;
        std::vector<float> area(cells.size()),weight(cells.size()),rate(cells.size());
        // Each interior edge is visited twice. Its weights are normalized
        // with the same multiplicity, including at the band boundaries.
        downhill.reserve(6*cells.size());
        for(unsigned k=0;k<count;k+=3){
            auto a=v[index[k]],b=v[index[k+1]],c=v[index[k+2]];
            if(a.n.w+b.n.w+c.n.w==0)continue;
            float dA=simd::length(simd::cross(b.p.xyz-a.p.xyz,c.p.xyz-a.p.xyz))/6.f;
            for(unsigned j=0;j<3;j++){
                unsigned i=unsigned(v[index[k+j]].n.w),to=unsigned(v[index[k+(j+1)%3]].n.w);
                if(!i)continue;
                area[i]+=dA;
                if(!to)continue;
                if(cells[i].positionRate.y<cells[to].positionRate.y)std::swap(i,to);
                float3 d=cells[i].positionRate.xyz-cells[to].positionRate.xyz;
                if(d.y<.001f)continue;
                float length=std::max(.042f,simd::length(d));
                float s=d.y/length,w=(.019f+s*s*s*s)/length;
                downhill.push_back({i,to,w});
                weight[i]+=w;
                rate[i]+=w*std::min(30.f,(.36f+2.f*s)/length);
                cells[to].row.y++;
            }
        }
        unsigned at=0;
        for(unsigned i=1;i<cells.size();i++){
            auto& c=cells[i];
            c.row.x=at;at+=c.row.y;
            float over=std::clamp((-c.normalShed.y-.24f)*1.8f,0.f,1.f);
            c.normalShed.w=weight[i]>0?.78f*over*over:1.f;
            c.positionRate.w=weight[i]>0?rate[i]/weight[i]:6.f;
            area[i]=std::max(area[i],.0012f);
        }
        links.resize(at);
        std::vector<unsigned> cursor(cells.size());
        for(auto& e:downhill){
            auto& up=cells[e.high];auto& low=cells[e.low];
            float share=e.weight/weight[e.high]*(1-up.normalShed.w);
            float delta=share*area[e.high]/area[e.low];
            links[low.row.x+cursor[e.low]++]={e.high,delta,up.positionRate.w};
        }
        // Integrated incoming volume plus the detached fraction must equal
        // the outgoing volume at every source, independently of time step.
        std::vector<double> check(cells.size());
        for(unsigned i=1;i<cells.size();i++){
            auto r=cells[i].row;
            if(r.y!=cursor[i])throw std::runtime_error("Runoff graph row");
            for(unsigned j=r.x;j<r.x+r.y;j++)check[links[j].src]+=double(links[j].weight)*area[i];
        }
        for(unsigned i=1;i<cells.size();i++){
            double residual=check[i]/area[i]+cells[i].normalShed.w-1.;
            if(std::abs(residual)>1e-5)throw std::runtime_error("Runoff graph conservation");
        }
    }
};
}
