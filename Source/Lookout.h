#pragma once
#include "Shared.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace ocean {
// Conservative one-metre upper envelope of the entire scene. A horizontal
// distance transform creates a gradual ramp before a free camera meets a
// vertical cliff. This is deliberately independent of wetness or the tide.
struct Lookout {
    static constexpr int W=256,H=592,X0=-120,Z0=-310;
    std::vector<float> floor;
    Lookout():floor(W*H,-32.f){}
    void add(float x,float y,float z,float radius=0) {
        const int z1=std::max(0,int(std::floor(z-radius))-Z0);
        const int z2=std::min(H-1,int(std::ceil(z+radius))-Z0);
        const int x1=std::max(0,int(std::floor(x-radius))-X0);
        const int x2=std::min(W-1,int(std::ceil(x+radius))-X0);
        for(int k=z1;k<=z2;k++)for(int j=x1;j<=x2;j++)
            floor[k*W+j]=std::max(floor[k*W+j],y+1.6f);
    }
    void fromRocks(const LandVertex* v,const uint32_t* ix,size_t count){
        for(size_t i=0;i<count;i+=3){
            const auto a=v[ix[i]].p,b=v[ix[i+1]].p,c=v[ix[i+2]].p;
            float4 l=simd::min(simd::min(a,b),c),r=simd::max(simd::max(a,b),c);
            if(r.y>1.f)add((l.x+r.x)*.5f,r.y,(l.z+r.z)*.5f,.5f*std::max(r.x-l.x,r.z-l.z));
        }
    }
    void build(){
        auto ramp=[&](int i,int j){floor[i]=std::max(floor[i],floor[j]-1.04f);};
        for(int i=0;i<H;i++){
            int n=i*W;
            for(int j=n+1;j<n+W;j++)ramp(j,j-1);
            for(int j=n+W-2;j>=n;j--)ramp(j,j+1);
        }
        for(int j=W;j<W*H;j++)ramp(j,j-W);
        for(int j=W*(H-1)-1;j>=0;j--)ramp(j,j+W);
    }
    float height(float x,float z)const{
        x-=X0;z-=Z0;
        if(x<0||x>=W-1||z<0||z>=H-1)return -32.f;
        int a=int(x)+int(z)*W;
        float u=x-int(x),v=z-int(z);
        return (1-v)*((1-u)*floor[a]+u*floor[a+1])+v*((1-u)*floor[a+W]+u*floor[a+W+1]);
    }
    float3 safeEye(float3 e,float waterClearance)const{
        float bound=std::max(waterClearance,height(e.x,e.z));
        float skirt=std::max(0.f,1.5f-std::abs(bound-e.y));
        e.y=std::max(e.y,bound)+skirt*skirt/6.f;
        return e;
    }
};
}
