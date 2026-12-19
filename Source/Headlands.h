#pragma once
#include "Lookout.h"
#include <array>
#include <map>

namespace ocean {
// Deterministic wind-swept ground cover, palms and open-sided pavilions.
// Scatter on the actual upward-facing triangles. Small batches are rejected
// on the CPU when the camera looks down at the foam or out to sea.
struct PropBatch {
    float3 center;
    float radius;
    unsigned first,count;
    bool visible(const Frame& f)const{
        float3 v=center-f.eye.xyz;
        float z=simd::dot(f.forward.xyz,v);
        if(z < -radius)return false;
        float tanY=f.eye.w,tanX=f.eye.w*f.forward.w;
        float pad=radius*sqrtf(1.f+std::max(tanX*tanX,tanY*tanY));
        return fabsf(simd::dot(v,f.right.xyz))<z*tanX+pad &&
               fabsf(simd::dot(v,f.up.xyz))<z*tanY+pad;
    }
};
// Reorder the opaque index buffer once, keeping all triangle winding and
// vertex numbers. Finer groups in the bay are useful during close-ups.
// These bounds only cull raster draws. Ray queries still see the whole BLAS.
inline std::vector<PropBatch> groupTerrain(const LandVertex* v,uint32_t* idx,size_t n){
    struct Bin {std::vector<uint32_t> list;float3 lo,hi;};
    std::map<int,Bin> groups;
    int prev=-1; Bin* current=nullptr;
    for(unsigned i=0;i<n;i+=3){
        float3 p=v[idx[i]].p.xyz;
        bool detail=std::max(fabsf(p.x),fabsf(p.z))<34.f;
        float inv=detail?1.f/5.4f:1.f/22.f;
        int key=int(floorf(p.x*inv)+32)+
                int(floorf(p.y*inv)+32)*64+int(floorf(p.z*inv)+32)*4096+int(detail)*262144;
        if(key!=prev){
            current=&groups[key];
            if(current->list.empty()){current->lo=current->hi=p;}
            prev=key;
        }
        for(int j=0;j<3;j++){
            auto x=idx[i+j];auto point=v[x].p.xyz;
            current->list.push_back(x);
            current->lo=simd::min(current->lo,point);current->hi=simd::max(current->hi,point);
        }
    }
    std::vector<PropBatch> result;
    unsigned at=0;
    for(auto& pair:groups){
        auto& g=pair.second;
        auto len=unsigned(g.list.size());
        std::copy(g.list.begin(),g.list.end(),idx+at);
        result.push_back({(g.hi+g.lo)*.5f,simd::length(g.hi-g.lo)*.5f+.1f,at,len});at+=len;
    }
    return result;
}
struct Headlands {
    using List=std::vector<CoastProp>;
    std::map<int,List> bins;
    List *active=nullptr;
    uint32_t seed=4632;
    inline static constexpr float tau=6.2831853f;
    inline static constexpr float3 up{0,1,0};
    float rnd(){
        seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
        return float(seed>>8)*(1.f/16777216.f);
    }
    float3 radial(float a){return {cosf(a),0,sinf(a)};}
    void block(float3 p){active=&bins[int(floorf(p.x/25))+64*int(floorf(p.z/25))];}
    void tri(float3 a,float3 b,float3 c,float3 color,float kind=0,float wind=0){
        float4 mat=simd::make_float4(color,wind);
        for(float3 p:{a,b,c})active->push_back({simd::make_float4(p,kind),mat});
    }
    void quad(float3 a,float3 b,float3 c,float3 d,float3 tint,float kind=0,float wind=0){
        tri(a,b,c,tint,kind,wind);tri(a,c,d,tint,kind,wind);
    }
    void box(float3 c,float3 half,float3 color){
        float3 x={half.x,0,0},y={0,half.y,0},z={0,0,half.z};
        quad(c-x+y-z,c-x+y+z,c+x+y+z,c+x+y-z,color);
        quad(c-x-y+z,c-x-y-z,c+x-y-z,c+x-y+z,color*.41f);
        quad(c-x-y-z,c-x+y-z,c+x+y-z,c+x-y-z,color);
        quad(c+x-y+z,c+x+y+z,c-x+y+z,c-x-y+z,color);
        quad(c-x-y-z,c-x-y+z,c-x+y+z,c-x+y-z,color*.84f);
        quad(c+x-y+z,c+x-y-z,c+x+y-z,c+x+y+z,color*.84f);
    }
    void pole(float3 a,float3 b,float r,float t,float3 tint,int sides=5){
        auto axis=simd::normalize(b-a);
        auto u=simd::normalize(simd::cross(axis,fabsf(axis.y)>.93f?float3{1,0,0}:up));
        auto v=simd::cross(axis,u);
        float3 p=u;
        for(int j=1;j<=sides;j++){
            float th=tau*j/sides;
            float3 q=u*cosf(th)+v*sinf(th);
            quad(a+p*r,a+q*r,b+q*t,b+p*t,tint);
            p=q;
        }
    }
    void palm(float3 root,float height,Lookout& limit) {
        float3 bend=radial(rnd()*tau)*height*(.06f+.12f*rnd());
        float3 crown=root+bend+up*height;
        float3 a=root-up*.43f;
        block(root);
        for(int j=1;j<=7;j++){
            float u=j/7.f;
            auto p=root+bend*sqrtf(u)+up*height*u;
            pole(a,p,height*(.026f-.012f*u),height*(.024f-.012f*u),float3{.173f,.104f,.059f}*(.51f+rnd()*.55f));
            a=p;
        }
        limit.add(crown.x,crown.y+1.5f,crown.z,height*.41f);
        float spin=rnd()*tau;
        for(int j=0;j<17;j++){
            auto branch=radial(spin+j*2.4f+rnd()*.2f);
            auto side=simd::cross(branch,up);
            float rise=.09f+.41f*j/17.f;
            float len=height*(.374f+.148f*rnd());
            float bendY=height*(.36f+.15f*rnd());
            float3 hue=float3{.075,.099,.025}*(.44f+rnd()*.83f);
            float3 pos=crown,edge=crown;
            for(int k=1;k<=7;k++){
                float r=k/7.f;
                float3 b=crown+branch*(len*r)+up*(height*rise*r-bendY*r*r);
                float3 wd=side*(.119f*len*sqrtf(sinf(r*3.13f)));
                quad(pos,edge,b+wd,b-wd,hue*(.85f+.21f*r),2,.024f+r*.135f);
                pos=b-wd;edge=b+wd;
            }
        }
    }
    void bush(float3 root,float r,bool tree,Lookout& limit){
        float3 top=root+up*r*(tree?.84f:.073f);
        float stretch=.92f+rnd()*.41f;
        float offset=rnd()*.47f;
        float3 tint=float3{.074,.097,.022}*float3{.62f+rnd()*.63f,.69f+rnd()*.49f,.71f+rnd()*.53f};
        float3 bark={.073,.041,.024};
        block(root);
        if(tree){
            pole(root-up*.38f,top,.085f*r,.04f*r,bark,4);
            for(int k=0;k<4;k++)pole(root+up*(r*.54f),
                top+radial(k*1.571f)*(.49f*r),.038f*r,.02f*r,bark,3);
        }
        int count=tree?36:19;
        limit.add(top.x,top.y+r,top.z,r*.9f);
        float shift=rnd()*tau;
        for(int j=0;j<count;j++){
            float y=(j+.5f)/count;
            float angle=shift+j*2.4f;
            float3 norm=radial(angle)*sqrtf(1-y*y)+up*y;
            float3 p=top+norm*float3{stretch,.81f+offset,1.1f}*r*(.39f+.58f*rnd());
            float3 u=radial(angle+1.57f);
            float3 v=simd::normalize(simd::cross(u,norm)+up*(1.2f*rnd()));
            float s=r*(.23f+.45f*rnd());
            u*=s;v*=s*(.71f+rnd()*.46f);
            float gain=.32f+.45f*y+.47f*rnd()+.24f*std::max(-norm.x,0.f);
            quad(p-u-v,p+u-v,p+u+v,p-u+v,tint*gain,1.f,.028f+.057f*rnd());
        }
    }
    void pavilion(float3 base,float scale,float3 tile,Lookout& limit){
        block(base);
        auto p=[&](float x,float y,float z){return base+float3{x,y,z}*scale;};
        float3 wood={.102,.056,.031};
        float3 stone={.31,.258,.17};
        float3 plaster={.77,.703,.54};
        box(p(0,-.24,0),float3{3.85,.29,2.38}*scale,stone);
        box(p(0,0,0),float3{3.98,.105,2.54}*scale,plaster*.94f);
        box(p(.49,.88,-.74),float3{2.63,.899,1.14}*scale,plaster*.38f);
        for(float x:{-3.45f,-1.15f,1.15f,3.45f})for(float z:{-2.f,2.f}){
            box(p(x,1.28,z),float3{.085,1.29,.085}*scale,wood);
            box(p(x,-3,z),float3{.19,3,.19}*scale,stone*.39f);
        }
        box(p(0,2.36,0),float3{4.17,.095,2.81}*scale,plaster);
        box(p(0,2.21,0),float3{3.61,.121,2.21}*scale,wood);
        float3 ridge={.15,.102,.08};
        auto row=[&](float t,int i){
            float x=4.37-2.98*t,z=3.01*(1-t);
            float y=2.42+2.22f*t*(.85f+.15f*t);
            return p(i==0||i==3?-x:x,y,i<2?z:-z);
        };
        for(int j=0;j<16;j++){
            for(int i=0;i<4;i++){
                int n=(i+1)%4;
                float lo=j/16.f,hi=(j+1)/16.f;
                quad(row(lo,i),row(lo,n),row(hi,n),row(hi,i),tile*(.78f+.31f*rnd()));
            }
        }
        for(int i=0;i<4;i++)pole(row(0,i),row(1,i),.077f,.068f,ridge,4);
        pole(p(-1.67,4.65,0),p(1.67,4.65,0),.12,.12,ridge);
        limit.add(base.x,base.y+4.8f*scale,base.z,scale*4.4f);
    }
    void scatter(const LandVertex* verts,const uint32_t* indices,int n,Lookout& limit){
        float2 houses[]={{-12,-80},{-1,-91},{6.9f,-54},{-39,-165}};
        for(int i=0;i<4;i++){
            auto q=houses[i];
            float h=limit.height(q.x,q.y)-1.3f;
            pavilion({q.x,h,q.y},i==0?.96f:i==1?.83f:.91f,
                     i%2?float3{.078,.062,.057}:float3{.204,.078,.047},limit);
        }
        // Each candidate has an area weight, to avoid denser growth on the
        // finely tesselated rocks next to the shore.
        for(int i=0;i<n;i+=3){
            auto& a=verts[indices[i]];
            if(a.p.y<7 || a.p.x>49 || a.p.z>106 || a.p.z<-245)continue;
            float3 p=a.p.xyz,b=verts[indices[i+1]].p.xyz-p,c=verts[indices[i+2]].p.xyz-p;
            float3 face=simd::cross(b,c);
            if(face.y<.46f*simd::length(face))continue;
            float cover=(p.z<-36?.289f:.099f)*(.82f+.29f*sinf(p.z*.43f+p.x*.26f));
            if(rnd()>.5f*face.y*cover)continue;
            float u=rnd(),v=rnd();
            if(u+v>1){u=1-u;v=1-v;}
            p+=u*b+v*c;
            if(p.y<8.6f || (p.z>-32&&p.y<10.7f))continue;
            bool occupied=false;
            for(auto q:houses)if(fabsf(p.x-q.x)<4.55f&&fabsf(p.z-q.y)<3.24f)occupied=true;
            if(occupied)continue;
            if(rnd()<.035 && p.z>-145 && p.z<-15 && p.y>11.6f){
                palm(p,4.3f+4.43f*rnd(),limit);
            } else {
                bool tree=rnd()<.21f && p.y>9.2f;
                float r=tree?1.02f+1.24f*rnd():.51f+1.54f*rnd();
                bush(p,r,tree,limit);
            }
        }
    }
    List merge(std::vector<PropBatch>& batches){
        List result;
        size_t size=0;for(auto& k:bins)size+=k.second.size();
        result.reserve(size);
        for(auto& k:bins){
            auto& b=k.second;
            float3 lo=b.front().point.xyz,hi=lo;
            for(auto& v:b){
                lo=simd::min(lo,v.point.xyz);hi=simd::max(hi,v.point.xyz);
            }
            batches.push_back({(lo+hi)*.5f,simd::length(hi-lo)*.5f+.3f,
                               unsigned(result.size()),unsigned(b.size())});
            result.insert(result.end(),b.begin(),b.end());
        }
        return result;
    }
};
}
