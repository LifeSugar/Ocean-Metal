#pragma once
#include "Rays.h"
// A non-repeating 64 m material patch built once. It follows the real
// shelf, combining limestone, dark rock, algae and current-aligned ripples.
// Sub-grid relief affects only the optical ray, never the wet/dry solver.
kernel void depositSand(texture2d<float> bed [[texture(0)]],
                        texture2d<half> limestone [[texture(1)]],
                        texture2d<half> normal [[texture(2)]],
                        texture2d<half> volcanic [[texture(3)]],
                        texture2d<half> atlas [[texture(4)]],
                        texture2d<half,access::write> bottom [[texture(5)]],
                        uint2 px [[thread_position_in_grid]]){
    float2 p=((float2(px)+.5f)/SHELF_N-.5f)*SHELF_SPAN;
    float4 shelf=bed.sample(linearEdge,toUV(p),level(0));
    float4 field=float4(atlas.sample(trilinear,p*.054f,level(1)));
    float2 st=rot(p)*.186f+field.zw*.146f;
    float3 stone=float3(limestone.sample(trilinear,st,level(3.1f)).rgb);
    float2 slope=float2(normal.sample(trilinear,st,level(2.43f)).rg)-.5f;
    float fine=float(volcanic.sample(trilinear,p*.37f,level(3.1f)).g);
    float grain=rand1(px.x+px.y*SHELF_N);
    float4 beads=float4(atlas.sample(trilinear,p*.34f,level(2.4f)));
    float bare=fbm(p*.21f)+.34*field.w-.14f;
    float mass=smoothstep(.34f,.64f,bare+.15f*(beads.y-.51f)+.13f*(stone.g-.31f));
    mass=max(mass,1.f-smoothstep(.8f,3.4f,shelf.y));
    float dune=dot(p,float2(.881f,-.472f));
    float pattern=22.4f*dune+4.6f*noise2(p*.76f)+field.z*4.1f;
    float falloff=.19f+.81f*smoothstep(.06f,.53f,field.w);
    float3 sand=float3(.584f,.521f,.361f)*(.84f+.19f*field.z+.23f*grain+.093f*cos(pattern)*falloff);
    float3 rock=(.056f+stone*.76f)*clamp(.81f+fine*3.8f+slope.x*.39f,.41f,1.47f);
    float weed=smoothstep(.47f,.69f,field.y*.46f+beads.w*.37f+.44f*bare);
    rock*=mix(float3(.76f,.83f,.81f),float3(.167f,.293f,.131f),weed);
    float3 albedo=mix(sand,rock,mass);
    float relief=mass*(.21f+.4f*field.z+.43f*stone.g+.15f*beads.z)+.051f*falloff*sin(pattern);
    bottom.write(half4(half3(albedo),half(saturate(.07f+relief))),px);
}
// Forward refraction. Deposit energy, not color, on the local height field.
// Four bilinear weights in 12-bit fixed point let independent SIMD groups
// scatter to the same cell. The gather pass exchanges each bucket with zero.
inline void sendLight(device atomic_uint *buckets,int2 p,float power){
    if(all(p>=0) && all(p<LIGHT_N)){
        uint q=uint(power*4096.f+.5f);
        atomic_fetch_add_explicit(buckets+p.x+LIGHT_N*p.y,q,memory_order_relaxed);
    }
}
kernel void focusSun(constant Frame& f [[buffer(0)]],
                     device atomic_uint *buckets [[buffer(8)]],
                     primitive_acceleration_structure coast [[buffer(6)]],
                     texture2d_array<half> bands [[texture(0)]],
                     texture2d<half> local [[texture(1)]],
                     texture2d<float> bed [[texture(2)]],
                     texture2d_array<half> displacements [[texture(3)]],
                     texture2d<half> white [[texture(4)]],
                     uint2 p [[thread_position_in_grid]]) {
    float2 pos=((float2(p)+.5f)/PHOTON_N-.5f)*LIGHT_BOX;
    float2 uv=toUV(pos);
    float4 water=float4(local.sample(linearEdge,uv,level(0)));
    if(water.w<.04f)return;
    float2 d=float2(1.f/GRID,0);
    float2 slope=float2(local.sample(linearEdge,uv-d,level(0)).r-local.sample(linearEdge,uv+d,level(0)).r,
                        local.sample(linearEdge,uv-d.yx,level(0)).r-local.sample(linearEdge,uv+d.yx,level(0)).r)*(.5f/DX);
    float height=water.x;
    for(uint j=0;j<2;j++){
        float2 st=pos/bandScale[j];
        float3 n=float3(bands.sample(trilinear,st,j,level(j?.43f:0.f)).xyz);
        slope+=n.xy/max(n.z,.52f)*(j?1.20f:1.17f);
        height+=float(displacements.sample(trilinear,st,j,level(j?.43f:0.f)).y);
    }
    float3 N=normalize(float3(slope.x,1,slope.y));
    float3 T=refract(-f.sun.xyz,N,.7502f);
    if(T.y>=-.08f || dot(N,f.sun.xyz)<.01f)return;
    float2 path=T.xz/(-T.y);
    float depth=max(.01f,water.w+height-water.x);
    float2 guess=pos+path*depth;
    float b=bed.sample(linearEdge,toUV(guess),level(0)).x;
    depth=mix(depth,clamp(height-b,0.f,8.f),.8f);
    float2 where=pos+path*depth;
    float2 uvTarget=(where/LIGHT_BOX+.5f)*float(LIGHT_N)-.5f;
    int2 cell=int2(floor(uvTarget));
    float2 r=fract(uvTarget);
    float2 foam=float2(white.sample(linearEdge,uv,level(0)).xy);
    float visibility=exp(-1.5f*foam.y-2.1f*foam.x*f.params.x);
    if(f.mode.z && !f.mode.w && visibility>.075f){
        float3 launch=float3(pos.x,height,pos.y);
        float wallD=bed.sample(linearEdge,uv,level(0)).y;
        if(wallD<mix(13.f,5.5f,f.sun.w)){
            if(castCoast(coast,launch,f.sun.xyz,22.f,true)<22.f)return;
            if(wallD<3.f && castCoast(coast,launch,T,8.f,true)<depth/(-T.y)-.08f)return;
        }
    }
    float power=visibility*saturate(dot(N,f.sun.xyz)/max(.34f,f.sun.y));
    sendLight(buckets,cell,                   power*(1-r.x)*(1-r.y));
    sendLight(buckets,cell+int2(1,0),         power*r.x*(1-r.y));
    sendLight(buckets,cell+int2(0,1),         power*(1-r.x)*r.y);
    sendLight(buckets,cell+1,                 power*r.x*r.y);
}
kernel void collectLight(device atomic_uint *buckets [[buffer(8)]],
                          texture2d<half,access::write> illumination [[texture(0)]],
                          uint2 p [[thread_position_in_grid]]){
    uint q=atomic_exchange_explicit(buckets+p.x+LIGHT_N*p.y,0,memory_order_relaxed);
    constexpr float energyScale=float(LIGHT_N*LIGHT_N)/float(PHOTON_N*PHOTON_N)/4096.f;
    illumination.write(half4(half(min(20.f,q*energyScale)),0,0,0),p);
}
// Upper-hemisphere horizon slopes in metres. Cache them on the basin grid
// so the camera can look straight into a trough without a per-pixel march.
kernel void waveVisibility(constant Frame& f [[buffer(0)]],
                           texture2d<half> surf [[texture(0)]],
                           texture2d<half,access::write> vis [[texture(1)]],
                           uint2 p [[thread_position_in_grid]]){
    float2 uv=(float2(p)+.5f)/GRID;
    float4 near=float4(surf.read(p));
    float h=near.x,shadow=0,drain=0,ao=0;
    float2 toSun=unit2(f.sun.xz);
    float span=max(.01f,length(f.sun.xz));
    float elevation=f.sun.y/span;
    if(near.w<=.018f){ vis.write(half4(1,1,0,0),p);return; }
    for(uint i=0;i<7;i++){
        float r=.42f*exp2(float(i)*.75f);
        float2 sampleUV=uv+toSun*(r/BASIN);
        float4 v=float4(surf.sample(linearEdge,sampleUV,level(0)));
        float delta=v.x-h-r*elevation;
        shadow=max(shadow,smoothstep(-.145,.48,delta)*smoothstep(.01,.34,v.w));
    }
    // The height field has no cliffs. Compute only self-occlusion here,
    // leaving rock shadows and static rock AO to the acceleration structure.
    for(uint i=0;i<8;i++){
        float a=TAU*float(i)/8.f;
        float2 dir=float2(cos(a),sin(a));
        float ridge=0.f;
        for(int j=0;j<3;j++){
            float r=j==0?.52f:j==1?1.26f:2.85f;
            float4 v=float4(surf.sample(linearEdge,uv+dir*(r/BASIN),level(0)));
            float slope=clamp((v.x-h)/r,-1.15f,1.15f)*smoothstep(.05f,.45f,v.w);
            ridge=max(ridge,slope);
            if(j==1)drain+=slope;
        }
        ao+=ridge*rsqrt(1+ridge*ridge);
    }
    float ambient=clamp(1.f-.189*ao,.49f,1.f);
    float concave=clamp(.5+.21*drain,0.f,1.f);
    vis.write(half4(ambient,1-.92f*shadow,concave,0),p);
}
constexpr sampler lightSampler(coord::normalized,filter::linear,mip_filter::linear,address::clamp_to_edge);
inline float focusAt(texture2d<half> field,float2 xz,float mip){
    float2 uv=xz/LIGHT_BOX+.5f;
    float influence=1-smoothstep(.388f,.485f,max(abs(uv.x-.5f),abs(uv.y-.5f)));
    return mix(1.f,float(field.sample(lightSampler,uv,level(mip)).r),influence);
}
