#pragma once
#include "Common.h"
kernel void packSea(constant Frame& f [[buffer(0)]], device half *out [[buffer(5)]],
        texture2d<half,access::read> local [[texture(0)]], texture2d<half,access::read> drive [[texture(1)]],
        texture2d<float,access::read> bed [[texture(2)]], uint2 p [[thread_position_in_grid]]) {
    uint2 index=p+(GRID-FORECAST_N)/2;
    float4 fluid=float4(local.read(index)), impulse=float4(drive.read(index)), reef=bed.read(index);
    uint i=p.x+p.y*FORECAST_N,k=FORECAST_N*FORECAST_N;
    out[i]=half(.5f*(fluid.x-f.clock.z));
    out[i+k]=half(fluid.y*.35f);out[i+k*2]=half(fluid.z*.35f);
    out[i+k*3]=half(.25f*fluid.w);
    out[i+k*4]=half(clamp(.32f*reef.y,-1.f,1.f));
    out[i+k*5]=half(impulse.x);
    out[i+k*6]=half(clamp(.4f*impulse.z,-1.f,1.f));
    out[i+k*7]=half(impactTarget(impulse,fluid,reef,f.clock.z));
}
// Sum the local impact field in camera space, independently of the
// visible particle budget. Only four scalars are read by the audio mixer.
kernel void listenSurf(constant Frame& f [[buffer(0)]],device float4* meter [[buffer(9)]],
                       texture2d<half,access::read> local [[texture(0)]],
                       texture2d<half,access::read> impulses [[texture(1)]],
                       texture2d<float,access::read> state [[texture(2)]],
                       uint i [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
                       uint group [[simdgroup_index_in_threadgroup]],uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float4 sums[32];
    float4 e=0;
    // 0.5 m quadrature on the central 48 m near-shore square.
    for(uint j=i;j<96u*96u;j+=256){
        uint2 xy=uint2(j%96u,j/96u)*2+(GRID/2-96);
        float4 drive=float4(impulses.read(xy));
        if(drive.x<.003f&&drive.y<.003f)continue;
        float4 fluid=float4(local.read(xy));
        float2 xz=fromUV((float2(xy)+.5f)/GRID);
        float3 d=float3(xz.x,fluid.x,xz.y)-f.eye.xyz;
        float r2=dot(d,d);
        float s=dot(d,f.right.xyz)*rsqrt(.1f+r2);
        float k=smoothstep(.02f,.27f,fluid.w)/(1.f+.00091f*r2);
        float hit=k*sq(min(1.25f,drive.y)),wash=k*sq(drive.x);
        e+=float4(hit,wash,s*hit,s*wash);
    }
    float4 g=simd_sum(e);
    if(lane==0)sums[group]=g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(i==0){
        e=0;
        for(uint j=0;j<groups;j++)e+=sums[j];
        float pressure=1.f-exp(-.027f*e.x);
        float foam=1.f-exp(-.0078f*e.y);
        float azimuth=(e.z+.18f*e.w)/(.01f+e.x+.18f*e.y);
        *meter=float4(pressure,foam,clamp(azimuth,-1.f,1.f),e.x);
        // Fixed observation cell. Sample the exact conserved state, before
        // interpolation, surface displacement and the artistic foam layer.
        uint2 cell=uint2(GAUGE_X,GAUGE_Z);
        float2 xz=fromUV((float2(cell)+.5f)/GRID);
        float4 b=state.read(cell);
        float4 clip=f.viewProj*float4(xz.x,b.w,xz.y,1);
        meter[1]=b;
        float2 marker=clip.w>.2f?float2(.5,-.5)*clip.xy/clip.w+.5f:float2(-1);
        meter[2]=float4(marker,0,0);
    }
}
// GPU compaction & spawning. Counts double as the indirect arguments for
// the next spray draw. No CPU counter read is required during simulation.
struct DrawArgs {
    uint vertices;
    atomic_uint live;
    uint vertexStart;
    uint base;
};
kernel void resetDrops(device DrawArgs& args [[buffer(1)]]){
    args.vertices=4;atomic_store_explicit(&args.live,0,memory_order_relaxed);args.vertexStart=0;args.base=0;
}
// Reserve one contiguous block per active SIMD group, including partial
// groups after rejection. Avoid a contended atomic for every droplet.
inline uint reserveDrops(device DrawArgs& args,uint count){
    uint total=simd_sum(count);
    uint local=simd_prefix_exclusive_sum(count);
    uint first=0;
    if(simd_is_first() && total)
        first=atomic_fetch_add_explicit(&args.live,total,memory_order_relaxed);
    return simd_broadcast_first(first)+local;
}
kernel void limitDrops(device DrawArgs& args [[buffer(1)]]){
    atomic_fetch_min_explicit(&args.live,SPRAY_CAP,memory_order_relaxed);
}
kernel void advanceDrops(constant Frame& f [[buffer(0)]],device DrawArgs& args [[buffer(1)]],
                        device Particle* dst [[buffer(2)]],device DrawArgs& oldArgs [[buffer(3)]],
                        device const Particle* src [[buffer(4)]],
                        texture2d<half> local [[texture(0)]],texture2d<float> bed [[texture(1)]],
                        uint i [[thread_position_in_grid]]){
    if(i>=atomic_load_explicit(&oldArgs.live,memory_order_relaxed))return;
    float dt=f.clock.y;
    Particle drop=src[i];drop.posLife.w-=dt;
    if(drop.posLife.w<=0)return;
    bool sheet=drop.velSize.w<-.88f;
    bool mist=drop.velSize.w<0 && !sheet;
    float3 pos=drop.posLife.xyz;
    float3 prev=drop.velSize.xyz;
    float3 air=float3(2.55f,.36f,-1.12f)*f.params.z*f.atmosphere.y;
    float drag=mist?1.89f:.44f;
    float3 v=mix(prev,air,dt*drag);
    v.y-=dt*(mist?5.6f:GRAV);
    pos+=(prev+v)*(.5f*dt);
    float2 uv=toUV(pos.xz);
    float water=float(local.sample(linearEdge,uv,level(0)).x);
    if(pos.y<water-.14f && v.y<=0)return;
    float4 rock=bed.sample(linearEdge,uv,level(0));
    float vn=dot(rock.zw,v.xz);
    if(rock.y<0.f && vn<0 && pos.y<3.f){
        v.xz-=1.26f*vn*rock.zw;
        v.y+=min(3.f,-vn*.9f);
    }
    drop.posLife.xyz=pos;
    drop.velSize.xyz=v;
    if(mist)drop.velSize.w-=dt*.133f;
    if(sheet)drop.velSize.w-=dt*.11f;
    uint index=reserveDrops(args,1u);
    if(index<SPRAY_CAP)dst[index]=drop;
}
// Reduce births as the pool fills, so a single breaker cannot reserve
// every remaining slot before distant cells get their turn.
inline float availableDrops(device DrawArgs& oldArgs){
    float pressure=float(atomic_load_explicit(&oldArgs.live,memory_order_relaxed))/float(SPRAY_CAP);
    return 1.f-.966f*smoothstep(.68f,.988f,pressure);
}
kernel void burst(constant Frame& f [[buffer(0)]],device DrawArgs& args [[buffer(1)]],
                  device Particle* dst [[buffer(2)]],device DrawArgs& oldArgs [[buffer(3)]],
                  texture2d<half,access::read> local [[texture(0)]],
                  texture2d<half,access::read> drive [[texture(1)]],
                  texture2d<float,access::read> bed [[texture(2)]],texture2d<half> forecast [[texture(3)]],uint2 p [[thread_position_in_grid]]){
    float2 xz=fromUV((float2(p)+.5f)/GRID);
    float4 impulse=float4(drive.read(p));
    float4 reef=bed.read(p);
    float4 fluid=float4(local.read(p));
    float2 vel=fluid.yz;
    float press=max(0.f,-dot(reef.zw,vel));
    float2 forces=sourceStrength(impulse,fluid,reef,f.clock.z);
    float wave=forces.x, strike=forces.y;
    float2 fuv=xz/(FORECAST_N*DX)+.5f;
    float trust=f.screen.w*(1-smoothstep(.425f,.49f,max(abs(fuv.x-.5),abs(fuv.y-.5))));
    float next=float(forecast.sample(linearEdge,fuv,level(0)).r)*trust;
    float lead=saturate(next-max(wave,strike)*.52f);
    float near=1-smoothstep(12.f,34.f,length(xz));
    float amount=(wave*2.18+strike*3.5+.13*impulse.w+1.8*lead)*near*f.params.y*smoothstep(.025f,.67f,fluid.w);
    if(amount<.008)return;
    uint seed=uint(p.x+p.y*GRID)*176831u+f.mode.y*9539u;
    uint num=min(36u,uint(amount*availableDrops(oldArgs)*f.clock.y*60.f+rand1(seed)));
    uint first=reserveDrops(args,num);
    float2 dir=unit2(vel);
    for(uint j=0;j<num && first+j<SPRAY_CAP;j++){
        seed+=1251;
        float r0=rand1(seed),r1=rand1(seed+1),r2=rand1(seed+2),r3=rand1(seed+3);
        bool mist=r2<.125f+.15*lead;
        float2 jitter=float2(r0,r1)*2-1;
        bool spraySheet=r2>.865f && (wave>.38||strike>.31);
        float2 horizontal=dir*(.72f+3.55f*wave)+jitter*(.88f+strike*1.99f)+reef.zw*(strike*2.62);
        float lift=(.83+wave*2.62+strike*4.19+.42*press+1.1*lead)*(.47+.70*r3);
        float2 start=xz+(.157f+wave*.17f)*jitter+dir*wave*.38;
        float y=fluid.x+.088+rand1(seed+11)*.44*wave;
        float life=(.49f+r3*.76f)*(mist?1.01f:1.12f);
        float size=mist?-(.041+.14*min(1.f,r2*6.9)):.003+.016*sq(rand1(seed+6));
        if(spraySheet){
            size=-1.0f-(.014f+.079f*rand1(seed+9));life=.22f+.26f*r3;
            lift*=.83f;
        }
        Particle sp={float4(start.x,y,start.y,life),float4(horizontal.x,lift,horizontal.y,size)};
        dst[first+j]=sp;
    }
}
// Droplets shed from overhangs. Seed on the actual rock surface so that
// gravity takes over at the end of the same path traced by the water film.
kernel void shedDrops(constant Frame& f [[buffer(0)]],device DrawArgs& args [[buffer(1)]],
                      device Particle* dst [[buffer(2)]],device DrawArgs& oldArgs [[buffer(3)]],
                      device const DrainCell* cells [[buffer(4)]],device const half4* film [[buffer(9)]],
                      texture2d<half> local [[texture(0)]],uint i [[thread_position_in_grid]]){
    float loss=float(film[i].w);
    if(loss<.21f)return;
    uint seed=i*342367u+f.mode.y*182591u;
    float chance=min(.8f,loss*f.clock.y*1.98f*f.params.y);
    if(rand1(seed)>chance*availableDrops(oldArgs))return;
    DrainCell rim=cells[i];
    float3 N=rim.normalShed.xyz;
    float3 p=rim.positionRate.xyz+N*.041f;
    float water=float(local.sample(linearEdge,toUV(p.xz),level(0)).x);
    if(water>p.y-.12f)return;
    float2 jitter=float2(rand1(seed+1),rand1(seed+2))-.5f;
    float2 v=N.xz*(.23f+.63f*rand1(seed+3))+jitter*.53f;
    float fall=.89f+2.1f*rand1(seed+4);
    float size=.0036f+rand1(seed+5)*.009f;
    Particle sp={float4(p,.86f),float4(v.x,-fall,v.y,size)};
    uint idx=reserveDrops(args,1u);
    if(idx<SPRAY_CAP)dst[idx]=sp;
}
struct SprayOut{
    float4 pos [[position]];
    float2 uv;
    float4 data;
    float2 seed;
};
vertex SprayOut sprayVert(uint v [[vertex_id]],uint i [[instance_id]],constant Frame& f [[buffer(0)]],
                           device const Particle* drops [[buffer(1)]]){
    Particle d=drops[i];float3 p=d.posLife.xyz,vel=d.velSize.xyz;
    float2 corner=float2(v&1,v>>1)*2-1;
    float2 screenVel=float2(dot(f.right.xyz,vel),dot(f.up.xyz,vel));
    float2 a=unit2(screenVel),b=float2(-a.y,a.x);
    float z=dot(f.forward.xyz,p-f.eye.xyz);
    float px=2*f.eye.w*max(0.f,z)/f.screen.y;
    float radius=abs(d.velSize.w);
    bool sheet=d.velSize.w<-.88f;
    if(sheet)radius-=1;
    bool mist=d.velSize.w<0 && !sheet;
    float width=mist?radius:max(.75f*px,radius);
    float len=mist?width*1.62f:width+min(.079f,.0068f*length(screenVel));
    if(sheet){
        width=radius;
        len=width+min(.34f,.042f*length(screenVel));
    }
    float2 off=corner.x*width*b+corner.y*len*a;
    float3 pos=p+off.x*f.right.xyz+off.y*f.up.xyz;
    float fade=smoothstep(.0f,.36f,d.posLife.w)*(1-smoothstep(65.f,190.f,z));
    float opacity=fade*(mist?.044f*smoothstep(-1.f,3.f,vel.y)*min(1.f,.14f/width):.62f*saturate(radius/max(.001f,width)));
    if(sheet)opacity=.346f*fade;
    float2 seed=(d.posLife.ww+float2(.43,.23))*float2(.18,-.31);
    return {f.viewProj*float4(pos,1),corner,float4(opacity,sheet?2.f:float(mist),p.y,vel.y),seed};
}
fragment half4 sprayFrag(SprayOut in [[stage_in]], constant Frame& f [[buffer(0)]],
                         texture2d<half> lace [[texture(0)]]){
    float2 p=in.uv;
    float r=dot(p,p);
    float factor=1-smoothstep(.015,1.f,r);
    bool mist=in.data.y>.5, sheet=in.data.y>1.5;
    float density=mist?factor*factor*(.04f+float(lace.sample(trilinear,p*.24+in.seed).g)*1.54f):factor;
    if(sheet){
        float2 uv=p*float2(.154,.18)+in.seed;
        float2 holes=float2(lace.sample(trilinear,uv).rg);
        density=factor*saturate(.19+holes.x*1.19+holes.y*.65);
    }
    float alpha=density*in.data.x;
    float brightness=(mist?.91f:1.26f)*(.64f+.36f*f.sun.w);
    float3 water=mix(float3(1.14,.8,.61),float3(.95,.99,1),f.sun.w)*brightness;
    water*=mix(float3(1),float3(.58,.71,.80),f.atmosphere.x);
    return half4(half3(water*alpha),half(alpha));
}
