#pragma once
#include "Common.h"
// A periodic 3D tropical weather field. Integrate two lighting directions
// once on the GPU, then sample the HDR sky in both the view and reflection.
// The elevation coordinate is quadratic, concentrating detail at the horizon.
inline float densityNoise(float3 coord,int n) {
    float3 p=coord*float3(n,n,.126*n);
    int3 g=int3(floor(p));
    float3 r=fract(p);r=r*r*(3.f-2.f*r);
    auto row=[&](int z,int y){
        uint h=uint((g.y+y+n*32)%n)*20063u+uint(g.z+z)*57241u;
        return mix(rand1(h+uint((g.x+n*32)%n)),rand1(h+uint((g.x+1+n*32)%n)),r.x);
    };
    return mix(mix(row(0,0),row(0,1),r.y),mix(row(1,0),row(1,1),r.y),r.z);
}
kernel void weatherCells(texture3d<half,access::write> field [[texture(0)]],
                          uint3 p [[thread_position_in_grid]]) {
    float3 uv=(float3(p)+.5)/float3(field.get_width(),field.get_height(),field.get_depth());
    float3 q=uv+float3(.24,.71,1.23);
    float region=densityNoise(float3(q.xy,1.05f),6);
    float big=densityNoise(q,14);
    float n=.39*big+.256*densityNoise(q-.431,27)+.18*densityNoise(q+.74,51)+
            .103*densityNoise(q,109)+.071*densityNoise(q,209);
    float vertical=saturate((.59f-uv.z)*1.78f);
    float low=smoothstep(.003f,.17f,uv.z);
    float coverage=n+.14*(region-.51)+.093*vertical;
    float shape=coverage-.720f-.131*sq(uv.z)-.1*(1-low);
    float mass=smoothstep(.018,.092,shape+.095f*(region-.5f))*low*(1-smoothstep(.68,.97,uv.z));
    float squall=smoothstep(-.129,-.025,shape+.17*(region-.27))*low*(1-smoothstep(.68,.99,uv.z));
    field.write(half4(half(mass),half(squall),0,0),p);
}
constexpr sampler volumeSampler(coord::normalized,s_address::repeat,t_address::repeat,r_address::clamp_to_zero,filter::linear);
inline float weather(texture3d<half> field,float3 pos,bool storm){
    half2 mass=field.sample(volumeSampler,float3(pos.xz*.04,(pos.y-1.38f)*.52f),level(0)).xy;
    return float(storm?mass.y:mass.x);
}
inline float litCloud(texture3d<half> field,float3 p,float3 sun,bool storm) {
    float s=.10*weather(field,p+sun*.071,storm)+.18*weather(field,p+sun*.207,storm)+
            .48*weather(field,p+sun*.47,storm)+.83*weather(field,p+sun*.963,storm);
    return .055f+.945f*exp(-4.7*s);
}
kernel void integrateSky(texture3d<half> field [[texture(0)]],texture2d<half,access::write> dome [[texture(1)]],
                 texture2d<half,access::write> cloud [[texture(2)]],uint3 gid [[thread_position_in_grid]]){
    uint2 px=gid.xy;bool storm=gid.z!=0;
    float2 uv=(float2(px)+.5)/float2(dome.get_width(),dome.get_height());
    float th=(uv.x-.5)*TAU,h=uv.y*uv.y;
    float r=sqrt(max(.0f,1-h*h));
    float3 view=float3(sin(th)*r,h,cos(th)*r);
    // Distances are in kilometres. A small curvature pulls the bottom
    // of the layer away from the apparent ocean horizon.
    float R=6360.f;
    float t0=sqrt(2*R*1.38f+R*R*h*h)-R*h;
    float t1=min(92.f,sqrt(2*R*3.33f+R*R*h*h)-R*h);
    float dt=max(.0f,t1-t0)/52.f;
    float at=t0+dt*(.36+.28*rand1(px.x+px.y*2048));
    float3 a=0;
    float trans=1;
    for(int i=0;i<52 && trans>.012f && dt>0;i++){
        float3 p=at*view;
        p.y+=dot(p.xz,p.xz)/(2*R);
        float density=weather(field,p,storm);
        if(density>.002f){
            float opacity=(1.f-exp(-dt*7.7f*density))*trans;
            float day=litCloud(field,p,float3(-.51,.81,.29),storm);
            float dusk=litCloud(field,p,float3(-.81,.14,-.57),storm);
            float ao=saturate((p.y-1.38)*.59);
            a+=float3(day,dusk,ao)*opacity;
            trans-=opacity;
        }
        at+=dt;
    }
    float fade=smoothstep(.012f,.078f,h);
    if(storm)cloud.write(half4(float4(a,1-trans)*fade),px);
    else dome.write(half4(float4(a,1-trans)*fade),px);
}
constexpr sampler skySampler(coord::normalized,s_address::repeat,t_address::clamp_to_edge,filter::linear,mip_filter::linear);
