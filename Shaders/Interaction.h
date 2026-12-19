#pragma once
#include "Rocks.h"
// User pressure disturbances change momentum, never the column mass. Find
// the surface on the last resolved grid and reject picks behind the coast.
// The shader follows the resolved SWE, ignoring sub-cell optical displacements.
kernel void surfacePick(constant Frame& f [[buffer(0)]],
                         device float4& result [[buffer(7)]],
                         primitive_acceleration_structure coast [[buffer(6)]],
                         texture2d<half> surf [[texture(0)]]){
    result=float4(0);
    float2 q=f.push.xy*float2(2,-2)+float2(-1,1);
    float3 dir=normalize(f.forward.xyz+f.eye.w*(q.x*f.forward.w*f.right.xyz+q.y*f.up.xyz));
    if(dir.y>=-.001)return;
    float a=max(.1f,(f.eye.y-f.clock.z-4.7f)/-dir.y);
    float b=min(238.f,(f.eye.y-f.clock.z+4.7f)/-dir.y);
    if(b<=a)return;
    float step=min(.25f,(b-a)/32.f);
    for(int i=0;i<1024&&a<b;i++,a+=step){
        float3 p=f.eye.xyz+dir*a;
        float4 h=float4(surf.sample(linearEdge,toUV(p.xz),level(0)));
        if(p.y>h.x)continue;
        if(edgeDistance(p.xz)<10.f||h.w<.12f)return;
        if(f.mode.z && castCoast(coast,f.eye.xyz,dir,a,true)<a-.12f)return;
        result=float4(p.xz,f.push.zw);
        return;
    }
}
kernel void pressureImpulse(device const float4& impulse [[buffer(7)]],
                        texture2d<float,access::read> src [[texture(0)]],
                        texture2d<float,access::write> dst [[texture(1)]],
                        uint2 p [[thread_position_in_grid]]){
    float4 q=src.read(p);
    if(impulse.z>0 && q.x>.01f){
        float2 r=(fromUV((float2(p)+.5f)/GRID)-impulse.xy)/impulse.w;
        float2 flow=q.yz/q.x+impulse.z*r*exp(.5f-.5f*dot(r,r))*smoothstep(.012,.43,q.x);
        q.yz=q.x*flow*min(1.f,6.4f*rsqrt(max(1.e-7f,dot(flow,flow))));
    }
    dst.write(q,p);
}
