#pragma once
#include "Detail.h"
#include "Rays.h"
// Static shadow receiver positions and the BLAS use the same rest pose.
// Alpha-tested branches can cover one sample many times. Trace their
// visibility only when the solar direction changes.
kernel void canopySun(constant Frame& f [[buffer(0)]],
                      device const CoastProp* v [[buffer(3)]],device half* shadow [[buffer(4)]],
                      primitive_acceleration_structure coast [[buffer(6)]],uint id [[thread_position_in_grid]]){
    float4 point=v[id].point;
    float3 start=point.xyz+f.sun.xyz*(point.w>0?.32f:.105f);
    float sky=step(41.f,castCoast(coast,start,f.sun.xyz,41.f,true));
    shadow[id]=half(mix(point.w>0?.26f:.04f,1.f,sky));
}
struct PropOut {
    float4 clip [[position]];
    float3 world;
    float3 pigment;
    float2 uv;
    float kind [[flat]];
    float visibility [[centroid_perspective]];
};
vertex PropOut propsVert(uint id [[vertex_id]],constant Frame& f [[buffer(0)]],
                         device const CoastProp* v [[buffer(3)]],device const half* shadow [[buffer(4)]]){
    CoastProp q=v[id];
    float3 P=q.point.xyz;
    float gust=sin(dot(P.xz,float2(.54,.25))-f.clock.x*2.37);
    P.xz+=q.tint.w*f.params.z*f.atmosphere.y*float2(.77,-.45)*(gust+.29*sin(4*f.clock.x+dot(P,float3(2.1,1.2,1.6))));
    float2 corners[]={float2(-1,-1),float2(1,-1),float2(1,1),float2(-1,-1),float2(1,1),float2(-1,1)};
    return {f.viewProj*float4(P,1),P,q.tint.xyz,corners[id%6],q.point.w,f.mode.z?float(shadow[id]):1.f};
}
fragment half4 propsFrag(PropOut in [[stage_in]],constant Frame& f [[buffer(0)]],
                        texture2d<half> details [[texture(0)]]){
    float3 p=in.world;
    float dist=length(f.eye.xyz-p);
    float3 normal=normalize(cross(dfdx(p),dfdy(p)));
    normal*=dot(normal,f.eye.xyz-p)>0?1:-1;
    float light=saturate(dot(normal,f.sun.xyz));
    float3 albedo=in.pigment;
    if(in.kind>0){
        float2 uv=(p.xz+p.yy*float2(.79,-.53))*.136;
        float4 noise=float4(details.sample(trilinear,uv,bias(-.53f)));
        float4 cluster=float4(details.sample(trilinear,uv*3.2+noise.zw*.055f));
        float leaf=noise.y*.55+noise.x*.35+noise.w*.12+.29*cluster.r+.14f*cluster.g;
        float d=dot(in.uv,in.uv);
        if(in.kind<1.5){
            if(leaf+.16<.31+.58*d)discard_fragment();
        }else{
            float teeth=.08+.74*abs(in.uv.x);
            float vein=sin(in.uv.y*13-abs(in.uv.x)*3.14);
            if(vein+leaf<teeth-.77f)discard_fragment();
        }
        light=.35+.65*abs(dot(normal,f.sun.xyz));
        albedo*=.22+.89*leaf+.63f*(cluster.y-.47f);
        albedo*=mix(float3(.67f,.70f,.81f),float3(1.22f,1.13f,.86f),noise.z);
        albedo=max(albedo,0.f);
    }else{
        float2 st=(p.xz+p.yy*float2(.71f,-.53f))*float2(.27f,.48f);
        float tiles=smoothstep(.39f,.81f,float(details.sample(trilinear,st).g));
        albedo*=.77f+.27f*tiles;
    }
    float day=f.sun.w;
    float vis=saturate(in.visibility);
    float3 radiance=albedo*(.26*skyIrr(day)+1.27*sunTint(day)*light*vis*(.3+.7*day));
    if(f.atmosphere.x>.5f)radiance=mix(radiance*float3(.43,.47,.54),mix(float3(.201,.106,.116),float3(.284,.39,.452),day),1-exp(-max(0.f,dist-15.f)*.006f));
    if(diagnostic(f,in.clip.x))radiance=float3(.06,.084,.085)*(.44+light);
    return half4(half3(airPerspective(radiance,dist,day)),1);
}
