#pragma once
#include "Common.h"
// Positive upwind transport through the irregular mesh. Compute each
// outgoing fraction at the source rate for both the donor and receiver.
inline float transfer(float rate,float dt) {return 1.f-exp(-dt*rate);}
kernel void drainFaces(constant Frame& f [[buffer(0)]],
                       device const half4* src [[buffer(1)]],device half4* dst [[buffer(2)]],
                       device const DrainCell* cells [[buffer(3)]],device const Inflow* edges [[buffer(4)]],
                       texture2d<half> wall [[texture(0)]],texture2d<float> bed [[texture(1)]],
                       texture2d<half> surf [[texture(2)]],uint i [[thread_position_in_grid]]){
    if(i==0){dst[i]=half4(0);return;}
    DrainCell cell=cells[i];
    float dt=f.clock.y,rate=cell.positionRate.w;
    float4 old=float4(src[i]);
    float2 layer=old.xy*(1-transfer(rate,dt));
    for(uint j=cell.row.x;j<cell.row.x+cell.row.y;j++){
        Inflow link=edges[j];
        layer+=float2(src[link.src].xy)*(link.weight*transfer(link.rate,dt));
    }
    // A bore recharges the film only while the run-up is high. This avoids
    // painting white streaks on a cliff long after the crest has receded.
    float3 p=cell.positionRate.xyz;
    float4 floor=bed.sample(linearEdge,toUV(p.xz),level(0));
    float2 uv=toUV(p.xz+floor.zw*max(.0f,-floor.y-.12f)*.64f);
    float4 run=float4(wall.sample(linearEdge,uv,level(0)));
    float4 fluid=float4(surf.sample(linearEdge,uv+floor.zw*.93f/BASIN,level(0)));
    float level0=f.clock.z;
    float surface=max(fluid.x,run.w);
    float height=min(max(run.x,surface),surface+.28f);
    float wet=smoothstep(-.09f,.26f,height-p.y);
    float energy=excitation(f,length(fluid.yz))*smoothstep(.09f,1.87f,surface-level0);
    float charge=wet*energy*(1-smoothstep(1.12f,3.f,-floor.y));
    charge*=shoreBlend(p.xz);
    float mass=dt*charge*(3.2f+energy*8.3f);
    layer+=float2(mass,mass*(.53f+.47f*energy));
    layer*=exp(-float2(1.35f,2.07f)*dt);
    layer=min(float2(4.f),layer);
    float damp=max(old.z*exp(-.27f*dt),saturate(2.1f*layer.x));
    float shed=cell.normalShed.w*rate*min(1.5f,layer.x);
    dst[i]=half4(half2(layer),half(damp),half(shed));
}
