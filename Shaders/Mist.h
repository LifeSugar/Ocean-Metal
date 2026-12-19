#pragma once
#include "Common.h"
// Water drops larger than a few millimetres are ballistic. The very fine
// fraction is transported as a dilute aerosol in a near-shore 3-D box.
// Index order X,Z,Y keeps neighbouring water samples on adjacent threads.
constant float3 mistOrigin=float3(-18.f,-2.5f,-18.f);
constant float3 mistSpan=float3(36.f,10.f,36.f);
constexpr sampler fogSample(coord::normalized,address::clamp_to_zero,filter::linear);
inline float3 plumeUV(float3 pos){return ((pos-mistOrigin)/mistSpan).xzy;}
kernel void clearMist(texture3d<half,access::write> field [[texture(0)]],
                      uint3 p [[thread_position_in_grid]]){
    field.write(half4(0),p);
}
kernel void advectMist(constant Frame& f [[buffer(0)]],
                       texture3d<half> old [[texture(0)]],
                       texture3d<half,access::write> field [[texture(1)]],
                       texture2d<half,access::read> basin [[texture(2)]],
                       texture2d<half,access::read> drives [[texture(3)]],
                       texture2d<float,access::read> bed [[texture(4)]],
                       texture2d<half> detail [[texture(5)]],
                       uint3 p [[thread_position_in_grid]]){
    float3 uv=(float3(p)+.5f)/float3(PLUME_N,PLUME_N,PLUME_Y);
    float3 pos=mistOrigin+mistSpan*uv.xzy;
    uint2 k=p.xy+uint((GRID-PLUME_N)/2);
    float4 fluid=float4(basin.read(k));
    float height=pos.y-fluid.x;
    if(height<-.18f || f.params.y<.0001f){
        field.write(half4(0),p);return;
    }
    float dt=f.clock.y;
    float3 air=float3(2.36f,.14f,-1.28f)*f.params.z*f.atmosphere.y;
    float2 st=(pos.xz+.73f*pos.y*float2(-.55f,.84f)-.63f*air.xz*f.clock.x)*.064f;
    float3 eddy=float3(detail.sample(trilinear,st,level(4)).zwy)-float3(.422f,.422f,.57f);
    air+=eddy*float3(4.11f,6.15f,4.11f);
    // Local velocity is premultiplied by density to avoid entraining a
    // strong upward jet where an old plume has almost completely vanished.
    float4 here=float4(old.read(p));
    float3 v=mix(air,here.xyz/max(.015f,here.w),.79f*saturate(here.w*22.f));
    float4 prior=float4(old.sample(fogSample,plumeUV(pos-dt*v),level(0)));
    float density=prior.w*exp(-dt*(1.67f-.39f*f.atmosphere.x));
    float3 velocity=mix(prior.xyz/max(.001f,prior.w),air,1-exp(-2.18f*dt));
    float4 solid=bed.read(k);
    if(solid.y<-.82f && pos.y<solid.x)density*=exp(-dt*12.f);
    if(height<1.18f && fluid.w>.037f){
        float4 drive=float4(drives.read(k));
        float2 impact=sourceStrength(drive,fluid,solid,f.clock.z);
        float source=saturate(sq(impact.x)*.67f+sq(impact.y)*1.29f);
        float above=exp(-sq((height-.43f)*2.45f));
        float strength=source*above*smoothstep(.04f,.56f,fluid.w)*clamp(1.f+eddy.x*2.9f,.12f,2.55f);
        float mass=dt*strength*f.params.y*7.3f;
        float2 sideways=.56f*fluid.yz+1.97f*impact.y*solid.zw;
        float3 launch=float3(sideways.x,3.f+impact.x*2.4f+impact.y*3.24f,sideways.y)+.22f*air;
        velocity=mix(velocity,launch,mass/max(.00001f,density+mass));
        density+=mass;
    }
    density*=1-smoothstep(.42f,.5f,max(abs(uv.x-.5f),abs(uv.y-.5f)));
    density=min(1.88f,density);
    field.write(half4(half3(velocity*density),half(density)),p);
}
inline float eyeZ(float depth){
    constexpr float nearZ=.20f,farZ=15000.f;
    return nearZ*farZ/max(nearZ,farZ-(farZ-nearZ)*depth);
}
constexpr sampler depthNearest(coord::normalized,address::clamp_to_edge,filter::nearest);
kernel void integrateMist(constant Frame& f [[buffer(0)]],
                          texture3d<half> volume [[texture(0)]],
                          depth2d<float> zMap [[texture(1)]],
                          texture2d<half,access::write> image [[texture(2)]],
                          texture2d<half> detail [[texture(3)]],
                          uint2 p [[thread_position_in_grid]]){
    float2 uv=(float2(p)+.5f)/float2(image.get_width(),image.get_height());
    float2 q=uv*float2(2,-2)+float2(-1,1);
    float3 dir=f.forward.xyz+f.eye.w*(q.x*f.forward.w*f.right.xyz+q.y*f.up.xyz);
    float3 eye=f.eye.xyz;
    float3 inverse=select(float3(1),float3(-1),dir<0)/max(abs(dir),1.e-6f);
    float3 a=(mistOrigin-eye)*inverse,b=(mistOrigin+mistSpan-eye)*inverse;
    float3 lo=min(a,b),hi=max(a,b);
    float enter=max(max(.2f,lo.x),max(lo.y,lo.z));
    float leave=min(min(hi.x,hi.y),min(hi.z,eyeZ(zMap.sample(depthNearest,uv,level(0)))));
    if(leave<=enter){image.write(half4(0),p);return;}
    float meters=length(dir);
    float stepSize=max(.24f/meters,(leave-enter)/(f.mode.w?27.f:44.f));
    float jitter=rand1(p.x+p.y*98473u);
    float opacity=0,weight=0,depth=0;
    for(float d=enter+(.24f+.51f*jitter)*stepSize;d<leave&&opacity<.98f;d+=stepSize){
        float3 pos=eye+dir*d;
        float den=float(volume.sample(fogSample,plumeUV(pos),level(0)).a);
        if(den>.007f){
            float shade=float(volume.sample(fogSample,plumeUV(pos+.59f*f.sun.xyz),level(0)).a);
            float2 st=pos.xz+float2(-.461f,.78f)*pos.y;
            st-=float2(1.26f,-.59f)*f.params.z*f.clock.x;
            float2 fleck=float2(detail.sample(trilinear,st*.112f,level(3.32f)).zw)-.423f;
            den*=clamp(1.f+2.21f*fleck.x+1.92f*fleck.y,.06f,2.24f);
            float opticalDepth=den*stepSize*meters*(.312f+.20f*f.atmosphere.x);
            float extinction=1-exp(-opticalDepth);
            float sample=(1-opacity)*extinction;
            weight+=sample*exp(-.84f*shade);
            depth+=sample*d;opacity+=sample;
        }
    }
    image.write(half4(half(opacity),half(weight),half(depth),0),p);
}
inline float3 mistColor(float3 col,float2 uv,constant Frame& f,texture2d<half> image,depth2d<float> zMap){
    if(f.atmosphere.w<.5f)return col;
    float3 fog=float3(image.sample(linearEdge,uv).rgb);
    if(fog.x<=.001f)return col;
    // Suppress low-resolution light leaking in front of a nearer rock.
    float z=eyeZ(zMap.sample(depthNearest,uv));
    float keep=smoothstep(-.23f,.12f,z-fog.z/fog.x);
    float3 warmth=mix(float3(1.31f,.68f,.38f),float3(1.f,.97f,.95f),f.sun.w);
    float3 scattered=fog.x*float3(.32,.37,.45)+warmth*fog.y*.65f;
    scattered*=mix(float3(1),float3(.51,.61,.67),f.atmosphere.x);
    return col*(1-keep*fog.x)+keep*scattered;
}
