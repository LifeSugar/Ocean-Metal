#pragma once
#include "Common.h"
#include "Clouds.h"
#include "Mist.h"
// One-off periodic turbulence atlas. Red is the ridge skeleton, green the
// finer bubble lace. The last two channels provide continuous vector noise.
inline uint wrapID(int2 c,int n){c=(c+n*16)%n;return uint(c.x+1279*c.y+n*8173);}
inline float gridNoise(float2 uv,int n){
    float2 p=uv*n; int2 g=int2(floor(p));
    float2 f=fract(p); f=f*f*(3-2*f);
    float a=rand1(wrapID(g,n)),b=rand1(wrapID(g+int2(1,0),n));
    float c=rand1(wrapID(g+int2(0,1),n)),d=rand1(wrapID(g+1,n));
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}
inline float2 flowNoise(float2 uv,int n){
    return float2(gridNoise(uv,n),gridNoise(uv+.367f,n))-.5f;
}
inline float cells(float2 uv,int n){
    float2 p=uv*n;int2 ip=int2(floor(p));
    float2 f=fract(p); float a=3,b=3;
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
        uint id=wrapID(ip+int2(x,y),n);
        float2 s=float2(x,y)+.03+.94*float2(rand1(id),rand1(id+154609u))-f;
        float d=dot(s,s);
        b=min(b,max(a,d));a=min(a,d);
    }
    return sqrt(b)-sqrt(a);
}
kernel void makeLace(texture2d<half,access::write> atlas [[texture(0)]],
                     uint2 p [[thread_position_in_grid]]) {
    float2 uv=(float2(p)+.5)/atlas.get_width();
    float2 eddy=flowNoise(uv,5)+.55*flowNoise(uv,11)+.286*flowNoise(uv,23)
               +.149*flowNoise(uv,45)+.083*flowNoise(uv,92)+.041*flowNoise(uv,185);
    float2 a=uv+.061*eddy;
    float2 b=flowNoise(a,48)*.0066+flowNoise(a,120)*.0036+flowNoise(uv,311)*.00178;
    a+=b;
    float2 w=uv+.012*flowNoise(uv,25)+b;
    float n=gridNoise(uv,53)*.37+gridNoise(a,116)*.26+gridNoise(uv,223)*.21+gridNoise(uv,579)*.16;
    float e=cells(a,9), f=cells(a,22);
    float lace=1-smoothstep(.001f,.45f,e);
    float fine=1-smoothstep(.0f,.27f,f);
    float cent=exp(-e*43.f);
    float threads=exp(-f*26.f);
    float large=saturate(.04+.72*cent+.42*threads+.205*lace+.09*fine+(n-.48)*.54);
    float v=cells(w,64), t=cells(w,158);
    float micro=saturate(.09f+.48*exp(-v*14)+.23*exp(-t*12)+.22*fine+.24*lace+(n-.34f)*1.24);
    atlas.write(half4(large,micro,.5+eddy.x*.72,.5+eddy.y*.72),p);
}
inline float3 sunTint(float d){return mix(float3(1.0,.421,.181),float3(1.f,.962,.9),d);}
inline float3 skyIrr(float d){return mix(float3(.36,.42,.57),float3(.73,.843,1.07),d);}
inline float3 haze(float d){return mix(float3(1.05,.542,.302),float3(.365,.571,.842),d);}
inline float3 airPerspective(float3 c,float depth,float daylight){
    return mix(c,haze(daylight),1-exp(-max(0.f,depth-24.f)*mix(.0027,.00125,daylight)));
}
// Sky and sea sample the same two-sun volume integral. The slow rotation
// approximates cloud drift. There is no per-frame volume marching.
inline float3 skyColor(float3 dir,constant Frame& f,texture2d<half> dome,bool disc){
    float y=saturate(dir.y),ct=saturate(dot(f.sun.xyz,dir));
    float d=f.sun.w;
    float3 zen=mix(float3(.051,.094,.23),float3(.076,.235,.594),d);
    float3 base=haze(d)*mix(.79f,1.f,d);
    base*=1.f-.124f*d;
    float3 col=mix(zen,base,exp(-y*4.53));
    float3 warm=sunTint(d);
    col+=warm*(.12*pw5(ct)+.38*pow(ct,44.f)+1.14*pow(ct,510.f));
    float2 uv=float2(atan2(dir.x,dir.z)/TAU+.481+f.clock.x*mix(.00019,.00084,f.atmosphere.x),sqrt(y));
    float4 a=float4(dome.sample(skySampler,uv,level(disc?.0f:5.18f)));
    // A clearing along the northern cliffs, the denser trade-wind bank
    // further offshore. Advect the clearing with the same sky coordinate.
    float toNorth=cos(uv.x*TAU+.21f);
    float clearing=smoothstep(.22f,.88f,toNorth)*smoothstep(.21f,.83f,d);
    a*=1.f-.992f*clearing*(1-f.atmosphere.x);
    float sunlit=mix(a.y,a.x,d);
    float transmittance=1-a.w;
    float3 skyAmb=mix(float3(.139,.123,.184),float3(.36,.45,.59),d);
    float3 mass=skyAmb*(.57*a.w+.79*a.z)+warm*(.71+.58*d)*sunlit;
    float lining=transmittance*a.w*pow(ct,9.f);
    mass+=warm*(.53*lining+.12*pow(ct,19.f)*a.w);
    col=mix(col,col*transmittance+mass,saturate(.45+2.24*y)*(disc?1.f:.42f));
    if(disc){
        float2 v=dir.xz/(.065+y);
        float veil=fbm(v*float2(.87,2.6)+f.clock.x*.0012);
        float threads=fbm(v*float2(1.5,7.3)+veil*.84+f.clock.x*.0012);
        col+=.086*warm*smoothstep(.55,.81,veil*.52+threads*.48)*transmittance;
        float wisp=fbm(v*float2(4.5,8.9)-threads*.44f+f.clock.x*.0019f);
        col+=warm*.164f*smoothstep(.61f,.812f,.21f*veil+.48f*threads+.31f*wisp)*transmittance*smoothstep(.11f,.58f,y);
        col+=warm*.21f*smoothstep(.612f,.77f,wisp*.4f+threads*.6f)*clearing*exp(-sq((y-.042f)*36.f));
        col+=warm*(41.f*smoothstep(.999942f,.999971f,ct)*(.11+.89*sq(transmittance)));
    }
    if(f.atmosphere.x>.5f){
        float3 palette=mix(float3(.09,.123,.179),float3(.204,.301,.384),d);
        float3 storm=palette*mix(1.56,.36,smoothstep(0.f,.48f,y));
        storm+=float3(.41,.53,.65)*(a.z*.73f+.24*sunlit);
        storm+=warm*(.56f+.6*ct)*sunlit*(.47+.5*d);
        float lightbox=smoothstep(.02,.5,y)*(1-.74*a.w);
        col=mix(storm,col,.05f+.19*lightbox);
        col+=warm*(.28f*pow(ct,23.f)+.027f)*transmittance;
    }
    return col;
}
struct FullScreen{float4 position [[position]];float2 uv;};
vertex FullScreen triangle(uint id [[vertex_id]]) {
    float2 uv=float2((id<<1)&2,id&2);
    return {float4(uv*float2(2,-2)+float2(-1,1),.999999,1),uv};
}
fragment half4 skyFrag(FullScreen in [[stage_in]],constant Frame& f [[buffer(0)]],texture2d<half> dome [[texture(10)]]){
    if(diagnostic(f,in.position.x))return half4(.009h,.02h,.035h,1.h);
    float2 q=in.uv*float2(2,-2)+float2(-1,1);
    float3 dir=normalize(f.forward.xyz+f.eye.w*(q.x*f.forward.w*f.right.xyz+q.y*f.up.xyz));
    return half4(half3(skyColor(dir,f,dome,true)),1);
}
inline float3 outputCurve(float3 c,float headroom){
    float3 a=max(c,0.f);
    // Luma-preserving shoulder before display conversion. Leave a little
    // headroom for the specular glints of an EDR panel.
    float peak=max(max(a.x,a.y),a.z);
    float shoulder=.68;
    float x=max(0.f,peak-shoulder)/(headroom-shoulder);
    float t=shoulder+(headroom-shoulder)*(1-exp(-x));
    float3 rgb=peak>shoulder?a*(t/peak):a;
    return mix(rgb,float3(headroom),smoothstep(2.6f,18.f,peak)*.84);
}
fragment half4 grade(FullScreen in [[stage_in]],constant Frame& f [[buffer(0)]],
        texture2d<half> src [[texture(0)]],texture2d<half> glow [[texture(1)]],
        texture2d<half> fog [[texture(2)]],depth2d<float> depth [[texture(3)]]){
    float3 c=float3(src.sample(linearEdge,in.uv).xyz);
    if(!f.mode.x||in.uv.x<f.atmosphere.z){
        float3 b=float3(glow.sample(linearEdge,in.uv).xyz);
        c=mistColor(c,in.uv,f,fog,depth);
        c+=b*.104f;
        float2 xy=in.uv*2-1;
        c*=f.params.w*(1.025-.072*dot(xy,xy));
        c=outputCurve(max(0.f,c*1.035f-.002f),f.screen.z);
    }
    return half4(half3(c),1.h);
}
kernel void extractBloom(texture2d<half,access::sample> src [[texture(0)]],texture2d<half,access::write> glow [[texture(1)]],
                         uint2 p [[thread_position_in_grid]]){
    float2 uv=(float2(p)+.5)/float2(glow.get_width(),glow.get_height());
    half3 b=0;
    for(int i=0;i<9;i++){
        float a=float(i)*2.4, r=sqrt(float(i))*1.45f;
        half3 v=src.sample(linearEdge,uv+float2(cos(a),sin(a))*r/float2(glow.get_width(),glow.get_height()),level(0)).xyz;
        b+=min(max(0.h,v-.76h),4.h);
    }
    glow.write(half4(b/9.h,1),p);
}
