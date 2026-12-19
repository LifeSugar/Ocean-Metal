#pragma once
#include "../Source/Shared.h"
constexpr sampler linearEdge(coord::normalized, filter::linear, address::clamp_to_edge);
constexpr sampler trilinear(coord::normalized, filter::linear, mip_filter::linear, address::repeat);
constexpr sampler repeatLin(coord::normalized, filter::linear, address::repeat);
constant float PI=3.14159265359f;
constant float TAU=6.28318530718f;
constant float GRAV=9.81f;
constant float pathSeconds=1.52f;
constant float bandScale[BANDS]={112.0f,17.6f,2.81f};
inline float2 fromUV(float2 uv){return (uv-0.5f)*BASIN;}
inline float2 toUV(float2 xz){return xz/BASIN+0.5f;}
inline float sq(float x){return x*x;}
inline float cube(float x){return x*x*x;}
inline float pw5(float x){return x*x*x*x*x;}
inline float rand1(uint x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    return float(x>>8)*(1.0/16777216.0);
}
inline bool diagnostic(constant Frame& f,float pixelX){
    return f.mode.x && pixelX>=f.screen.x*f.atmosphere.z;
}
inline float2 rot(float2 p){return float2(0.8*p.x-0.6*p.y,0.6*p.x+0.8*p.y);}
inline float2 unrot(float2 p){return float2(.8*p.x+.6*p.y,-.6*p.x+.8*p.y);}
inline float2 unit2(float2 v){return v*rsqrt(max(1e-8f,dot(v,v)));}
inline float edgeDistance(float2 pos){return BASIN*.5-max(abs(pos.x),abs(pos.y));}
inline float shoreBlend(float2 pos){return smoothstep(3.f,20.f,edgeDistance(pos));}
inline float2 cmul(float2 a,float2 b){return float2(a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y);}
inline float noise2(float2 p) {
    int2 i=int2(floor(p));
    uint h=uint(i.x)+3571u*uint(i.y);
    float2 f=fract(p);f=f*f*(3-2*f);
    return mix(mix(rand1(h),rand1(h+1),f.x),mix(rand1(h+3571),rand1(h+3572),f.x),f.y);
}
inline float fbm(float2 p){
    return .54f*noise2(p)+.26f*noise2(rot(p)*2.09f)+.13f*noise2(p*4.1f)+.07f*noise2(rot(p)*8.3f);
}
// Five swell modes shared by the offshore surface and the open water boundary.
// Components are parametrized by finite-depth dispersion at the outer shelf.
constant float4 trains[5]={
    { .925f,-.380f, 38.0f, .585f},
    { .736f,-.677f, 29.0f, .32f},
    { .986f, .166f, 49.0f, .29f},
    { .889f,-.458f, 15.3f, .167f},
    { .506f,-.863f, 20.1f, .155f}
};
struct Swell{float h; float2 flow; float2 offset;};
inline Swell swell(float2 xz,float t,float intensity){
    Swell s={0,float2(0),float2(0)};
    for(uint i=0;i<5;i++){
        float4 p=trains[i];
        float k=TAU/p.z;
        float w=sqrt(GRAV*k*tanh(k*4.8));
        float a=dot(p.xy,xz)*k-w*t+float(i)*2.47;
        float c; float sn=sincos(a,c);
        float A=p.w*intensity;
        s.h+=c*A;
        s.flow+=p.xy*(c*A*w/(k*4.8));
        s.offset-=p.xy*(A*.87*sn);
    }
    return s;
}

// Learning target at t+0.167 s. Channel 7 is the instantaneous baseline.
// These same features feed both the offline data recorder and Core ML.
inline float2 sourceStrength(float4 impulse, float4 fluid, float4 reef, float tide){
    float approach=max(0.f,-dot(reef.zw,fluid.yz));
    float edge=1-smoothstep(0.f,1.47f,reef.y);
    float wave=smoothstep(.23f,.96f,impulse.y)*smoothstep(-.06f,.7f,fluid.x-tide);
    float strike=edge*saturate(smoothstep(.4f,2.23f,approach)+smoothstep(.2f,1.55f,fluid.x-tide)*.57f);
    return float2(wave,strike);
}

inline float impactTarget(float4 impulse,float4 fluid,float4 reef,float tide){
    float2 v=sourceStrength(impulse,fluid,reef,tide);
    return saturate(max(v.x,v.y)*smoothstep(.025f,.67f,fluid.w));
}
// Small subgrid motion comes from unresolved wind and breakers. A calm,
// hydrostatic lake and dry walls must not continually manufacture foam.
inline float excitation(constant Frame& f,float speed){
    return smoothstep(.012f,.44f,max(speed,f.clock.w+.24f*f.params.z));
}
