#include "Engine.h"
#include <algorithm>
namespace ocean {
static float rad(float x){return x*.01745329251994f;}
float3 Lens::dir()const{
    float p=rad(pitch),y=rad(yaw);
    return float3{sinf(y)*cosf(p),-sinf(p),-cosf(y)*cosf(p)};
}
void seaPreset(Controls& c,int index) {
    // Keep the selected view, presentation, diagnostics and hardware controls.
    c.tide=0;c.swell=c.wind=c.foam=c.spray=1;
    c.autoTide=c.storm=false;
    if(index==1){
        c.tide=-1.07f;c.swell=.075f;c.wind=.51f;c.foam=.21f;
    }else if(index==2){
        c.swell=.51f;c.wind=.76f;c.autoTide=true;
    }else if(index==3){
        c.storm=true;c.tide=.18f;c.swell=1.51f;c.wind=1.57f;
        c.foam=.97f;c.spray=1.35f;
    }
}
Lens shot(int i) {
    const Lens shots[]={
        {{1.61f,.12f,3.1f},38.7f,-11.f,37.4f,24.8f},       // 4632
        {{-20,0,-30},63,-9,11,46},       // headlands
        {{1.3,.42,-4.35},19,11,13,37},       // at the lip
        {{-72,0,-20},41,-97,8,47},       // open sea
        {{0,0,-1},49,-2,77,47},          // basin
        {{-26,0,-22},47,-40,10,50},        // dusk
        {{-4.423f,5.891f,.138f},39,-36,12,78}, // lookout, 4629/4630
        {{1.65f,.86f,-5.34f},13.9f,12,12.8f,25}, // runoff
        {{5.45f,-.15f,2.3f},18,54,39,36} // shallow reef
    };
    static_assert(std::size(shots)==ocean::shots);
    return shots[std::clamp(i,0,int(std::size(shots))-1)];
}
Lens moveCamera(float seconds) {
    const Lens keys[]={
        {{1.61f,.12f,3.1f},38.7f,-11.f,37.4f,24.8f},{{1,.4,-3},29,16,29,33},
        {{3,.55,-5.6},24,19,18,39},{{-.5,.3,-6.8},21,39,13,35},
        {{-2,0,-17},37,15,17,46},{{-17,0,-23},63,-7,18,51},
        {{-47,0,-22},50,-62,13,53},{{-52,0,0},42,-92,10,46},
        {{-30,0,-14},40,-49,26,42},{{-4,0,-2},51,-14,45,35}};
    const int n=sizeof(keys)/sizeof(Lens);
    float k=seconds/6.f;int i=(int(floorf(k))%n+n)%n;float u=k-floorf(k);
    auto &a=keys[(i+n-1)%n],&b=keys[i],&c=keys[(i+1)%n],&d=keys[(i+2)%n];
    auto sp=[u](auto a,auto b,auto c,auto d){
        return .5f*((2.f*b)+(-a+c)*u+(2.f*a-5.f*b+4.f*c-d)*u*u+(-a+3.f*b-3.f*c+d)*u*u*u);
    };
    return {sp(a.at,b.at,c.at,d.at),sp(a.distance,b.distance,c.distance,d.distance),
        sp(a.yaw,b.yaw,c.yaw,d.yaw),sp(a.pitch,b.pitch,c.pitch,d.pitch),sp(a.fov,b.fov,c.fov,d.fov)};
}
}
