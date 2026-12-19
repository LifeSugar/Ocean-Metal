#pragma once
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include "Shared.h"
#include <array>
#include <string>
#include <memory>
#include <cmath>
#include <vector>
namespace ocean {
using Tex=id<MTLTexture>; using Buf=id<MTLBuffer>;
struct Lens {
    float3 at;
    float distance,yaw,pitch,fov;
    float3 dir() const;
    float3 eye() const {return at-distance*dir();}
};
constexpr int shots=9;
Lens shot(int index);
Lens moveCamera(float seconds);
struct Controls {
    Lens lens=shot(0);
    float4 push={0,0,0,0};
    float tide=0, swell=1.f, wind=1.f, daylight=.94f, foam=1, spray=1;
    float exposure=1, headroom=1;
    int debug=0;
    float divider=0; // normalized width of the finished view during comparison
    bool trace=true, autoTide=false, neural=true, storm=false, mist=true;
};
void seaPreset(Controls& c,int index);
struct Stats {
    double gpu=0;
    std::array<double,6> passes={};
    unsigned step=0,alive=0;
    double forecastMS=0;
    unsigned forecasts=0;
    int ane=0,operators=0;
    bool predictive=false;
    float4 surf={0,0,0,0}; // breaker pressure, wash, stereo pan, raw energy
    float4 gauge={0,0,0,0}; // h, h*u, h*v, bed at the intertidal ledge
    float2 station={-1,-1}; // screen position of that bed point
    float4 lastPush={0,0,0,0};
    unsigned pushCount=0;
    double simTime=0;
    float tide=0;
    size_t resident=0;
    bool error=false;
};
struct Quality {
    int patches=64; // grid width in 8-cell patches
    float scale=1;
    int antialias=0;
    bool measure=false;
};
struct Engine {
    struct GPU;
    std::unique_ptr<GPU> p;
    Engine(id<MTLDevice> device,NSString* resources,MTLPixelFormat format);
    ~Engine();
    void resize(int width,int height,Quality quality);
    void reset(Controls controls,float initialTime=-8);
    void warm(Controls controls,float seconds);
    void draw(Tex output,id<CAMetalDrawable> drawable,const Controls& controls,double delta,bool wait=false);
    Stats stats();
    void waitIdle();
#ifdef OCEAN_VERIFY
    struct Measurement { double start,end; Stats stats; };
    void startTiming(size_t count);
    std::vector<Measurement> timing();
    void check(const char *file);
    void validate();
    void compareTides(NSString* csv);
    float2 scan();
    void dataset(const char *folder);
#endif
    Tex captureTarget();
};
CGImageRef captureImage(Tex image) CF_RETURNS_RETAINED;
void saveImage(Tex image, NSString *output);
}
