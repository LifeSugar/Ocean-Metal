#pragma once
// The CPU, the Metal kernels and the offline coast builder share one metric grid.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <simd/simd.h>
using simd::float4; using simd::float4x4; using simd::uint4; using simd::float3; using simd::float2;
#endif
#define GRID 384
#define DX 0.25f
#define BASIN (GRID*DX)
#define GAUGE_X (GRID/2+28)
#define GAUGE_Z (GRID/2+16)
#define FOAM_N (GRID*2)
#define LIGHT_N 640
#define SHELF_SPAN 64.f
#define SHELF_N 2048
#define PHOTON_N (2*LIGHT_N)
#define LIGHT_BOX 48.f
#define VIEW_MODES 10
#define PLUME_N 144
#define PLUME_Y 40
#define BAND_N 256
#define BANDS 3
#define SPRAY_CAP 196608
#define SUBSTEP (1.0f/120.0f)
#define FORECAST_N 128
#define FORECAST_CH 8
#define MATERIAL_TEX 16
struct Frame {
    float4x4 viewProj;
    float4 eye;                 // xyz, vertical fov tan(half)
    float4 forward;             // xyz, aspect
    float4 right;
    float4 up;
    float4 clock;               // seconds, seconds/frame, sea level, swell multiplier
    float4 sun;                 // xyz, daylight 0-1
    float4 params;              // foam, spray, wind, exposure
    float4 screen;              // internal width, height, EDR headroom, optics
    float4 atmosphere;          // storm cover, gust, normalized divider, volume mist
    float4 push;                // normalized cursor, velocity and radius
    uint4 mode;                 // diagnostic, step counter, has rays, flags
};
struct Particle { float4 posLife; float4 velSize; };
struct LandVertex {float4 p; float4 n;};
struct CoastProp { float4 point; float4 tint; };
// Compact directed rows on the actual intertidal triangle mesh. Row zero
// supplies a dry film for the rest of the land.
struct DrainCell {
    float4 positionRate;
    float4 normalShed;
    uint4 row;
};
struct Inflow { unsigned src; float weight,rate; };
