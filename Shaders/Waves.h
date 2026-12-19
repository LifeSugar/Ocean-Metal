#pragma once
#include "Common.h"
// Tessendorf pairs, with an angular-frequency JONSWAP spectrum transformed
// to the 2-D k plane. H, Dx and Dz are real. Pack H + i Dx in one transform.
inline float2 signedK(uint2 p,uint band) {
    int2 v=int2(p); v=select(v,v-BAND_N,v>=BAND_N/2);
    return float2(v)*(TAU/bandScale[band]);
}
inline float2 coeff(uint2 p,uint band) {
    float2 k=signedK(p,band); float K=length(k);
    if(K==0 || p.x==BAND_N/2 || p.y==BAND_N/2)return 0;
    float w=sqrt(GRAV*K);
    float wp=1.85; // shorter wind waves ride the explicitly modelled swell
    float angle=dot(normalize(k),float2(.831f,-.5563f));
    float spread=mix(7.f,2.1f,smoothstep(1.f,17.f,K));
    float dir=(.86*pow(max(0.f,angle),spread)+.14*pow(max(0.f,-angle),spread*.72f))*sqrt(spread*.15915f);
    float sigma=w<=wp?.07:.09;
    float peak=exp(-.5*sq((w/wp-1)/sigma));
    float S=.0095*GRAV*GRAV*pow(w,-5.f)*exp(-1.25*pow(wp/w,4.f))*pow(2.4f,peak);
    float power=S*dir*(.5*GRAV/w)/K*sq(TAU/bandScale[band]);
    float hi=band==0?5.2f:band==1?31.f:262.f;
    float lo=band==0?0.f:band==1?5.2f:31.f;
    power*=smoothstep(lo*.69f,lo+.001f,K)*(1-smoothstep(hi*.69f,hi,K));
    uint seed=p.x+p.y*BAND_N+band*BAND_N*BAND_N;
    float r=sqrt(-2*log(max(rand1(seed*2+315),.000001f)));
    float a=rand1(seed*2+316)*TAU;
    return float2(cos(a),sin(a))*r*sqrt(power*.25f);
}
kernel void seedBands(texture2d_array<float,access::write> seed [[texture(0)]],uint3 p [[thread_position_in_grid]]) {
    uint2 neg=(BAND_N-p.xy)&(BAND_N-1);
    seed.write(float4(coeff(p.xy,p.z),coeff(neg,p.z)*float2(1,-1)),p.xy,p.z);
}
kernel void evolveBands(constant Frame& f [[buffer(0)]],texture2d_array<float,access::read> seed [[texture(0)]],
                        texture2d_array<float,access::write> fft [[texture(1)]],uint3 p [[thread_position_in_grid]]) {
    float2 k=signedK(p.xy,p.z);
    float w=sqrt(GRAV*length(k));
    float c;float sn=sincos(w*f.clock.x,c);
    float4 h=seed.read(p.xy,p.z);
    float2 ht=(cmul(h.xy,float2(c,-sn))+cmul(h.zw,float2(c,sn)))*f.params.z;
    float2 d=unit2(k)*1.17;
    // positive exponential inverse, i*k/k maps cos to -sin
    float2 ux=ht.yx*float2(-1,1)*d.x;
    float2 uz=ht.yx*float2(-1,1)*d.y;
    fft.write(float4(ht+ux.yx*float2(-1,1),uz),p.xy,p.z);
}
kernel void ifftTranspose(texture2d_array<float,access::read> src [[texture(0)]],
                          texture2d_array<float,access::write> dst [[texture(1)]],
                          uint3 g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
    threadgroup float4 q[BAND_N];
    for(uint i=t;i<BAND_N;i+=BAND_N/2)q[reverse_bits(i)>>(32-ctz(uint(BAND_N)))]=src.read(uint2(i,g.x),g.y);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint h=1;h<BAND_N;h<<=1){
        uint j=t&(h-1),a=t*2-j;
        float c;float sn=sincos(PI*float(j)/float(h),c);
        float4 u=q[a],v=q[a+h];
        v=c*v+sn*v.yxwz*float4(-1,1,-1,1);
        q[a]=u+v;q[a+h]=u-v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=t;i<BAND_N;i+=BAND_N/2)dst.write(q[i],uint2(g.x,i),g.y);
}
kernel void finishWaves(texture2d_array<float,access::read> src [[texture(0)]],
                        texture2d_array<half,access::write> disp [[texture(1)]],
                        texture2d_array<half,access::write> normals [[texture(2)]],uint3 p [[thread_position_in_grid]]){
    uint2 a=uint2(1,0),b=a.yx;
    float3 mid=src.read(p.xy,p.z).yxz;
    float3 tx=(src.read((p.xy+a)&255,p.z).yxz-src.read((p.xy-a)&255,p.z).yxz)*(.5*BAND_N/bandScale[p.z])+float3(1,0,0);
    float3 tz=(src.read((p.xy+b)&255,p.z).yxz-src.read((p.xy-b)&255,p.z).yxz)*(.5*BAND_N/bandScale[p.z])+float3(0,0,1);
    float3 cr=cross(tz,tx);
    disp.write(half4(half3(mid),half(cr.y)),p.xy,p.z);
    // An isotropic second moment survives mip filtering. Recover unresolved
    // normal variance as E[|n|²] - |E[n]|² in the lighting pass.
    normals.write(half4(half2(cr.xz),half(cr.y),half(dot(cr.xz,cr.xz))),p.xy,p.z);
}
// Estimate surface compression from the Jacobian determinant. Backtrace
// the wake with orbital displacement so whitecaps can outlive the crest.
kernel void driftCaps(constant Frame& f [[buffer(0)]],
                      texture2d_array<half,access::read> disp [[texture(0)]],
                      texture2d<half> last [[texture(1)]],
                      texture2d<half,access::write> next [[texture(2)]],
                      uint2 p [[thread_position_in_grid]]) {
    float4 d=float4(disp.read(p,0)), prev=float4(last.read(p));
    float dt=f.clock.y;
    float2 coord=(float2(p)+.5f)/BAND_N;
    float2 delta=(d.xz-prev.yz)+float2(.31,-.18)*dt*f.params.z;
    float existing=float(last.sample(repeatLin,coord-delta/bandScale[0],level(0)).r);
    float compression=smoothstep(.181f,.387f,1-d.w);
    float crest=smoothstep(.012f,.32f,d.y);
    float seed=saturate(crest*compression*(.5f+.75*f.params.z));
    float intensity=max(seed,existing*exp(-dt*1.24f));
    if(dt<=0.f)intensity=prev.w<.5f?seed:prev.x;
    next.write(half4(intensity,d.x,d.z,1+seed),p);
}
