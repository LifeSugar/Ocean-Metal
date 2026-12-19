#pragma once
#include "Detail.h"
#include "Daylight.h"
kernel void rockAO(device const LandVertex* v [[buffer(1)]],device half* occlusion [[buffer(2)]],
                   primitive_acceleration_structure coast [[buffer(6)]],uint p [[thread_position_in_grid]]){
    float3 n=v[p].n.xyz;
    float3 t=normalize(cross(n,abs(n.y)>.96?float3(0,0,1):float3(0,1,0))), b=cross(n,t);
    float phi=TAU*rand1(p);
    float occ=0;
    for(int i=0;i<12;i++){
        float a=phi+2.4*i;float s=(i+.5f)/12.f;
        float3 dir=sqrt(s)*(cos(a)*t+sin(a)*b)+sqrt(1-s)*n;
        float d=castCoast(coast,v[p].p.xyz+n*.05,dir,8,false);
        occ+=smoothstep(.0f,3.8f,d);
    }
    occlusion[p]=half(.15+.85*occ/12.f);
}
kernel void rockSun(constant Frame& f [[buffer(0)]],device const LandVertex* v [[buffer(1)]],
                    device half* shadow [[buffer(4)]],primitive_acceleration_structure coast [[buffer(6)]],
                    uint i [[thread_position_in_grid]]){
    float3 launch=v[i].p.xyz+v[i].n.xyz*.045f;
    shadow[i]=half(step(96.f,castCoast(coast,launch,f.sun.xyz,96.f,true)));
}
struct CliffOut{
    float4 position [[position]];
    float3 world;
    float3 normal;
    // At an MSAA silhouette the pixel center may lie outside a sliver
    // triangle. Extrapolated negative film thickness breaks absorption.
    float occlusion [[centroid_perspective]];
    float visibility [[centroid_perspective]];
    half3 film [[centroid_perspective]];
};
vertex CliffOut terrain(uint id [[vertex_id]],constant Frame &f [[buffer(0)]],
                        device const LandVertex* v [[buffer(1)]],device const half* ao [[buffer(2)]],
                        device const half* shadow [[buffer(4)]],device const half4* wet [[buffer(9)]]) {
    return {f.viewProj*v[id].p,v[id].p.xyz,v[id].n.xyz,float(ao[id]),f.mode.z?float(shadow[id]):1.f,wet[uint(v[id].n.w)].xyz};
}
inline half3 triSample(texture2d<half> tex,float3 p,half3 w){
    return tex.sample(trilinear,p.zy).xyz*w.x+tex.sample(trilinear,p.xz).xyz*w.y+tex.sample(trilinear,p.xy).xyz*w.z;
}
inline float3 triDeriv(texture2d<half> tex,float3 p,half3 w){
    half2 a=(tex.sample(trilinear,p.zy).xy-.5h)*w.x;
    half2 b=(tex.sample(trilinear,p.xz).xy-.5h)*w.y;
    half2 c=(tex.sample(trilinear,p.xy).xy-.5h)*w.z;
    return float3(b.x+c.x,-a.y-c.y,a.x-b.y)*2;
}
fragment half4 stone(CliffOut in [[stage_in]],constant Frame& f [[buffer(0)]],
                     texture2d<half> wall [[texture(0)]],texture2d<float> bed [[texture(1)]],
                     texture2d<half> detail [[texture(2)]],texture2d<half> color1 [[texture(3)]],
                     texture2d<half> normal1 [[texture(4)]],texture2d<half> arm1 [[texture(5)]],
                     texture2d<half> color2 [[texture(6)]],texture2d<half> normal2 [[texture(7)]],
                     texture2d<half> arm2 [[texture(8)]],
                     texture2d<half> sunlight [[texture(13)]]){
    float occlusion=clamp(in.occlusion,.15f,1.f);
    float3 P=in.world, V=normalize(f.eye.xyz-P),N=normalize(in.normal);
    float dist=length(f.eye.xyz-P);
    float3 face=normalize(cross(dfdx(P),dfdy(P)));
    if(dot(face,N)<0)face=-face;
    N=normalize(mix(N,face,.24));
    float3 wt=N*N; wt=wt*wt;
    half3 w=half3(wt/(wt.x+wt.y+wt.z));
    float2 wallCoord=P.xz+float2(.35,.18)*P.y;
    float2 pNoise=float2(detail.sample(trilinear,wallCoord*.0127).zw)-.418;
    float3 uv=(P+float3(pNoise.x,pNoise.y,pNoise.x)*2.72*smoothstep(12.f,34.f,dist))*float3(.16,.146,.16)+4.15;
    float3 detailP=P*.59+1.38;
    float3 base=float3(triSample(color1,uv,w));
    float3 micro=float3(triSample(color2,detailP,w));
    float ao=float(triSample(arm1,uv,w).r*triSample(arm2,detailP,w).r);
    float3 dn=triDeriv(normal1,uv,w)+triDeriv(normal2,detailP,w)*.94f;
    float2 x=P.xz+float2(.71,.38)*P.y;
    float patch=fbm(x*.42f);
    float grain=saturate(micro.g*7.1);
    float3 tiny=float3(triSample(detail,P*.43+uv*.11,w));
    float stratum=P.y+pNoise.x*1.5+pNoise.y*.45+.06*P.x+.09*P.z;
    float weathering=smoothstep(.1,.85,.47-.36*pNoise.x+.6*pNoise.y+.69*(patch-.5));
    float seams=smoothstep(.12,.75,noise2(float2(.2*P.x+.06*P.z,stratum*1.21)));
    float erodedBand=.5+.5*sin(4.78*stratum+2.04*seams+1.97*patch);
    float level=P.y+.64*(patch-.5)+.3*(grain-.5);
    float2 grid=toUV(P.xz);
    float4 field=float4(wall.sample(linearEdge,grid));
    float4 floor=bed.sample(linearEdge,grid);
    float wetRegion=1-smoothstep(1.65,2.32,level);
    float deposit=1-smoothstep(1.52,1.76,level);
    float wet=max(saturate(float(in.film.z)),max(.77*wetRegion,1-smoothstep(field.y-.45,field.y+.1,level)));
    float lum=dot(base,float3(.34,.45,.21));
    float3 tint=mix(float3(.57,.552,.49),float3(1.24,1.08,.88),smoothstep(.1,.78,patch));
    float3 surface=(lum*tint*1.02+.14*base)*(.44+micro*7.f);
    surface*=.9+.11*smoothstep(1.f,6.f,P.y)+.21*smoothstep(-.1f,.81f,N.y);
    surface*=.73+.33*weathering+.16*seams+.084*erodedBand;
    float waterline=smoothstep(1.54,2.1,level)*(1-smoothstep(2.55,3.83,level));
    surface*=mix(float3(1),float3(1.49,1.31,.94),waterline);
    float moss=smoothstep(6.f,12.f,P.y)*smoothstep(.39,.74,patch+.22*pNoise.x+.16*seams)*smoothstep(.27,.91,N.y);
    surface=mix(surface,surface*float3(.317,.58,.13),moss*.94);
    surface=mix(surface,surface*float3(.243,.118,.121)+float3(.009,.0025,.003),deposit);
    float3 speck=f.mode.w?micro:float3(triSample(color2,detailP*2.8f,w));
    float fleck=saturate(micro.g*5.7+speck.r*3.5);
    float dents=smoothstep(.12,.84,fleck);
    surface*=mix(.078,1.61,dents);
    surface*=mix(1.f,.39f,wet);
    surface=mix(surface,surface*float3(.54,.55,.77)*(.29+fleck*1.94),deposit);
    if(!f.mode.w)dn+=(triDeriv(normal2,detailP*3.2,w)+triDeriv(normal2,detailP*1.32,w)*.67)*(wet*1.51+.72);
    else dn*=1.33+wet*.61;
    float mussel=smoothstep(.35,.76,tiny.g*.64+tiny.r*.47+tiny.b*.29)*deposit;
    float barnacle=smoothstep(.67,.926,tiny.g*.54+tiny.r*.29+grain*.21)*deposit;
    surface*=mix(1.f,.18f+.87*grain,mussel);
    surface+=float3(.207,.111,.072)*barnacle;
    dn+=deposit*(tiny-.46)*1.22;
    float3 normal=normalize(N+(dn-N*dot(N,dn))*(.72+wet*.28));
    float sunlit=saturate(dot(normal,f.sun.xyz));
    float shadow=smoothstep(.116f,.89f,in.visibility);
    float day=f.sun.w;
    float3 ambient=skyIrr(day)*(.16+.32*saturate(normal.y*.5+.5))*occlusion;
    ambient+=float3(.014,.037,.044)*(1-smoothstep(.3,5.f,P.y));
    float3 col=surface*(ambient+sunTint(day)*(1.23*sunlit*shadow))*mix(.28,1.f,ao);
    col*=mix(float3(.95,.933,.971),float3(.82,.73,.703),deposit);
    float chalk=smoothstep(.09f,.79f,N.y)*smoothstep(1.3f,3.1f,level);
    float upper=smoothstep(3.27f,7.2f,level)*(1-chalk);
    float lichen=clamp(.56f+2.85f*(speck.g-.065f)+.29f*tiny.b,.24f,1.47f);
    float pits=clamp(.41f+dot(tiny,float3(.19,.63,.48)),.24f,1.36f);
    col*=mix(1.f,lichen*pits,(.32f+chalk*.19f)*(1-smoothstep(41.f,148.f,dist)));
    col*=mix(float3(1),float3(.62f,.74f,.81f),upper);
    col*=1.f+.155f*chalk;
    float grains=mix(tiny.y,speck.g*3.1,.42);
    col*=mix(1.f,clamp(.37+grains*1.26,.44,1.36),1.f-smoothstep(36.f,110.f,dist));
    // Soft sea bounce onto the shaded underside of the eroded rim.
    if(level<3.3 && abs(floor.y)<1.8f){
        float incident=focusAt(sunlight,P.xz+floor.zw*(.96f+abs(P.y-f.clock.z)*.57f),1.32f);
        col+=surface*float3(.052f,.184f,.155f)*min(1.3f,incident)*day*wet*shoreBlend(P.xz);
    }
    float glint=pow(saturate(dot(normal,normalize(V+f.sun.xyz))),mix(15.f,82.f,wet));
    col+=sunTint(day)*(.016+.182*wet)*glint*shadow*sunlit;
    col+=float3(.1,.11,.116)*wet*pow(mussel,3.f)*saturate(1.6*tiny.x-.81)*sunlit;
    col+=wet*float3(.026,.031,.038)*(.07+pw5(1-saturate(dot(normal,V))))*occlusion;
    if(P.y<4.25 && shoreBlend(P.xz)>.05){
        // Interpolated area density on the actual mesh, modulated with
        // a small moving streak pattern falling at about 2.5 m/s.
        float2 water=max(float2(in.film.xy),0.f);
        float2 slope=P.xz+normal.xz*.005f+grain*.019f;
        float s=dot(slope,float2(.79f,-.61f))+.032f*patch;
        float2 st=float2(s*.47f,.077f*P.y+f.clock.x*.194f);
        float mip=clamp(log2(max(.031f,dist*f.eye.w*1491.f/f.screen.y)),.2f,4.f);
        float4 streak=float4(detail.sample(trilinear,st,metal::level(mip)));
        float4 fine=float4(detail.sample(trilinear,float2(s*.87f+streak.b*.018f,.19f*P.y+f.clock.x*.563f),metal::level(mip+.46f)));
        float fill=1-exp(-water.x*4.7f-water.y*3.5f);
        float bubbles=saturate(water.y/(water.x+.055f));
        float veins=.51f*streak.x+.48f*fine.y+.36f*fine.x+.22f*streak.w+.14f*(grain-.46f);
        float scatter=smoothstep(.46f,.94f,veins+.235f*fill);
        float alpha=fill*(.075f+1.04f*scatter)*(.44f+.73f*bubbles);
        float wetLight=.48f+.29f*streak.g+.17f*sunlit+.22f*fine.g;
        col+=fill*(.017f+.15f*glint)*skyIrr(day);
        col=mix(col,mix(skyIrr(day),float3(.96,1.,.98),day*.52)*wetLight,saturate(alpha*f.params.x));
    }
    if(f.atmosphere.x>.5f){
        col=mix(col*float3(.39,.494,.608),mix(float3(.201,.106,.116),float3(.284,.39,.452),day),
              1-exp(-max(0.f,dist-15.f)*.006f));
    }
    if(diagnostic(f,in.position.x)){
        col=float3(.047,.058,.069)*(.67+sunlit)*occlusion;
        if(f.mode.x==4)col=mix(col,float3(.07,.78,.93),wet*.76);
        if(f.mode.x==9)col+=float3(.074,.76,.92)*saturate(float(in.film.x)*4);
    }
    return half4(half3(airPerspective(col,dist,day)),1);
}
