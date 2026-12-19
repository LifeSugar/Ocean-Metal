#pragma once
#include "Rocks.h"
constexpr sampler seaSampler(coord::normalized,filter::linear,mip_filter::linear,address::repeat,max_anisotropy(4));
struct WaveOut{
    float4 position [[position]];
    float3 P [[centroid_perspective]];
    float2 param [[centroid_perspective]];
    float3 broadNormal [[centroid_perspective]];
    float swellHeight [[centroid_perspective]];
    float roller [[centroid_perspective]];
};
// A projected ocean patch covers a rectangle of the virtual camera's frustum.
// Adjacent threadgroups evaluate the same boundary points. Resolution stays
// in screen space even across a flight from the foam to the headland.
using WavePatch=metal::mesh<WaveOut,void,81,128,metal::topology::triangle>;
[[mesh,max_total_threads_per_threadgroup(96)]]
void seaGrid(WavePatch out,constant Frame& f [[buffer(0)]],
        texture2d_array<half> disp [[texture(7)]],texture2d<half> shore [[texture(1)]],
        texture2d<half> drives [[texture(2)]],
        uint tid [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]],
        uint3 extent [[threadgroups_per_grid]]){
    if(tid==0)out.set_primitive_count(128);
    if(tid<64){
        uint x=tid%8,y=tid/8,v=x+y*9,q=tid*6;
        out.set_index(q,v);out.set_index(q+1,v+1);out.set_index(q+2,v+9);
        out.set_index(q+3,v+9);out.set_index(q+4,v+1);out.set_index(q+5,v+10);
    }
    if(tid<81){
        float2 st=float2(group.xy*8+uint2(tid%9,tid/9))/float2(extent.xy*8);
        float eyeH=f.eye.y-f.clock.z;
        float pad=1.19+1.52/max(2.f,eyeH);
        float high=clamp((-f.forward.y-eyeH/6200.f)/max(.0001f,f.up.y*f.eye.w),-.98f,pad);
        float2 ndc=float2((2*st.x-1)*pad,mix(-pad,high,st.y));
        float3 dir=f.forward.xyz+f.eye.w*(ndc.x*f.forward.w*f.right.xyz+ndc.y*f.up.xyz);
        // A displaced crest can occupy the bottom of a low perspective
        // where a mean-plane intersection would be beyond the visible point.
        // Pull a peripheral apron back towards the near clip plane.
        float shallow=smoothstep(.12f,.56f,f.up.y+f.forward.y*pad*f.eye.w);
        float apron=(1.f-smoothstep(0,.159f,st.y))*shallow;
        float2 xz=f.eye.xz+dir.xz*(eyeH*(1-.95f*apron)/max(.00002f,-dir.y));
        float d=length(xz-f.eye.xz);
        float2 uv=toUV(xz);
        float w=shoreBlend(xz);
        float4 local=float4(shore.sample(linearEdge,uv,level(0)));
        float4 drive=float4(drives.sample(linearEdge,uv,level(0)));
        Swell sw=swell(xz,f.clock.x,f.clock.w);
        float h=mix(sw.h+f.clock.z,local.x,w);
        float fade=smoothstep(.05,2.1,local.w)*w+1-w;
        float2 offset=mix(sw.offset,float2(0),w);
        float3 n=0;
        for(int i=0;i<5;i++){
            float4 p=trains[i];
            float k=TAU/p.z;
            float a=k*dot(p.xy,xz)-sqrt(GRAV*k*tanh(4.8*k))*f.clock.x+i*2.47;
            n.xz+=k*sin(a)*p.w*f.clock.w*p.xy;
        }
        n.y=1;
        float3 small=0;
        for(int j=0;j<2;j++){
            float mip=max(0.f,log2(max(.01f,d)*f.eye.w*2.4/float(extent.x*8)*float(BAND_N)/bandScale[j]));
            float3 wave=float3(disp.sample(trilinear,xz/bandScale[j],j,level(mip)).xyz);
            small+=wave;
        }
        small*=fade*(1.14-.12*drive.x*w);
        float crest=w*drive.y;
        float roller=0.f;
        // An overturning lip reconstructed on the bore. The impact and
        // compressive front come from SWE. Displace the trailing shoulder
        // further forward than the foot, allowing the projected grid to fold.
        // This is a visual closure only. No vertical momentum goes into HLL.
        if(w>0 && local.w>.18 && h>f.clock.z-.15f) {
            float2 v=local.yz;
            float2 dir=unit2(v);
            float2 dx=dir/BASIN;
            float4 tip=float4(drives.sample(linearEdge,uv+dx*.34,level(0)));
            float4 fwd=float4(shore.sample(linearEdge,uv+dx*.64,level(0)));
            float4 rear=float4(shore.sample(linearEdge,uv-dx*.46,level(0)));
            float steep=rear.x-fwd.x;
            float slope=smoothstep(.16,.86,steep);
            float surge=smoothstep(.17,.87,length(v))*smoothstep(.15,1.12,local.w);
            float front=saturate(.69*tip.y+.31*drive.y)*smoothstep(.04,1.6,-tip.z);
            float crestHead=smoothstep(.10,.68,h-f.clock.z);
            roller=w*surge*slope*crestHead*front*smoothstep(.1,.61,fwd.w);
            float crestDisturbance=.62+.64*small.y+.25*noise2(xz*3.66+float2(-1.96,.48)*f.clock.x);
            float curl=roller*crestDisturbance;
            offset+=dir*(.76*curl);
            h+=curl*(.34-.26*front*crestHead)+roller*.156;
        }
        h+=small.y+crest*min(.23f,.086f*length(local.yz));
        offset+=small.xz+local.yz*crest*.023;
        h=mix(h,f.clock.z,smoothstep(1040.f,4400.f,d));
        offset*=1-apron;
        float3 P=float3(xz.x+offset.x,h,xz.y+offset.y);
        WaveOut result={f.viewProj*float4(P,1),P,xz,n,sw.h,roller};
        out.set_vertex(tid,result);
    }
}
inline float2 slopeSWE(texture2d<half> tex,float2 uv){
    float2 d=float2(1.f/GRID,0);
    float l=float(tex.sample(linearEdge,uv-d.xy).x);
    float r=float(tex.sample(linearEdge,uv+d.xy).x);
    float t=float(tex.sample(linearEdge,uv-d.yx).x);
    float b=float(tex.sample(linearEdge,uv+d.yx).x);
    return clamp(float2(l-r,t-b)*(.5f/DX),-1.35f,1.35f);
}
inline float3 heat(float x){
    return mix(mix(float3(.012,.034,.066),float3(.02,.75,.68),saturate(x*1.58)),float3(1.0,.355,.075),smoothstep(.45,.99,x));
}
inline half4 evaluateOcean(WaveOut in,
                      constant Frame& f,
                      primitive_acceleration_structure coast,
                      texture2d_array<half> spectra,
                      texture2d<half> surface,
                      texture2d<half> drives,
                      texture2d<half> history,
                      texture2d<float> bed,
                      texture2d<half> lace,
                      texture2d<float> farBed,
                      texture2d<half> forecast,
                      texture2d<half> paths,
                      texture2d<half> dome,
                      texture2d<half> caps,
                      texture2d<half> slip,
                      texture2d<half> daylight,
                      texture2d<half> visibility,
                      texture2d<half> fronts,
                      texture2d<half> sand){
    float3 P=in.P, V=normalize(f.eye.xyz-P);
    float2 xz=in.param;
    float2 uv=toUV(xz);
    float w=shoreBlend(xz),dist=length(f.eye.xyz-P);
    float4 fluid=float4(surface.sample(linearEdge,uv)), drive=float4(drives.sample(linearEdge,uv));
    float4 floor=bed.sample(linearEdge,uv);
    float farD=float(farBed.sample(linearEdge,xz/512.f+.5f).x);
    farD=mix(80.f,farD,1-smoothstep(185.f,248.f,max(abs(xz.x),abs(xz.y))));
    float coastD=mix(farD,floor.y,w);


    float2 v=fluid.yz*w;
    float4 jetLayer=float4(slip.sample(linearEdge,uv))*w;
    float t=f.clock.x;
    float4 hist=float4(history.sample(linearEdge,uv))*w;
    float2 back=hist.zw;
    float2 flow=xz-back*.46;
    // Keep both paths independent until after texture filtering. Blending
    // the coordinates themselves makes a reset drag the texture backwards.
    float4 advection=float4(paths.sample(linearEdge,uv))*w;
    float blend=.5-.5*cos(t*TAU/pathSeconds);
    float2 micro=float2(lace.sample(trilinear,.54*xz-.104*back+float2(.029,-.11)*t).zw)-.422;
    float2 crease=micro*(.021f+.22f*jetLayer.z+.096f*hist.x+.084f*drive.x*w);
    float2 path0=xz-advection.xy+crease;
    float2 path1=xz-advection.zw+crease;
    float2 flow0=path0+float2(.046,-.028)*t;
    float2 flow1=path1+float2(.046,-.028)*t;
    float4 coarse0=float4(lace.sample(trilinear,flow0*.043));
    float4 coarse1=float4(lace.sample(trilinear,flow1*.043));
    float2 swirls=(mix(coarse1.zw,coarse0.zw,blend)-.422)*(.93+.32*jetLayer.z);
    float2 fUV=toUV(xz+swirls*1.7+float2(.25,-.37));
    float4 mixed=float4(history.sample(linearEdge,fUV))*w;
    float moving=excitation(f,length(v));
    float contact=moving*(1-smoothstep(-.1f,1.35f,coastD));
    float attack=drive.x*w, crash=drive.y*w;
    float2 waterSlope=mix(in.broadNormal.xz,slopeSWE(surface,uv),w);
    float J=1;
    float2 ripple=0;
    float whitecap=0,variance=0;
    for(uint j=0;j<BANDS;j++){
        float mipBias=j==2?1.06f:j==1?.42f:0.f;
        float4 sn=f.mode.w ? float4(spectra.sample(trilinear,xz/bandScale[j],j,bias(mipBias)))
                           : float4(spectra.sample(seaSampler,xz/bandScale[j],j,bias(mipBias)));
        ripple+=sn.xy*(j==2?.68f:1.f)/max(.47f,sn.z);
        J*=sn.z;
        variance+=max(0.f,sn.w-dot(sn.xy,sn.xy));
        whitecap=max(whitecap,saturate((.48-sn.z)*2.95));
    }
    // Cross seas roughen the long wind faces without increasing their
    // geometric height. Reuse the resolved slopes at a second heading
    // and phase, reducing coherence outside the grid close to shore.
    float crossSea=0.f;
    if(hist.x<.22f && dist<415.f){
        float2 p=rot(xz)*.817f+float2(.94f,-.299f)*f.clock.x;
        float4 waves=float4(spectra.sample(seaSampler,p/bandScale[1],1,bias(-.38f)));
        float2 rough=unrot(waves.xy);
        float amount=(1.f-smoothstep(.015f,.22f,hist.x))*(1.f-smoothstep(240.f,415.f,dist));
        ripple+=rough*(amount*.561f);
        crossSea=amount*(.113f*rough.x-.184f*rough.y);
        variance+=.291f*amount*max(0.f,waves.w-dot(rough,rough));
    }
    float2 turbulenceSlope=float2(lace.sample(trilinear,(flow-.2*back)*.346).zw)-.422;
    float microWave=smoothstep(.0,.56,f.params.z);
    float2 n=waterSlope+ripple*mix(1.6,1.83,saturate(attack))+
                turbulenceSlope*(.245*microWave+attack*.81+hist.x*.49);
    float2 chops=float2(lace.sample(trilinear,xz*1.22+t*float2(-.31,.17)).ba)-.422f;
    n+=chops*(.20*microWave+.44*hist.x+.62*attack);
    float3 N=normalize(float3(n.x,1,n.y));
    float3 D=cross(dfdx(P),dfdy(P));
    D*=rsqrt(max(1.e-20,dot(D,D)));
    if(dot(D,V)<0) D=-D;
    N=normalize(mix(N,D,saturate(.48*in.roller)));
    float3 R=reflect(-V,N);
    float NV=saturate(dot(N,V));
    // At grazing angles, unresolved facets that face away from the
    // camera are hidden. Folding out this lobe prevents a flat bright band.
    float roughHorizon=smoothstep(36.f,236.f,dist)*(.57+.43*microWave);
    float fres=.026+.945*pw5(1-max(.162*roughHorizon,NV));
    float3 light=f.sun.xyz;
    float day=f.sun.w;
    float sunVis=1.f;
    if(f.mode.z && coastD<mix(22.f,7.f,day) && dist<200){
        sunVis=step(34.f,castCoast(coast,P+float3(0,.07,0),light,34.f,true));
    }
    float3 ambientVis=mix(float3(1,1,.5),float3(visibility.sample(linearEdge,uv).xyz),w);
    sunVis*=ambientVis.y*(1.f-.8f*f.atmosphere.x);
    float3 reflected=skyColor(float3(R.x,max(.025f,abs(R.y)),R.z),f,dome,false);
    reflected*=mix(.48f,.91f,smoothstep(.07f,.49f,R.y));
    reflected=mix(reflected,skyIrr(day)*float3(.083,.165,.215),.32*roughHorizon);
    if(f.mode.z && R.y>.003 && coastD<54 && dist<245 && R.x>-.76 &&
       (coastD<4.f||fres>.029) && (!f.mode.w || fres>.084f || coastD<1.6f)){
        float hit=castCoast(coast,P+float3(0,.045,0),R,60.f,false);
        if(hit<60){
            float3 rp=P+R*hit;
            float3 rock=mix(float3(.033,.019,.021),float3(.148,.115,.087),smoothstep(1.f,4.f,rp.y));
            float fades=max(1-smoothstep(.003,.102,R.y),smoothstep(29.f,60.f,hit));
            fades=max(fades,smoothstep(3.f,4.f,coastD)*(1.f-smoothstep(.029,.053,fres)));
            reflected=mix(rock,reflected,fades+(1-fades)*smoothstep(30.f,160.f,dist)*.6);
        }
    }
    // Trapped air is a lower-frequency optical field below the free surface.
    // Offset the lookup by the transmitted direction for a small parallax.
    float3 T=refract(-V,N,.7502);
    float2 refr=toUV(xz+T.xz*1.2f+swirls*2.55f);
    float air=float(history.sample(linearEdge,refr).y)*w;
    float4 filigree0=float4(lace.sample(trilinear,rot(path0+(coarse0.zw-.422)*.28)*.167));
    float4 filigree1=float4(lace.sample(trilinear,rot(path1+(coarse1.zw-.422)*.28)*.167));
    float4 grain=mix(filigree1,filigree0,blend);
    float2 warp=grain.zw-.468;
    float4 wake=float4(history.sample(linearEdge,toUV(xz+swirls*1.8+warp*1.35)))*w;
    float bubbles=.22*hist.y+.31*air+.47*wake.y;
    float distanceNoise=swirls.y*3.0f+warp.x*2.1f+chops.x*.57f;
    float rimWidth=5.8f+1.76f*in.swellHeight+distanceNoise;
    float offshoreEdge=moving*(1-w)*(1-smoothstep(.1f,rimWidth,coastD));
    bubbles=saturate(bubbles+offshoreEdge*.78);
    float4 mass=float4(lace.sample(trilinear,(xz-.53*back+float2(.18,-.08)*t)*.027+swirls*.038));
    float turnover=.56+.89*(mass.w-.422)+.68*(mass.z-.422)+.19*(mass.g-.58)+.41*warp.x;
    float holes=smoothstep(.69,1.02,turnover)*smoothstep(.26,.6,bubbles)*(1-smoothstep(.82,.975,bubbles));
    holes*=w*(1.f-saturate(.93*attack+.83*crash+.5*contact));
    float blue=smoothstep(.283f,.882f,bubbles+.23*warp.y+.17*swirls.x+.116*chops.y-.244*holes);
    float crest=saturate(.45+(P.y-f.clock.z)*.44);
    float3 ocean=mix(float3(.0016,.008,.014),float3(.001,.064,.082),crest);
    ocean*=clamp(1.f+crossSea*7.f,.61f,1.6f);
    float translucency=pow(saturate(dot(-V,light)+.2),3.f)*sq(crest);
    ocean+=float3(.013,.171,.13)*translucency;
    float3 milk=mix(float3(.011,.171,.176),float3(.32,.703,.675),blue);
    milk*=.76+.24*crest+.35*warp.y+.16*swirls.x+.13*chops.y;
    milk=mix(milk,milk*float3(.56,.89,.92),.44*sq(crest));
    float3 water=mix(ocean,milk,blue);
    float sunInt=saturate(dot(N,light));
    water*=mix(skyIrr(day),sunTint(day),.53)*(.34+.53*sunVis*sunInt+.23*day);
    water+=float3(.009,.016,.031)*(1-smoothstep(.33,.94,NV))*day;
    // A second height query follows the camera's refracted ray to the
    // same bathymetry used by the photon pass. Attenuate on the two legs.
    float3 under=water;
    if(w>.002f && fluid.w>.01f && day>.02f && bubbles<.935f){
        float2 tDir=T.xz/max(.13f,-T.y);
        float range=max(.01f,P.y-floor.x);
        float2 hitxz=P.xz+tDir*range;
        float4 targetBed=bed.sample(linearEdge,toUV(hitxz));
        range=mix(range,max(.0f,P.y-targetBed.x),.8f);
        hitxz=P.xz+tDir*range;
        float patch=1.f-smoothstep(.401f,.477f,max(abs(hitxz.x),abs(hitxz.y))/SHELF_SPAN);
        float mip=max(.02f,log2(max(.001f,dist)*f.eye.w*2.f/f.screen.y*float(SHELF_N)/SHELF_SPAN));
        float4 material=float4(sand.sample(lightSampler,hitxz/SHELF_SPAN+.5f,level(mip)));
        float relief=patch*.237f*(material.w-.25f);
        hitxz-=tDir*relief;
        range=max(0.f,range-relief);
        float travelled=range*(1.13f+1.f/max(.13f,-T.y));
        float3 transmission=exp(-float3(.663f,.322f,.25f)*travelled);
        float clarity=exp(-4.2f*bubbles-1.22f*attack)*w*day*sunVis;
        float flux=focusAt(daylight,hitxz,clamp(.012f+dist*.006f,.06f,1.9f));
        float3 base=float3(sand.sample(lightSampler,hitxz/SHELF_SPAN+.5f,level(mip)).rgb);
        float3 chalk=mix(float3(.14,.20,.17),base,patch);
        float floorVis=smoothstep(.16f,1.5f,targetBed.y)*smoothstep(.06f,.76f,fluid.w)*smoothstep(.08f,.92f,coastD);
        float3 ground=chalk*(.21f+min(3.55f,flux)*1.02f);
        under=mix(water,ground,transmission*clarity*floorVis);
        if(f.mode.z && !f.mode.w && coastD<3.f && clarity>.077f && T.y<-.03f){
            // Hit the actual submerged cliff before accepting the planar
            // shelf sample. A single short ray also covers undercuts.
            float depthMax=clamp(1.2f+range*1.55f,1.4f,7.f);
            float k=castCoast(coast,P,T,depthMax,false);
            if(k<depthMax){
                float3 rp=P+T*k;
                float pat=float(lace.sample(trilinear,rp.xz*.36f+rp.yy*float2(.11f,.24f),level(2)).g);
                float3 mineral=mix(float3(.011,.022,.023),float3(.058,.09,.068),pat*pat);
                float wetness=(1-smoothstep(1.8f,3.f,coastD))*exp(-.74f*k)*w;
                under=mix(under,mineral,wetness*exp(-4.8f*bubbles));
            }
        }
    }
    float3 sea=mix(under,reflected,min(.94f,fres));
    sea+=float3(.056,.173,.184)*day*max(0.f,crossSea)*(1-blue)*sunVis;
    sea+=day*sunVis*float3(.01,.018,.024)*smoothstep(.44,1.36,length(n))*microWave;
    // GGX sun disc. Roughness grows with unresolved micro-slopes.
    float3 H=normalize(light+V);
    float rr=mix(.023,.125,smoothstep(27.f,280.f,dist))+.064*attack;
    float a2=rr*rr+min(.015f,.164f*variance);
    float denom=1+(a2-1)*sq(saturate(dot(H,N)));
    float lobe=a2/(PI*sq(denom)+.000001);
    float fH=.0204+.9796*pw5(1-saturate(dot(H,V)));
    float irradiance=lobe*fH*sunVis*sunInt*.736f/max(.135f,NV);
    float maxGlint=9.4f+3.7f*f.screen.z;
    sea+=sunTint(day)*(irradiance*maxGlint/(irradiance+maxGlint));
    // Fine lace is transported with the flow. Its coverage, breakup and
    // lighting vary independently of the subsurface scattering field.
    float4 atlas0=float4(lace.sample(trilinear,(flow0+(coarse0.zw-.422)*.34)*.066));
    float4 atlas1=float4(lace.sample(trilinear,(flow1+(coarse1.zw-.422)*.34)*.066));
    float4 atlas=mix(atlas1,atlas0,blend);
    float4 pores0=float4(lace.sample(trilinear,(path0+.05*micro)*.572));
    float4 pores1=float4(lace.sample(trilinear,(path1+.05*micro)*.572));
    float4 pores=mix(pores1,pores0,blend);
    float foam=.46*hist.x+.28*wake.x+.26*mixed.x;
    float remnant=saturate(bubbles-foam);
    // Two sizes of collapsing bubble walls, with intermittency correlated
    // to the entrained air. Old, nearly drained patches break into beads.
    float roughAge=atlas.y*.38+grain.y*.38+pores.y*.24;
    float base=saturate(foam+.067*remnant)*(1.f-.48*holes);
    base=max(base,contact*.72f);
    float clump=saturate(.47+.86*warp.x+.81*swirls.y+.89*(grain.w-.422));
    float net=smoothstep(.264,.838,atlas.x)*1.16+.65*smoothstep(.301,.79,grain.x)+.155*pores.x;
    float streak=smoothstep(.003,.53,base+.24*clump-.097)*saturate(12*base+2*attack);
    float mask=net*streak*(.24+.876*roughAge+.58*clump+.31*micro.x);
    float dense=smoothstep(.54,1.36,base+.69*in.roller+.34*attack+.62*crash+net*.22+roughAge*.61-.31+clump*.14);
    // The 112 m band carries whitewater history. Rebuild a sharper windward
    // edge from the two shorter bands. Let the lee side dissolve into beads.
    float2 along=float2(.831,-.5563);
    float2 crosswind=float2(-along.y,along.x);
    float2 windUV=float2(dot(xz,along),dot(xz,crosswind));
    float2 capUV=windUV*float2(.235f,.106f)-f.params.z*t*float2(.137f,.012f);
    float4 stipple=float4(lace.sample(trilinear,capUV+swirls*.06));
    float2 eddy=(stipple.zw-.422)*.96f+swirls*.82f;
    float4 cap=float4(caps.sample(trilinear,(xz+eddy)/bandScale[0]));
    float ageFoam=cap.r;
    float active=saturate(cap.a-1.f);
    float compression=saturate((.686-J)*3.12+whitecap*.63);
    float pinch=saturate(.58f+.62f*stipple.x+.61f*(stipple.g-.52)+.27f*chops.x);
    float fringe=.41f*(stipple.g-.535)+.38f*(stipple.w-.42)+.30f*(pores.y-.52);
    float threshold=.45*ageFoam+.27*active+.27*compression;
    float windward=smoothstep(.298,.656,threshold+fringe)*(.36+.78*pinch);
    float decaying=smoothstep(.088,.645,ageFoam)*(.04+.36*net+.16*stipple.r+.24*smoothstep(.7,.9,stipple.g));
    float fresh=sq(compression)*(.13+.91*grain.y)*smoothstep(.09,.65,crest);
    float seafoam=(windward+decaying+fresh)*(.16+.84*smoothstep(.12,.69,crest))*(1-.976*w);
    float shorefoam=(.10+.46*grain.x+.57*net+roughAge*.45)*offshoreEdge;
    float flecks=smoothstep(.659,1.15,.53*pores.y+.43*pores.x+.31*grain.y)*sqrt(streak);
    // Long-lived aerated fronts break into intermittent ribbons.
    // Estimate a physical thickness from the gradient of the advected
    // marker, otherwise a diffuse front blooms into a uniform white ring.
    float strand=0;
    if(w>.03f && bubbles<.47f && moving>0.f){
        float2 spread=swirls*.68f+warp*.45f+chops*.13f;
        float2 contourUV=toUV(xz+spread);
        float2 jet=float2(fronts.sample(linearEdge,contourUV,level(0)).rg);
        if(jet.x>.135f && jet.x<.57f){
            float2 delta=float2(.44f/BASIN,0);
            float gx=float(fronts.sample(linearEdge,contourUV+delta,level(0)).x)-jet.x;
            float gy=float(fronts.sample(linearEdge,contourUV+delta.yx,level(0)).x)-jet.x;
            float gradient=length(float2(gx,gy))/.44f;
            float width=clamp(.43f*gradient,.011f,.044f);
            float position=jet.x-.351f+.043f*(stipple.g-.53f)+.018f*distanceNoise;
            float pulse=smoothstep(.12f,.77f,coarse0.w*.25+coarse1.z*.22+jet.y*1.67+grain.y*.33f-.075f);
            float r=abs(position)/width;
            float line=1.f-smoothstep(.09f,1.38f,r);
            float fleck=1.f-smoothstep(.0f,3.3f,r);
            float poresMask=saturate(-.44f+1.92f*grain.y+.80f*net+.53f*stipple.r+.61f*warp.x);
            float laceRim=(.66f*line+.41f*fleck*poresMask)*poresMask;
            float tail=1-smoothstep(.0,.021f,abs(position-.082f+.062f*(mass.w-.48f)));
            float breakUp=smoothstep(.012f,.096f,gradient)*.46f+smoothstep(.05f,.151f,jet.y)*.45f;
            strand=w*(laceRim+.255f*tail*poresMask)*pulse*(.21f+1.31f*breakUp)*(1-smoothstep(.13f,.47f,bubbles));
        }
    }
    float coverage=saturate(strand+mask+.088*base+dense+.21*attack+seafoam+shorefoam+contact*.17+.79*flecks);
    coverage=saturate(coverage*f.params.x);
    float3 white=mix(skyIrr(day)*.68,sunTint(day)*1.12,.65*sunVis*sunInt);
    float4 fractal=float4(lace.sample(trilinear,(P.xz+float2(.213,.51)*P.y)*.57-t*float2(.741,-.295)));
    white*=1.f+(.29*in.roller+.105*attack)*(fractal.x+fractal.y-.82);
    white*=.47+.32*grain.y+.15*atlas.z+.15*crest+.23*pores.y+.17*chops.y;
    white=mix(white,white*float3(.824,.895,.908)+float3(.097,.107,.122)*(.24f+.76f*day),f.atmosphere.x);
    sea=mix(sea,white,coverage);
    float shape=ambientVis.x*(1.f-.24f*(ambientVis.z-.5f));
    sea*=mix(float3(.64f,.78f,.84f),float3(1.f),1.f-abs(1-shape))*(.43+.57*shape);
    // Remaining glints from capillary waves too small to displace a vertex.
    float sparkle=smoothstep(.77,.933,pores.y*.47+pores.x*.31+chops.y*.455+.104f);
    sea+=sunTint(day)*sparkle*smoothstep(.20,.91,sunInt)*.78*sunVis*microWave;
    bool debug=diagnostic(f,in.position.x);
    if(debug){
        if(f.mode.x==1)sea=heat(.5+(P.y-f.clock.z)*.30);
        if(f.mode.x==2)sea=heat(length(v)*.36)*(.58+.61*grain.y);
        if(f.mode.x==3)sea=float3(coverage,coverage,coverage);
        if(f.mode.x==4)sea=float3(.015,.08,.13)+float3(.021,.47,.68)*blue;
        if(f.mode.x==5)sea=float3(.13,.78,.72);
        if(f.mode.x==6)sea=mix(heat((crash+drive.w*.48)*w),float3(1,.88,.39),saturate(in.roller));
        if(f.mode.x==8){
            float2 projected=P.xz+T.xz*(max(0.f,P.y-floor.x)/max(.13f,-T.y));
            float value=focusAt(daylight,projected,.0f);
            float region=1.f-smoothstep(.385f,.483f,max(abs(projected.x),abs(projected.y))/LIGHT_BOX);
            sea=float3(.01,.025,.041)+region*(float3(.015,.216,.29)*value+float3(.85,.55,.32)*smoothstep(1.35,4.2,value));
        }
        if(f.mode.x==9){
            float2 flow=jetLayer.xy+v;
            float axis=dot(flow,f.right.xz);
            float3 tint=mix(float3(.019,.81,.8),float3(1,.23,.063),smoothstep(-.45,.45,axis));
            sea=float3(.008,.018,.043)+tint*(.27*length(flow)+.34*jetLayer.z)*(.44+.71*grain.y);
        }
        if(f.mode.x==7){
            float2 uvp=xz/(FORECAST_N*DX)+.5f;
            float inBounds=float(all(uvp>0.f)&&all(uvp<1.f));
            float prediction=forecast.sample(linearEdge,uvp).x*f.screen.w*inBounds;
            float actual=impactTarget(drive,fluid,floor,f.clock.z)*inBounds;
            sea=float3(.013,.026,.05)+float3(.025,.66,.91)*actual+float3(1.8,.49,.12)*prediction;
        }
    }
    float3 farWater=mix(float3(.19,.116,.109),float3(.067,.158,.261),day);
    farWater+=sunTint(day)*(.197*pow(saturate(dot(-V,light)),32.f));
    float falloff=1.f-exp(-max(0.f,dist-64.f)*.00142f);
    if(!debug && f.atmosphere.x>.5f){
        float stormMist=1-exp(-max(0.f,dist-22.f)*.0065f);
        float3 haze=mix(float3(.14,.106,.114),float3(.234,.349,.41),day);
        sea=mix(sea*mix(float3(.57,.725,.836),float3(.83,.922,.976),coverage),haze,stormMist);
        farWater=haze;
    }
    return half4(half3(mix(sea,farWater,falloff)),1);
}

#define OCEAN_RESOURCES constant Frame& f [[buffer(0)]],\
    primitive_acceleration_structure coast [[buffer(6)]],\
    texture2d_array<half> spectra [[texture(0)]],\
    texture2d<half> surface [[texture(1)]],\
    texture2d<half> drives [[texture(2)]],\
    texture2d<half> history [[texture(3)]],\
    texture2d<float> bed [[texture(4)]],\
    texture2d<half> lace [[texture(5)]],\
    texture2d<float> farBed [[texture(6)]],\
    texture2d<half> forecast [[texture(8)]],\
    texture2d<half> paths [[texture(9)]],\
    texture2d<half> dome [[texture(10)]],\
    texture2d<half> caps [[texture(11)]],\
    texture2d<half> slip [[texture(12)]],\
    texture2d<half> daylight [[texture(13)]],\
    texture2d<half> visibility [[texture(14)]],\
    texture2d<half> fronts [[texture(18)]],\
    texture2d<half> sand [[texture(19)]]
#define OCEAN_INPUTS f,coast,spectra,surface,drives,history,bed,lace,farBed,forecast,paths,dome,caps,slip,daylight,visibility,fronts,sand

fragment half4 oceanFrag(WaveOut in [[stage_in]], OCEAN_RESOURCES){
    return evaluateOcean(in,OCEAN_INPUTS);
}

// In MSAA mode keep subpixel coverage but avoid running the ray queries
// once per tiny fragment. The three transient MSAA attachments are resolved
// by the tile hardware. Land and spray are precomposited in premultiplied
// RGB. Their alpha is one minus the visible-water weight.
struct SeaSamples {
    half4 background [[color(0)]];
    half4 offsetHeight [[color(1)]];
    half4 normalAndLip [[color(2)]];
};
fragment SeaSamples recordSea(WaveOut in [[stage_in]]){
    float2 delta=in.param-in.P.xz;
    return {half4(0),half4(half2(delta),half(in.P.y),1.h),
            half4(half2(in.broadNormal.xz),half(in.roller),half(in.swellHeight))};
}
fragment half4 resolveSea(FullScreen screen [[stage_in]], OCEAN_RESOURCES,
                          texture2d<half,access::read> background [[texture(15)]],
                          texture2d<half,access::read> record [[texture(16)]],
                          texture2d<half,access::read> slope [[texture(17)]]){
    uint2 px=uint2(screen.position.xy);
    half4 prior=background.read(px);
    float4 geometry=float4(record.read(px));
    if(geometry.a<.001f || prior.a>=.9999h)return half4(prior.rgb,1);
    float inv=1.f/geometry.a;
    geometry.xyz*=inv;
    float4 attr=float4(slope.read(px))*inv;
    float2 q=screen.uv*float2(2,-2)+float2(-1,1);
    float3 dir=f.forward.xyz+f.eye.w*(q.x*f.forward.w*f.right.xyz+q.y*f.up.xyz);
    float range=clamp((f.eye.y-geometry.z)/max(1.e-6f,-dir.y),.2f,10500.f);
    float3 hit=f.eye.xyz+dir*range;
    WaveOut in={screen.position,hit,hit.xz+geometry.xy,float3(attr.x,1,attr.y),attr.w,attr.z};
    half3 water=evaluateOcean(in,OCEAN_INPUTS).rgb;
    return half4(prior.rgb+water*saturate(1.h-prior.a),1.h);
}
#undef OCEAN_RESOURCES
#undef OCEAN_INPUTS
