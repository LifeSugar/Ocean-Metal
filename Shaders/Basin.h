#pragma once
#include "Common.h"
// State (h, hu, hv, bed). Hydrostatic reconstruction prevents an uneven
// bottom from accelerating a lake at rest. Bed steps higher than the
// neighbouring surface reflect the incident momentum.
inline float2 speed(float4 s){return s.yz/max(.025f,s.x);}
inline float3 edgeFlux(float4 a,float4 b,float2 velA,float2 n){
    float2 velB=speed(b);
    if(b.x<=.001f && b.w>a.x+a.w) {
        b=a; velB=velA-2.f*dot(velA,n)*n;
    }
    float bed=max(a.w,b.w);
    float hA=max(0.f,a.x+(a.w-bed)), hB=max(0.f,b.x+(b.w-bed));
    float unA=dot(velA,n),unB=dot(velB,n);
    float cA=sqrt(GRAV*hA), cB=sqrt(GRAV*hB);
    float lo=min(min(unA-cA,unB-cB),0.f),hi=max(max(unA+cA,unB+cB),0.f);
    float3 A=hA*float3(1,velA),B=hB*float3(1,velB);
    float3 flux=hi*unA*A-lo*unB*B+lo*hi*(B-A);
    // Subtract the local hydrostatic pressure before summing the four
    // sides. This is equivalent to the standard reconstruction correction.
    flux.yz-=n*(lo*.5f*GRAV*(hB-hA)*(hB+hA));
    return flux/max(.0001f,hi-lo);
}
kernel void startBasin(constant Frame &f [[buffer(0)]],
                       texture2d<float,access::read> bed [[texture(0)]],
                       texture2d<float,access::write> state [[texture(1)]],
                       uint2 p [[thread_position_in_grid]]) {
    float b=bed.read(p).x;
    float2 pos=fromUV((float2(p)+.5f)/GRID);
    Swell s=swell(pos,f.clock.x,f.clock.w);
    float h=max(0.f,f.clock.z+s.h-b);
    state.write(float4(h,s.flow*h,b),p);
}
kernel void marchBasin(constant Frame &f [[buffer(0)]],
                       texture2d<float,access::read> src [[texture(0)]],
                       texture2d<float,access::write> dst [[texture(1)]],
                       uint2 p [[thread_position_in_grid]]){
    float4 C=src.read(p);
    uint2 hi=min(p+1u,uint2(GRID-1)),lo=max(p,1u)-1;
    float4 E=src.read(uint2(hi.x,p.y)),W=src.read(uint2(lo.x,p.y)),
           S=src.read(uint2(p.x,hi.y)),N=src.read(uint2(p.x,lo.y));
    if(C.x==0 && E.x+W.x+N.x+S.x==0 && C.w>2.5){dst.write(C,p);return;}
    float2 v=speed(C);
    float3 flux=edgeFlux(C,E,v,float2(1,0))+edgeFlux(C,W,v,float2(-1,0))
               +edgeFlux(C,S,v,float2(0,1))+edgeFlux(C,N,v,float2(0,-1));
    float3 q=C.xyz-flux*(SUBSTEP/DX);
    q.x=max(q.x,0.f);
    q.yz*=1.f/(1.f+SUBSTEP*(.009f+.021f*length(v)/max(.09f,q.x)));
    float2 pos=fromUV((float2(p)+.5f)/GRID);
    float d=edgeDistance(pos);
    if(d<17.f){
        Swell s=swell(pos,f.clock.x,f.clock.w);
        float target=max(0.f,s.h+f.clock.z-C.w);
        float w=sq(1.f-d/17.f);
        q=mix(q,float3(target,target*s.flow),1.f-exp(-9.f*SUBSTEP*w));
    }
    if(q.x<.0015)q.yz=0;
    else q.yz*=min(1.f,6.6f*q.x*rsqrt(max(1.e-9f,dot(q.yz,q.yz))));
    dst.write(float4(q,C.w),p);
}
// The render surface is extrapolated a little way into solid cells to avoid
// the dry-cell bed appearing as a vertical wall of water.
kernel void prepareSurface(constant Frame& f [[buffer(0)]],
                          texture2d<float,access::read> state [[texture(0)]],
                          texture2d<float,access::read> bed [[texture(1)]],
                          texture2d<half,access::write> surf [[texture(2)]],
                          texture2d<half,access::write> drives [[texture(3)]],
                          texture2d<half,access::sample> oldWall [[texture(4)]],
                          texture2d<half,access::write> wall [[texture(5)]],
                          texture2d<half> previousSlip [[texture(6)]],
                          texture2d<half,access::write> nextSlip [[texture(7)]],
                          uint2 p [[thread_position_in_grid]]){
    float4 s=state.read(p), floor=bed.read(p);
    uint2 a=uint2(1,0),b=a.yx;
    float4 l=state.read(max(p,a)-a),r=state.read(min(p+a,uint2(GRID-1))),
           u=state.read(max(p,b)-b),d=state.read(min(p+b,uint2(GRID-1)));
    float2 uv=(float2(p)+.5)/GRID;
    float h=s.x+s.w;
    float2 v=speed(s);
    float2 g=float2((r.x+r.w)-(l.x+l.w),(d.x+d.w)-(u.x+u.w))/(2*DX);
    float div=(speed(r).x-speed(l).x+speed(d).y-speed(u).y)/(2*DX);
    float vort=(speed(r).y-speed(l).y-speed(d).x+speed(u).x)/(2*DX);
    float wallDist=floor.y;
    float2 normal=floor.zw;
    float edge=1.f-smoothstep(0.f,3.2f,wallDist);
    float wet=smoothstep(0.001f,.22f,s.x);
    float approach=max(0.f,-dot(v,normal));
    float rise=h-f.clock.z;
    float breaker=(smoothstep(.20f,.65f,length(g))*smoothstep(-.2f,2.f,-div)
                 +smoothstep(.45f,3.7f,-div)*.73f)*smoothstep(-.35f,.7f,rise);
    float collision=edge*(smoothstep(.1f,2.45f,approach)*.72f+smoothstep(.35f,1.8f,rise)*.5f);
    float agitation=wet*saturate(breaker+collision+edge*(.12f+.22f*length(v))+.11f*abs(vort));
    float splash=wet*max(breaker,collision);
    float moving=excitation(f,length(v));
    agitation*=moving;
    splash*=moving;
    float runoff=0;
    // Only interpolate open-water heights, never the height of the dry bed.
    // Keep the reconstructed surface slightly inside the actual undercut.
    if(s.x<.82f || wallDist<.64f) {
        float H=0.f, total=0.f;
        for(int i=0;i<8;i++){
            float angle=float(i)*.785398;
            float2 axis=float2(cos(angle),sin(angle));
            uint2 j=uint2(clamp(float2(p)+.5+axis*5.f,0.f,float(GRID-1)));
            float4 o=state.read(j);
            float weight=smoothstep(.4f,1.4f,o.x);
            H+=weight*(o.x+o.w);total+=weight;
        }
        float level=total>.01f ? H/total:f.clock.z;
        h=mix(level,h,smoothstep(.09f,.8f,s.x)*smoothstep(-.62f,.6f,wallDist));
    }
    if(wallDist<3.5f){
        float2 coord=uv+normal*max(.5f,.82f-wallDist)/BASIN;
        uint2 p2=uint2(saturate(coord)*float(GRID-1)+.5);
        float4 on=state.read(p2);
        float2 prior=float2(oldWall.sample(linearEdge,uv,level(0)).xy);
        float2 other=float2(oldWall.sample(linearEdge,coord,level(0)).xy);
        float runup=on.x>.04f?on.x+on.w+.22f*sq(max(0.f,-dot(speed(on),normal))):f.clock.z;
        float crest=max(clamp(runup,-2.5f,4.5f),max(prior.x,other.x-.10f)-f.clock.y*.79f);
        float dh=max(0.f,crest-runup);
        runoff=dh*(1-smoothstep(.08f,2.5f,wallDist));
        half4 newWall=half4(crest,max(crest,prior.y-f.clock.y*.065f),runoff,runup);
        if(f.clock.y<=0.f){
            newWall=oldWall.read(p);
            runoff=float(newWall.z);
        }
        wall.write(newWall,p);

    }else{
        // Adjacent cells sample this ring when carrying runup inland.
        // Zero is an artificial crest when the tide is below datum.
        wall.write(half4(f.clock.z,f.clock.z,0,f.clock.z),p);
    }
    // A shallow-water solver gives depth-averaged discharge. The aerated
    // skin moves faster. Track its residual velocity and dissipating impact
    // energy without adding mass or momentum to the underlying HLL solver.
    float dt=f.clock.y;
    float4 saved=float4(previousSlip.read(p));
    if(dt<=0){
        nextSlip.write(half4(saved),p);
    }else if(wet>0){
        float2 backtrace=uv-(v*.75f+saved.xy)*dt/BASIN;
        float4 old=float4(previousSlip.sample(linearEdge,backtrace,level(0)));
        float2 outDir=unit2(-trains[0].xy*float2(1,.72));
        float shoal=smoothstep(-4.73f,-3.06f,s.w);
        float region=max(.78f*(1-smoothstep(1.27f,5.3f,wallDist)),shoal);
        float wallJet=(1-smoothstep(.2f,3.9f,wallDist))*saturate(.86f*collision+.67f*runoff);
        float hit=wet*region*saturate(1.35f*wallJet+.62f*agitation+.29f*splash);
        float activity=moving*max(hit,old.z*exp(-dt*.38f));
        float2 jetDir=unit2(outDir+normal*(.77f*edge+.54f*wallJet));
        float recovery=saturate(activity+region*.44f);
        float strength=region*(1.23f+3.03f*activity)+wallJet*1.87f;
        float2 desired=jetDir*strength;
        float transfer=1-exp(-dt*(.86f+2.6f*hit));
        float2 drift=mix(old.xy,desired*moving,transfer);
        drift-=normal*min(0.f,dot(drift,normal))*edge;
        float2 curl=unit2(float2(-g.y,g.x));
        drift+=curl*dt*clamp(vort,-2.f,2.f)*activity*.19f;
        nextSlip.write(half4(float4(drift*wet,activity,region*recovery*moving)),p);
    }else nextSlip.write(half4(0),p);
    surf.write(half4(h,v.x,v.y,s.x),p);
    drives.write(half4(agitation,splash,clamp(div,-8.f,8.f),runoff),p);
}
// Advect foam and trapped air separately. A turbulent drift adds sub-grid
// detail, while the surface velocity and the source terms come from SWE.
kernel void carryWhitewater(constant Frame& f [[buffer(0)]],
                      texture2d<half,access::sample> surf [[texture(0)]],
                      texture2d<half,access::sample> drive [[texture(1)]],
                      texture2d<float,access::sample> bed [[texture(2)]],
                      texture2d<half,access::sample> src [[texture(3)]],
                      texture2d<half,access::write> dst [[texture(4)]],
                      texture2d<half,access::sample> detail [[texture(5)]],
                      texture2d<half,access::sample> oldPaths [[texture(6)]],
                      texture2d<half,access::write> paths [[texture(7)]],
                      texture2d<half> nowSlip [[texture(8)]],
                      texture2d<half> oldFront [[texture(9)]],
                      texture2d<half,access::write> newFront [[texture(10)]],
                      uint2 p [[thread_position_in_grid]]){
    float2 uv=(float2(p)+.5)/FOAM_N;
    float2 pos=fromUV(uv);
    float dt=f.clock.y;
    float4 a=float4(surf.sample(linearEdge,uv,level(0)));
    float4 b=bed.sample(linearEdge,uv,level(0));
    float4 gen=float4(drive.sample(linearEdge,uv,level(0)));
    float4 chaos=float4(detail.sample(trilinear,(pos+float2(.62,-.27)*f.clock.x)*.062,level(2)));
    float2 curl=(chaos.zw-.422f)*2;
    float4 jetLayer=float4(nowSlip.sample(linearEdge,uv,level(0)));
    float moving=excitation(f,length(a.yz));
    float2 vel=a.yz+moving*curl*(.67f+gen.x*1.42f+jetLayer.z);
    float dist=max(0.f,b.y);
    float edge=1.f-smoothstep(.25f,4.f,dist);
    float wet=smoothstep(.01f,.21f,a.w);
    float speed1=length(a.yz);
    float influence=1-smoothstep(.35f,7.2f,dist);
    float wakeZone=jetLayer.w;
    float2 drift=vel+jetLayer.xy+moving*b.zw*(influence*.47f+gen.w*.6f);
    float2 coord=uv-drift*dt/BASIN;
    // Staggered integrated pathlines. Each coordinate is reset while its
    // blend weight is zero. Backtracing includes the movement of the foam.
    float4 movement=float4(oldPaths.sample(linearEdge,coord,level(0)));
    float2 cycle=float2(0,.5)+f.clock.x/pathSeconds;
    float2 prior=cycle-dt/pathSeconds;
    movement.xy=(floor(cycle.x)>floor(prior.x))?float2(0):movement.xy+dt*drift;
    movement.zw=(floor(cycle.y)>floor(prior.y))?float2(0):movement.zw+dt*drift;
    paths.write(half4(clamp(movement,-10.f,10.f)),p);
    float4 old=float4(src.sample(linearEdge,uv-drift*dt/BASIN,level(0)));
    float foam0=old.x;
    float air0=float(src.sample(linearEdge,uv-(drift*.87f+float2(-.34f,.074f))*dt/BASIN,level(0)).y);
    float jet=saturate(gen.x+gen.w*.56f+edge*(.085f+.088f*speed1));
    float mixRate=.57+.43*sin(dot(pos,float2(.5,.63))+f.clock.x*.83);
    float diffuse=influence*influence*(.017+.081*min(2.f,speed1)*mixRate);
    float source=(jet+diffuse+.115f*jetLayer.z+.045f*wakeZone)*wet;
    float patches=chaos.x;
    float scatter=(patches+.13f)*(.29f*gen.x+.03f*wakeZone)*wet;
    source=(source+scatter)*moving;
    float deep=1.f-smoothstep(-4.53f,-3.12f,b.x);
    float foam=foam0*exp(-dt*(.284f+.15f*saturate(gen.z)+deep*.35f));
    foam+= (1.f-foam)*(1-exp(-dt*source*2.56f));
    float bubbles=air0*exp(-dt*(.212f+.3f*deep));
    bubbles+=(1.f-bubbles)*(1-exp(-dt*(source+moving*wet*.022*wakeZone*saturate(.4+mixRate+gen.x))*5.8f));
    float strength=shoreBlend(pos)*(1.f-smoothstep(1.f,3.f,-b.y));
    // Follow the dilute edge of the return flow beyond the surf zone.
    // The marker travels further than the opaque white foam. It has no
    // feedback into the HLL state. A second tracer tracks compression.
    float2 fan=unit2(float2(-9.4f,4.72f)+(pos-float2(4,-2))*float2(.46f,.54f));
    float2 exportV=.83f*a.yz+.52f*jetLayer.xy+moving*(fan*(1.43f+.38f*chaos.w)+.63f*curl);
    float2 film=float2(oldFront.sample(linearEdge,uv-exportV*dt/BASIN,level(0)).rg);
    float recharge=saturate(source*2.31f+.38f*foam)*smoothstep(.21f,.61f,moving);
    float convergence=saturate(-1.69f*gen.z);
    float2 power=float2(recharge*2.1f,convergence*film.x*2.7f);
    film*=exp(-dt*float2(.109f,.542f));
    film+=(1.f-film)*(1.f-exp(-dt*power));
    newFront.write(half4(half2(film*wet*strength),0,0),p);
    float2 back=old.zw;
    back=back*exp(-dt*.56f)+drift*dt;
    dst.write(half4(foam*strength,bubbles*strength,back.x,back.y),p);
}
