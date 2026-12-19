#pragma once
// Included only in the offline probe, inside namespace ocean.
// Synchronize here, never on the application's frame path.
static Buf snapshot(id<MTLDevice> dev,Tex tex,size_t bytes,unsigned layer=0) {
    size_t w=tex.width,h=tex.height;
    Buf copy=[dev newBufferWithLength:w*h*bytes options:MTLResourceStorageModeShared];
    auto queue=[dev newCommandQueue];auto cb=[queue commandBuffer];auto blit=[cb blitCommandEncoder];
    [blit copyFromTexture:tex sourceSlice:layer sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
         sourceSize:grid(int(w),int(h)) toBuffer:copy destinationOffset:0
         destinationBytesPerRow:w*bytes destinationBytesPerImage:w*h*bytes];
    [blit endEncoding];[cb commit];[cb waitUntilCompleted];
    ensure(!cb.error,@"Readback",cb.error);
    return copy;
}
static Buf bufferSnapshot(id<MTLDevice> dev,Buf input) {
    Buf output=[dev newBufferWithLength:input.length options:MTLResourceStorageModeShared];
    auto queue=[dev newCommandQueue];auto cb=[queue commandBuffer];auto blit=[cb blitCommandEncoder];
    [blit copyFromBuffer:input sourceOffset:0 toBuffer:output destinationOffset:0 size:input.length];
    [blit endEncoding];[cb commit];[cb waitUntilCompleted];
    ensure(!cb.error,@"Buffer readback",cb.error);
    return output;
}
struct SeaRange {
    double volume=0;
    float velocity=0,depth=0,residual=0;
    int wet=0;
};
static SeaRange inspectWater(Buf b,float stillLevel) {
    SeaRange a;
    auto data=(const float4*)b.contents;
    for(unsigned i=0;i<GRID*GRID;i++){
        auto q=data[i];
        for(int j=0;j<4;j++)if(!std::isfinite(q[j]))throw std::runtime_error("Nonfinite SWE value");
        if(q.x<0)throw std::runtime_error("Negative water depth");
        if(q.x<.0015f && simd::length(q.yz)>1e-6f)throw std::runtime_error("Dry momentum");
        float vel=simd::length(q.yz)/std::max(.025f,q.x);
        a.volume+=q.x*double(DX)*DX;
        a.velocity=std::max(a.velocity,vel);
        a.depth=std::max(a.depth,q.x);
        if(q.x>.01f)a.wet++;
        a.residual=std::max(a.residual,std::abs(q.x-std::max(0.f,stillLevel-q.w)));
    }
    ensure(a.wet>0 && a.wet<GRID*GRID && a.velocity<6.601f,@"Wet cells or speed");
    return a;
}
static float maxFields(Buf b,int components=4){
    auto values=(const __fp16*)b.contents;
    float peak=0;
    for(size_t i=0;i<b.length/2;i++){
        float v=values[i];
        if(!std::isfinite(v))throw std::runtime_error("Nonfinite half field");
        if(i%4<unsigned(components))peak=std::max(peak,std::abs(v));
    }
    return peak;
}
static void checkSpectrum(id<MTLDevice> dev,Tex seed,Tex dist,float t){
    // Independent direct sum with double precision, no FFT or packing.
    constexpr int N=BAND_N;
    const int coords[][2]={{0,0},{1,0},{0,1},{3,7},{65,133},{88,187},{163,5},{255,251},{203,49}};
    for(unsigned band=0;band<BANDS;band++)@autoreleasepool {
        auto h=snapshot(dev,seed,16,band),d=snapshot(dev,dist,8,band);
        const float4* h0=(const float4*)h.contents;
        const auto* xyz=(const __fp16*)d.contents;
        const double L[]={112.,17.6,2.81};
        double maxErr=0,power=0,err=0;
        for(auto& pixel:coords){
            int u=pixel[0],v=pixel[1];
            double ref[3]={0,0,0};
            for(int j=0;j<N;j++)for(int i=0;i<N;i++){
                int x=i<N/2?i:i-N,y=j<N/2?j:j-N;
                if(!(x||y))continue;
                double mag=std::hypot(x,y),omega=std::sqrt(9.81*mag*2*M_PI/L[band]);
                auto H=h0[i+j*N];
                double c=std::cos(omega*t),s=std::sin(omega*t);
                double re=(double(H.x)+H.z)*c+(double(H.y)-H.w)*s;
                double im=(double(H.y)+H.w)*c+(double(H.z)-H.x)*s;
                double theta=2*M_PI*(x*u+y*v)/N,C=std::cos(theta),S=std::sin(theta);
                double scale=-1.17*(im*C+re*S)/mag;
                ref[0]+=x*scale;ref[1]+=re*C-im*S;ref[2]+=y*scale;
            }
            for(int channel=0;channel<3;channel++){
                double delta=ref[channel]-double(xyz[(u+v*N)*4+channel]);
                maxErr=std::max(maxErr,std::abs(delta));
                power+=ref[channel]*ref[channel];err+=delta*delta;
            }
        }
        double rel=std::sqrt(err/power);
        printf("  DFT t=%5.3f L=%6.2f m   relative L2 %.3g   max %.3g m\n",t,L[band],rel,maxErr);
        ensure(power>1e-7 && rel<.001 && maxErr<.00035,@"Spectral transform");
    }
}
// This path is deliberately opt-in: full resolution CPU readback is not
// part of the frame time benchmark. Test *before* the display shoulder.
float2 Engine::scan(){
    p->allDone();
    auto color=snapshot(p->dev,p->hdr,8);
    const auto* data=(const __fp16*)color.contents;
    float lo=1.e10f,hi=-1.e10f;
    double sum=0;
    unsigned failures=0;
    for(size_t i=0;i<color.length/8;i++){
        const auto* v=data+4*i;
        float a=v[0],b=v[1],c=v[2];
        float m=std::min({a,b,c}),M=std::max({a,b,c});
        if(!(a>=-.005f && b>=-.005f && c>=-.005f && M<62.f)){
            if(failures++<4)
                fprintf(stderr,"HDR t %.4f  x %zu y %zu   %.3g %.3g %.3g\n",p->time(),i%p->width,i/p->width,a,b,c);
        }
        sum+=b;lo=std::min(lo,m);hi=std::max(hi,M);
    }
    ensure(!failures && sum>.0002*p->width*p->height,@"Invalid HDR frame");
    if(p->sceneFrame.atmosphere.w>.5f){
        auto mist=snapshot(p->dev,p->mistMap,8);
        auto values=(const __fp16*)mist.contents;
        for(size_t j=0;j<mist.length/2;j+=4){
            float a=values[j],weight=values[j+1],depth=values[j+2];
            if(!(a>=0 && a<=1.f && weight>=0 && weight<=a+.001f &&
                 depth>=0 && std::isfinite(depth) && values[j+3]==0))
                throw std::runtime_error("Invalid mist integral");
        }
    }
    return {lo,hi};
}
// A matched pair, apart from the still water datum. The reservoir, inlet
// and shelf gauge are sampled directly in the conserved HLL state.
void Engine::compareTides(NSString* csv){
    auto target=captureTarget();
    NSMutableString* table=[NSMutableString stringWithString:
        @"datum_m,elapsed_s,volume_m3,wet_m2,reef_wet_m2,ledge_depth_m,ledge_speed_mps,impact,particles\n"];
    struct Summary {int count=0,hits=0;double area=0,volume=0,reef=0,maxDepth=0;};
    Summary runs[2];
    for(int test=0;test<2;test++){
        Controls scene;scene.tide=test?1.06f:-1.06f;scene.neural=false;
        scene.lens=shot(8);
        reset(scene,-15);warm(scene,15);
        auto& result=runs[test];float bedHeight=0;
        for(int i=0;i<1800;i++)@autoreleasepool{
            draw(target,nil,scene,i?1./60.:0,true);
            if(i%6)continue;
            auto q=snapshot(p->dev,p->state[p->stateIndex],16);
            auto sea=inspectWater(q,scene.tide);
            auto h=(const float4*)q.contents;
            int ledge=0;
            for(int z=GRID/2+12;z<GRID/2+32;z++)
                for(int x=GRID/2+24;x<GRID/2+40;x++){
                    auto state=h[z*GRID+x];
                    ledge+=(state.w>0 && state.w<=1.5f && state.x>.01f);
                }
            float4 point=h[GAUGE_Z*GRID+GAUGE_X];
            float speed=simd::length(point.yz)/std::max(.025f,point.x);
            auto stat=stats();bedHeight=point.w;
            ensure(simd::all(point==stat.gauge),@"Telemetry differs from conserved state");
            result.count++;result.hits+=point.x>.01f;
            result.volume+=sea.volume;result.area+=sea.wet*DX*DX;result.reef+=ledge*DX*DX;
            result.maxDepth=std::max(result.maxDepth,double(point.x));
            [table appendFormat:@"%.2f,%.1f,%.5f,%.4f,%.4f,%.6f,%.6f,%.6f,%u\n",
                scene.tide,i/60.,sea.volume,sea.wet*DX*DX,ledge*DX*DX,point.x,speed,stat.surf.x,stat.alive];
        }
        double n=result.count;
        printf("Datum %+.2f m  %.0f samples   mean wet area %.3f m2   volume %.2f m3   reef wet %.3f m2\n",
            scene.tide,n,result.area/n,result.volume/n,result.reef/n);
        printf("  (7.125,4.125) bed %+.3f m   depth >1 cm for %d samples (%.1f%%)   peak depth %.3f m\n",
            bedHeight,result.hits,100.*result.hits/n,result.maxDepth);fflush(stdout);
    }
    ensure(runs[0].count==300 && runs[1].count==300 && runs[1].hits>runs[0].hits &&
           runs[1].reef>runs[0].reef && runs[1].volume>runs[0].volume,@"Matched tide runs");
    NSError* err=nil;
    ensure([table writeToFile:csv atomically:YES encoding:NSUTF8StringEncoding error:&err],@"Tide CSV",err);
    printf("PASS   Matched 30 s tide trials at 10 Hz.\n");
}
void Engine::validate() {
    printf("Ocean GPU checks on %s\n",p->dev.name.UTF8String);
    Tex target=captureTarget();
    auto water=[&](float level){
        p->allDone();
        return inspectWater(snapshot(p->dev,p->state[p->stateIndex],16),level);
    };
    auto rills=[&](){
        auto data=bufferSnapshot(p->dev,p->film[p->filmIndex]);
        const __fp16* x=(const __fp16*)data.contents;
        maxFields(data);
        int wet=0;
        for(int i=0;i<p->drainCount;i++){
            float a=x[i*4],b=x[i*4+1],c=x[i*4+2],d=x[i*4+3];
            ensure(a>=0 && a<=4 && b>=0 && b<=a+.003 && c>=0 && c<=1 && d>=0 && d<=45,@"Cliff film");
            if(a>.013)wet++;
        }
        return wet;
    };
    auto expectRange=[&](){
        ensure(!stats().error && stats().alive<=SPRAY_CAP,@"GPU or particle bounds");
        ensure(maxFields(snapshot(p->dev,p->foams[p->foamIndex],8),2)<=1.001f,@"Foam range");
        ensure(maxFields(snapshot(p->dev,p->fronts[p->foamIndex],4))<=1.001f,@"Outflow markers");
        maxFields(snapshot(p->dev,p->surface,8));
        maxFields(snapshot(p->dev,p->impulse,8));
        maxFields(snapshot(p->dev,p->wall[p->wallIndex],8));
        maxFields(snapshot(p->dev,p->slip[p->wallIndex],8));
        maxFields(snapshot(p->dev,p->paths[p->foamIndex],8));
        maxFields(snapshot(p->dev,p->offshore[p->capIndex],8));
        ensure(maxFields(snapshot(p->dev,p->visibility,8))<=1.f,@"Wave visibility");
        ensure(maxFields(snapshot(p->dev,p->sunlight,2))<=20.f,@"Focused irradiance");
        scan();
        auto gauge=stats().gauge;
        ensure(gauge.x>=0 && gauge.x<12 && fabsf(gauge.w-.59f)<.001f,@"Gauge depth or bed");
        auto audio=stats().surf;
        ensure(audio.x>=0 && audio.x<=1 && audio.y>=0 && audio.y<=1 && fabsf(audio.z)<=1 && audio.w>=0,@"Surf meter");
    };
    Controls c;c.neural=false;c.swell=c.wind=0;
    int oldWet=0;
    for(float level:{-1.25f,0.f,1.25f})@autoreleasepool {
        c.tide=level;reset(c,0);
        auto before=water(level);
        warm(c,6.f);
        draw(target,nil,c,0,true);
        auto lake=water(level);
        float generated=maxFields(snapshot(p->dev,p->foams[p->foamIndex],8),2);
        printf("  lake %+5.2f m   %d wet   max dh %.3g m   max |v| %.3g m/s   delta volume %.3g m3   foam %.3g\n",
               level,lake.wet,lake.residual,lake.velocity,lake.volume-before.volume,generated);
        ensure(lake.velocity<.0005 && lake.residual<.0001 && fabs(before.volume-lake.volume)<.01,@"Lake balance");
        ensure(lake.wet>oldWet && generated<.001 && stats().alive==0,@"Wet/dry lake or foam at rest");
        ensure(maxFields(snapshot(p->dev,p->mistMap,8))<.0001f,@"Mist at rest");
        ensure(rills()==0 && stats().surf.w<1.e-6f && stats().surf.y<1.e-6f,@"Resting film or surf sound");
        // No wind at the flat water test. Check the refracted flux density
        // away from the map's border, the receiving shelf and cliff shadow.
        auto light=snapshot(p->dev,p->sunlight,2);
        const auto* data=(const __fp16*)light.contents;
        double sum=0,sumSq=0;unsigned n=0;
        for(int y=LIGHT_N*80/384;y<LIGHT_N*180/384;y++)for(int x=LIGHT_N*25/384;x<LIGHT_N*72/384;x++){
            float power=data[y*LIGHT_N+x];sum+=power;sumSq+=power*power;n++;
        }
        printf("  calm irradiance in clear patch   mean %.5f   std %.5f\n",sum/n,sqrt(std::max(0.,sumSq/n-sum*sum/n/n)));
        ensure(sum/n>.9 && sum/n<1.15,@"Clear patch irradiance");
        expectRange();
        oldWet=lake.wet;
    }
    c.tide=0;reset(c,0);draw(target,nil,c,0,true);
    auto before=water(0);
    c.push={.43f,.45f,4,1.24f};draw(target,nil,c,0,true);
    auto picked=stats().lastPush;
    c.push={};
    auto kicked=water(0);
    ensure(picked.z>0 && kicked.velocity>3.9 && before.volume==kicked.volume,@"Pick or mass addition");
    for(int i=0;i<30;i++)draw(target,nil,c,1./60.,true);
    auto moved=water(0);
    printf("  impulse at (%.2f, %.2f)   instantaneous delta volume %.5g m3   peak dh after 0.5s %.3g m\n",
           picked.x,picked.y,kicked.volume-before.volume,moved.residual);
    ensure(moved.residual>.025f,@"Impulse failed to propagate");
    auto step=stats().step;
    auto prev=snapshot(p->dev,p->state[p->stateIndex],16);
    auto frozen=bufferSnapshot(p->dev,p->film[p->filmIndex]);
    for(int j=0;j<VIEW_MODES;j++){c.debug=j;draw(target,nil,c,0,true);}
    auto now=snapshot(p->dev,p->state[p->stateIndex],16);
    ensure(stats().step==step && !memcmp(prev.contents,now.contents,now.length),@"Paused state advanced");
    auto film=bufferSnapshot(p->dev,p->film[p->filmIndex]);
    ensure(!memcmp(film.contents,frozen.contents,frozen.length),@"Paused runoff advanced");
    c.debug=0;
    c.push={.94f,.031f,3,1};draw(target,nil,c,0,true);
    ensure(stats().lastPush.z==0,@"Land accepted a click");
    c=Controls{};c.neural=false;
    for(float t:{0.f,3.125f}){
        reset(c,t);draw(target,nil,c,0,true);
        checkSpectrum(p->dev,p->h0,p->disp,t);
    }
    // Exercise the actual changing boundary, not only different initial states.
    c.swell=0;c.wind=0;c.autoTide=true;
    reset(c,0);warm(c,21);auto high=water(0);warm(c,42);auto low=water(0);
    printf("  tidal response at +21 / +63 s   wet %d / %d   volume %.1f / %.1f m3\n",
           high.wet,low.wet,high.volume,low.volume);
    ensure(high.wet>low.wet && high.volume>low.volume*1.15,@"Tide failed to propagate");
    c=Controls{};c.swell=1.6f;c.wind=1.7f;c.spray=1.8f;c.autoTide=true;
    for(float tide:{-1.25f,1.25f}){
        c.tide=tide;reset(c,tide<0?46.f:6.f);
        float depth=0,velocity=0;
        unsigned alive=0;int peakFilm=0;float pressure=0;
        for(int j=0;j<10;j++)@autoreleasepool{
            warm(c,3.f);draw(target,nil,c,1./60.,true);
            auto sea=water(tide);expectRange();
            depth=std::max(depth,sea.depth);velocity=std::max(velocity,sea.velocity);
            alive=std::max(alive,stats().alive);
            peakFilm=std::max(peakFilm,rills());pressure=std::max(pressure,stats().surf.x);
        }
        printf("  storm %+5.2f m   %u steps   max h %.2f m   max |v| %.3f m/s   sampled peak drops %u\n",
                tide,stats().step,depth,velocity,alive);
        printf("  wall cells with water %d of %d   impact meter %.3f\n",peakFilm,p->drainCount-1,pressure);
        ensure(depth<15 && alive>0 && alive<SPRAY_CAP && peakFilm>100 && pressure>.05f,@"Storm bounds");
    }
    printf("PASS   Lake at rest, wetting, pick, pause, FFT, light, tide, runoff, sound and extreme swell.\n");
}
