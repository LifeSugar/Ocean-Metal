#include "../Source/Engine.h"
#include <algorithm>
#include <vector>
#include <string>
#include <numeric>
#include <cstdio>
using namespace ocean;
#include "Shimmer.h"
int main(int argc,char **argv){
 @autoreleasepool {
    try{
    NSString* assets=[NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:@"Resources"],*out=@"frame";
    int w=1280,h=800,count=1,index=0,every=0,report=0,scan=0;float t=0,warm=8,dt=1.f/60;
    const char *dataset=nullptr;
    NSString* tideCSV=nil;
    bool sweep=false,moving=false,read=false,checks=false,save=true,glints=false;
    Shimmer motion;
    Quality q;q.measure=true;Lens custom{};
    Controls c;
    float4 kick={};
    for(int i=1;i<argc;i++){
        std::string k=argv[i];
        auto arg=[&](){if(i+1>=argc)throw std::runtime_error(k);return argv[++i];};
        if(k=="--no-ml")c.neural=false;
        else if(k=="--validate")checks=true;
        else if(k=="--tides")tideCSV=[NSString stringWithUTF8String:arg()];
        else if(k=="--glints")glints=true;
        else if(k=="--scan")scan=atoi(arg());
        else if(k=="--no-save")save=false;
        else if(k=="--preset"){
            int which=atoi(arg());if(which<0 || which>3)throw std::runtime_error("Preset 0...3");
            seaPreset(c,which);
        }
        else if(k=="--auto-tide")c.autoTide=true;
        else if(k=="--foam")c.foam=atof(arg());
        else if(k=="--spray")c.spray=atof(arg());
        else if(k=="--kick"){kick.x=atof(arg());kick.y=atof(arg());kick.z=atof(arg());kick.w=1.24f;}
        else if(k=="--record")dataset=arg();
        else if(k=="--cam") { for(int j=0;j<3;j++)custom.at[j]=atof(arg());custom.distance=atof(arg());custom.yaw=atof(arg());custom.pitch=atof(arg());custom.fov=atof(arg()); }
        else if(k=="-o")out=[NSString stringWithUTF8String:arg()];
        else if(k=="-a")assets=[NSString stringWithUTF8String:arg()];
        else if(k=="-w")w=atoi(arg());
        else if(k=="-h")h=atoi(arg());
        else if(k=="-n")count=atoi(arg());
        else if(k=="-i")index=atoi(arg());
        else if(k=="-s")q.scale=atof(arg());
        else if(k=="--aa")q.antialias=atoi(arg());
        else if(k=="-p")q.patches=atoi(arg());
        else if(k=="-t")t=atof(arg());
        else if(k=="--day")c.daylight=atof(arg());
        else if(k=="--tide")c.tide=atof(arg());
        else if(k=="--wind")c.wind=atof(arg());
        else if(k=="--swell")c.swell=atof(arg());
        else if(k=="--warm")warm=atof(arg());
        else if(k=="--fps")dt=1.f/atof(arg());
        else if(k=="--debug")c.debug=atoi(arg());
        else if(k=="--divider")c.divider=atof(arg());
        else if(k=="--every")every=atoi(arg());
        else if(k=="--report")report=atoi(arg());
        else if(k=="--data")read=true;
        else if(k=="--views")sweep=true;
        else if(k=="--move")moving=true;
        else if(k=="--no-mist")c.mist=false;
        else if(k=="--no-rt")c.trace=false;
        else if(k=="--no-timers")q.measure=false;
        else throw std::runtime_error(k);
    }
    if(w<32||w>16384||h<32||h>16384||count<1||warm<0||warm>300||
       q.scale<.25f||q.scale>1||q.patches<4||q.patches>384||
       dt<=0||dt>.1f||c.divider<0||c.divider>=1||c.debug<0||c.debug>=VIEW_MODES||c.swell<0||c.swell>1.7f||
       c.foam<0||c.foam>2||c.spray<0||c.spray>2||c.wind<0||c.wind>2||fabsf(c.tide)>2.2f||c.daylight<0||c.daylight>1||
       (q.antialias!=0&&q.antialias!=1&&q.antialias!=2&&q.antialias!=4))
        throw std::runtime_error("Invalid probe options. See README.md.");
    auto start=CACurrentMediaTime();
    id<MTLDevice>d=MTLCreateSystemDefaultDevice();
    c.lens=custom.distance>0?custom:shot(index);
    Engine e(d,assets,MTLPixelFormatBGRA8Unorm_sRGB);
    e.resize(w,h,q);if(checks){e.validate();return 0;}
    if(dataset){e.dataset(dataset);return 0;}
    if(tideCSV){e.compareTides(tideCSV);return 0;}
    printf("%s setup %.3f\n",d.name.UTF8String,CACurrentMediaTime()-start);fflush(stdout);
    e.reset(c,t-warm);e.warm(c,warm);
    printf("warm %.3f\n",CACurrentMediaTime()-start);fflush(stdout);
    auto target=e.captureTarget();
    std::vector<double> times;
    double pass[6]={};int m=0;
    float2 bounds={1.e8f,0};unsigned scans=0;
    unsigned maxDrops=0,clipped=0;size_t maxMemory=0;
    for(int j=0;j<count;j++)@autoreleasepool{
        if(moving)c.lens=moveCamera(t+dt*j);
        c.push=j==1?kick:float4{};
        e.draw(target,nil,c,j?dt:0,true);
        c.push={};
        auto stats=e.stats();
        maxDrops=std::max(maxDrops,stats.alive);clipped+=(stats.alive>=SPRAY_CAP);
        maxMemory=std::max(maxMemory,stats.resident);
        if(stats.error || !std::isfinite(stats.gpu) || !std::isfinite(simd::length(stats.surf)) || stats.alive>SPRAY_CAP ||
           simd::any(simd::abs(stats.surf.xyz)>1.001f))throw std::runtime_error("Invalid GPU feedback");
        if(report && (j%report==0 || j==count-1)){
            printf("Frame %d  t %.3f  tide %+.2f m  %6u drops  %6.2f ms  %.1f MiB  surf %.3f wash %.3f pan %+.3f  thermal %ld\n",
                j,stats.simTime,stats.tide,stats.alive,stats.gpu,stats.resident/1048576.,
                stats.surf.x,stats.surf.y,stats.surf.z,(long)NSProcessInfo.processInfo.thermalState);
            fflush(stdout);
        }
        if(j>=std::min(count-1,10)){
            times.push_back(stats.gpu);
            for(int i=0;i<6;i++)pass[i]+=stats.passes[i];
            m++;
        }
        if(scan && (j%scan==0 || j==count-1)){
            auto r=e.scan();scans++;
            bounds.x=std::min(bounds.x,r.x);bounds.y=std::max(bounds.y,r.y);
        }
        if(glints)motion.sample(target);
        if(save&&((every&&!(j%every))||(!every&&j==count-1&&!sweep))){
           saveImage(target,[NSString stringWithFormat:@"%@-%04d.png",out,j]);
        }
    }
    if(glints)motion.report();
    if(scans)printf("Checked %u HDR frames   RGB range %.6g ... %.6g.\n",scans,bounds.x,bounds.y);
    auto stat=e.stats();
    if(report)printf("Peak %u drops, %u frames at capacity, %.1f MiB peak GPU allocation.\n",maxDrops,clipped,maxMemory/1048576.);
    printf("Live %u / %d. Forecast updates %u at %.3f ms, plan ANE %d of %d.\n",stat.alive,SPRAY_CAP,stat.forecasts,stat.forecastMS,stat.ane,stat.operators);
    if(stat.pushCount)printf("Impact target x %.3f z %.3f, velocity %.2f m/s\n",stat.lastPush.x,stat.lastPush.y,stat.lastPush.z);
    if(read)e.check(out.fileSystemRepresentation);
    sort(times.begin(),times.end());
    printf("GPU ms n=%d med %.3f p95 %.3f | coast %.3f FFT %.3f rays %.3f scene %.3f lens %.3f out %.3f, allocated %.1f MiB\n",
        m,times[m/2],times[int(.95*(m-1))],pass[0]/m,pass[1]/m,pass[2]/m,pass[3]/m,pass[4]/m,pass[5]/m,e.stats().resident/1048576.);
    const float daylight=c.daylight;
    if(sweep) for(int i=0;i<shots;i++){
        c.lens=shot(i);c.daylight=i==5?.045f:daylight;
        e.draw(target,nil,c,0,true);saveImage(target,[NSString stringWithFormat:@"%@-v%d.png",out,i]);
    }
    }catch(const std::exception& e){fprintf(stderr,"error: %s\n",e.what());return 1;}
 }
}
