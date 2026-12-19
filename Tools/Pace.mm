// Native, three-frames-in-flight timing run. CPU encode, GPU time,
// end-to-end submission deadline and optional layer presentation are
// intentionally different series. The output is one row per frame.
#import <AppKit/AppKit.h>
#import <mach/mach_time.h>
#include <pthread.h>
#include "../Source/Engine.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <string>
#include <vector>
using namespace ocean;
namespace {
struct Series {
    std::vector<double> x;
    void add(double value){ if(std::isfinite(value))x.push_back(value); }
    void print(const char* name){
        if(!x.size())return;
        std::sort(x.begin(),x.end());
        auto q=[&](double k){return x[size_t((x.size()-1)*k)];};
        printf("%-22s n %6zu   p50 %7.3f   p95 %7.3f   p99 %7.3f   max %7.3f ms\n",name,x.size(),q(.5),q(.95),q(.99),x.back());
    }
};
struct Timing { double intended=0,cpuStart=0,cpuEnd=0;int thermal=0; };
struct Presented {
    std::vector<double> stamp;
    std::atomic<int> callbacks{0};
    std::mutex m;
    Presented(int n):stamp(n){}
    void post(int index,double time) {
        std::lock_guard<std::mutex> lock(m);
        stamp[index]=time;callbacks++;
    }
};
void spinEvents(){
    while(auto event=[NSApp nextEventMatchingMask:NSEventMaskAny untilDate:nil inMode:NSDefaultRunLoopMode dequeue:YES])
        [NSApp sendEvent:event];
    [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate date]];
}
}
int main(int argc,char**argv){
    @autoreleasepool{
        try{
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
            int w=3024,h=1964,seconds=60,mode=1,selected=-1;
            float headroom=1.2f;
            std::string csv;
            bool present=false,storm=false,mini=false;
            for(int i=1;i<argc;i++){
                std::string key=argv[i];
                auto value=[&](){ if(i+1>=argc) throw std::runtime_error(key);return argv[++i]; };
                if(key=="-w")w=atoi(value());
                else if(key=="-h")h=atoi(value());
                else if(key=="--seconds")seconds=atoi(value());
                else if(key=="--mode")mode=atoi(value());
                else if(key=="-i")selected=atoi(value());
                else if(key=="--window")present=true;
                else if(key=="--preview")present=mini=true;
                else if(key=="--storm")storm=true;
                else if(key=="--csv")csv=value();
                else throw std::runtime_error("Use --seconds N --mode 0|1|2 [--window] [--storm] [--csv new.csv]");
            }
            if(seconds<1 || seconds>3600 || w<640 || w>8192 || h<360 || h>8192 || mode<0 || mode>2 ||
               selected>=shots || selected< -1)throw std::runtime_error("Check duration, dimensions, camera and mode.");
            auto dev=MTLCreateSystemDefaultDevice();
            Quality q;q.measure=true;
            if(mode==0){q.scale=std::clamp(sqrtf(2180000.f/(float(w)*h)),.49f,.82f);q.patches=58;}
            else if(mode==1)q.patches=78;
            else {q.antialias=4;q.patches=104;}
            const int fps=mode==0?120:60;
            const double dt=1./fps;
            int n=fps*seconds;
            auto timed=std::make_shared<Presented>(n);
            NSWindow *window=nil; CAMetalLayer *layer=nil;
            if(present){
                [NSApplication sharedApplication];[NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];[NSApp finishLaunching];
                auto screen=NSScreen.mainScreen;
                headroom=std::clamp(float(screen.maximumExtendedDynamicRangeColorComponentValue),1.f,2.7f);
                double dw=mini?240.:std::min({screen.visibleFrame.size.width*.88,1248.,double(w)*.5});
                NSRect box=NSMakeRect(0,0,dw,std::min(dw*h/w,screen.visibleFrame.size.height*.88));
                window=[[NSPanel alloc] initWithContentRect:box styleMask:NSWindowStyleMaskNonactivatingPanel|
                                                         (mini?NSWindowStyleMaskBorderless:(NSWindowStyleMaskTitled|NSWindowStyleMaskClosable))
                                               backing:NSBackingStoreBuffered defer:NO];
                window.releasedWhenClosed=NO;window.title=@"Ocean  ·  Frame timing";
                window.contentView.wantsLayer=YES;layer=[CAMetalLayer layer];
                layer.device=dev;layer.pixelFormat=MTLPixelFormatRGBA16Float;
                auto space=CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
                layer.colorspace=space;CGColorSpaceRelease(space);
                layer.wantsExtendedDynamicRangeContent=YES;
                layer.displaySyncEnabled=YES;layer.maximumDrawableCount=3;layer.allowsNextDrawableTimeout=YES;
                window.contentView.layer=layer;layer.contentsScale=window.backingScaleFactor;
                layer.drawableSize=CGSizeMake(w,h);
                window.hidesOnDeactivate=NO;
                if(mini){
                    window.ignoresMouseEvents=YES;
                    [window setFrameOrigin:NSMakePoint(NSMinX(screen.visibleFrame)+12,NSMinY(screen.visibleFrame)+12)];
                }else [window center];
                [window orderFrontRegardless];spinEvents();
                [CATransaction flush];
            }
            auto assets=[NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:@"Resources"];
            Engine engine(dev,assets,MTLPixelFormatRGBA16Float);
            engine.resize(w,h,q);
            auto surface=engine.captureTarget();
            Controls c;c.autoTide=true;c.headroom=headroom;
            if(storm){seaPreset(c,3);c.autoTide=true;}
            c.lens=shot(std::max(0,selected));
            engine.reset(c,-15);engine.warm(c,15);
            for(int i=0;i<12;i++)@autoreleasepool {engine.draw(surface,nil,c,0,true);}
            printf("%s   %dx%d to %dx%d, %.0f Hz, EDR %.2f   %s. %d seconds, %s, %s.\n",
                   dev.name.UTF8String,int(w*q.scale+.5),int(h*q.scale+.5),w,h,double(fps),headroom,present?"CAMetalLayer":"offscreen",
                   seconds,storm?"storm":"normal",selected<0?"tour":"fixed camera");
            fflush(stdout);
            engine.startTiming(n);
            std::vector<Timing> cpu(n);
            mach_timebase_info_data_t timebase;mach_timebase_info(&timebase);
            double ticks=1.e9*timebase.denom/timebase.numer;
            uint64_t origin=mach_absolute_time()+uint64_t(.065*ticks);
            double start=origin/ticks;
            int thermal=0,peakState=0;
            for(int i=0;i<n;i++)@autoreleasepool{
                auto& f=cpu[i];
                f.intended=start+i*dt;
                mach_wait_until(origin+uint64_t((dt*i)*ticks));
                f.cpuStart=CACurrentMediaTime();
                if(present){
                    spinEvents();
                    if(!window.visible)throw std::runtime_error("Window closed.");
                }
                if(i%fps==0){
                    thermal=int(NSProcessInfo.processInfo.thermalState);
                    peakState=std::max(peakState,thermal);
                    if(i%(fps*30)==0){
                        auto status=engine.stats();
                        printf("%4ds  %.2f ms  %6u particles   %.1f MiB   thermal %d\n",i/fps,status.gpu,status.alive,status.resident/1048576.,thermal);
                        fflush(stdout);
                    }
                }
                f.thermal=thermal;
                if(selected<0)c.lens=moveCamera((i+1)*dt);
                auto draw=present?[layer nextDrawable]:nil;
                if(present){
                    if(!draw || draw.texture.width!=w || draw.texture.height!=h)
                        throw std::runtime_error("Drawable changed.");
                    [draw addPresentedHandler:^(id<MTLDrawable> d){timed->post(i,d.presentedTime);}];
                }
                engine.draw(draw?draw.texture:surface,draw,c,dt);
                f.cpuEnd=CACurrentMediaTime();
                if(f.cpuEnd>f.intended+5)throw std::runtime_error("Over 5 s behind schedule.");
            }
            auto gpu=engine.timing();
            if(int(gpu.size())!=n)throw std::runtime_error("Lost GPU feedback.");
            if(present){
                double timeout=CACurrentMediaTime()+1.5;
                while(timed->callbacks<n && CACurrentMediaTime()<timeout){
                    @autoreleasepool{spinEvents();[NSThread sleepForTimeInterval:.002];}
                }
                [window close];
            }
            std::lock_guard<std::mutex> lock(timed->m);
            Series encode,gpuMS,deadline,interval,overhead,alpha;
            FILE* out=csv.empty()?nullptr:fopen(csv.c_str(),"wx");
            if(!csv.empty()&&!out)throw std::runtime_error("Choose a new CSV path.");
            if(out)fputs("frame,sim_s,thermal,cpu_ms,gpu_ms,wakeup_ms,ready_ms,display_ms,tide_m,ledge_depth_m,drops,metal_mib\n",out);
            double lastDisplay=0;
            unsigned peakDrops=0;size_t peakBytes=0;
            int overGPU=0,overEnd=0,shown=0,late=0,atCapacity=0;
            for(int i=0;i<n;i++){
                auto f=cpu[i];auto g=gpu[i];auto& s=g.stats;
                if(s.error || !std::isfinite(s.gpu) || s.gpu<=0 || (i&&s.step-gpu[i-1].stats.step!=120/fps) ||
                   !std::isfinite(s.gauge.x) || s.alive>SPRAY_CAP || !std::isfinite(simd::length(s.surf)))
                    throw std::runtime_error("Invalid timing feedback or simulation values.");
                double cost=(f.cpuEnd-f.cpuStart)*1000,delay=(f.cpuStart-f.intended)*1000;
                double ready=(g.end-f.intended)*1000;
                double shownAt=timed->stamp[i];
                encode.add(cost);gpuMS.add(s.gpu);deadline.add(ready);overhead.add(delay);
                if(g.end<g.start || ready<0 || ready>5500)throw std::runtime_error("Inconsistent clock.");
                peakBytes=std::max(peakBytes,s.resident);peakDrops=std::max(peakDrops,s.alive);
                overGPU+=s.gpu>dt*1000.;overEnd+=ready>dt*1000.;atCapacity+=s.alive==SPRAY_CAP;
                if(shownAt>0){
                    shown++;
                    if(lastDisplay>0){
                        interval.add((shownAt-lastDisplay)*1000);
                        late+=(shownAt-lastDisplay)>dt*1.21;
                    }
                    alpha.add((shownAt-f.intended)*1000);lastDisplay=shownAt;
                }
                if(out)fprintf(out,"%d,%.6f,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%u,%.2f\n",i,s.simTime,f.thermal,cost,s.gpu,delay,
                               ready,shownAt>0?(shownAt-start)*1000:-1.,s.tide,s.gauge.x,s.alive,s.resident/1048576.);
            }
            if(out){bool ok=!ferror(out);if(fclose(out)||!ok)throw std::runtime_error("CSV write.");}
            printf("%d frames   GPU within %.3f ms: %.3f%%   ready by target: %.3f%%\n",n,1000*dt,100.-overGPU*100./n,100.-overEnd*100./n);
            overhead.print("Wakeup delay");encode.print("CPU / drawable");gpuMS.print("GPU elapsed");deadline.print("Planned to GPU end");
            if(present){
                printf("Presented %d/%d   callbacks %d   intervals over 1.21 ticks %d\n",shown,n,timed->callbacks.load(),late);
                interval.print("Presentation interval");alpha.print("Planned to display");
            }
            printf("Peak %u drops, %d frames at capacity. %.1f MiB peak, worst thermal state %d. %u ML forecasts.\n",
                   peakDrops,atCapacity,peakBytes/1048576.,peakState,engine.stats().forecasts);
        }catch(const std::exception& e){fprintf(stderr,"Pace: %s\n",e.what());return 1;}
    }
}
