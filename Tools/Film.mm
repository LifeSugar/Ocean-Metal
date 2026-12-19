#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#import <AudioToolbox/AudioToolbox.h>
#include "../Source/Engine.h"
#include "../Source/SurfMix.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
#include "Breakdown.h"
using namespace ocean;
namespace {
struct Shot {
    const char* name;
    float seconds,start,speed,swell,wind,tide,light,level;
    Lens a,b;
    bool storm=false;
    float foam=1.f,spray=1.f;
    Lens motion(float x)const{
        float k=x*.55f+.45f*x*x*(3-2*x);
        return {a.at+(b.at-a.at)*k,a.distance+(b.distance-a.distance)*k,
                a.yaw+(b.yaw-a.yaw)*k,a.pitch+(b.pitch-a.pitch)*k,a.fov+(b.fov-a.fov)*k};
    }
};
const Shot cinematic[]={
    {"Inlet",6.8f,3.38f,1.f,1.03f,1.f,0,.94f,1,
      {{1.78,.09,3.18},39.1f,-11.5f,37.8f,24.8f},{{1.09,.13,1.18},35.5f,-5.f,34.2f,25.6f}},
    {"Roller",5.4f,3.37f,.50f,1.08f,1.09f,-.08f,.91f,1,
      {{-3,.08,-2.12},18,-19,14,38},{{-.57,.18,-3.02},16,-12.5f,12,36}},
    {"Lookout",5.6f,5.31f,1.f,.74f,.82f,.06f,.937f,.77f,
      {{-4.423,5.891,.138},39,-36,12,65},{{-5.1,6.31,-3.52},38,-32,11,60}},
    {"Reef pool",4.8f,5.26f,1.f,.078f,.49f,-1.07f,.932f,.88f,
      {{2.3,-.46,3.4},19,42,48,35},{{5.45,-.15,2.3},18,54,39,36},false,.17f},
    {"Incoming tide",5.3f,4.6f,1.f,1.11f,1.08f,.76f,.84f,.83f,
      {{-1.2,.15,1.5},45,-23,72,42},{{.41,.21,-3.8},51,4,78,42}},
    {"Impact",6.2f,4.21f,.50f,1.18f,1.18f,.16f,.96f,1.09f,
      {{.43,.79,-4.85},16.9f,9.3f,13.4f,31},{{2.1,.82,-4.7},15.8f,11.3f,12.7f,31.4f}},
    {"Squall",6.1f,3.61f,1,1.51f,1.57f,.18f,.85f,.81f,
      {{-18,.1,-23},54,-11,10.4f,48},{{-13,0,-21},49,-5.1f,11.4f,45},true,.97f,1.35f},
    {"Trade wind",4.8f,9.2f,1,1.16f,1.22f,.41f,.176f,.74f,
      {{-70,.2,-19},35,-88,7,54},{{-72,.18,-26},40,-76,6.4f,55}},
    {"Last light",7.4f,3.24f,1.f,1.16f,1.12f,.04f,.045f,.76f,
      {{-24,.4,-21},46,-35,11.0f,50},{{-32,.6,-24},53,-43,9.5f,48}}
};
// The last pair starts with the same 15 s pre-roll as --tides.
constexpr Lens ledge={{7.125,.59,4.125},21,34,47,38};
const Shot layers[]={
    {"Grid",4.2f,4.72f,1,.98f,.98f,0,.94f,.84f,
      {{-19,.8,-15},42,-21,17,54},{{-14,.2,-12},32,-25,24,50}},
    {"Depth",4.4f,2.95f,1,1.05f,1,-.17f,.94f,.84f,
      {{-6,.17,0},42,-4,61,40},{{-1,.12,-.72},39,2,65,38}},
    {"Breaker",4.4f,3.53f,.50f,1.14f,1.1f,0,.92f,.91f,
      {{-.75f,.32,-3.6},19,-9,16,36},{{.7,.25,-4.25},17,-6,14,36}},
    {"Foam",4.6f,5.39f,.82f,1.f,1.f,0,.94f,.9f,
      {{2.04,.15,2.73},37,-11,41,25},{{1.13,.21,1.21},32,-7,37,26}},
    {"Return",4.8f,5.85f,.63f,1.02f,1.f,0,.92f,.82f,
      {{1.15,.59,-5.24},17,9,17,28},{{1.46,.46,-5.4},15,10,16,26}},
    {"Prediction",5.2f,3.87f,.5f,1.12f,1.06f,.1f,.94f,.87f,
      {{-1.16,.18,-1.33},29,-9,51,35},{{1.08,.12,-2.37},28,-4,53,34}},
    {"Sunlight",4.8f,4.1f,1,.078f,.49f,-1.07f,.93f,.78f,
      {{1.53,-.27,3.52},17,45,53,33},{{3.21,-.26,3.96},15,51,47,33},false,.17f},
    {"Tide study",6.8f,0,1,1,1,-1.06f,.94f,.87f,ledge,ledge}
};
static_assert(std::size(layers)==std::size(breakdown::pages));
struct Movie {
    AVAssetWriter *writer=nil;
    AVAssetWriterInput *video=nil,*audio=nil;
    AVAssetWriterInputPixelBufferAdaptor *adapter=nil;
    CMAudioFormatDescriptionRef audioDesc=nullptr;
    AVAssetWriter *audioWriter=nil;
    NSURL *videoPath,*soundPath,*outPath;
    SurfMix synth;
    int width,height,fps,nSamples;
    std::vector<float> sounds;
    double audioSum=0,peak=0;
    int64_t frames=0;
    void require(bool ok,const char* stage) {
        if(!ok){
            NSString *detail=writer.error.localizedDescription?:@"";
            throw std::runtime_error(std::string(stage)+" "+detail.UTF8String);
        }
    }
    Movie(NSString *file,int w,int h,int rate,int bitrate):width(w),height(h),fps(rate),nSamples(48000/rate),sounds(2*nSamples) {
        NSError *error=nil;
        if([NSFileManager.defaultManager fileExistsAtPath:file])
            throw std::runtime_error("Choose a new movie path to avoid overwriting a file.");
        outPath=[NSURL fileURLWithPath:file];
        auto name=[outPath.URLByDeletingLastPathComponent URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
        videoPath=[name URLByAppendingPathExtension:@"mp4"];
        soundPath=[name URLByAppendingPathExtension:@"m4a"];
        writer=[[AVAssetWriter alloc] initWithURL:videoPath fileType:AVFileTypeMPEG4 error:&error];
        audioWriter=[[AVAssetWriter alloc] initWithURL:soundPath fileType:AVFileTypeAppleM4A error:&error];
        if(!audioWriter)throw std::runtime_error(error.localizedDescription.UTF8String);
        if(!writer)throw std::runtime_error(error.localizedDescription.UTF8String);
        writer.shouldOptimizeForNetworkUse=YES;
        NSDictionary *settings=@{
            AVVideoCodecKey:AVVideoCodecTypeH264, AVVideoWidthKey:@(w), AVVideoHeightKey:@(h),
            AVVideoColorPropertiesKey:@{AVVideoColorPrimariesKey:AVVideoColorPrimaries_ITU_R_709_2,
              AVVideoTransferFunctionKey:AVVideoTransferFunction_ITU_R_709_2,AVVideoYCbCrMatrixKey:AVVideoYCbCrMatrix_ITU_R_709_2},
            AVVideoCompressionPropertiesKey:@{
                AVVideoProfileLevelKey:AVVideoProfileLevelH264HighAutoLevel,
                AVVideoAverageBitRateKey:@(bitrate),AVVideoExpectedSourceFrameRateKey:@(fps),
                AVVideoMaxKeyFrameIntervalKey:@(rate*2),AVVideoAllowFrameReorderingKey:@YES
            }};
        video=[AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
        adapter=[AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:video
            sourcePixelBufferAttributes:@{(NSString*)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_32BGRA),
                (NSString*)kCVPixelBufferWidthKey:@(w),(NSString*)kCVPixelBufferHeightKey:@(h),
                (NSString*)kCVPixelBufferIOSurfacePropertiesKey:@{}}];
        video.preferredMediaChunkDuration=CMTimeMake(1,4);
        require([writer canAddInput:video],"Video track");[writer addInput:video];
        AudioStreamBasicDescription pcm={};
        pcm.mSampleRate=48000;pcm.mFormatID=kAudioFormatLinearPCM;
        pcm.mFormatFlags=kLinearPCMFormatFlagIsSignedInteger|kLinearPCMFormatFlagIsPacked;
        pcm.mChannelsPerFrame=2;pcm.mBitsPerChannel=16;pcm.mBytesPerFrame=4;pcm.mBytesPerPacket=4;pcm.mFramesPerPacket=1;
        require(CMAudioFormatDescriptionCreate(kCFAllocatorDefault,&pcm,0,nullptr,0,nullptr,nullptr,&audioDesc)==noErr,"PCM format");
        audio=[AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio outputSettings:@{
            AVFormatIDKey:@(kAudioFormatMPEG4AAC), AVNumberOfChannelsKey:@2, AVSampleRateKey:@48000,
            AVEncoderBitRateKey:@192000} sourceFormatHint:audioDesc];
        audio.preferredMediaChunkDuration=CMTimeMake(1,4);
        require([audioWriter canAddInput:audio],"AAC track");[audioWriter addInput:audio];
        require([audioWriter startWriting],"Audio start");[audioWriter startSessionAtSourceTime:kCMTimeZero];
        require([writer startWriting],"Movie start");[writer startSessionAtSourceTime:kCMTimeZero];
    }
    ~Movie(){
        if(audioWriter.status==AVAssetWriterStatusWriting)[audioWriter cancelWriting];
        [NSFileManager.defaultManager removeItemAtURL:videoPath error:nil];
        [NSFileManager.defaultManager removeItemAtURL:soundPath error:nil];
        if(writer.status==AVAssetWriterStatusWriting)[writer cancelWriting];
        if(audioDesc)CFRelease(audioDesc);
    }
    void ready(AVAssetWriterInput *input){
        double deadline=CACurrentMediaTime()+8.;
        while(!input.readyForMoreMediaData){
            if(writer.status!=AVAssetWriterStatusWriting||audioWriter.status!=AVAssetWriterStatusWriting||CACurrentMediaTime()>=deadline){
                fprintf(stderr,"Waiting for video input at frame %lld.\n",frames);
                require(false,"Encoder backpressure");
            }
            usleep(600);
        }
    }
    void add(Tex tex,const Stats& stat,float wind,float amplitude,const breakdown::Card& card,Tex alt,NSString* proof){
        ready(video);
        CVPixelBufferRef frame=nullptr;
        require(CVPixelBufferPoolCreatePixelBuffer(nullptr,adapter.pixelBufferPool,&frame)==kCVReturnSuccess,"BGRA pool");
        CVPixelBufferLockBaseAddress(frame,0);
        card.composite(tex,alt,width,height,CVPixelBufferGetBaseAddress(frame),CVPixelBufferGetBytesPerRow(frame),proof);
        CVPixelBufferUnlockBaseAddress(frame,0);
        bool accepted=[adapter appendPixelBuffer:frame withPresentationTime:CMTimeMake(frames,fps)];
        CVPixelBufferRelease(frame);require(accepted,"Video sample");
        float *left=sounds.data(),*right=left+nSamples;
        synth.render(left,right,nSamples,stat.surf,wind,amplitude*.87f);
        CMBlockBufferRef data=nullptr;
        size_t total=nSamples*4;
        require(CMBlockBufferCreateWithMemoryBlock(nullptr,nullptr,total,kCFAllocatorDefault,nullptr,0,total,
                    kCMBlockBufferAssureMemoryNowFlag,&data)==noErr,"PCM block");
        char *buf=nullptr;
        require(CMBlockBufferGetDataPointer(data,0,nullptr,nullptr,&buf)==noErr,"PCM allocation");
        auto pcm=(int16_t*)buf;
        for(int i=0;i<nSamples;i++)for(int j=0;j<2;j++){
            double v=j?right[i]:left[i];peak=std::max(peak,std::abs(v));audioSum+=v*v;
            pcm[2*i+j]=int16_t(lrint(std::clamp(v,-1.,1.)*32767));
        }
        CMSampleTimingInfo info={CMTimeMake(1,48000),CMTimeMake(frames*nSamples,48000),kCMTimeInvalid};
        size_t bytes=4;
        CMSampleBufferRef samples=nullptr;
        require(CMSampleBufferCreateReady(kCFAllocatorDefault,data,audioDesc,nSamples,1,&info,1,&bytes,&samples)==noErr,"PCM sample");
        CFRelease(data);
        ready(audio);
        bool soundOK=[audio appendSampleBuffer:samples];CFRelease(samples);
        require(soundOK,"Audio sample");
        frames++;
    }
    void finish(){
        CMTime duration=CMTimeMake(frames,fps);
        [video markAsFinished];[audio markAsFinished];
        for(AVAssetWriter *w in @[writer,audioWriter]){
            [w endSessionAtSourceTime:duration];
            auto done=dispatch_semaphore_create(0);
            [w finishWritingWithCompletionHandler:^{dispatch_semaphore_signal(done);}];
            require(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,60*NSEC_PER_SEC)),"Finalize");
            require(w.status==AVAssetWriterStatusCompleted,"Finalize");
        }
        // Preserve the hardware-encoded elementary streams. Neither track
        // is recompressed when combining them at the common 48 kHz clock.
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wdeprecated-declarations"
        auto composition=[AVMutableComposition composition];
        for(NSURL *url in @[videoPath,soundPath]){
            AVURLAsset *asset=[AVURLAsset URLAssetWithURL:url options:@{AVURLAssetPreferPreciseDurationAndTimingKey:@YES}];
            auto src=asset.tracks.firstObject;
            require(src!=nil,"Media track missing");
            auto track=[composition addMutableTrackWithMediaType:src.mediaType preferredTrackID:kCMPersistentTrackID_Invalid];
            NSError *err=nil;
            require([track insertTimeRange:CMTimeRangeMake(kCMTimeZero,duration) ofTrack:src atTime:kCMTimeZero error:&err],"Track duration");
        }
        auto mux=[[AVAssetExportSession alloc] initWithAsset:composition presetName:AVAssetExportPresetPassthrough];
        mux.outputURL=outPath;mux.outputFileType=AVFileTypeMPEG4;mux.shouldOptimizeForNetworkUse=YES;
        auto gate=dispatch_semaphore_create(0);
        [mux exportAsynchronouslyWithCompletionHandler:^{dispatch_semaphore_signal(gate);}];
        require(!dispatch_semaphore_wait(gate,dispatch_time(DISPATCH_TIME_NOW,90*NSEC_PER_SEC)),"Muxing timeout");
        if(mux.status!=AVAssetExportSessionStatusCompleted)throw std::runtime_error(mux.error.localizedDescription.UTF8String?:"MP4 error");
        #pragma clang diagnostic pop
        printf("Wrote %lld frames. Stereo peak %.1f dBFS, RMS %.1f dBFS.\n",frames,
               20*log10(peak+1e-10),10*log10(audioSum/(frames*nSamples*2.)+1e-10));
    }
};
}
int main(int argc,char**argv) {
    @autoreleasepool{
        try{
            NSString* root=[NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:@"Resources"];
            NSString* dest=nil,*proofs=nil;
            int width=1920,height=1080,fps=60,bitrate=31000000,first=0,end=-1;
            Quality quality;quality.patches=108;quality.antialias=4;
            bool stills=false,showLayers=false;
            for(int i=1;i<argc;i++){
                std::string key=argv[i];
                auto next=[&]{if(i+1>=argc)throw std::runtime_error(key);return argv[++i];};
                if(key=="-o")dest=[NSString stringWithUTF8String:next()];
                else if(key=="--proofs")proofs=[NSString stringWithUTF8String:next()];
                else if(key=="--only"){first=atoi(next());end=first+1;}
                else if(key=="-w")width=atoi(next());
                else if(key=="-h")height=atoi(next());
                else if(key=="--fps")fps=atoi(next());
                else if(key=="--mbps")bitrate=1000000*atoi(next());
                else if(key=="--aa")quality.antialias=atoi(next());
                else if(key=="-p")quality.patches=atoi(next());
                else if(key=="-a")root=[NSString stringWithUTF8String:next()];
                else if(key=="--stills")stills=true;
                else if(key=="--layers")showLayers=true;
                else throw std::runtime_error(key);
            }
            const Shot* cut=showLayers?layers:cinematic;
            int shotsCount=showLayers?std::size(layers):std::size(cinematic);
            if(end<0)end=shotsCount;
            if(first<0||end>shotsCount||end<=first||(fps!=24&&fps!=30&&fps!=60)||width<64||height<64||
               quality.patches<8||quality.patches>256||bitrate<1000000||bitrate>450000000||
               (quality.antialias!=0&&quality.antialias!=1&&quality.antialias!=2&&quality.antialias!=4)||
               (showLayers&&width%4)||width%2||height%2||width>4096||height>4096||(!stills&&!dest)||(stills&&!proofs))
                throw std::runtime_error("Use -o movie.mp4 [--layers] or --stills --proofs folder. Choose 24, 30 or 60 fps.");
            if(proofs)[NSFileManager.defaultManager createDirectoryAtPath:proofs withIntermediateDirectories:YES attributes:nil error:nil];
            Engine engine(MTLCreateSystemDefaultDevice(),root,MTLPixelFormatBGRA8Unorm_sRGB);
            engine.resize(width,height,quality);
            auto target=engine.captureTarget();
            int total=0;
            for(int j=first;j<end;j++)total+=int(lrintf(cut[j].seconds*fps));
            std::unique_ptr<Movie> movie;
            if(!stills)movie=std::make_unique<Movie>(dest,width,height,fps,bitrate);
            auto started=CACurrentMediaTime();
            int at=0;
            for(int j=first;j<end;j++)@autoreleasepool{
                const auto& s=cut[j];
                // Leave enough pixels between the thin lines for the
                // compressed wireframe to be legible in the first chapter.
                if(showLayers && j<=1){
                    auto q=quality;
                    if(j==0)q.patches=std::min(quality.patches,42);
                    engine.resize(width,height,q);target=engine.captureTarget();
                }
                Controls ctrl;ctrl.lens=s.a;ctrl.wind=s.wind;ctrl.tide=s.tide;ctrl.swell=s.swell;ctrl.daylight=s.light;
                ctrl.storm=s.storm;ctrl.foam=s.foam;ctrl.spray=s.spray;
                int n=int(lrintf(s.seconds*fps));
                breakdown::Card card;
                std::unique_ptr<Engine> alternate;
                Controls second;
                Tex alt=nil;
                if(showLayers){
                    card.page=j;
                    ctrl.debug=breakdown::pages[j].view;
                }
                float pre=card.matched()?15.f:16.f;
                if(card.matched()){
                    ctrl.neural=false;
                    second=ctrl;second.tide=1.06f;
                    alternate=std::make_unique<Engine>(MTLCreateSystemDefaultDevice(),root,MTLPixelFormatBGRA8Unorm_sRGB);
                    alternate->resize(width,height,quality);alt=alternate->captureTarget();
                    alternate->reset(second,s.start-pre);alternate->warm(second,pre);
                }
                engine.reset(ctrl,s.start-pre);engine.warm(ctrl,pre);
                printf("Shot %d  %s  %.2fs  frame %d\n",j,s.name,s.seconds,at);fflush(stdout);
                double sum=0;int count=0;
                for(int i=0;i<n;i++)@autoreleasepool{
                    float u=float(i)/(n-1);
                    ctrl.lens=s.motion(u);
                    if(showLayers){
                        card.progress=u;
                        if(!card.matched()){
                            float k=std::clamp((u-.02f)/.225f,0.f,1.f);
                            card.split=ctrl.divider=.943f-.45f*k*k*(3-2*k)-.094f*u;
                        }
                    }
                    bool proof=proofs&&(i==0||i==n/4||i==n/2||i==n*3/4||i==n-1);
                    if(stills&&!proof){continue;}
                    if(stills && i>0){
                        float time=s.start+s.speed*i/fps;
                        engine.reset(ctrl,time-pre);engine.warm(ctrl,pre);
                        if(alternate){alternate->reset(second,time-pre);alternate->warm(second,pre);}
                    }
                    double dt=(i&&!stills)?s.speed/fps:0;
                    engine.draw(target,nil,ctrl,dt,true);
                    auto stat=engine.stats();sum+=stat.gpu;count++;
                    if(alternate){
                        alternate->draw(alt,nil,second,dt,true);
                        auto high=alternate->stats();
                        card.low=stat.gauge.x;card.high=high.gauge.x;
                        stat.surf=(stat.surf+high.surf)*.5f;
                    }
                    NSString* path=nil;
                    if(proof){
                        NSString* name=[NSString stringWithFormat:@"shot%d-%03d.png",j,int(lrintf(100*u))];
                        path=[proofs stringByAppendingPathComponent:name];
                        if(!showLayers)saveImage(target,path);
                        else if(stills){
                            std::vector<uint8_t> bytes(4*width*height);
                            card.composite(target,alt,width,height,bytes.data(),width*4,path);
                        }
                    }
                    float fade=std::clamp(std::min(float(at)/fps/.71f,float(total-at-1)/fps/1.8f),0.f,1.f);
                    if(movie)movie->add(target,stat,s.wind,fade*s.level,card,alt,path);
                    at++;
                }
                printf("%d samples, %.2f ms GPU mean, %.2fs elapsed\n",count,sum/count,CACurrentMediaTime()-started);
            }
            if(movie)movie->finish();
        }catch(const std::exception& e){fprintf(stderr,"Ocean: %s\n",e.what());return 1;}
    }
    return 0;
}
