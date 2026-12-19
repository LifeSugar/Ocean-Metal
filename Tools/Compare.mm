// A local calibration tool for the 4:3 inlet camera. Only numeric summaries
// are produced. Images and shots never become runtime textures.
#import <AVFoundation/AVFoundation.h>
#import <Vision/Vision.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>

namespace {
constexpr int W=640,H=480;
struct Distribution {
    std::vector<float> values;
    void add(float v){ if(std::isfinite(v))values.push_back(v); }
    float quantile(double q) {
        if(values.empty())return 0;
        size_t i=size_t((values.size()-1)*q);
        std::nth_element(values.begin(),values.begin()+i,values.end());
        return values[i];
    }
};
struct Region {
    float left,top,right,bottom;
    bool has(int x,int y) const {return x>=left*W && x<right*W && y>=top*H && y<bottom*H;}
};
const Region water{.04f,.205f,.704f,.743f},skyward{.02f,.015f,.17f,.14f},
             lower{.09f,.862f,.82f,.967f},rock{.57f,.003f,.93f,.073f},right{.935f,.414f,.99f,.564f};
struct Color {
    double r=0,g=0,b=0,light=0,mint=0,dark=0,acutance=0;
    int count=0;
    void add(const uint8_t* p){
        float Y=p[0]*.213f+p[1]*.715f+p[2]*.072f;
        r+=p[0];g+=p[1];b+=p[2];count++;
        light+=Y>=195;dark+=Y<90;mint+=p[1]>105 && Y<195 && p[1]>p[0]+22;
        acutance+=fabs(float(p[1])-float(p[5]));
    }
    void print(const char* name)const{
        double n=std::max(1,count);
        printf("%-10s    %3.0f %3.0f %3.0f     %5.1f     %5.1f     %5.1f     %5.2f\n",name,
               r/n,g/n,b/n,light*100/n,mint*100/n,dark*100/n,acutance/n);
    }
};
struct Comparison {
    CGImageRef previous=nullptr;
    double previousTime=-1;
    int frames=0;
    Color center,open,near,limestone;
    Distribution speeds,leftRight,upDown;
    ~Comparison(){if(previous)CGImageRelease(previous);}
    void process(CGImageRef cg,double time){
        auto cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        auto ctx=CGBitmapContextCreate(nullptr,W,H,8,4*W,cs,uint32_t(kCGImageAlphaPremultipliedLast)|uint32_t(kCGBitmapByteOrder32Big));
        CGContextSetInterpolationQuality(ctx,kCGInterpolationHigh);
        CGContextDrawImage(ctx,CGRectMake(0,0,W,H),cg);
        auto src=(const uint8_t*)CGBitmapContextGetData(ctx);
        for(int j=0;j<H;j++)for(int i=0;i<W-1;i++){
            auto p=src+(j*W+i)*4;
            if(water.has(i,j))center.add(p);
            if(skyward.has(i,j))open.add(p);
            if(lower.has(i,j))near.add(p);
            if(rock.has(i,j)||right.has(i,j))limestone.add(p);
        }
        auto img=CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);CGColorSpaceRelease(cs);
        frames++;
        if(previous && time>previousTime+.001){
            VNImageRequestHandler* handler=[[VNImageRequestHandler alloc] initWithCGImage:previous options:@{}];
            auto request=[[VNGenerateOpticalFlowRequest alloc] initWithTargetedCGImage:img options:@{}];
            request.computationAccuracy=VNGenerateOpticalFlowRequestComputationAccuracyHigh;
            NSError* error=nil;
            if([handler performRequests:@[request] error:&error]){
                auto flow=request.results.firstObject.pixelBuffer;
                if(!flow||CVPixelBufferGetWidth(flow)!=W||CVPixelBufferGetHeight(flow)!=H||
                   CVPixelBufferGetPixelFormatType(flow)!=kCVPixelFormatType_TwoComponent32Float)abort();
                CVPixelBufferLockBaseAddress(flow,kCVPixelBufferLock_ReadOnly);
                auto field=(const uint8_t*)CVPixelBufferGetBaseAddress(flow);
                int stride=int(CVPixelBufferGetBytesPerRow(flow));
                Distribution dx,dy;
                for(int j=0;j<H;j+=2)for(int i=0;i<W;i+=2)if(rock.has(i,j)||right.has(i,j)){
                    auto vec=(const float*)(field+stride*j)+i*2;
                    dx.add(vec[0]);dy.add(vec[1]);
                }
                float shiftX=dx.quantile(.5),shiftY=dy.quantile(.5);
                for(int j=0;j<H;j+=3)for(int i=0;i<W;i+=3)if(water.has(i,j)){
                    auto v=(const float*)(field+stride*j)+i*2;
                    float u=(v[0]-shiftX)/(time-previousTime)/W*100;
                    float w=(v[1]-shiftY)/(time-previousTime)/W*100;
                    speeds.add(std::hypot(u,w));leftRight.add(u);upDown.add(w);
                }
                CVPixelBufferUnlockBaseAddress(flow,kCVPixelBufferLock_ReadOnly);
            }else fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
        }
        if(previous)CGImageRelease(previous);
        previous=img;previousTime=time;
    }
    void report(){
        printf("%d frames at 640x480. sRGB fixed regions, percentages by luma and cyan thresholds.\n",frames);
        printf("Region           R   G   B    Y>=195      Mint      Y<90    |dxG|\n");
        center.print("Inlet");open.print("Top left");near.print("Lower");limestone.print("Rock");
        if(!speeds.values.empty()){
            printf("Flow minus rock translation (%% frame width/s). Speed p50 %.2f p90 %.2f. Median x,y %+.2f %+.2f\n",
             speeds.quantile(.50),speeds.quantile(.90),leftRight.quantile(.5),upDown.quantile(.5));
        }
    }
};
}
int main(int argc,const char** argv) {
 @autoreleasepool {
    if(argc<2){fprintf(stderr,"Supply a local MOV, or a sequence of PNGs at 10 Hz.\n");return 1;}
    auto url=[](const char* path){return [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];};
    Comparison test;
    auto source=url(argv[1]);
    if(argc==2&&[source.pathExtension.lowercaseString isEqualToString:@"mov"]){
        AVAsset *asset=[AVURLAsset URLAssetWithURL:source options:nil];
        auto generator=[AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        generator.appliesPreferredTrackTransform=YES;
        generator.requestedTimeToleranceBefore=CMTimeMake(1,30);
        generator.requestedTimeToleranceAfter=CMTimeMake(1,30);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        double duration=CMTimeGetSeconds(asset.duration);
        for(int i=0;i/10.<std::min(duration,10.);i++)@autoreleasepool{
            CMTime actual=kCMTimeZero;
            auto image=[generator copyCGImageAtTime:CMTimeMake(i,10) actualTime:&actual error:nil];
            if(image){test.process(image,CMTimeGetSeconds(actual));CGImageRelease(image);}
        }
#pragma clang diagnostic pop
    }else for(int i=1;i<argc;i++)@autoreleasepool{
        auto in=CGImageSourceCreateWithURL((__bridge CFURLRef)url(argv[i]),nullptr);
        if(!in)return 2;
        auto image=CGImageSourceCreateImageAtIndex(in,0,nullptr);
        if(!image)return 3;
        test.process(image,(i-1)/10.);CGImageRelease(image);CFRelease(in);
    }
    if(test.frames<1)return 4;
    test.report();
 }
}
