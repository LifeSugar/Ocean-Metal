#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Decode the exported movie from start to finish. Check presentation times,
// a sparse luminance grid in each frame, the stereo format and peak level.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
int main(int argc,const char** argv) {
    if(argc<2)return 1;
    @autoreleasepool {
        auto asset=[AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] options:@{AVURLAssetPreferPreciseDurationAndTimingKey:@YES}];
        auto picture=[asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
        auto sound=[asset tracksWithMediaType:AVMediaTypeAudio].firstObject;
        if(!picture||!sound)return 2;
        double fps=picture.nominalFrameRate, duration=CMTimeGetSeconds(asset.duration);
        if(!std::isfinite(duration)||duration<=0||!(fps>0))return 3;
        printf("%.4f s | %.0fx%.0f %.2f fps\n",duration,picture.naturalSize.width,picture.naturalSize.height,fps);
        int frames=0,black=0,stale=0,skips=0,channels=0,lastCut=-20;
        long long nSamples=0;double peak=0,square=0,sampleRate=0;
        double maxGap=0,prev=-1/fps;
        std::vector<unsigned char> last(96*54);
        for(int stream=0;stream<2;stream++)@autoreleasepool{
            NSError* err=nil;
            auto reader=[[AVAssetReader alloc] initWithAsset:asset error:&err];
            NSDictionary* settings=stream?@{
                AVFormatIDKey:@(kAudioFormatLinearPCM),AVLinearPCMBitDepthKey:@16,
                AVLinearPCMIsNonInterleaved:@NO,AVLinearPCMIsFloatKey:@NO,AVLinearPCMIsBigEndianKey:@NO
            }:@{(NSString*)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)};
            auto output=[AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:stream?sound:picture outputSettings:settings];
            output.alwaysCopiesSampleData=NO;
            [reader addOutput:output];
            if(![reader startReading])return 4;
            for(;;)@autoreleasepool{
                auto sample=[output copyNextSampleBuffer];
                if(!sample)break;
                double stamp=CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample));
                if(!stream){
                    auto buf=CMSampleBufferGetImageBuffer(sample);
                    CVPixelBufferLockBaseAddress(buf,kCVPixelBufferLock_ReadOnly);
                    auto src=(const uint8_t*)CVPixelBufferGetBaseAddressOfPlane(buf,0);
                    if(!src)return 8;
                    auto h=CVPixelBufferGetHeightOfPlane(buf,0),w=CVPixelBufferGetWidthOfPlane(buf,0);
                    size_t stride=CVPixelBufferGetBytesPerRowOfPlane(buf,0);
                    int lum=0,delta=0;
                    for(int j=0;j<54;j++)for(int i=0;i<96;i++){
                        int k=i+j*96;
                        int v=src[((2*j+1)*h/108)*stride+(2*i+1)*w/192];
                        lum+=v;delta+=std::abs(v-last[k]);last[k]=v;
                    }
                    CVPixelBufferUnlockBaseAddress(buf,kCVPixelBufferLock_ReadOnly);
                    double diff=delta/double(last.size());
                    if(frames>0&&diff<.001)stale++;
                    if(lum<21*last.size())black++;
                    if(frames>0&&diff>22&&frames-lastCut>12){
                        printf("Cut candidate %7.3f s    |dY| %.1f\n",stamp,diff);lastCut=frames;
                    }
                    double gap=stamp-prev;
                    if(std::abs(gap-1/fps)>.0003)skips++;
                    maxGap=std::max(maxGap,gap);prev=stamp;frames++;
                } else {
                    auto desc=CMAudioFormatDescriptionGetStreamBasicDescription(CMSampleBufferGetFormatDescription(sample));
                    channels=desc->mChannelsPerFrame;sampleRate=desc->mSampleRate;
                    auto data=CMSampleBufferGetDataBuffer(sample);
                    size_t size=CMBlockBufferGetDataLength(data);
                    std::vector<int16_t> v(size/2);
                    if(CMBlockBufferCopyDataBytes(data,0,size,v.data())!=noErr)return 9;
                    for(auto value:v){double a=double(value)/32768;peak=std::max(peak,std::abs(a));square+=a*a;nSamples++;}
                }
                CFRelease(sample);
            }
            if(reader.status!=AVAssetReaderStatusCompleted){
                fprintf(stderr,"%s\n",reader.error.localizedDescription.UTF8String);return 5;
            }
        }
        if(channels!=2||sampleRate!=48000||nSamples<=0)return 10;
        double seconds=nSamples/(sampleRate*channels);
        printf("Video %d frames, %d black, %d static, %d irregular timestamps, max interval %.6f s\n",
            frames,black,stale,skips,maxGap);
        printf("Audio %.0f Hz %d channels %.5f s, %.1f dBFS peak, %.1f dBFS RMS\n",sampleRate,channels,seconds,
            20*log10(peak),10*log10(square/nSamples));
        if(black||skips||std::abs(frames-duration*fps)>.51||peak<.001||std::abs(seconds-duration)>.035)return 6;
    }
    return 0;
}
#pragma clang diagnostic pop
