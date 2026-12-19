#pragma once
#import <AVFoundation/AVFoundation.h>
#include <atomic>
#include "SurfMix.h"
#include <cmath>
#include <algorithm>
namespace ocean {
// Stereo surf from four differently coloured noise bands. No microphone,
// recordings or external audio files. Impact energy and pan come from the basin.
struct SurfAudio {
    SurfMix mix;
    AVAudioEngine *engine=nil;
    AVAudioSourceNode *surf=nil;
    std::atomic<float> impact{0},wash{0},pan{0},wind{1},target{0};
    bool enabled=false;
    bool toggle(){
        if(enabled){enabled=false;target.store(0);return true;}
        if(!engine){
            engine=[AVAudioEngine new];
            auto fmt=[[AVAudioFormat alloc] initStandardFormatWithSampleRate:48000 channels:2];
            surf=[[AVAudioSourceNode alloc] initWithFormat:fmt renderBlock:^OSStatus(BOOL* silence,const AudioTimeStamp*,AVAudioFrameCount n,AudioBufferList* out){
                float *L=(float*)out->mBuffers[0].mData,*R=(float*)out->mBuffers[1].mData;
                float k=impact.load(),v=target.load(),w=wind.load();
                mix.render(L,R,n,float4{k,wash.load(),pan.load(),0},w,v);
                *silence=NO;return noErr;
            }];
            [engine attachNode:surf];
            [engine connect:surf to:engine.mainMixerNode format:fmt];
        }
        NSError* err=nil;
        if(!engine.isRunning && ![engine startAndReturnError:&err]){NSLog(@"Surf: %@",err);return false;}
        enabled=true;target.store(.48f);return true;
    }
    void update(float4 field,float scale,bool live) {
        impact.store(field.x);wash.store(field.y);pan.store(field.z);
        wind.store(scale);
        target.store(enabled&&live?.48f:0.f);
    }
    ~SurfAudio(){[engine stop];if(surf)[engine detachNode:surf];}
};
}
