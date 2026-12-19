#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "Shared.h"
namespace ocean {
// A stereo surf synthesizer shared by the live mix and offline movie.
// All filter coefficients assume 48 kHz, also the AVAudioSourceNode format.
struct SurfMix {
    struct Band {
        uint32_t state;
        float rumble=0,low=0,mid=0,treble=0,fizz=0,deep=0;
        float drift=0,slowDrift=0;
        float noise(){
            state^=state<<13;state^=state>>17;state^=state<<5;
            return float(int32_t(state))*(1.f/2147483648.f);
        }
        float process(float energy,float slow,float burst,float wind) {
            float sample=noise();
            deep+=.0024f*(sample-deep);
            rumble+=.0107f*(sample-rumble);
            low+=.029f*(sample-low);
            mid+=.110f*(sample-mid);
            fizz+=.24f*(sample-fizz);
            treble+=.784f*(sample-treble);
            drift+=.00047f*(noise()-drift);
            slowDrift+=.000049f*(sample-slowDrift);
            float rolling=std::clamp(slowDrift*44.f,-.25f,.25f);
            float rush=1.f+std::clamp(drift*13.f,-.31f,.31f);
            float thunder=(rumble-deep)*(1.33f+1.9f*energy+burst*6.5f+rolling);
            float roar=(low-rumble)*(.77f+1.1f*slow+burst+rolling);
            float splash=(mid-low)*(.31f+.67f*energy+.54f*burst)*rush;
            float air=(treble-fizz)*(.036f+.142f*slow+.041f*burst+wind*.019f)*rush;
            return std::tanh((thunder+roar+splash+air)*.64f)*.73f;
        }
    };
    Band left{223},right{997},center{8934};
    float energy=0,slow=0,volume=0,pan=0;
    void render(float* L,float* R,unsigned n,float4 surf,float wind,float level){
        float impact=surf.x*.82f+surf.y*.18f;
        float gain=level*std::clamp(wind*.53f+impact*1.6f+.35f*surf.y,0.f,1.f);
        for(unsigned i=0;i<n;i++){
            energy+=(impact-energy)*.00013f;
            slow+=(energy-slow)*.000026f;
            volume+=(gain-volume)*.00021f;
            pan+=(surf.z*std::min(impact*1.4f,1.f)-pan)*.000127f;
            float burst=std::max(0.f,energy-slow);
            float both=center.process(energy,slow,burst,wind)*.55f;
            L[i]=volume*std::sqrt(1.f-.73f*pan)*(left.process(energy,slow,burst,wind)*.71f+both);
            R[i]=volume*std::sqrt(1.f+.73f*pan)*(right.process(energy,slow,burst,wind)*.71f+both);
        }
    }
};
}
