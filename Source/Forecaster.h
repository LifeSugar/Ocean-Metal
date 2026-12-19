#pragma once
#import <Metal/Metal.h>
#import <CoreML/CoreML.h>
#import <QuartzCore/QuartzCore.h>
#include "Shared.h"
#include <array>
#include <atomic>
#include <mutex>

namespace ocean {
constexpr size_t Pixels=FORECAST_N*FORECAST_N;
constexpr size_t InputCount=Pixels*FORECAST_CH;
using Field=std::array<uint16_t,Pixels>;
struct InferenceStats {double cost=0;uint32_t samples=0;};
struct Prediction : InferenceStats {
    Field field{};
    int64_t step=-100000;
};
class Forecaster {
    MLModel *model=nil;
    dispatch_queue_t inference=dispatch_queue_create("ocean.crest.predict",DISPATCH_QUEUE_SERIAL);
    std::array<uint16_t,InputCount> input{};
    std::atomic<bool> pending=false;
    std::mutex guard;
    Prediction last;
public:
    bool preferANE=false;
    int preferredOps=0,computeOps=0;
    explicit Forecaster(NSURL* url,bool cpu=false);
    bool available() const {return model!=nil;}
    bool infer(const void* data,Field& result);
    void submit(const void* data,int64_t step);
    void clear();
    ~Forecaster(){clear();}
    float publish(id<MTLTexture> tex,int64_t now);
    InferenceStats info();
};
}
