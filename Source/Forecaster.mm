#import "Forecaster.h"
#include <algorithm>
namespace ocean {
Forecaster::Forecaster(NSURL* url,bool cpu){
    if(!url || ![NSFileManager.defaultManager fileExistsAtPath:url.path])return;
    @autoreleasepool {
        auto cfg=[MLModelConfiguration new];
        cfg.computeUnits=cpu?MLComputeUnitsCPUOnly:MLComputeUnitsCPUAndNeuralEngine;
        NSError* err=nil;
        model=[MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if(!model){NSLog(@"Impact forecast is disabled: %@",err);return;}
        auto signal=dispatch_semaphore_create(0);
        __block int preferred=0,total=0;
        [MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan* plan,NSError* error){
            if(error)NSLog(@"Core ML plan: %@",error);
            auto main=plan.modelStructure.program.functions[@"main"];
            for(MLModelStructureProgramOperation* op in main.block.operations){
                auto use=[plan computeDeviceUsageForMLProgramOperation:op];
                if(!use || [op.operatorName isEqual:@"const"])continue;
                total++;
                if([(id)use.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]])preferred++;
            }
            dispatch_semaphore_signal(signal);
        }];
        if(dispatch_semaphore_wait(signal,dispatch_time(DISPATCH_TIME_NOW,3*NSEC_PER_SEC))==0){
            preferredOps=preferred;computeOps=total;preferANE=preferred>0;
        }
    }
}
bool Forecaster::infer(const void* data,Field& result) {
    if(!model)return false;
    @autoreleasepool{
        NSError* err=nil;
        auto array=[[MLMultiArray alloc] initWithDataPointer:const_cast<void*>(data)
            shape:@[@1,@(FORECAST_CH),@(FORECAST_N),@(FORECAST_N)]
            dataType:MLMultiArrayDataTypeFloat16 strides:@[@(InputCount),@(Pixels),@(FORECAST_N),@1]
            deallocator:nil error:&err];
        if(!array)return false;
        auto feat=[MLFeatureValue featureValueWithMultiArray:array];
        auto args=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"sea":feat} error:&err];
        auto output=[model predictionFromFeatures:args error:&err];
        MLMultiArray* y=[output featureValueForName:@"impact"].multiArrayValue;
        if(y.count!=Pixels || y.dataType!=MLMultiArrayDataTypeFloat16){
            if(err)NSLog(@"Core ML prediction: %@",err);return false;
        }
        __block bool ok=false;
        [y getBytesWithHandler:^(const void* bytes,NSInteger size){
            if(size>=sizeof(Field)){
                memcpy(result.data(),bytes,sizeof(Field));ok=true;
            }
        }];
        return ok;
    }
}
void Forecaster::submit(const void* data,int64_t at){
    if(!model || pending.exchange(true))return;
    // The MTL4 completion handler owns the staging slot only until it returns.
    memcpy(input.data(),data,sizeof(input));
    dispatch_async(inference,^{
        @autoreleasepool {
            double start=CACurrentMediaTime();Field next;
            if(infer(input.data(),next)){
                double ms=(CACurrentMediaTime()-start)*1000;
                std::lock_guard<std::mutex> lock(guard);
                last.field=next;last.step=at;
                last.cost=last.samples>1?.85*last.cost+.15*ms:ms;
                last.samples++;
            }
            pending=false;
        }
    });
}
float Forecaster::publish(id<MTLTexture> tex,int64_t now) {
    std::lock_guard<std::mutex> lock(guard);
    int64_t age=now-last.step;
    if(age<0 || age>22)return 0;
    [tex replaceRegion:MTLRegionMake2D(0,0,FORECAST_N,FORECAST_N) mipmapLevel:0
             withBytes:last.field.data() bytesPerRow:FORECAST_N*2];
    return std::clamp((22.f-age)/9.f,0.f,1.f);
}
void Forecaster::clear(){
    dispatch_sync(inference,^{});
    std::lock_guard<std::mutex> lock(guard);last=Prediction{};
}
InferenceStats Forecaster::info(){
    std::lock_guard<std::mutex> lock(guard);return last;
}
}
