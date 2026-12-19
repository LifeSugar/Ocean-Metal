#import "Engine.h"
#import "Forecaster.h"
#include "Headlands.h"
#include "Drainage.h"
#import <MetalKit/MetalKit.h>
#import <MetalFX/MetalFX.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <mutex>
#include <sys/time.h>
#include <stdexcept>
#include <numeric>
#include <vector>
#include <initializer_list>

namespace ocean {
using Table=id<MTL4ArgumentTable>; using Compute=id<MTL4ComputeCommandEncoder>;
using Kernel=id<MTLComputePipelineState>; using Render=id<MTL4RenderCommandEncoder>;
using PSO=id<MTLRenderPipelineState>; using Queue=id<MTL4CommandQueue>;
using Buffer4=id<MTL4CommandBuffer>;
constexpr int Flight=3;
constexpr int MaxDispatch=160;
constexpr size_t StepBytes=(sizeof(Frame)+255)&~size_t(255);
constexpr MTLPixelFormat Color=MTLPixelFormatRGBA16Float,Depth=MTLPixelFormatDepth32Float;
constexpr auto Dispatch=MTLStageDispatch;
static void ensure(bool ok,NSString* label,NSError* e=nil){
    if(!ok)throw std::runtime_error([[NSString stringWithFormat:@"%@  %@",label,e?:@"unavailable"] UTF8String]);
}
static NSString* path(NSString* root,NSString* item){return [root stringByAppendingPathComponent:item];}
static MTLSize grid(int x,int y=1,int z=1){return MTLSizeMake(x,y,z);}
static void after(id<MTL4CommandEncoder> enc,MTLStages before, MTLStages stage) {
    [enc barrierAfterQueueStages:before beforeStages:stage visibilityOptions:MTL4VisibilityOptionDevice];
}
static void syncGPU(Compute enc,MTLStages before=Dispatch,MTLStages stage=Dispatch){
    [enc barrierAfterEncoderStages:before beforeEncoderStages:stage visibilityOptions:MTL4VisibilityOptionDevice];
}
static void bind(Table table,std::initializer_list<Tex> tex) {
    int i=0;for(Tex t:tex)[table setTexture:t.gpuResourceID atIndex:i++];
}
struct Slot {
    id<MTL4CommandAllocator> allocator;
    Table table;
    Buf frame,mlInput,counts,kick,meter;
    Tex prediction;
    dispatch_semaphore_t available;
    id<MTL4CounterHeap> counters;
    void init(id<MTLDevice> d,id<MTLResidencySet> set){
        available=dispatch_semaphore_create(1);
        allocator=[d newCommandAllocator];
        NSError *err=nil;
        MTL4ArgumentTableDescriptor* desc=[MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount=10;desc.maxTextureBindCount=20;desc.initializeBindings=YES;
        table=[d newArgumentTableWithDescriptor:desc error:&err];ensure(table!=nil,@"Argument table",err);
        frame=[d newBufferWithLength:MaxDispatch*StepBytes options:MTLResourceStorageModeShared];
        [set addAllocation:frame];
        mlInput=[d newBufferWithLength:InputCount*2 options:MTLResourceStorageModeShared];
        counts=[d newBufferWithLength:16 options:MTLResourceStorageModeShared];
        kick=[d newBufferWithLength:16 options:MTLResourceStorageModeShared];[set addAllocation:kick];
        meter=[d newBufferWithLength:48 options:MTLResourceStorageModeShared];[set addAllocation:meter];
        [set addAllocation:mlInput];[set addAllocation:counts];
        auto counter=[MTL4CounterHeapDescriptor new];counter.count=8;counter.type=MTL4CounterHeapTypeTimestamp;
        counters=[d newCounterHeapWithDescriptor:counter error:&err];
    }
};
struct Engine::GPU {
    id<MTLDevice> dev;Queue queue;
    id<MTLResidencySet> set;
    id<MTLLibrary> lib;
    MTLPixelFormat outputFormat;
    Slot slots[Flight];int next=0; Slot* slot=nullptr;
    Buffer4 cb;
    Table table;
    std::unique_ptr<Forecaster> model;
    int64_t lastForecast=-500;
    float confidence=0;
    bool predict=false;
    std::mutex lock;Stats last;
#ifdef OCEAN_VERIFY
    bool recording=false;
    std::vector<Measurement> timeline;
#endif
    int width=0,height=0,ow=0,oh=0;
    int stateIndex=0,wallIndex=0,foamIndex=0,frameCount=0,uniformIndex=0;
    int64_t step=0;
    double residue=0, epoch=0;
    Quality quality;
    Kernel pick,push,caps,photons,resolveLight;
    Tex sunlight,visibility,sand;
    Kernel deposit;
    Kernel horizons,rockLight,canopyLight;
    Buf cliffSun,treeSun;
    float cachedDay=-1;
    Buf flux;
    Tex offshore[2];
    int capIndex=0;
    Kernel initSWE, march, prepare, carry, seed, evolve, inverse, combine, bloom, atlas, bake;
    PSO cliff, ocean, sky, grade, spray;
    Kernel drain,shed,listen;
    Buf cells,links,film[2];
    int drainCount=0,filmIndex=0;
    Kernel zeroDrops,limitDrops,burst,advance,pack;
    Buf drops[2],dropArgs[2];
    int dropIndex=0;
    id<MTLDepthStencilState> depth, noDepth;
    id<MTLAccelerationStructure> coast;
    Tex slip[2],fronts[2];
    Tex bed,farBed,wall[2],state[2],foams[2],paths[2],surface,impulse;
    Tex h0,a,b,disp,normals,lace,dome,cloudy,volume;
    Kernel weather,skyBake;
    Tex diffuse[2],normal[2],arm[2];
    Kernel clearMist,advectMist,integrateMist;
    Tex plume[2],mistMap,zOpaque;
    int plumeIndex=0;
    Tex hdr,depthTex,glow,capture,aa,scaled;
    Tex backplate,offsetHeight,slopeLip,aaOffset,aaSlope;
    PSO lightSea;
    id<MTL4FXSpatialScaler> scaler;
    id<MTL4Compiler> compiler;
    id<MTLFence> fxFence;
    int samples=1;
    Lookout lookout;
    Buf props;
    PSO propLighting;
    std::vector<PropBatch> batches,cliffBatches;
    Frame sceneFrame{};
    Buf land,indices,ao;
    uint32_t vertexCount=0,indexCount=0;

    GPU(id<MTLDevice> device,NSString* resources,MTLPixelFormat format):dev(device),outputFormat(format) {
        ensure([dev supportsFamily:MTLGPUFamilyMetal4] && dev.supportsRaytracingFromRender,@"Metal 4 + hardware ray tracing");
        queue=[dev newMTL4CommandQueue];ensure(queue!=nil,@"Metal 4 queue");
        NSError *err=nil;
        set=[dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];ensure(set!=nil,@"Residency",err);
        [queue addResidencySet:set];
        lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:path(resources,@"Ocean.metallib")] error:&err];
        ensure(lib!=nil,@"Ocean.metallib",err);
        for(auto &s:slots){
            s.init(dev,set);
            s.prediction=texture(@"Neural impact forecast",FORECAST_N,FORECAST_N,MTLPixelFormatR16Float,1,false,MTLTextureUsageShaderRead,MTLStorageModeShared);
            const Field empty{};
            [s.prediction replaceRegion:MTLRegionMake2D(0,0,FORECAST_N,FORECAST_N) mipmapLevel:0
                withBytes:empty.data() bytesPerRow:FORECAST_N*2];
        }
        model=std::make_unique<Forecaster>([NSURL fileURLWithPath:path(resources,@"Crest.mlmodelc")]);
        last.ane=model->preferredOps;last.operators=model->computeOps;
        last.predictive=model->available();
        compiler=[dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        fxFence=[dev newFence];
        pipelines();
        loadAssets(resources);
        simTextures();
        [set commit];
        bootstrap();
    }
    void allDone(){
        for(auto &s:slots){
            dispatch_semaphore_wait(s.available,DISPATCH_TIME_FOREVER);
            dispatch_semaphore_signal(s.available);
        }
    }
    ~GPU(){allDone();}
    void pipelines(){
        NSError* err=nil;
        auto kernel=[&](NSString *name){
            auto fn=[lib newFunctionWithName:name];ensure(fn!=nil,name);
            auto ps=[dev newComputePipelineStateWithFunction:fn error:&err];ensure(ps!=nil,name,err);return ps;
        };
        clearMist=kernel(@"clearMist");advectMist=kernel(@"advectMist");integrateMist=kernel(@"integrateMist");
        listen=kernel(@"listenSurf");drain=kernel(@"drainFaces");shed=kernel(@"shedDrops");
        caps=kernel(@"driftCaps");
        rockLight=kernel(@"rockSun");canopyLight=kernel(@"canopySun");
        horizons=kernel(@"waveVisibility");
        deposit=kernel(@"depositSand");
        photons=kernel(@"focusSun");resolveLight=kernel(@"collectLight");
        pick=kernel(@"surfacePick");push=kernel(@"pressureImpulse");
        weather=kernel(@"weatherCells");skyBake=kernel(@"integrateSky");
        pack=kernel(@"packSea");zeroDrops=kernel(@"resetDrops");limitDrops=kernel(@"limitDrops");
        burst=kernel(@"burst");advance=kernel(@"advanceDrops");
        initSWE=kernel(@"startBasin");march=kernel(@"marchBasin");
        prepare=kernel(@"prepareSurface");carry=kernel(@"carryWhitewater");
        seed=kernel(@"seedBands");evolve=kernel(@"evolveBands");
        inverse=kernel(@"ifftTranspose");combine=kernel(@"finishWaves");
        bloom=kernel(@"extractBloom");atlas=kernel(@"makeLace");bake=kernel(@"rockAO");
        auto pipe=[&](NSString *v,NSString *p,bool final=false){
            auto desc=[MTLRenderPipelineDescriptor new];desc.label=p;
            desc.vertexFunction=[lib newFunctionWithName:v];desc.fragmentFunction=[lib newFunctionWithName:p];
            desc.rasterSampleCount=final?1:samples;
            desc.depthAttachmentPixelFormat=final?MTLPixelFormatInvalid:Depth;
            desc.colorAttachments[0].pixelFormat=final?outputFormat:Color;
            if(!final && samples>1){
                for(int i=1;i<=2;i++){
                    desc.colorAttachments[i].pixelFormat=Color;
                    desc.colorAttachments[i].writeMask=MTLColorWriteMaskNone;
                }
            }
            if([p isEqualToString:@"sprayFrag"]){
                auto a=desc.colorAttachments[0];a.blendingEnabled=YES;
                a.sourceRGBBlendFactor=MTLBlendFactorOne;a.destinationRGBBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
                a.sourceAlphaBlendFactor=MTLBlendFactorOne;a.destinationAlphaBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
            }
            auto ps=[dev newRenderPipelineStateWithDescriptor:desc error:&err];ensure(ps!=nil,p,err);return ps;
        };
        propLighting=pipe(@"propsVert",@"propsFrag");
        spray=pipe(@"sprayVert",@"sprayFrag");
        cliff=pipe(@"terrain",@"stone");sky=pipe(@"triangle",@"skyFrag");grade=pipe(@"triangle",@"grade",true);
        auto mesh=[MTLMeshRenderPipelineDescriptor new];mesh.label=@"Projected wave patches";
        mesh.meshFunction=[lib newFunctionWithName:@"seaGrid"];
        mesh.fragmentFunction=[lib newFunctionWithName:samples>1?@"recordSea":@"oceanFrag"];
        if(samples>1){
            mesh.colorAttachments[1].pixelFormat=Color;mesh.colorAttachments[2].pixelFormat=Color;
            auto resolve=[MTLRenderPipelineDescriptor new];resolve.label=@"Shade resolved water";
            resolve.vertexFunction=[lib newFunctionWithName:@"triangle"];
            resolve.fragmentFunction=[lib newFunctionWithName:@"resolveSea"];
            resolve.colorAttachments[0].pixelFormat=Color;
            lightSea=[dev newRenderPipelineStateWithDescriptor:resolve error:&err];ensure(lightSea!=nil,@"Resolve sea pipeline",err);
        }
        mesh.depthAttachmentPixelFormat=Depth;mesh.colorAttachments[0].pixelFormat=Color;
        mesh.maxTotalThreadsPerMeshThreadgroup=96;mesh.rasterSampleCount=samples;
        ocean=[dev newRenderPipelineStateWithMeshDescriptor:mesh options:MTLPipelineOptionNone reflection:nil error:&err];
        ensure(ocean!=nil,@"Mesh shader",err);
        auto d=[MTLDepthStencilDescriptor new];d.depthCompareFunction=MTLCompareFunctionLessEqual;d.depthWriteEnabled=YES;
        depth=[dev newDepthStencilStateWithDescriptor:d];d.depthWriteEnabled=NO;noDepth=[dev newDepthStencilStateWithDescriptor:d];
    }
    Buf buffer(const void *p,size_t bytes,NSString *label){
        auto b=p?[dev newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared]:
            [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        ensure(b!=nil,label);b.label=label;[set addAllocation:b];return b;
    }
    Tex texture(NSString *name,int w,int h,MTLPixelFormat fmt=Color,int bands=1,bool mip=false,
                MTLTextureUsage usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite,MTLStorageMode mode=MTLStorageModePrivate){
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:mip];
        desc.usage=usage;desc.storageMode=mode;
        if(mode==MTLStorageModeMemoryless && samples>1){
            desc.textureType=MTLTextureType2DMultisample;desc.sampleCount=samples;
        }
        if(bands>1){desc.textureType=MTLTextureType2DArray;desc.arrayLength=bands;}
        auto t=[dev newTextureWithDescriptor:desc];ensure(t!=nil,name);
        t.label=name;if(mode!=MTLStorageModeMemoryless)[set addAllocation:t];return t;
    }
    void loadAssets(NSString *root){
        auto data=[NSData dataWithContentsOfFile:path(root,@"Bali.coast") options:NSDataReadingMappedIfSafe error:nil];
        ensure(data.length>=16,@"Bali.coast");
        const uint32_t *header=(const uint32_t*)data.bytes;
        vertexCount=header[1];indexCount=header[2];
        size_t vbytes=vertexCount*sizeof(LandVertex), ibytes=indexCount*sizeof(uint32_t);
        ensure(header[0]==0x42414c49 && header[3]==GRID &&
               data.length==16+vbytes+ibytes+GRID*GRID*sizeof(float4)+512*512*sizeof(float),@"Coast version");
        auto ptr=(const uint8_t*)data.bytes+16;
        land=buffer(ptr,vbytes,@"Limestone · surface nets");ptr+=vbytes;
        indices=buffer(ptr,ibytes,@"Cliff indices");ptr+=ibytes;
        lookout.fromRocks((const LandVertex*)land.contents,(const uint32_t*)indices.contents,indexCount);
        {
            Headlands scene;
            scene.scatter((const LandVertex*)land.contents,(const uint32_t*)indices.contents,int(indexCount),lookout);
            auto v=scene.merge(batches);
            props=buffer(v.data(),v.size()*sizeof(CoastProp),@"Canopy / palm leaves / pavilions");
        }
        cliffBatches=groupTerrain((const LandVertex*)land.contents,(uint32_t*)indices.contents,indexCount);
        lookout.build();
        {
            Drainage graph((LandVertex*)land.contents,vertexCount,(const unsigned*)indices.contents,indexCount,(const float4*)ptr);
            drainCount=int(graph.cells.size());
            cells=buffer(graph.cells.data(),drainCount*sizeof(DrainCell),@"Slopes and runoff rows");
            links=buffer(graph.links.data(),graph.links.size()*sizeof(Inflow),@"Rock face connectivity");
            for(auto& b:film)b=buffer(nullptr,drainCount*8,@"Rock surface film");
        }
        treeSun=buffer(nullptr,props.length/sizeof(CoastProp)*sizeof(__fp16),@"Sun • leaves and pavilions");
        cliffSun=buffer(nullptr,vertexCount*sizeof(__fp16),@"Sun • limestone");
        ao=buffer(nullptr,vertexCount*sizeof(__fp16),@"Twelve-ray rock visibility");
        bed=texture(@"Reef bathymetry",GRID,GRID,MTLPixelFormatRGBA32Float,1,false,MTLTextureUsageShaderRead,MTLStorageModeShared);
        [bed replaceRegion:MTLRegionMake2D(0,0,GRID,GRID) mipmapLevel:0 withBytes:ptr bytesPerRow:GRID*sizeof(float4)];
        ptr+=GRID*GRID*sizeof(float4);
        farBed=texture(@"Shelf distance",512,512,MTLPixelFormatR32Float,1,false,MTLTextureUsageShaderRead,MTLStorageModeShared);
        [farBed replaceRegion:MTLRegionMake2D(0,0,512,512) mipmapLevel:0 withBytes:ptr bytesPerRow:512*4];
        auto loader=[[MTKTextureLoader alloc] initWithDevice:dev];
        auto mat=[&](NSString* name,NSString* suffix,BOOL srgb){
            NSString* fn=[NSString stringWithFormat:@"%@_%@_2k.jpg",name,suffix];NSError* err=nil;
            auto tex=[loader newTextureWithContentsOfURL:[NSURL fileURLWithPath:path(root,fn)] options:@{
              MTKTextureLoaderOptionSRGB:@(srgb),MTKTextureLoaderOptionGenerateMipmaps:@YES,
              MTKTextureLoaderOptionTextureStorageMode:@(MTLStorageModePrivate),
              MTKTextureLoaderOptionTextureUsage:@(MTLTextureUsageShaderRead)} error:&err];
            ensure(tex!=nil,fn,err);tex.label=fn;[set addAllocation:tex];return tex;
        };
        for(int i=0;i<2;i++){
            NSString* name=i?@"seaside_rock":@"rock_06";
            diffuse[i]=mat(name,@"diff",YES);normal[i]=mat(name,@"nor_gl",NO);arm[i]=mat(name,@"arm",NO);
        }
        auto geometry=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geometry.vertexBuffer=land;geometry.vertexStride=sizeof(LandVertex);
        geometry.vertexFormat=MTLAttributeFormatFloat3;
        geometry.indexBuffer=indices;geometry.indexType=MTLIndexTypeUInt32;
        geometry.triangleCount=indexCount/3;geometry.opaque=YES;
        // Include vegetation in the opaque visibility proxy so palms
        // and pavilions cast onto the limestone. Leaves use cutouts only
        // during rasterization, which keeps secondary rays inexpensive.
        auto canopy=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        canopy.vertexBuffer=props;canopy.vertexStride=sizeof(CoastProp);
        canopy.vertexFormat=MTLAttributeFormatFloat3;
        canopy.triangleCount=props.length/sizeof(CoastProp)/3;canopy.opaque=YES;
        auto desc=[MTLPrimitiveAccelerationStructureDescriptor descriptor];
        desc.geometryDescriptors=@[geometry,canopy];
        auto size=[dev accelerationStructureSizesWithDescriptor:desc];
        coast=[dev newAccelerationStructureWithSize:size.accelerationStructureSize];ensure(coast!=nil,@"BLAS");
        [set addAllocation:coast];
        auto scratch=[dev newBufferWithLength:size.buildScratchBufferSize options:MTLResourceStorageModePrivate];
        auto initQueue=[dev newCommandQueue];auto init=[initQueue commandBuffer];
        auto acc=[init accelerationStructureCommandEncoder];
        [acc buildAccelerationStructure:coast descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [acc endEncoding];[init commit];[init waitUntilCompleted];
        ensure(!init.error,@"Construct reef BLAS",init.error);
    }
    void simTextures(){
        for(int i=0;i<2;i++){
            offshore[i]=texture(@"Compression history",BAND_N,BAND_N,Color,1,true,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget);
            drops[i]=buffer(nullptr,SPRAY_CAP*sizeof(Particle),@"Ballistic droplets");
            dropArgs[i]=buffer(nullptr,16,@"Live list and draw arguments");
            state[i]=texture(@"Conserved water height and discharge",GRID,GRID,MTLPixelFormatRGBA32Float);
            wall[i]=texture(@"Rock runoff",GRID,GRID,Color,1,false,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget);
            slip[i]=texture(@"Surface outwash",GRID,GRID,Color,1,false,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget);
            paths[i]=texture(@"Staggered pathlines",FOAM_N,FOAM_N,Color,1,false,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget);
            fronts[i]=texture(@"Expelled water and convergence",FOAM_N,FOAM_N,MTLPixelFormatRG16Float,1,false,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget);
            foams[i]=texture(@"Foam, entrained air and drift",FOAM_N,FOAM_N,Color,1,false,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget);
        }
        flux=buffer(nullptr,LIGHT_N*LIGHT_N*sizeof(uint32_t),@"Refracted solar flux");
        visibility=texture(@"Wave self visibility",GRID,GRID);
        sand=texture(@"Reef albedo and relief",SHELF_N,SHELF_N,MTLPixelFormatRGBA8Unorm,1,true);
        sunlight=texture(@"Seabed caustics",LIGHT_N,LIGHT_N,MTLPixelFormatR16Float,1,true);
        surface=texture(@"Water, velocity and depth",GRID,GRID);
        impulse=texture(@"Crests and outwash",GRID,GRID);
        h0=texture(@"JONSWAP",BAND_N,BAND_N,MTLPixelFormatRGBA32Float,BANDS);
        a=texture(@"Frequency",BAND_N,BAND_N,MTLPixelFormatRGBA32Float,BANDS);
        b=texture(@"Transpose",BAND_N,BAND_N,MTLPixelFormatRGBA32Float,BANDS);
        disp=texture(@"Orbital motion",BAND_N,BAND_N,Color,BANDS,true);
        normals=texture(@"Slopes and compression",BAND_N,BAND_N,Color,BANDS,true);
        auto v=[MTLTextureDescriptor new];v.textureType=MTLTextureType3D;
        v.width=384;v.height=384;v.depth=48;v.pixelFormat=MTLPixelFormatRG8Unorm;
        v.storageMode=MTLStorageModePrivate;v.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        volume=[dev newTextureWithDescriptor:v];[set addAllocation:volume];
        v.width=v.height=PLUME_N;v.depth=PLUME_Y;v.pixelFormat=Color;
        for(auto& tex:plume){
            tex=[dev newTextureWithDescriptor:v];ensure(tex!=nil,@"Mist");
            tex.label=@"Plume velocity / density";
            [set addAllocation:tex];
        }
        dome=texture(@"Trade wind sky",2048,512,MTLPixelFormatRGBA8Unorm,1,true);
        cloudy=texture(@"Storm sky",2048,512,MTLPixelFormatRGBA8Unorm,1,true);
        lace=texture(@"White water atlas",2048,2048,MTLPixelFormatRGBA8Unorm,1,true);
    }
    void begin(){
        slot=&slots[next];next=(next+1)%Flight;
        dispatch_semaphore_wait(slot->available,DISPATCH_TIME_FOREVER);
        [slot->allocator reset];table=slot->table;
        cb=[dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:slot->allocator];
        cb.label=@"Ocean • frame";uniformIndex=0;predict=false;confidence=0;
        [table setResource:coast.gpuResourceID atBufferIndex:6];
    }
    void mark(int i){
        if(quality.measure && slot->counters)[cb writeTimestampIntoHeap:slot->counters atIndex:i];
    }
    void submit(bool wait,id<CAMetalDrawable> drawable=nil,bool measure=false){
        [cb endCommandBuffer];
        auto signal=slot->available;
        auto counter=slot->counters;
        bool breakdown=measure&&quality.measure&&counter;
        uint64_t freq=breakdown?[dev queryTimestampFrequency]:0;
        auto opt=[MTL4CommitOptions new];
        GPU* self=this;auto seq=step;auto input=slot->mlInput;auto counts=slot->counts;auto meter=slot->meter;
        bool useModel=predict;
        auto impact=slot->kick;bool inputEvent=measure && sceneFrame.push.z>0;
        double t=time();float tide=sceneFrame.clock.z;size_t resident=dev.currentAllocatedSize;
        [opt addFeedbackHandler:^(id<MTL4CommitFeedback> feedback){
            @autoreleasepool {
                if(!feedback.error && useModel)self->model->submit(input.contents,seq);
                if(feedback.error)NSLog(@"Metal execution failed: %@",feedback.error);
                {
                    std::lock_guard<std::mutex> l(self->lock);auto& s=self->last;
                    if(feedback.error)s.error=true;
                    if(measure){
                        if(inputEvent){s.pushCount++;s.lastPush=*(const float4*)impact.contents;}
                        s.gpu=(feedback.GPUEndTime-feedback.GPUStartTime)*1000.0;
                        s.simTime=t;s.step=unsigned(seq);s.resident=resident;s.tide=tide;
                        auto levels=(const float4*)meter.contents;
                        s.surf=levels[0];s.gauge=levels[1];s.station=levels[2].xy;
                        s.alive=((const uint32_t*)counts.contents)[1];
#ifdef OCEAN_VERIFY
                        if(self->recording)self->timeline.push_back({feedback.GPUStartTime,feedback.GPUEndTime,s});
#endif
                        if(breakdown && freq){
                            auto result=[counter resolveCounterRange:NSMakeRange(0,7)];
                            if(result.length>=7*sizeof(uint64_t)){
                                auto ticks=(const uint64_t*)result.bytes;
                                for(int j=0;j<6;j++)s.passes[j]=ticks[j+1]>=ticks[j]?double(ticks[j+1]-ticks[j])*1000.0/freq:0;
                            }
                        }
                    }
                }
            }
            dispatch_semaphore_signal(signal);
        }];
        id<MTL4CommandBuffer> cmds[]={cb};
        if(drawable)[queue waitForDrawable:drawable];
        [queue commit:cmds count:1 options:opt];
        if(drawable){[queue signalDrawable:drawable];[drawable present];}
        cb=nil;
        if(wait){
            dispatch_semaphore_wait(signal,DISPATCH_TIME_FOREVER);dispatch_semaphore_signal(signal);
            ensure(!last.error,@"GPU command");
        }
    }
    void dispatch(Compute enc,Kernel k,std::initializer_list<Tex> args, MTLSize threads, MTLSize group=MTLSizeMake(16,16,1)){
        bind(table,args);[enc setComputePipelineState:k];[enc setArgumentTable:table];
        [enc dispatchThreads:threads threadsPerThreadgroup:group];
    }
    double time()const{return epoch+step/120.;}
    Frame frame(const Controls& ctrl,float delta){
        float t=float(time());
        Frame f={};
        auto camera=ctrl.lens;
        float level=ctrl.tide+(ctrl.autoTide?.87f*sinf(.075f*t):0);
        float guard=std::max(3.5f,2.77f+.88f*ctrl.swell+level);
        float3 eye=lookout.safeEye(camera.eye(),guard);
        float3 dir=simd::normalize(camera.at-eye);
        float3 r=simd::normalize(simd::cross(dir,float3{0,1,0}));
        float3 u=simd::cross(r,dir);
        float halfTan=tanf(camera.fov*.00872664626f), aspect=height?float(width)/height:1.6f;
        f.eye=simd::make_float4(eye,halfTan);f.forward=simd::make_float4(dir,aspect);
        f.up=simd::make_float4(u,0);f.right=simd::make_float4(r,0);
        float near=.20f,far=15000,depth=far/(far-near);
        auto row=[&](float3 v){return simd::make_float4(v,-simd::dot(v,eye));};
        f.viewProj=simd::transpose(float4x4(row(r/(halfTan*aspect)),row(u/halfTan),
                     row(dir)*depth-float4{0,0,0,near*depth},row(dir)));
        f.clock={t,delta,level,ctrl.swell};
        float day=ctrl.daylight,ang=.066f+day*.935f;
        float theta=.91f+day*1.18f;
        f.sun={-cosf(ang)*sinf(theta),sinf(ang),-cosf(ang)*cosf(theta),day};
        f.params={ctrl.foam,ctrl.spray,ctrl.wind,ctrl.exposure};
        f.screen={float(width),float(height),ctrl.headroom,confidence};
        f.atmosphere={float(ctrl.storm),ctrl.storm?1.58f+.56f*sinf(1.05f*t):1.f,ctrl.debug?ctrl.divider:0,
                      float(ctrl.mist && ctrl.spray>.001f && (!ctrl.debug || ctrl.divider>0))};
        f.push=ctrl.push;
        f.mode={unsigned(ctrl.debug),unsigned(step),unsigned(ctrl.trace),unsigned(quality.scale<.999f)};
        return f;
    }
    void supply(const Frame& f){
        sceneFrame=f;
        size_t off=uniformIndex++*StepBytes;
        if(off+sizeof(f)>slot->frame.length)throw std::runtime_error("Uniform ring exhausted");
        memcpy((char*)slot->frame.contents+off,&f,sizeof(f));
        [table setAddress:slot->frame.gpuAddress+off atIndex:0];
    }
    void bootstrap(){
        begin();auto enc=[cb computeCommandEncoder];enc.label=@"Generate static sea data";
        [enc fillBuffer:flux range:NSMakeRange(0,flux.length) value:0];
        [table setAddress:land.gpuAddress atIndex:1];[table setAddress:ao.gpuAddress atIndex:2];
        dispatch(enc,bake,{},grid(vertexCount),grid(128));
        dispatch(enc,seed,{h0},grid(BAND_N,BAND_N,BANDS));
        dispatch(enc,atlas,{lace},grid(2048,2048));
        dispatch(enc,weather,{volume},grid(384,384,48),grid(8,8,4));syncGPU(enc);
        dispatch(enc,skyBake,{volume,dome,cloudy},grid(2048,512,2));
        syncGPU(enc,Dispatch,MTLStageBlit);
        [enc generateMipmapsForTexture:dome];[enc generateMipmapsForTexture:cloudy];[enc generateMipmapsForTexture:lace];
        syncGPU(enc,MTLStageBlit,Dispatch);
        dispatch(enc,deposit,{bed,diffuse[0],normal[0],diffuse[1],lace,sand},grid(SHELF_N,SHELF_N));
        syncGPU(enc,Dispatch,MTLStageBlit);
        [enc generateMipmapsForTexture:sand];
        [enc endEncoding];submit(true);
        [set removeAllocation:volume];[set commit];volume=nil;
    }
    void resize(int x,int y,Quality q){
        allDone();quality=q;
        int targetSamples=q.antialias>=2&&[dev supportsTextureSampleCount:q.antialias]?q.antialias:1;
        if(targetSamples!=samples){samples=targetSamples;pipelines();}
        for(Tex t:{hdr,zOpaque,mistMap,glow,capture,aa,scaled,backplate,offsetHeight,slopeLip})if(t && t.storageMode!=MTLStorageModeMemoryless)[set removeAllocation:t];
        capture=nil;ow=x;oh=y;
        width=std::max(4,int(x*q.scale+.5f)); height=std::max(4,int(y*q.scale+.5f));
        scaler=nil;scaled=nil;aa=nil;
        backplate=offsetHeight=slopeLip=aaOffset=aaSlope=nil;
        MTLTextureUsage use=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
        if(q.scale<.999f && compiler && [MTLFXSpatialScalerDescriptor supportsMetal4FX:dev]){
            auto d=[MTLFXSpatialScalerDescriptor new];
            d.inputWidth=width;d.inputHeight=height;d.outputWidth=ow;d.outputHeight=oh;
            d.colorTextureFormat=Color;d.outputTextureFormat=Color;d.colorProcessingMode=MTLFXSpatialScalerColorProcessingModeHDR;
            scaler=[d newSpatialScalerWithDevice:dev compiler:compiler];
            if(scaler){
                use|=scaler.colorTextureUsage;
                scaled=texture(@"MetalFX HDR output",ow,oh,Color,1,false,scaler.outputTextureUsage|MTLTextureUsageShaderRead);
                scaler.outputTexture=scaled;scaler.fence=fxFence;
            }
        }
        hdr=texture(@"Linear HDR",width,height,Color,1,false,use);
        if(scaler)scaler.colorTexture=hdr;
        if(samples>1){
            auto ms=[&](NSString* label){
                return texture(label,width,height,Color,1,false,MTLTextureUsageRenderTarget,MTLStorageModeMemoryless);
            };
            auto rec=[&](NSString* label){
                return texture(label,width,height,Color,1,false,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
            };
            aa=ms(@"Transient reef and spray");aaOffset=ms(@"Transient position");aaSlope=ms(@"Transient slope");
            backplate=rec(@"Opaque scene and spray");offsetHeight=rec(@"Ocean offset, height, coverage");slopeLip=rec(@"Swell and lip");
        }
        zOpaque=texture(@"Nearest opaque depth",width,height,Depth,1,false,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
        depthTex=samples>1?texture(@"Transient Z",width,height,Depth,1,false,MTLTextureUsageRenderTarget,MTLStorageModeMemoryless):zOpaque;
        int divisor=quality.scale<.999f?5:4;
        mistMap=texture(@"Integrated aerosol",std::max(1,width/divisor),std::max(1,height/divisor));
        glow=texture(@"Lens diffusion",width/4,height/4);
        [set commit];
    }
    void reset(Controls c,float t){
        allDone();model->clear();lastForecast=-500;stateIndex=wallIndex=foamIndex=capIndex=0;step=0;epoch=t;residue=0;
        begin();
        for(Tex tex:{fronts[0],fronts[1],slip[0],slip[1],foams[0],foams[1],paths[0],paths[1],wall[0],wall[1],offshore[0],offshore[1]}){
            auto desc=[MTL4RenderPassDescriptor new];
            auto att=desc.colorAttachments[0];att.texture=tex;att.loadAction=MTLLoadActionClear;att.storeAction=MTLStoreActionStore;
            float initialTide=frame(c,0).clock.z;
            att.clearColor=(tex==wall[0]||tex==wall[1]) ? MTLClearColorMake(initialTide,initialTide,0,initialTide)
                                                       : MTLClearColorMake(0,0,0,0);
            auto clear=[cb renderCommandEncoderWithDescriptor:desc];[clear endEncoding];
        }
        auto s=[cb computeCommandEncoder];s.label=@"Initial water column";
        dropIndex=filmIndex=plumeIndex=0;
        dispatch(s,clearMist,{plume[0]},grid(PLUME_N,PLUME_N,PLUME_Y),grid(8,8,4));
        [s fillBuffer:film[0] range:NSMakeRange(0,film[0].length) value:0];
        [table setAddress:dropArgs[0].gpuAddress atIndex:1];
        dispatch(s,zeroDrops,{},grid(1),grid(1));
        supply(frame(c,0));dispatch(s,initSWE,{bed,state[0]},grid(GRID,GRID));
        // Make a valid pick surface even if the first frame has no pre-roll.
        after(s,MTLStageFragment,Dispatch);syncGPU(s);solve(s,c,0,false);
        [s endEncoding];submit(true);
    }
    void solve(Compute s,const Controls& c,int steps,bool emit){
        for(int i=0;i<steps;i++){
            step++;supply(frame(c,SUBSTEP));
            dispatch(s,march,{state[stateIndex],state[1-stateIndex]},grid(GRID,GRID));stateIndex^=1;
            syncGPU(s);
        }
        supply(frame(c,SUBSTEP*steps));
        dispatch(s,prepare,{state[stateIndex],bed,surface,impulse,wall[wallIndex],wall[1-wallIndex],slip[wallIndex],slip[1-wallIndex]},grid(GRID,GRID));wallIndex^=1;
        syncGPU(s);
        if(steps>0){
            dispatch(s,carry,{surface,impulse,bed,foams[foamIndex],foams[1-foamIndex],lace,paths[foamIndex],paths[1-foamIndex],slip[wallIndex],fronts[foamIndex],fronts[1-foamIndex]},grid(FOAM_N,FOAM_N));
            foamIndex^=1;
            [table setAddress:film[filmIndex].gpuAddress atIndex:1];
            [table setAddress:film[1-filmIndex].gpuAddress atIndex:2];
            [table setAddress:cells.gpuAddress atIndex:3];[table setAddress:links.gpuAddress atIndex:4];
            dispatch(s,drain,{wall[wallIndex],bed,surface},grid(drainCount),grid(128));filmIndex^=1;
            if(emit){
                if(c.mist){
                    dispatch(s,advectMist,{plume[plumeIndex],plume[1-plumeIndex],surface,impulse,bed,lace},
                             grid(PLUME_N,PLUME_N,PLUME_Y),grid(8,8,4));
                    plumeIndex^=1;
                }
                [table setAddress:dropArgs[1-dropIndex].gpuAddress atIndex:1];
                [table setAddress:drops[1-dropIndex].gpuAddress atIndex:2];
                [table setAddress:dropArgs[dropIndex].gpuAddress atIndex:3];
                [table setAddress:drops[dropIndex].gpuAddress atIndex:4];
                dispatch(s,zeroDrops,{},grid(1),grid(1));syncGPU(s);
                dispatch(s,advance,{surface,bed},grid(SPRAY_CAP),grid(128));
                syncGPU(s);
                if(c.spray>.001f){
                    dispatch(s,burst,{surface,impulse,bed,slot->prediction},grid(GRID,GRID));
                    [table setAddress:cells.gpuAddress atIndex:4];
                    [table setAddress:film[filmIndex].gpuAddress atIndex:9];
                    dispatch(s,shed,{surface},grid(drainCount),grid(128));
                    syncGPU(s);
                }
                dispatch(s,limitDrops,{},grid(1),grid(1));dropIndex^=1;
            }
        }
    }
    void warm(const Controls& c,float seconds){
        int total=int(lrintf(seconds*120));
        while(total>0){
            begin();auto enc=[cb computeCommandEncoder];enc.label=@"Pre-roll";
            after(enc,MTLStageAll,Dispatch);
            int n=std::min(total,108);
            for(int i=0;i<n;i+=9){
                solve(enc,c,std::min(n-i,9),total<225);syncGPU(enc);
            }
            [enc endEncoding];submit(false);total-=n;
        }
        allDone();
    }
    void spectral(Compute e){
        dispatch(e,evolve,{h0,a},grid(BAND_N,BAND_N,BANDS));syncGPU(e);
        [e setComputePipelineState:inverse];
        for(int i=0;i<2;i++){
            bind(table,{i==0?a:b,i==0?b:a});[e setArgumentTable:table];
            [e dispatchThreadgroups:grid(BAND_N,BANDS) threadsPerThreadgroup:grid(BAND_N/2)];
            syncGPU(e);
        }
        dispatch(e,combine,{a,disp,normals},grid(BAND_N,BAND_N,BANDS));
        syncGPU(e);
        dispatch(e,caps,{disp,offshore[capIndex],offshore[1-capIndex]},grid(BAND_N,BAND_N));capIndex^=1;
        syncGPU(e,Dispatch,MTLStageBlit);
        [e generateMipmapsForTexture:offshore[capIndex]];
        [e generateMipmapsForTexture:disp];[e generateMipmapsForTexture:normals];
    }
    void lighting(){
        auto l=[cb computeCommandEncoder];l.label=@"Forward solar refraction";
        after(l,MTLStageAll,Dispatch);
        if(sceneFrame.mode.z && cachedDay!=sceneFrame.sun.w){
            [table setAddress:land.gpuAddress atIndex:1];[table setAddress:cliffSun.gpuAddress atIndex:4];
            dispatch(l,rockLight,{},grid(vertexCount),grid(128));
            [table setAddress:props.gpuAddress atIndex:3];[table setAddress:treeSun.gpuAddress atIndex:4];
            dispatch(l,canopyLight,{},grid(int(props.length/sizeof(CoastProp))),grid(128));
            cachedDay=sceneFrame.sun.w;
        }
        [table setAddress:flux.gpuAddress atIndex:8];
        dispatch(l,horizons,{surface,visibility},grid(GRID,GRID));
        dispatch(l,photons,{normals,surface,bed,disp,foams[foamIndex]},grid(PHOTON_N,PHOTON_N));
        syncGPU(l);
        dispatch(l,resolveLight,{sunlight},grid(LIGHT_N,LIGHT_N));
        syncGPU(l,Dispatch,MTLStageBlit);
        [l generateMipmapsForTexture:sunlight];[l endEncoding];
    }
    void drawScene(const Controls& c){
        auto desc=[MTL4RenderPassDescriptor new];
        auto target=desc.colorAttachments[0];target.texture=hdr;
        target.loadAction=MTLLoadActionDontCare;target.storeAction=MTLStoreActionStore;
        if(aa){
            target.texture=aa;target.resolveTexture=backplate;target.storeAction=MTLStoreActionMultisampleResolve;
            for(int i=1;i<=2;i++){
                auto a=desc.colorAttachments[i];
                a.texture=i==1?aaOffset:aaSlope;a.resolveTexture=i==1?offsetHeight:slopeLip;
                a.loadAction=MTLLoadActionClear;a.clearColor=MTLClearColorMake(0,0,0,0);
                a.storeAction=MTLStoreActionMultisampleResolve;
            }
        }
        desc.depthAttachment.texture=depthTex;desc.depthAttachment.loadAction=MTLLoadActionClear;
        desc.depthAttachment.clearDepth=1;
        if(aa){
            desc.depthAttachment.resolveTexture=zOpaque;
            desc.depthAttachment.depthResolveFilter=MTLMultisampleDepthResolveFilterMin;
            desc.depthAttachment.storeAction=MTLStoreActionMultisampleResolve;
        }else desc.depthAttachment.storeAction=MTLStoreActionStore;
        auto r=[cb renderCommandEncoderWithDescriptor:desc];r.label=@"Sky / reef / sea";
        after(r,Dispatch|MTLStageBlit|MTLStageFragment,MTLStageFragment|MTLStageMesh|MTLStageVertex);
        Tex skyMap=c.storm?cloudy:dome;
        [table setTexture:skyMap.gpuResourceID atIndex:10];
        [table setTexture:sunlight.gpuResourceID atIndex:13];
        [table setTexture:visibility.gpuResourceID atIndex:14];
        [table setTexture:fronts[foamIndex].gpuResourceID atIndex:18];
        [table setTexture:sand.gpuResourceID atIndex:19];
        [r setRenderPipelineState:sky];[r setDepthStencilState:noDepth];
        [r setArgumentTable:table atStages:MTLRenderStageFragment];
        [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        // Surface nets have outward CCW winding. Keep foliage, sheets and
        // overturning water double-sided. The BLAS always keeps both sides.
        [r setFrontFacingWinding:MTLWindingCounterClockwise];[r setCullMode:MTLCullModeBack];
        [r setRenderPipelineState:cliff];[r setDepthStencilState:depth];
        [table setAddress:land.gpuAddress atIndex:1];[table setAddress:ao.gpuAddress atIndex:2];
        [table setAddress:film[filmIndex].gpuAddress atIndex:9];
        [table setAddress:cliffSun.gpuAddress atIndex:4];
        bind(table,{wall[wallIndex],bed,lace,diffuse[0],normal[0],arm[0],diffuse[1],normal[1],arm[1]});
        [r setArgumentTable:table atStages:MTLRenderStageVertex|MTLRenderStageFragment];
        for(auto& b:cliffBatches)if(b.visible(sceneFrame)){
            [r drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:b.count indexType:MTLIndexTypeUInt32
                         indexBuffer:indices.gpuAddress+b.first*sizeof(uint32_t) indexBufferLength:b.count*sizeof(uint32_t)];
        }
        {
            [r setCullMode:MTLCullModeNone];
            [r setRenderPipelineState:propLighting];
            [table setAddress:props.gpuAddress atIndex:3];[table setAddress:treeSun.gpuAddress atIndex:4];bind(table,{lace});
            [r setArgumentTable:table atStages:MTLRenderStageVertex|MTLRenderStageFragment];
            for(auto& b:batches)if(b.visible(sceneFrame))
                [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:b.first vertexCount:b.count];
        }
        [r setRenderPipelineState:ocean];
        const int split=c.debug&&c.divider>0.f ? std::clamp(int(width*c.divider+.5f),1,width-1) : 0;
        bind(table,{normals,surface,impulse,foams[foamIndex],bed,lace,farBed,disp,slot->prediction,paths[foamIndex],skyMap,offshore[capIndex],slip[wallIndex]});
        [r setArgumentTable:table atStages:MTLRenderStageMesh];
        [r setArgumentTable:table atStages:MTLRenderStageFragment];
        int nx=quality.patches,ny=std::max(18,int(float(nx)*height/width+.5f));
        auto mesh=[&](){
            [r drawMeshThreadgroups:grid(nx,ny) threadsPerObjectThreadgroup:grid(1) threadsPerMeshThreadgroup:grid(96)];
        };
        auto crop=[&](int start,int end){
            MTLScissorRect rect={NSUInteger(start),0,NSUInteger(end-start),NSUInteger(height)};
            [r setScissorRect:rect];
        };
        if(c.debug==5){
            if(split){crop(0,split);mesh();crop(split,width);}
            [r setTriangleFillMode:MTLTriangleFillModeLines];mesh();
            [r setTriangleFillMode:MTLTriangleFillModeFill];
        }else mesh();
        if((!c.debug||split) && c.spray>0){
            if(split)crop(0,split);
            [r setRenderPipelineState:spray];[r setDepthStencilState:noDepth];
            [table setAddress:drops[dropIndex].gpuAddress atIndex:1];bind(table,{lace});
            [r setArgumentTable:table atStages:MTLRenderStageVertex|MTLRenderStageFragment];
            [r drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:dropArgs[dropIndex].gpuAddress];
        }
        if(scaler&&!aa)[r updateFence:fxFence afterEncoderStages:MTLStageFragment];
        [r endEncoding];
        if(aa){
            auto material=[MTL4RenderPassDescriptor new];
            auto color=material.colorAttachments[0];color.texture=hdr;
            color.loadAction=MTLLoadActionDontCare;color.storeAction=MTLStoreActionStore;
            auto shade=[cb renderCommandEncoderWithDescriptor:material];shade.label=@"Water • resolve once per pixel";
            after(shade,MTLStageFragment,MTLStageFragment);
            bind(table,{normals,surface,impulse,foams[foamIndex],bed,lace,farBed,disp,slot->prediction,
                        paths[foamIndex],skyMap,offshore[capIndex],slip[wallIndex],sunlight,visibility,
                        backplate,offsetHeight,slopeLip});
            [shade setRenderPipelineState:lightSea];
            [shade setArgumentTable:table atStages:MTLRenderStageFragment];
            [shade drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if(scaler)[shade updateFence:fxFence afterEncoderStages:MTLStageFragment];
            [shade endEncoding];
        }
    }
    void draw(Tex output,id<CAMetalDrawable> drawable,const Controls& c,double delta,bool wait){
        begin();
        if(drawable && drawable.layer.residencySet)[cb useResidencySet:drawable.layer.residencySet];
        mark(0);
        // Limit catch-up after stalls. Never let a paused redraw advance the solver.
        residue+=std::clamp(delta,0.,.1)*120.;
        int n=std::min(12,int(residue+1.e-6));residue=std::max(0.,residue-n);
        bool enabled=c.neural && model->available();
        confidence=enabled?model->publish(slot->prediction,step+n):0.f;
        auto s=[cb computeCommandEncoder];s.label=@"Reef: hydrostatic HLL and transport";
        after(s,MTLStageAll,Dispatch);
        if(c.push.z>0){
            supply(frame(c,0));[table setAddress:slot->kick.gpuAddress atIndex:7];
            dispatch(s,pick,{surface},grid(1),grid(1));syncGPU(s);
            dispatch(s,push,{state[stateIndex],state[1-stateIndex]},grid(GRID,GRID));stateIndex^=1;syncGPU(s);
        }
        solve(s,c,n,true);
        [table setAddress:slot->meter.gpuAddress atIndex:9];
        dispatch(s,listen,{surface,impulse,state[stateIndex]},grid(256),grid(256));
        if(enabled && step-lastForecast>=4){
            predict=true;lastForecast=step;
            [table setAddress:slot->mlInput.gpuAddress atIndex:5];
            dispatch(s,pack,{surface,impulse,bed},grid(FORECAST_N,FORECAST_N));
        }
        syncGPU(s,Dispatch,MTLStageBlit);
        [s copyFromBuffer:dropArgs[dropIndex] sourceOffset:0 toBuffer:slot->counts destinationOffset:0 size:16];
        [s endEncoding];mark(1);
        auto e=[cb computeCommandEncoder];e.label=@"Tessendorf spectra & IFFT";
        after(e,MTLStageAll,Dispatch);
        spectral(e);[e endEncoding];mark(2);
        lighting();mark(3);
        drawScene(c);mark(4);
        auto b=[cb computeCommandEncoder];b.label=@"Lens";
        after(b,MTLStageFragment,Dispatch);
        dispatch(b,bloom,{hdr,glow},grid(width/4,height/4));
        if(sceneFrame.atmosphere.w>.5f)
            dispatch(b,integrateMist,{plume[plumeIndex],zOpaque,mistMap,lace},grid(int(mistMap.width),int(mistMap.height)));
        [b endEncoding];mark(5);
        if(scaler)[scaler encodeToCommandBuffer:cb];
        auto out=[MTL4RenderPassDescriptor new];
        auto col=out.colorAttachments[0];col.texture=output;col.loadAction=MTLLoadActionDontCare;col.storeAction=MTLStoreActionStore;
        auto render=[cb renderCommandEncoderWithDescriptor:out];render.label=@"Display transform";
        after(render,Dispatch|MTLStageFragment,MTLStageFragment);
        if(scaler)[render waitForFence:fxFence beforeEncoderStages:MTLStageFragment];
        [render setRenderPipelineState:grade]; bind(table,{scaler?scaled:hdr,glow,mistMap,zOpaque});
        [render setArgumentTable:table atStages:MTLRenderStageFragment];
        [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [render endEncoding];mark(6);
        submit(wait,drawable,true);frameCount++;
    }
    Tex target(){
        if(!capture){
            capture=texture(@"Capture",ow,oh,outputFormat,1,false,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead,MTLStorageModeShared);
            [set commit];
        }
        return capture;
    }
};
Engine::Engine(id<MTLDevice> d,NSString* path,MTLPixelFormat fmt):p(new GPU(d,path,fmt)){}
Engine::~Engine()=default;
void Engine::resize(int w,int h,Quality q){p->resize(w,h,q);}
void Engine::reset(Controls c,float t){p->reset(c,t);}
void Engine::warm(Controls c,float sec){p->warm(c,sec);}
void Engine::draw(Tex out,id<CAMetalDrawable> drawable,const Controls& c,double dt,bool wait){p->draw(out,drawable,c,dt,wait);}
Stats Engine::stats(){
    std::lock_guard<std::mutex> guard(p->lock);
    auto info=p->model->info();
    p->last.forecastMS=info.cost;p->last.forecasts=info.samples;
    return p->last;
}
void Engine::waitIdle(){p->allDone();}
Tex Engine::captureTarget(){return p->target();}
#ifdef OCEAN_VERIFY
#include "../Tools/Checks.h"
void Engine::startTiming(size_t count){
    p->allDone();p->timeline.clear();p->timeline.reserve(count);p->recording=true;
}
std::vector<Engine::Measurement> Engine::timing(){
    p->allDone();p->recording=false;
    std::sort(p->timeline.begin(),p->timeline.end(),[](auto& a,auto& b){return a.stats.step<b.stats.step;});
    return std::move(p->timeline);
}
void Engine::dataset(const char* folder){
    // Eleven continuous experiments. We never draw from the validation run
    // during training. The last channel will be shifted by five observations.
    constexpr int bytes=FORECAST_N*FORECAST_N*FORECAST_CH*2;
    constexpr int batch=24;
    float scales[]={1.02f,1.33f,.85f,1.55f,.72f,1.16f,1.48f,.97f,1.19f,1.27f,1.08f};
    float levels[]={0,.82f,-.65f,-.28f,1.1f,-1.1f,.50f,-.32f,.26f,.45f,-.74f};
    Buf record=[p->dev newBufferWithLength:batch*bytes options:MTLResourceStorageModeShared];
    [p->set addAllocation:record];[p->set commit];
    for(int run=0;run<int(std::size(scales));run++)@autoreleasepool{
        auto file=fopen((std::string(folder)+"/sea"+std::to_string(run)+".f16").c_str(),"wb");
        ensure(file,@"Training destination");
        Controls c;c.tide=levels[run];c.swell=scales[run];c.spray=0;
        reset(c,run*27.f-9);warm(c,9);
        for(int chunk=0;chunk<19;chunk++){
            p->begin();
            auto enc=[p->cb computeCommandEncoder];after(enc,MTLStageAll,Dispatch);
            for(int k=0;k<batch;k++){
                p->solve(enc,c,4,false);syncGPU(enc);
                [p->table setAddress:record.gpuAddress+k*bytes atIndex:5];
                p->dispatch(enc,p->pack,{p->surface,p->impulse,p->bed},grid(FORECAST_N,FORECAST_N));syncGPU(enc);
            }
            [enc endEncoding];p->submit(true);
            ensure(fwrite(record.contents,bytes,batch,file)==batch,@"Training write");
        }
        printf("Sea state %d recorded.\n",run);fflush(stdout);fclose(file);
    }
    [p->set removeAllocation:record];[p->set commit];
}
void Engine::check(const char* folder){
    p->allDone();
    auto read=[&](Tex tex,const char* name,size_t bpp,int band=0){
        auto b=snapshot(p->dev,tex,bpp,band);
        std::string f=std::string(folder)+name;
        auto file=fopen(f.c_str(),"wb");
        ensure(file!=nullptr,@"Field snapshot file");
        bool ok=fwrite(b.contents,b.length,1,file)==1;
        int rc=fclose(file);
        ensure(ok&&rc==0,@"Field snapshot write");
    };
    read(p->state[p->stateIndex],".state",16);read(p->surface,".surf",8);read(p->impulse,".imp",8);
    read(p->foams[p->foamIndex],".foam",8);read(p->wall[p->wallIndex],".wall",8);read(p->bed,".bed",16);
    read(p->offshore[p->capIndex],".caps",8);
    read(p->sunlight,".light",2);read(p->fronts[p->foamIndex],".front",4);
    read(p->slip[p->wallIndex],".slip",8);
    read(p->disp,".disp",8);read(p->normals,".norm",8);read(p->lace,".lace",4);
}
#endif
CGImageRef captureImage(Tex image){
    size_t w=image.width,h=image.height;
    NSMutableData* d=[NSMutableData dataWithLength:w*h*4];
    if(image.pixelFormat==MTLPixelFormatRGBA16Float) {
        NSMutableData* pixels=[NSMutableData dataWithLength:w*h*8];
        [image getBytes:pixels.mutableBytes bytesPerRow:w*8 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
        auto dst=(uint8_t*)d.mutableBytes;auto src=(const __fp16*)pixels.bytes;
        dispatch_apply(h,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t y){
            for(size_t j=y*w*4;j<(y+1)*w*4;j+=4){
                for(int k=0;k<3;k++){
                    float v=std::clamp(float(src[j+k]),0.f,1.f);
                    dst[j+2-k]=uint8_t((v<.0031308f?12.92f*v:1.055f*powf(v,1.f/2.4f)-.055f)*255.f+.5f);
                }
                dst[j+3]=255;
            }
        });
    } else [image getBytes:d.mutableBytes bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
    CGColorSpaceRef rgb=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef data=CGDataProviderCreateWithCFData((__bridge CFDataRef)d);
    auto cg=CGImageCreate(w,h,8,32,w*4,rgb,uint32_t(kCGImageAlphaNoneSkipFirst)|kCGBitmapByteOrder32Little,data,nullptr,false,kCGRenderingIntentDefault);
    CGDataProviderRelease(data);CGColorSpaceRelease(rgb);
    ensure(cg!=nil,@"Image creation");
    return cg;
}
void saveImage(Tex image,NSString* file){
    auto cg=captureImage(image);
    auto dest=CGImageDestinationCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:file],CFSTR("public.png"),1,nullptr);
    ensure(dest&&cg,@"Image creation");
    CGImageDestinationAddImage(dest,cg,nullptr);ensure(CGImageDestinationFinalize(dest),@"Image destination");
    CFRelease(dest);CGImageRelease(cg);
}
}
