#pragma once
// Opt-in AppKit smoke test. It addresses only our own view and its Metal
// layer, without global input, screen recording, automation or audio.
static NSString* verificationPath(){
    NSArray<NSString*>* args=NSProcessInfo.processInfo.arguments;
    if(args.count>=3 && [args[1] isEqual:@"--check-app"])return args[2];
    return nil;
}
static void checkView(bool ok,const char* label){
    if(!ok)throw std::runtime_error(std::string("AppKit check failed: ")+label);
}
static void captureHUD(OceanView* v,NSString* folder,NSString* name){
    Controls c=v->state.ctrl;c.headroom=1;c.push={};
    Tex frame=v->engine->captureTarget();
    v->engine->draw(frame,nil,c,0,true);
    auto backdrop=captureImage(frame);
    auto space=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    size_t w=frame.width,h=frame.height;
    auto ctx=CGBitmapContextCreate(nullptr,w,h,8,w*4,space,kCGImageAlphaPremultipliedLast);
    checkView(ctx&&backdrop,"HUD bitmap");
    CGContextDrawImage(ctx,CGRectMake(0,0,w,h),backdrop);
    auto overlay=v->overlay;
    auto hud=[overlay bitmapImageRepForCachingDisplayInRect:overlay.bounds];
    [overlay cacheDisplayInRect:overlay.bounds toBitmapImageRep:hud];
    checkView(hud.CGImage!=nil,"view cache");
    CGContextDrawImage(ctx,CGRectMake(0,0,w,h),hud.CGImage);
    auto proof=CGBitmapContextCreateImage(ctx);
    auto file=[NSURL fileURLWithPath:[folder stringByAppendingPathComponent:name]];
    auto dest=CGImageDestinationCreateWithURL((__bridge CFURLRef)file,CFSTR("public.png"),1,nullptr);
    checkView(proof&&dest,"HUD destination");
    CGImageDestinationAddImage(dest,proof,nil);
    checkView(CGImageDestinationFinalize(dest),"HUD save");
    CGImageRelease(proof);CGImageRelease(backdrop);CGColorSpaceRelease(space);
    CGContextRelease(ctx);CFRelease(dest);
}
static void verifyApp(OceanView* v,NSString* dir){
    checkView([NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil],"test folder");
    auto win=v.window;
    v->link.paused=YES;
    auto& s=v->state;
    auto key=[&](unichar code){
        NSString* text=[NSString stringWithCharacters:&code length:1];
        auto event=[NSEvent keyEventWithType:NSEventTypeKeyDown location:NSZeroPoint modifierFlags:0 timestamp:CACurrentMediaTime()
            windowNumber:win.windowNumber context:nil characters:text charactersIgnoringModifiers:text isARepeat:NO keyCode:0];
        [v keyDown:event];[v keyUp:event];
    };
    auto click=[&](float x,float y){
        auto send=[&](NSEventType kind){
            auto p=[v convertPoint:NSMakePoint(x,y) toView:nil];
            auto evt=[NSEvent mouseEventWithType:kind location:p modifierFlags:0 timestamp:CACurrentMediaTime()
                    windowNumber:win.windowNumber context:nil eventNumber:0 clickCount:1 pressure:1];
            if(kind==NSEventTypeLeftMouseDown)[v mouseDown:evt];else [v mouseUp:evt];
        };
        send(NSEventTypeLeftMouseDown);send(NSEventTypeLeftMouseUp);
    };
    auto draw=[&](){
        @autoreleasepool {
            [v update:nil];v->engine->waitIdle();
            s.stats=v->engine->stats();
            checkView(!s.stats.error && s.stats.gpu>0 && s.stats.alive<=SPRAY_CAP,"render");
        }
    };
    key(' ');checkView(s.paused,"pause");draw();
    unsigned start=s.stats.step;
    key('p');key('g');draw();
    checkView(s.panel && s.statsOn && start==s.stats.step,"paused HUD");
    captureHUD(v,dir,@"Controls.png");
    auto dim=v.bounds.size;
    float x=dim.width-332+18;
    click(x+98,124);draw();checkView(s.sea==1 && s.ctrl.tide<-.8f,"preset hit area");
    click(x+53+78.5,160);draw();checkView(s.sea==-1 && fabs(s.ctrl.swell-.80f)<.025f,"slider");
    key('r');draw();key('p');key('g');draw();
    checkView(!s.panel&&!s.statsOn&&s.paused&&s.camera==0,"reset");
    captureHUD(v,dir,@"Inlet.png");
    unsigned before=s.stats.step,hit=s.stats.pushCount;
    click(.44f*dim.width,.47f*dim.height);draw();
    checkView(s.stats.pushCount==hit+1 && s.stats.lastPush.z>0 && s.stats.step==before,"pick");
    key(NSRightArrowFunctionKey);draw();
    checkView(s.stats.step==before+2,"step by 1/60");
    for(int i=0;i<VIEW_MODES;i++){key('v');draw();}
    checkView(!s.ctrl.debug&&s.stats.step==before+2,"cycle diagnostics");
    key('x');draw();checkView(s.ctrl.divider==.50f && s.ctrl.debug==VIEW_MODES-1,"split");
    captureHUD(v,dir,@"Flow.png");
    auto slide=[&](NSEventType type,float ratio){
        auto p=[v convertPoint:NSMakePoint(ratio*dim.width,.5f*dim.height) toView:nil];
        auto evt=[NSEvent mouseEventWithType:type location:p modifierFlags:0 timestamp:CACurrentMediaTime()
            windowNumber:win.windowNumber context:nil eventNumber:0 clickCount:1 pressure:1];
        if(type==NSEventTypeLeftMouseDown)[v mouseDown:evt];
        else if(type==NSEventTypeLeftMouseDragged)[v mouseDragged:evt];else [v mouseUp:evt];
    };
    slide(NSEventTypeLeftMouseDown,.5f);slide(NSEventTypeLeftMouseDragged,.416f);slide(NSEventTypeLeftMouseUp,.416f);
    key('v');draw();
    checkView(fabsf(s.ctrl.divider-.416f)<.002f && s.ctrl.debug==1 && s.stats.step==before+2,"drag divider");
    [v performAction:Debug+5];draw();captureHUD(v,dir,@"Mesh.png");
    [v performAction:Debug+7];draw();captureHUD(v,dir,@"Forecast.png");
    key('x');draw();checkView(!s.ctrl.divider && !s.ctrl.debug,"exit comparison");
    [win setFrame:NSMakeRect(90,90,820,600) display:NO];[win.contentView layoutSubtreeIfNeeded];
    key('p');key('g');key('i');draw();captureHUD(v,dir,@"Compact.png");
    checkView(s.instrument && !s.record.empty() && fabsf(s.stats.gauge.w-.59f)<.002f,"tide gauge");
    key('i');
    checkView(v.bounds.size.width<840,"window resize");
    key('p');key('g');
    for(int n=1;n<=shots;n++) { key('0'+n);draw();checkView(s.camera==n-1,"camera"); }
    key('1');
    for(int j=1;j<=4;j++) {key('b');draw();checkView(s.sea==j%4,"sea state");}
    for(int mode:{0,2,1}) { [v performAction:Mode+mode];draw();checkView(s.mode==mode,"quality"); }
    key('t');draw();checkView(s.ctrl.autoTide,"tide");
    key('9');key('i');draw();
    for(int i=0;i<60;i++)@autoreleasepool {
        s.ctrl.lens=shot(8);
        auto target=v->engine->captureTarget();
        v->engine->draw(target,nil,s.ctrl,.1,true);
        s.stats=v->engine->stats();s.sample();
    }
    checkView(s.record.size()>=55,"depth curve");
    draw();v->overlay.needsDisplay=YES;captureHUD(v,dir,@"Gauge.png");
    key('i');
    key('l');draw();checkView(s.ctrl.daylight<.1f,"daylight");
    key('h');checkView(s.hide,"hide");key('h');
    key('?');draw();captureHUD(v,dir,@"Guide.png");
    key(27);checkView(!s.help,"close help");
    key('c');draw();checkView(s.flying&&!s.paused,"tour");
    for(int i=0;i<36;i++)@autoreleasepool{[v update:nil];}
    v->engine->waitIdle();checkView(!v->engine->stats().error,"asynchronous present");
    printf("PASS   CAMetalLayer, window resize, HUD, slider, pick, step, split, %d cameras, %d diagnostics, 4 sea states, MetalFX, MSAA, tour.\n",
           shots,VIEW_MODES);fflush(stdout);
}
