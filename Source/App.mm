#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import "Engine.h"
#import "SurfAudio.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <set>
#include <deque>
using namespace ocean;

static NSArray<NSString*>* names(){return @[@"礁湾",@"望崖",@"涌浪",@"外海",@"俯瞰",@"暮光",@"崖顶",@"落水",@"浅礁"];}
static NSArray<NSString*>* subtitles(){return @[@"THE INLET",@"HEADLANDS",@"RUN-UP",@"OPEN SEA",@"BATHYMETRY",@"LAST LIGHT",@"THE LOOKOUT",@"RIVULETS",@"THE SHELF"];}
static NSArray<NSString*>* seaNames(){return @[@"4632",@"低潮",@"观潮",@"风暴"];}
static NSArray<NSString*>* passes(){return @[@"实景",@"水位",@"流速",@"白沫",@"气泡",@"网格",@"破碎",@"预测",@"焦散",@"回流"];}
static NSColor* ink(CGFloat alpha=1){return [NSColor colorWithWhite:1 alpha:alpha];}
static NSColor* marine(CGFloat alpha=1){return [NSColor colorWithSRGBRed:.42 green:.96 blue:.85 alpha:alpha];}
static NSColor* coal(CGFloat alpha=1){return [NSColor colorWithSRGBRed:.026 green:.064 blue:.083 alpha:alpha];}
static void rect(NSRect frame,float radius,NSColor* fill, NSColor* stroke=nil){
    auto p=[NSBezierPath bezierPathWithRoundedRect:frame xRadius:radius yRadius:radius];
    [fill setFill];[p fill];if(stroke){p.lineWidth=.8;[stroke setStroke];[p stroke];}
}
static void line(float x1,float y1,float x2,float y2,NSColor* color,float width=1){
    auto path=[NSBezierPath bezierPath];[path moveToPoint:NSMakePoint(x1,y1)];[path lineToPoint:NSMakePoint(x2,y2)];
    [color setStroke];path.lineWidth=width;[path stroke];
}
static void label(NSString* s,float x,float y,float size,NSColor* color,
                  CGFloat weight=NSFontWeightMedium,CGFloat tracking=0,int align=0,bool mono=false){
    auto font=mono?[NSFont monospacedDigitSystemFontOfSize:size weight:weight]:[NSFont systemFontOfSize:size weight:weight];
    auto attr=@{NSFontAttributeName:font,NSForegroundColorAttributeName:color,NSKernAttributeName:@(tracking)};
    NSSize z=[s sizeWithAttributes:attr];
    [s drawAtPoint:NSMakePoint(round(x-z.width*align*.5),round(y-z.height*.5)) withAttributes:attr];
}
static void icon(NSString* name,float x,float y,float size,NSColor* tint){
    NSImage* i=[NSImage imageWithSystemSymbolName:name accessibilityDescription:nil];
    if(!i)return;
    auto config=[NSImageSymbolConfiguration configurationWithPointSize:size weight:NSFontWeightMedium];
    config=[config configurationByApplyingConfiguration:[NSImageSymbolConfiguration configurationWithHierarchicalColor:tint]];
    auto sym=[i imageWithSymbolConfiguration:config];
    auto z=sym.size;
    [sym drawInRect:NSMakeRect(round(x-z.width*.5),round(y-z.height*.5),z.width,z.height)
           fromRect:NSZeroRect operation:NSCompositingOperationSourceOver fraction:1 respectFlipped:YES hints:nil];
}
enum Input:int{ Play=1,Prev,Next,Flying,Sound,Reset,ControlsPanel,Info,Help,Full,Save,Back,
    ToggleTrace,ToggleTide,ToggleANE,Compare,Divider,Gauge,Pick=60,Debug=70,Tune=80,Mode=90,Time=100,Preset=110 };
struct SceneState {
    Controls ctrl;
    Stats stats;
    int mode=1,camera=0,rate=1,active=-1,sea=0;
    int px=0,py=0,targetFPS=60,queuedSteps=0,lastDiagnostic=3;
    bool instrument=false;
    struct Reading {double time;float depth;};
    std::deque<Reading> record;
    void sample(){
        if(stats.gauge.w<=0)return;
        if(!record.empty() && stats.simTime<record.back().time)record.clear();
        while(!record.empty() && record.front().time<stats.simTime-20.)record.pop_front();
        if(record.empty() || stats.simTime-record.back().time>=.09)
            record.push_back({stats.simTime,stats.gauge.x});
    }
    float splitAt=.50f;
    double lastHit=-12.;
    float hitX=0,hitY=0;
    bool paused=false,flying=false,panel=false,statsOn=false,hide=false,help=false,dirty=true,didMove=false;
    float tour=0,fps=0;
    double touched=0;
    double shotChange=0;
    float speed() const {return rate==0?.25f:rate==1?1.f:rate==2?1.5f:2.f;}
    int targetHz()const{return mode==0?120:60;}
    Quality quality(int x,int y)const{
        Quality q;q.measure=true;
        if(mode==0){q.scale=std::clamp(sqrtf(2180000.f/(float(x)*y)),.49f,.82f);q.patches=58;}
        if(mode==1){q.patches=78;}
        if(mode==2){q.antialias=4;q.patches=104;}
        return q;
    }
};
struct Area { NSRect bounds;int action; __strong NSString* message; };
@class OceanView;
@interface Overlay : NSView {
    std::vector<Area> _areas;
    NSPoint _mouse;
}
@property (nonatomic,weak) OceanView* ocean;
-(int)locate:(NSPoint)pt;
-(void)moved:(NSPoint)pt;
@end
@interface OceanView : NSView<NSWindowDelegate> {
@public
    SceneState state;
    SurfAudio audio;
    std::unique_ptr<Engine> engine;
    __strong Overlay* overlay;
    __strong CAMetalLayer* metal;
    __strong CADisplayLink* link;
    __strong NSTrackingArea* tracking;
    std::set<int> pressed;
    int pixelWidth,pixelHeight,prevMode;
    double last,lastHUD,prevFPS;
    int rawFrames;
    bool shuttingDown,dragging;
    NSPoint dragFrom;
    Lens dragLens;
}
-(void)configure;
-(void)openScene;
-(void)update:(CADisplayLink*)sender;
-(void)performAction:(int)tag;
-(void)command:(id)sender;
-(void)awaken;
@end

static const char* params[]={"涌浪","风浪","潮位","白沫","飞沫","日光","曝光"};
static constexpr float lows[]={0.f,0.f,-1.25f,0,0,0,.48f};
static constexpr float highs[]={1.6f,1.7f,1.25f,1.55f,1.8f,1,1.60f};
static float* controlValue(Controls& c,int n){
    float* vars[]={&c.swell,&c.wind,&c.tide,&c.foam,&c.spray,&c.daylight,&c.exposure};
    return vars[std::clamp(n,0,6)];
}
@implementation Overlay
-(BOOL)isFlipped{return YES;}
-(NSView*)hitTest:(NSPoint)p{return nil;}
-(int)locate:(NSPoint)pt{
    if(self.alphaValue<.1)return 0;
    for(auto i=_areas.rbegin();i!=_areas.rend();i++)if(NSPointInRect(pt,i->bounds))return i->action;
    return 0;
}
-(void)moved:(NSPoint)pt{_mouse=pt;self.needsDisplay=YES;}
-(void)add:(NSRect)r key:(int)k name:(NSString*)msg{_areas.push_back({r,k,msg});}
-(void)button:(int)key x:(float)x y:(float)y glyph:(NSString*)symbol name:(NSString*)name on:(BOOL)on{
    NSRect r=NSMakeRect(x-17,y-17,34,34);
    if(on||NSPointInRect(_mouse,r))rect(r,17,on?marine(.17):ink(.10));
    icon(symbol,x,y,15,on?marine():ink(.95));
    [self add:r key:key name:name];
}
-(void)segments:(NSArray*)items active:(int)selected start:(int)first x:(float)x y:(float)y w:(float)w {
    int n=int(items.count);float step=w/n;
    rect(NSMakeRect(x,y,w,28),8,ink(.05));
    for(int i=0;i<n;i++){
        NSRect b=NSMakeRect(x+i*step+2,y+2,step-4,24);
        if(selected==i||NSPointInRect(_mouse,b))rect(b,6,selected==i?marine(.20):ink(.08));
        label(items[i],x+(i+.5)*step,y+14,11.5,selected==i?marine():ink(.84),NSFontWeightMedium,0,1);
        if(![items[i] isEqual:@""])[self add:b key:first+i name:nil];
    }
}
-(void)panel:(SceneState&)s{
    float x=self.bounds.size.width-332,y=64,w=310;
    float left=x+18,content=w-36,rx=left+content;
    float step=std::clamp(float((self.bounds.size.height-471)/7.),18.f,34.f);
    float h=324+step*7;
    NSRect pane=NSMakeRect(x,y,w,h);
    rect(pane,18,coal(.943),ink(.19));[self add:pane key:-2 name:nil];
    label(@"海况与渲染",left,y+25,15,ink(),NSFontWeightSemibold,.4);
    [self button:Reset x:rx-49 y:y+25 glyph:@"arrow.counterclockwise" name:@"恢复初始状态   R" on:NO];
    [self button:ControlsPanel x:rx-8 y:y+25 glyph:@"xmark" name:nil on:NO];
    [self segments:seaNames() active:s.sea start:Preset x:left y:y+46 w:content];
    float pos=y+96;
    for(int i=0;i<7;i++,pos+=step){
        float value=*controlValue(s.ctrl,i),norm=(value-lows[i])/(highs[i]-lows[i]);
        float xx=left+53,length=157;
        NSRect r=NSMakeRect(xx-6,pos-step/2,length+12,step);
        bool hot=NSPointInRect(_mouse,r)||s.active==Tune+i;
        label([NSString stringWithUTF8String:params[i]],left,pos,12,ink(.88));
        rect(NSMakeRect(xx,pos-1.5,length,3),1.5,ink(.21));
        rect(NSMakeRect(xx,pos-1.5,length*norm,3),1.5,marine(.87));
        float radius=hot?6:4.6;
        rect(NSMakeRect(xx+length*norm-radius,pos-radius,2*radius,2*radius),radius,hot?marine():ink());
        NSString* valueText=i==2?[NSString stringWithFormat:@"%+.2f m",value]:[NSString stringWithFormat:@"%.0f%%",value*100];
        label(valueText,rx,pos,11,ink(.73),NSFontWeightMedium,0,2,true);
        [self add:r key:Tune+i name:nil];
    }
    pos-=step*.4;line(left,pos,rx,pos,ink(.14));pos+=22;
    NSArray *labels=@[@"潮汐",@"光追",@"预测"];
    int ids[]={ToggleTide,ToggleTrace,ToggleANE};
    bool flags[]={s.ctrl.autoTide,s.ctrl.trace,s.ctrl.neural&&s.stats.predictive};
    for(int i=0;i<3;i++){
        float cx=left+i*93;
        label(labels[i],cx,pos+1,11.5,ink(.81));
        rect(NSMakeRect(cx+35,pos-7,27,15),8,flags[i]?marine(.90):ink(.20));
        rect(NSMakeRect(cx+(flags[i]?49:37),pos-5,11,11),5.5,flags[i]?coal():ink(.94));
        [self add:NSMakeRect(cx,pos-12,78,24) key:ids[i] name:i==2?@"Core ML  ·  提前 167 ms 预测破碎区":nil];
    }
    pos+=21;
    [self segments:@[@"慢放",@"1×",@"1.5×",@"2×"] active:s.rate start:Time x:left y:pos w:content];pos+=37;
    [self segments:@[@"流畅 · FX",@"原生",@"4× MSAA"] active:s.mode start:Mode x:left y:pos w:content];pos+=50;
    label(@"诊断视图",left,pos,12,ink(.86),NSFontWeightSemibold);
    NSRect toggle=NSMakeRect(rx-119,pos-11,60,22);
    bool split=s.ctrl.divider>0;
    if(split||NSPointInRect(_mouse,toggle))rect(toggle,7,split?marine(.18):ink(.08));
    label(@"分屏   X",NSMidX(toggle),pos,11,split?marine():ink(.73),NSFontWeightMedium,0,1);
    label(@"切换   V",rx-6,pos,11,ink(.66),NSFontWeightMedium,0,2);
    [self add:toggle key:Compare name:@"拖动分界线比较同一帧   X"];
    int next=(s.ctrl.debug+1)%VIEW_MODES;
    [self add:NSMakeRect(rx-55,pos-11,55,22) key:Debug+(split&&!next?1:next) name:@"切换诊断视图   V"];
    pos+=16;
    [self segments:[passes() subarrayWithRange:NSMakeRange(0,5)] active:s.ctrl.debug start:Debug x:left y:pos w:content];pos+=31;
    [self segments:[passes() subarrayWithRange:NSMakeRange(5,5)] active:s.ctrl.debug-5 start:Debug+5 x:left y:pos w:content];pos+=40;
    NSString* foot=s.ctrl.debug==7?@"青色  当前破碎   ·   橙色  预测":
      s.ctrl.debug==8?@"折射光通量   ·   48 m × 48 m":
      s.ctrl.debug==9?@"红  向右   ·   青  向左   ·   亮度  活跃度":
      [NSString stringWithFormat:@"渲染  %d × %d   /   目标 %d Hz",s.px,s.py,s.targetFPS];
    label(foot,left,pos,11,ink(.57),NSFontWeightRegular);
}
-(void)meters:(SceneState&)s{
    auto m=s.stats;float x=21,y=65,w=258;
    rect(NSMakeRect(x,y,w,315),16,coal(.90),ink(.17));
    [self add:NSMakeRect(x,y,w,315) key:-2 name:nil];
    float l=x+16,r=x+w-16;
    label(@"METAL 4",l,y+23,11,marine(),NSFontWeightBold,1.5);
    label([NSString stringWithFormat:@"%.2f ms",m.gpu],r,y+23,14,ink(),NSFontWeightMedium,0,2,true);
    NSArray* labels=@[@"近岸 / 粒子",@"三层 IFFT",@"焦散 / 遮挡",@"岩岸 / 水面",@"泛光 / 水雾",@"重建 / 显示"];
    for(int j=0;j<6;j++){
        float yy=y+52+j*24;
        label(labels[j],l,yy,11.5,ink(.80));
        rect(NSMakeRect(l+78,yy-2,85,4),2,ink(.13));
        rect(NSMakeRect(l+78,yy-2,std::clamp(m.passes[j]/std::max(1.,m.gpu)*85.,.8,85.),4),2,marine(.84));
        label([NSString stringWithFormat:@"%.2f",m.passes[j]],r,yy,11.5,ink(.94),NSFontWeightMedium,0,2,true);
    }
    line(l,y+192,r,y+192,ink(.18));
    auto row=[&](float py,NSString* text,NSString* v){
        label(text,l,y+py+24,11.5,ink(.72));
        label(v,r,y+py+24,11.5,ink(),NSFontWeightMedium,0,2,true);
    };
    row(188,@"活跃粒子",[NSString stringWithFormat:@"%u",m.alive]);
    row(211,@"Metal 分配",[NSString stringWithFormat:@"%.0f MiB",m.resident/1048576.]);
    row(234,@"Core ML",s.ctrl.neural&&m.predictive?[NSString stringWithFormat:@"%.2f ms",m.forecastMS]:@"关闭");
    row(257,@"ANE 优先算子",[NSString stringWithFormat:@"%d / %d",m.ane,m.operators]);
    label(@"HLL   384²      FOAM   768²      FFT   3 × 256²",l,y+301,9.5,ink(.55),NSFontWeightMedium);
}
-(void)gauge:(SceneState&)s {
    auto &current=s.stats;
    float w=258,h=142,x=21,y=s.statsOn?390:65;
    float W=self.bounds.size.width,H=self.bounds.size.height;
    float cx=W*current.station.x,cy=H*current.station.y;
    if(cx>26 && cx<W-26 && cy>70 && cy<H-83){
        NSBezierPath* ring=[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(cx-8,cy-8,16,16)];
        [coal(.87) setStroke];ring.lineWidth=4;[ring stroke];
        [marine() setStroke];ring.lineWidth=1.75;[ring stroke];
        rect(NSMakeRect(cx-11,cy-36,22,20),7,coal(.92),marine(.63));
        label(@"A",cx,cy-26,11,marine(),NSFontWeightSemibold,0,1);
    }
    auto bounds=NSMakeRect(x,y,w,h);
    rect(bounds,16,coal(.92),ink(.18));
    [self add:bounds key:-2 name:nil];
    float l=x+16,r=x+w-16;
    label(@"A   礁台水深",l,y+20,12,marine(),NSFontWeightSemibold,.5);
    label([NSString stringWithFormat:@"%.2f m",current.gauge.x],r,y+20,15,ink(),NSFontWeightSemibold,0,2,true);
    float peak=1.f;
    for(auto j:s.record)peak=std::max(peak,j.depth);
    peak=ceilf(2*peak)*.5f;
    label([NSString stringWithFormat:@"%.1f",peak],l,y+44,10,ink(.58),NSFontWeightRegular,0,0,true);
    label(@"0",l,y+94,10,ink(.58),NSFontWeightRegular,0,0,true);
    float a=l+25;
    for(int z=0;z<=2;z++)line(a,y+44+25*z,r,y+44+25*z,ink(.14));
    auto path=[NSBezierPath bezierPath];
    NSPoint q={};
    for(auto j:s.record){
        double frac=std::clamp(1.-(current.simTime-j.time)/20.,0.,1.);
        q=NSMakePoint(a+(r-a)*frac,y+94-j.depth*50.f/peak);
        if(path.empty)[path moveToPoint:q];else [path lineToPoint:q];
    }
    if(!path.empty){
        [marine() setStroke];path.lineWidth=1.5;path.lineJoinStyle=NSLineJoinStyleRound;[path stroke];
        rect(NSMakeRect(q.x-2.5,q.y-2.5,5,5),2.5,marine());
    }
    label(@"最近 20 秒",l,y+120,10.5,ink(.65));
    label([NSString stringWithFormat:@"礁面 %+.2f m",current.gauge.w],r,y+120,10.5,ink(.74),NSFontWeightMedium,0,2,true);
}
-(void)guide {
    float w=418,h=478,x=(self.bounds.size.width-w)*.5,y=(self.bounds.size.height-h)*.5;
    rect(self.bounds,0,coal(.32));
    [self add:self.bounds key:Back name:nil];
    rect(NSMakeRect(x,y,w,h),20,coal(.96),ink(.2));
    [self add:NSMakeRect(x,y,w,h) key:-2 name:nil];
    label(@"操作指南",x+24,y+30,17,ink(),NSFontWeightSemibold);
    [self button:Help x:x+w-26 y:y+30 glyph:@"xmark" name:nil on:NO];
    NSArray* items=@[@[@"单击  /  ⇧ 单击",@"近岸造浪  /  加大冲击"],@[@"拖动  /  滚动",@"环绕焦点  /  推拉镜头"],@[@"W A S D  ·  Q E",@"平移  /  升降焦点"],@[@"1 – 9   /   C",@"切换机位  /  自动巡航"],@[@"B",@"切换海况  /  保留当前机位"],@[@"空格   /   →",@"暂停播放  /  单步"],@[@"P   /   G   /   V",@"海况面板  /  GPU 数据  /  诊断"],@[@"X",@"分屏对比  /  拖动分界线"],@[@"I",@"礁台水深和最近 20 秒的曲线"],@[@"T   /   L   /   M",@"潮汐  /  光照  /  海浪声"],@[@"H   /   F",@"隐藏界面  /  全屏"],@[@"⌘ S   /   R",@"存图  /  复位"],@[@"?   /   Esc",@"帮助  /  返回"]];
    for(int i=0;i<int(items.count);i++){
        NSArray* pair=items[i];float yy=y+72+31*i;
        label(pair[0],x+24,yy,12.5,marine(),NSFontWeightSemibold);
        label(pair[1],x+152,yy,12.5,ink(.89));
    }
}
-(void)drawRect:(NSRect)dirtyRect{
    OceanView* host=self.ocean;if(!host)return;
    auto &s=host->state;_areas.clear();if(s.hide)return;
    float W=self.bounds.size.width,H=self.bounds.size.height;
    auto gradient=[[NSGradient alloc] initWithStartingColor:coal(.46) endingColor:coal(0)];
    [gradient drawInRect:NSMakeRect(0,0,W,112) angle:90];
    [gradient drawInRect:NSMakeRect(0,H-106,W,106) angle:270];
    if(s.ctrl.debug && s.ctrl.divider>0){
        float u=round(W*s.ctrl.divider),mid=round(.5f*H);
        line(u+1,0,u+1,H,coal(.42),1.5);
        line(u,0,u,H,ink(.94),1);
        rect(NSMakeRect(u-17,mid-17,34,34),17,coal(.86),ink(.82));
        icon(@"chevron.left.chevron.right",u,mid,12,marine());
        [self add:NSMakeRect(u-14,41,28,H-117) key:Divider name:nil];
        [self add:NSMakeRect(u-20,mid-20,40,40) key:Divider name:nil];
        if(!s.panel&&!s.statsOn && W>886){
            float cx=std::clamp(u,340.f,W-340.f);
            rect(NSMakeRect(cx-69,13,138,26),13,coal(.77),ink(.16));
            label(@"实景",cx-35,26,11.5,ink(.97),NSFontWeightSemibold,1,1);
            label(passes()[s.ctrl.debug],cx+35,26,11.5,marine(),NSFontWeightSemibold,1,1);
            line(cx,20,cx,32,ink(.36));
        }
    }
    float x=93,y=26;
    // Waveform mark
    for(int j=0;j<3;j++){
        auto p=[NSBezierPath bezierPath];float yy=y+j*4-4;
        [p moveToPoint:NSMakePoint(x,yy+2)];
        [p curveToPoint:NSMakePoint(x+26,yy-1) controlPoint1:NSMakePoint(x+10,yy+3) controlPoint2:NSMakePoint(x+14,yy-8)];
        p.lineWidth=1.75;p.lineCapStyle=NSLineCapStyleRound;[marine() setStroke];[p stroke];
    }
    label(@"OCEAN",x+38,y,15.5,ink(),NSFontWeightBold,3.3);
    line(x+130,y-7,x+130,y+7,ink(.45));
    label(@"BALI SHORE",x+146,y,11,ink(.87),NSFontWeightSemibold,1.45);
    float mx=W-29;
    [self button:Full x:mx y:y glyph:@"arrow.up.left.and.arrow.down.right" name:@"全屏   F" on:NO];
    [self button:Help x:mx-41 y:y glyph:@"questionmark.circle" name:@"操作指南   ?" on:s.help];
    [self button:Save x:mx-82 y:y glyph:@"camera" name:@"存储无界面画面   ⌘S" on:NO];
    [self button:Info x:mx-123 y:y glyph:@"waveform.path.ecg" name:@"性能监视   G" on:s.statsOn];
    [self button:Gauge x:mx-164 y:y glyph:@"water.waves" name:@"礁台水深   I" on:s.instrument];
    auto perf=s.paused?@"已暂停":[NSString stringWithFormat:@"%.0f FPS   ·   %.1f ms",s.fps,s.stats.gpu];
    label(perf,mx-192,y,11.5,ink(.94),NSFontWeightSemibold,.3,2,true);
    if(s.instrument)[self gauge:s];
    if(s.statsOn)[self meters:s];
    if(s.panel)[self panel:s];
    float barW=382,cx=W*.5,cy=H-47;
    rect(NSMakeRect(cx-barW/2,cy-24,barW,48),24,coal(.81),ink(.25));
    [self add:NSMakeRect(cx-barW/2,cy-24,barW,48) key:-2 name:nil];
    [self button:Play x:cx-164 y:cy glyph:s.paused?@"play.fill":@"pause.fill" name:@"播放 / 暂停   空格" on:NO];
    line(cx-137,cy-9,cx-137,cy+9,ink(.25));
    [self button:Prev x:cx-113 y:cy glyph:@"chevron.left" name:@"上一机位" on:NO];
    label([NSString stringWithFormat:@"0%d",s.camera+1],cx-82,cy,11.5,marine(),NSFontWeightBold,.55,0,true);
    label(s.flying?@"巡航":names()[s.camera],cx-35,cy,13,ink(),NSFontWeightSemibold,2,1);
    [self button:Next x:cx+5 y:cy glyph:@"chevron.right" name:@"下一机位" on:NO];
    line(cx+28,cy-9,cx+28,cy+9,ink(.25));
    [self button:Flying x:cx+53 y:cy glyph:@"point.topleft.down.to.point.bottomright.curvepath" name:@"自动巡航   C" on:s.flying];
    [self button:Sound x:cx+92 y:cy glyph:host->audio.enabled?@"speaker.wave.2":@"speaker.slash" name:@"合成海浪声   M" on:host->audio.enabled];
    [self button:ControlsPanel x:cx+139 y:cy glyph:@"slider.horizontal.3" name:@"海况与渲染   P" on:s.panel];
    [self button:Reset x:cx+171 y:cy glyph:@"arrow.counterclockwise" name:@"复位   R" on:NO];
    if(W>915){
        NSString* active=s.ctrl.debug?passes()[s.ctrl.debug]:subtitles()[s.camera];
        label(active,26,cy-6,10.5,ink(.97),NSFontWeightBold,1.8);
        label([NSString stringWithFormat:@"潮位  %+.2f m",s.stats.tide],26,cy+12,11,ink(.79),NSFontWeightMedium,.22,0,true);
        label(W>1080?@"单击  造浪      ⌘S  存图      H  隐藏":@"⌘S   存图      H   隐藏",W-24,cy+4,11,ink(.86),NSFontWeightMedium,.18,2);
    }
    double elapsed=CACurrentMediaTime()-s.lastHit;
    if(elapsed<1.25&&!s.help){
        bool valid=s.stats.lastPush.z>0;
        float k=std::clamp((1.25-elapsed)*3.,0.,1.);
        float size=std::clamp(float(elapsed)*2.15f,0.f,1.f);
        float r=9+size*22;
        if(valid && size<1){
            auto ring=[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(s.hitX-r,s.hitY-r,2*r,2*r)];
            [ink(1-size) setStroke];ring.lineWidth=1.35;[ring stroke];
        }
        if(!valid||s.paused){
            rect(NSMakeRect(cx-125,73,250,33),16,coal(.78*k));
            label(valid?@"已施加冲击，按 → 单步观察":@"请点击礁湾内的水面",cx,89,12,ink(.94*k),NSFontWeightMedium,0,1);
        }
    }
    if(s.help)[self guide];
    for(auto i=_areas.rbegin();i!=_areas.rend();i++)if(NSPointInRect(_mouse,i->bounds)){
        if(i->message){
            float w=18+[i->message sizeWithAttributes:@{NSFontAttributeName:[NSFont systemFontOfSize:12]}].width;
            float px=std::clamp(double(NSMidX(i->bounds)),w*.5+8,W-w*.5-8);
            float yy=NSMidY(i->bounds)+(NSMidY(i->bounds)>H/2?-43:42);
            rect(NSMakeRect(px-w/2,yy-13,w,26),7,coal(.96),ink(.15));
            label(i->message,px,yy,11.5,ink(.98),NSFontWeightMedium,0,1);
        }
        break;
    }
}
@end

@implementation OceanView
-(BOOL)isFlipped{return YES;}
-(BOOL)acceptsFirstResponder{return YES;}
-(BOOL)acceptsFirstMouse:(NSEvent*)event{return YES;}
-(BOOL)mouseDownCanMoveWindow{return NO;}
-(CALayer*)makeBackingLayer{return [CAMetalLayer layer];}
-(instancetype)initWithFrame:(NSRect)rect{
    if((self=[super initWithFrame:rect])){
        self.wantsLayer=YES;metal=(CAMetalLayer*)self.layer;
        metal.device=MTLCreateSystemDefaultDevice();
        metal.pixelFormat=MTLPixelFormatRGBA16Float;
        CGColorSpaceRef linear=CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
        metal.colorspace=linear;CGColorSpaceRelease(linear);
        metal.wantsExtendedDynamicRangeContent=YES;metal.framebufferOnly=YES;
        metal.displaySyncEnabled=YES;metal.maximumDrawableCount=3;
        metal.allowsNextDrawableTimeout=YES;
        self.autoresizingMask=NSViewWidthSizable|NSViewHeightSizable;
        prevMode=-1;
    }
    return self;
}
-(void)openScene{
    engine=std::make_unique<Engine>(metal.device,NSBundle.mainBundle.resourcePath,metal.pixelFormat);
    state.touched=CACurrentMediaTime();state.shotChange=state.touched;
    state.ctrl.neural=engine->stats().ane>0;
    engine->reset(state.ctrl,-10.3);engine->warm(state.ctrl,15);
    link=[self displayLinkWithTarget:self selector:@selector(update:)];
    [link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
    self.window.acceptsMouseMovedEvents=YES;
    [self.window makeFirstResponder:self];
    last=prevFPS=CACurrentMediaTime();
}
-(void)windowWillClose:(NSNotification*)note{
    shuttingDown=true;[link invalidate];link=nil;audio.update({},0,false);
    engine.reset();
}
-(void)windowDidResignKey:(NSNotification*)note{pressed.clear();}
-(void)windowDidMiniaturize:(NSNotification*)n{link.paused=YES;audio.update({},0,false);}
-(void)windowDidDeminiaturize:(NSNotification*)n{link.paused=NO;last=CACurrentMediaTime();[self awaken];}
-(void)windowDidChangeOcclusionState:(NSNotification*)n{
    bool visible=self.window.occlusionState&NSWindowOcclusionStateVisible;
    if(!visible){link.paused=YES;audio.update({},0,false);}
    else{link.paused=NO;last=CACurrentMediaTime();state.dirty=true;}
}
-(void)windowDidChangeScreen:(NSNotification*)n{prevMode=-1;}
-(void)updateTrackingAreas{
    if(tracking)[self removeTrackingArea:tracking];
    tracking=[[NSTrackingArea alloc] initWithRect:NSZeroRect
             options:NSTrackingInVisibleRect|NSTrackingActiveInKeyWindow|NSTrackingMouseMoved|NSTrackingMouseEnteredAndExited
             owner:self userInfo:nil];[self addTrackingArea:tracking];
    [super updateTrackingAreas];
}
-(void)configure{
    CGSize z=[self convertSizeToBacking:self.bounds.size];
    int x=std::max(32,(int)llround(z.width)),y=std::max(32,(int)llround(z.height));
    if(x!=pixelWidth || y!=pixelHeight || prevMode!=state.mode){
        pixelWidth=x;pixelHeight=y;prevMode=state.mode;
        metal.contentsScale=self.window.backingScaleFactor;
        metal.drawableSize=CGSizeMake(x,y);
        auto quality=state.quality(x,y);
        state.px=int(x*quality.scale+.5f);state.py=int(y*quality.scale+.5f);
        engine->resize(x,y,quality);
        NSInteger maxHz=std::max((NSInteger)60,self.window.screen.maximumFramesPerSecond);
        float hz=std::min(float(state.targetHz()),float(maxHz));
        state.targetFPS=int(hz);
        link.preferredFrameRateRange=CAFrameRateRangeMake(30,hz,hz);
        state.dirty=true;
    }
}
-(void)update:(CADisplayLink*)sender{
    if(!engine||shuttingDown||!self.window.isVisible)return;
    try{
        [self configure];
        double now=CACurrentMediaTime();
        float dt=std::clamp(float(now-last),0.f,.060f);
        last=now;
        Lens &lens=state.ctrl.lens;
        if(!pressed.empty()){
            state.flying=false;
            auto key=[&](char c){return pressed.count(c)?1.f:0.f;};
            float3 d=lens.dir();d.y=0;d=simd::normalize(d);
            float3 r=simd::cross(d,float3{0,1,0});
            float speed=std::max(2.f,.31f*lens.distance)*dt;
            lens.at+=(r*(key('d')-key('a'))+d*(key('w')-key('s'))+float3{0,1,0}*(key('e')-key('q')))*speed;
            lens.at=simd::clamp(lens.at,float3{-180,-2,-180},float3{32,40,120});state.dirty=true;
        }
        if(state.flying&&!state.paused){state.tour+=dt;lens=moveCamera(state.tour);}
        state.ctrl.headroom=std::clamp(float(self.window.screen.maximumExtendedDynamicRangeColorComponentValue),1.f,2.7f);
        if(!state.paused||state.dirty||state.queuedSteps>0){
            auto drawable=[metal nextDrawable];if(!drawable)return;
            double delta=state.paused?0:state.speed()*dt;
            if(state.paused&&state.queuedSteps>0){delta=1./60.;state.queuedSteps--;}
            engine->draw(drawable.texture,drawable,state.ctrl,delta);
            state.ctrl.push={};state.dirty=false;rawFrames++;
        }
        unsigned prevPushes=state.stats.pushCount;
        state.stats=engine->stats();state.sample();
        if(state.stats.pushCount!=prevPushes){
            state.lastHit=now;state.touched=now;overlay.needsDisplay=YES;
        }
        if(state.stats.error)throw std::runtime_error("The GPU did not complete the frame.");
        state.stats.tide=state.ctrl.tide+(state.ctrl.autoTide?.87f*sinf(.075f*state.stats.simTime):0);
        audio.update(state.stats.surf,state.ctrl.wind,!state.paused);
        if(now-prevFPS>.55){
            state.fps=rawFrames/(now-prevFPS);rawFrames=0;prevFPS=now;
        }
        bool visible=!state.hide&&(state.panel||state.help||state.statsOn||state.instrument||state.paused||now-state.touched<5.5);
        if((overlay.alphaValue>.05)!=visible){
            overlay.alphaValue=visible?1:0;overlay.needsDisplay=YES;
        }
        if(visible && now-lastHUD>(now-state.lastHit<1.4?.03:state.instrument?.066:.18)){lastHUD=now;overlay.needsDisplay=YES;}
    }catch(const std::exception& error){
        link.paused=YES;NSLog(@"Ocean: %s",error.what());auto alert=[NSAlert new];
        alert.messageText=@"渲染已停止";alert.informativeText=[NSString stringWithUTF8String:error.what()];
        [alert runModal];
    }
}
-(void)awaken{
    state.touched=CACurrentMediaTime();overlay.alphaValue=state.hide?0:1;overlay.needsDisplay=YES;
}
-(void)openCamera:(int)i{
    int idx=(i+shots)%shots;state.camera=idx;state.flying=false;
    state.ctrl.lens=shot(idx);
    if(idx==5)state.ctrl.daylight=.045f;
    else if(state.ctrl.daylight<.1f)state.ctrl.daylight=.94f;
    state.shotChange=CACurrentMediaTime();
    state.ctrl.debug=0;state.ctrl.divider=0;
}
-(void)saveStill{
    if(!engine)return;
    auto panel=[NSSavePanel savePanel];
    panel.nameFieldStringValue=@"Ocean.png";panel.allowedContentTypes=@[UTTypePNG];
    panel.canCreateDirectories=YES;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result){
        if(result!=NSModalResponseOK||!engine)return;
        try{
            Controls c=state.ctrl;c.headroom=1;c.push={};
            auto tex=engine->captureTarget();
            engine->draw(tex,nil,c,0,true);saveImage(tex,panel.URL.path);
        }catch(const std::exception& e){
            auto alert=[NSAlert new];alert.messageText=@"无法存图";alert.informativeText=[NSString stringWithUTF8String:e.what()];[alert runModal];
        }
    }];
}
-(void)command:(id)sender{[self performAction:int([sender tag])];}
-(void)performAction:(int)tag{
    if(tag>=Preset&&tag<Preset+4 && engine){
        state.queuedSteps=0;state.record.clear();state.sea=tag-Preset;
        seaPreset(state.ctrl,state.sea);
        state.ctrl.push={};
        engine->reset(state.ctrl,-10.3f);engine->warm(state.ctrl,15);
        state.lastHit=-12.;last=CACurrentMediaTime();
    }
    if(tag>=Pick&&tag<Pick+shots)[self openCamera:tag-Pick];
    if(tag>=Debug&&tag<Debug+VIEW_MODES){
        state.ctrl.debug=tag-Debug;
        if(state.ctrl.debug)state.lastDiagnostic=state.ctrl.debug;
        else state.ctrl.divider=0;
    }
    if(tag>=Mode&&tag<Mode+3)state.mode=tag-Mode;
    if(tag>=Time&&tag<Time+4)state.rate=tag-Time;
    switch(tag){
        case Play:state.paused=!state.paused;state.queuedSteps=0;break;
        case Prev:[self openCamera:state.camera-1];break;
        case Next:[self openCamera:state.camera+1];break;
        case Flying:
            state.flying=!state.flying;state.tour=0;
            if(state.flying){state.paused=false;state.ctrl.debug=0;state.ctrl.divider=0;}
            break;
        case Compare:
            if(state.ctrl.divider>0){state.ctrl.debug=0;state.ctrl.divider=0;}
            else{state.ctrl.debug=state.lastDiagnostic;state.ctrl.divider=state.splitAt;}
            break;
        case Sound:if(!audio.toggle())NSBeep();break;
        case Reset:{
            state.instrument=false;state.record.clear();
            state.flying=false;state.tour=0;state.ctrl=Controls{};state.rate=1;state.camera=0;state.sea=0;state.lastDiagnostic=3;state.splitAt=.50f;state.queuedSteps=0;state.lastHit=-12.;
            state.ctrl.neural=engine->stats().ane>0;
            engine->reset(state.ctrl,-10.3f);engine->warm(state.ctrl,15);last=CACurrentMediaTime();
            break;
        }
        case ControlsPanel:state.panel=!state.panel;state.help=false;state.hide=false;break;
        case Gauge:state.instrument=!state.instrument;state.hide=false;break;
        case Info:state.statsOn=!state.statsOn;state.hide=false;break;
        case Help:state.hide=false;state.help=!state.help;break;
        case Full:[self.window toggleFullScreen:nil];break;
        case Save:[self saveStill];break;
        case Back:
            if(state.help)state.help=false;
            else if(state.panel)state.panel=false;
            else if(state.hide)state.hide=false;
            else if(state.instrument)state.instrument=false;
            else if(state.ctrl.debug){state.ctrl.debug=0;state.ctrl.divider=0;}
            else if(self.window.styleMask&NSWindowStyleMaskFullScreen)[self.window toggleFullScreen:nil];
            break;
        case ToggleTrace:state.ctrl.trace=!state.ctrl.trace;break;
        case ToggleTide:state.ctrl.autoTide=!state.ctrl.autoTide;state.sea=-1;break;
        case ToggleANE:state.ctrl.neural=state.stats.predictive&&!state.ctrl.neural;break;
    }
    state.dirty=true;[self awaken];
}
-(void)tune:(NSPoint)p{
    int n=state.active-Tune;
    float u=std::clamp(float((p.x-(self.bounds.size.width-332+18+53))/157.),0.f,1.f);
    *controlValue(state.ctrl,n)=lows[n]+(highs[n]-lows[n])*u;
    if(n<5)state.sea=-1;
    if(n==2)state.ctrl.autoTide=false;
    state.dirty=true;[self awaken];
}
-(void)mouseMoved:(NSEvent*)event{
    [self awaken];[overlay moved:[self convertPoint:event.locationInWindow fromView:nil]];
}
-(void)mouseDown:(NSEvent*)event{
    dragFrom=[self convertPoint:event.locationInWindow fromView:nil];
    int action=[overlay locate:dragFrom];state.active=action;dragLens=state.ctrl.lens;
    dragging=action==0;state.didMove=false;[self awaken];
    if(action>=Tune&&action<Tune+7)[self tune:dragFrom];
    else if(action>0)[self performAction:action];
    else if(action==0 && dragFrom.y<41){dragging=false;[self.window performWindowDragWithEvent:event];}
}
-(void)mouseDragged:(NSEvent*)event{
    NSPoint p=[self convertPoint:event.locationInWindow fromView:nil];
    if(state.active==Divider){
        state.ctrl.divider=state.splitAt=std::clamp(float(p.x/self.bounds.size.width),.045f,.955f);
        state.dirty=true;[self awaken];return;
    }
    if(state.active>=Tune && state.active<Tune+7){[self tune:p];return;}
    if(!dragging)return;
    if(!state.didMove && hypot(p.x-dragFrom.x,p.y-dragFrom.y)<3.0)return;
    state.didMove=true;
    state.flying=false;
    state.ctrl.lens.yaw=dragLens.yaw-(p.x-dragFrom.x)*.17;
    state.ctrl.lens.pitch=std::clamp(float(dragLens.pitch+(p.y-dragFrom.y)*.13),2.f,87.f);
    state.dirty=true;[self awaken];
}
-(void)mouseUp:(NSEvent*)event{
    if(dragging&&!state.didMove && state.active==0){
        bool big=(event.modifierFlags&NSEventModifierFlagShift)!=0;
        state.hitX=dragFrom.x;state.hitY=dragFrom.y;
        state.ctrl.push={float(dragFrom.x/self.bounds.size.width),float(dragFrom.y/self.bounds.size.height),
                         big?5.6f:3.8f,big?1.94f:1.02f};
        state.dirty=true;
    }
    dragging=false;state.active=-1;[self awaken];
}
-(void)scrollWheel:(NSEvent*)event{
    if(state.help)return;
    float delta=event.scrollingDeltaY*(event.hasPreciseScrollingDeltas?.004:.07);
    state.flying=false;auto& d=state.ctrl.lens.distance;
    d=std::clamp(d*expf(-delta),5.5f,184.f);
    state.dirty=true;[self awaken];
}
-(void)magnifyWithEvent:(NSEvent*)event{
    state.flying=false;auto& d=state.ctrl.lens.distance;
    d=std::clamp(d*expf(-event.magnification),5.5f,184.f);state.dirty=true;[self awaken];
}
-(void)keyUp:(NSEvent*)event{
    NSString* key=event.charactersIgnoringModifiers.lowercaseString;
    if(key.length)pressed.erase([key characterAtIndex:0]);
}
-(void)keyDown:(NSEvent*)event{
    NSString* k=event.charactersIgnoringModifiers.lowercaseString;
    if(!k.length)return;
    unichar code=[k characterAtIndex:0];
    if(code<128 && strchr("wasdqe",code)){pressed.insert(code);return;}
    if(code==NSRightArrowFunctionKey && state.paused && engine){
        state.queuedSteps++;state.dirty=true;[self awaken];return;
    }
    if(event.isARepeat)return;
    int a=0;
    if(code>='1'&&code<='9')a=Pick+code-'1';
    switch(code){
        case ' ':a=Play;break;
        case NSLeftArrowFunctionKey:a=Prev;break;
        case NSRightArrowFunctionKey:a=Next;break;
        case 'm':a=Sound;break; case 'p':a=ControlsPanel;break; case 't':a=ToggleTide;break;
        case 'g':a=Info;break;case 'c':a=Flying;break;case 'r':a=Reset;break;case 'f':a=Full;break;
        case 27:a=Back;break;
        case '?':case '/':a=Help;break;
        case 'h':state.hide=!state.hide;break;
        case 'b':a=Preset+(state.sea+1)%4;break;
        case 'i':a=Gauge;break;
        case 'x':a=Compare;break;
        case 'v':a=Debug+(state.ctrl.debug+1)%VIEW_MODES;if(state.ctrl.divider>0&&a==Debug)a++;break;
        case 'l':state.ctrl.daylight=state.ctrl.daylight>.65?.04:(state.ctrl.daylight<.15?.48:.94);break;
        default:break;
    }
    [self performAction:a];
}
@end

#include "../Tools/Smoke.h"

@interface OceanApp : NSObject<NSApplicationDelegate>
@property (strong) NSWindow* window;
@property (strong) OceanView* view;
@end
@implementation OceanApp
-(void)setupMenus{
    NSMenu* bar=[[NSMenu alloc] initWithTitle:@"Ocean"];
    auto submenu=[&](NSString *title){
        NSMenuItem* item=[bar addItemWithTitle:title action:nil keyEquivalent:@""];
        item.submenu=[[NSMenu alloc] initWithTitle:title];return item.submenu;
    };
    auto action=[&](NSMenu* menu,NSString* title,int tag,NSString* key){
        NSMenuItem* item=[menu addItemWithTitle:title action:@selector(command:) keyEquivalent:key];
        item.target=self.view;item.tag=tag;return item;
    };
    auto app=submenu(@"Ocean");
    [app addItemWithTitle:@"关于 Ocean" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [app addItem:[NSMenuItem separatorItem]];
    [app addItemWithTitle:@"隐藏 Ocean" action:@selector(hide:) keyEquivalent:@"h"];
    [app addItemWithTitle:@"退出 Ocean" action:@selector(terminate:) keyEquivalent:@"q"];
    auto file=submenu(@"场景");
    action(file,@"存储画面…",Save,@"s");
    action(file,@"海况与渲染",ControlsPanel,@",");
    action(file,@"恢复初始状态",Reset,@"r");
    [file addItem:[NSMenuItem separatorItem]];
    for(int i=0;i<shots;i++)action(file,[NSString stringWithFormat:@"%d   %@",i+1,names()[i]],Pick+i,@"");
    auto sea=submenu(@"海况");
    for(int i=0;i<4;i++)action(sea,seaNames()[i],Preset+i,@"");
    [sea addItem:[NSMenuItem separatorItem]];
    action(sea,@"开关潮汐",ToggleTide,@"");action(sea,@"礁台水深",Gauge,@"");action(sea,@"海况与渲染",ControlsPanel,@"");
    auto view=submenu(@"显示");
    action(view,@"自动巡航",Flying,@"");action(view,@"性能监视",Info,@"");
    action(view,@"分屏对比",Compare,@"");
    action(view,@"全屏",Full,@"f").keyEquivalentModifierMask=NSEventModifierFlagCommand|NSEventModifierFlagControl;
    [view addItem:[NSMenuItem separatorItem]];
    for(int i=0;i<int(passes().count);i++)action(view,passes()[i],Debug+i,@"");
    auto window=submenu(@"窗口");
    [window addItemWithTitle:@"最小化" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [window addItemWithTitle:@"关闭" action:@selector(performClose:) keyEquivalent:@"w"];
    action(submenu(@"帮助"),@"操作指南",Help,@"?");
    NSApp.mainMenu=bar;NSApp.windowsMenu=window;
}
-(BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)app{return YES;}
-(void)applicationDidFinishLaunching:(NSNotification*)note{
    @autoreleasepool{
        try{
            auto screen=NSScreen.mainScreen.visibleFrame;
            CGFloat w=std::min(1410.,screen.size.width*.90),h=std::min(w/1.6,screen.size.height*.89);
            auto frame=NSMakeRect(0,0,round(w),round(h));
            self.window=[[NSWindow alloc] initWithContentRect:frame
               styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable|NSWindowStyleMaskResizable|NSWindowStyleMaskFullSizeContentView
               backing:NSBackingStoreBuffered defer:NO];
            auto win=self.window;
            win.releasedWhenClosed=NO;win.title=@"Ocean — Bali Shore";
            win.titleVisibility=NSWindowTitleHidden;win.titlebarAppearsTransparent=YES;
            win.backgroundColor=coal();win.minSize=NSMakeSize(820,600);
            win.appearance=[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
            win.collectionBehavior=NSWindowCollectionBehaviorFullScreenPrimary;
            win.contentView.wantsLayer=YES;
            self.view=[[OceanView alloc] initWithFrame:win.contentView.bounds];
            auto v=self.view;
            [win.contentView addSubview:v];win.delegate=v;
            v->overlay=[[Overlay alloc] initWithFrame:win.contentView.bounds];
            v->overlay.ocean=v;v->overlay.wantsLayer=YES;
            v->overlay.autoresizingMask=NSViewWidthSizable|NSViewHeightSizable;
            [win.contentView addSubview:v->overlay];
            [self setupMenus];[win center];
            if(auto path=verificationPath()){
                [win orderBack:nil];[v openScene];
                verifyApp(v,path);[win close];[NSApp terminate:nil];return;
            }
            [win makeKeyAndOrderFront:nil];
            [NSApp activate];[v openScene];
        }catch(const std::exception& e){
            NSLog(@"Ocean %@",[NSString stringWithUTF8String:e.what()]);
            if(verificationPath())exit(2);
            auto a=[NSAlert new];a.messageText=@"Ocean 无法初始化";
            a.informativeText=[NSString stringWithUTF8String:e.what()];[a runModal];[NSApp terminate:nil];
        }
    }
}
@end
int main(int argc,const char *argv[]){
    @autoreleasepool{
        NSApplication *app=NSApplication.sharedApplication;[app setActivationPolicy:verificationPath()?NSApplicationActivationPolicyAccessory:NSApplicationActivationPolicyRegular];
        __attribute__((objc_precise_lifetime)) OceanApp *delegate=[OceanApp new];
        app.delegate=delegate;[app run];
    }
    return 0;
}
