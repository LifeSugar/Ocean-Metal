#pragma once
#import <AppKit/AppKit.h>
#import <CoreText/CoreText.h>
#import <ImageIO/ImageIO.h>

// Titles are applied to the offline reel only. The splits in the first
// seven shots come directly from the same render path as the X key.
namespace breakdown {
struct Page {
    int view;
    const char *section,*title,*caption,*legend;
};
static const Page pages[]={
    {5,"PROJECTED GRID","把三角形留给近处","Mesh Shader 按视野铺开网格，随镜头重新分配海面的采样点。","海面三角网格"},
    {1,"SHALLOW WATER","浪在浅滩前转弯","每秒推演 120 步。海床抬高，波速降低，浪头逐渐变陡。",""},
    {6,"BREAKING WAVES","从浪峰到飞沫","追踪水流汇聚和浪峰变形，让飞沫从破碎处抛出。","破碎强度与浪尖"},
    {3,"FOAM TRANSPORT","退去的浪留下纹路","让白沫沿水流漂移、拉伸和消散。越白的地方，泡沫覆盖越密。","白沫覆盖率"},
    {9,"BACKWASH","看水沿着礁壁流回来","网格上的水膜顺着岩面下泄，海面的回流把泡沫带回外海。",""},
    {7,"IMPACT FORECAST","提前看见下一次撞击","Core ML 从当前流场预测约 167 毫秒后的撞击，提前触发少量飞沫。",""},
    {8,"CAUSTICS","阳光在海床上聚焦","追踪折射到海床的光线。波面改变了光的分布，亮纹随之游动。","海床光照"},
    {0,"TIDAL RANGE","同一块礁石，两种潮位","保持来浪和机位一致。圆环处的礁台高出基准面 0.59 米，读数来自浅水网格。",""}
};
struct Card {
    int page=-1;
    float split=.5f,progress=0,low=0,high=0;
    bool matched()const{return page>=0 && pages[page].view==0;}
    void composite(ocean::Tex base,ocean::Tex alt,int w,int h,void* dst,size_t stride,NSString* proof)const{
        if(matched()){
            for(int i=0;i<2;i++){
                auto src=i?alt:base;
                [src getBytes:(uint8_t*)dst+i*w*2 bytesPerRow:stride fromRegion:MTLRegionMake2D(w/4,0,w/2,h) mipmapLevel:0];
            }
        }else{
            [base getBytes:dst bytesPerRow:stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
        }
        if(page<0)return;
        auto space=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        auto c=CGBitmapContextCreate(dst,w,h,8,stride,space,CGBitmapInfo(kCGImageAlphaPremultipliedFirst)|CGBitmapInfo(kCGBitmapByteOrder32Little));
        if(!c)throw std::runtime_error("Title compositor");
        CGContextScaleCTM(c,w/1920.,h/1080.);
        const auto& p=pages[page];
        auto wash=[&](CGFloat y,CGFloat end,CGFloat alpha){
            CGFloat rgba[]={.016,.055,.076,alpha, .012,.041,.063,alpha*.66, .019,.043,.072,0.};
            CGFloat stops[]={0,.48,1};
            auto grad=CGGradientCreateWithColorComponents(space,rgba,stops,3);
            CGContextDrawLinearGradient(c,grad,CGPointMake(0,y),CGPointMake(0,end),0);
            CGGradientRelease(grad);
        };
        auto color=[](CGFloat r,CGFloat g,CGFloat b,CGFloat a=1){return [NSColor colorWithSRGBRed:r green:g blue:b alpha:a];};
        auto teal=color(.46,1,.91),paper=color(.976,.991,1),white=color(.88,.94,.98);
        auto type=[&](NSString* text,float size,float weight,NSColor* ink,float x,float y,float tracking=0,float align=0){
            NSDictionary *attrs=@{NSFontAttributeName:[NSFont systemFontOfSize:size weight:weight],
                (__bridge NSString*)kCTForegroundColorAttributeName:(__bridge id)ink.CGColor,
                NSKernAttributeName:@(tracking)};
            auto string=[[NSAttributedString alloc] initWithString:text attributes:attrs];
            auto line=CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)string);
            CGContextSetTextPosition(c,x-align*CTLineGetTypographicBounds(line,nullptr,nullptr,nullptr),y);
            CTLineDraw(line,c);CFRelease(line);
        };
        auto bar=[&](NSColor* ink,float x,float y,float width,float height){
            CGContextSetFillColorWithColor(c,ink.CGColor);
            CGContextFillRect(c,CGRectMake(x,y,width,height));
        };
        float div=roundf(1920.f*split);
        bar(color(.01,.024,.076,.24),div-2,0,4,1080);
        bar(color(1,1,1,.79),div-.75f,0,1.5f,1080);
        wash(0,307,.88);wash(1080,921,.58);
        if(matched()){
            for(float x:{480.f,1440.f}){
                auto pane=CGPathCreateWithRoundedRect(CGRectMake(x-202,965,404,75),21,21,nullptr);
                CGContextSetFillColorWithColor(c,color(.016,.052,.074,.78).CGColor);
                CGContextAddPath(c,pane);CGContextFillPath(c);CGPathRelease(pane);
                type(x<900?@"低潮  −1.06 m":@"高潮  +1.06 m",24,NSFontWeightSemibold,paper,x-101,993,.7f,.5f);
                bar(color(1,1,1,.34),x-3,988,1.5f,28);
                type(@"水深",23,NSFontWeightMedium,teal,x+19,993,.8f);
                type([NSString stringWithFormat:@"%.2f m",x<900?low:high],25,NSFontWeightSemibold,teal,x+176,993,.4f,1);
                CGContextSetStrokeColorWithColor(c,color(0,.09,.14,.63).CGColor);
                CGContextSetLineWidth(c,6);CGContextStrokeEllipseInRect(c,CGRectMake(x-15,525,30,30));
                CGContextSetStrokeColorWithColor(c,paper.CGColor);
                CGContextSetLineWidth(c,2.5);CGContextStrokeEllipseInRect(c,CGRectMake(x-15,525,30,30));
            }
        }else{
            type(@"BALI  SHORE   /   METAL",20,NSFontWeightSemibold,paper,76,1009,3.f);
            CGContextSaveGState(c);
            CGContextSetAlpha(c,std::clamp((progress-.062f)*13.f,0.f,1.f));
            if(p.view==1||p.view==7||p.view==9){
                bar(p.view==1?color(.16,.47,1):teal,1603,1011,14,14);
                bar(color(1,.58,.23),1742,1011,14,14);
                NSString *l=p.view==1?@"低水位":(p.view==7?@"当前":@"向左");
                NSString *r=p.view==1?@"高水位":(p.view==7?@"预测":@"向右");
                type(l,24,NSFontWeightMedium,paper,1630,1009,1);
                type(r,24,NSFontWeightMedium,paper,1770,1009,1);
            }else type(@(p.legend),24,NSFontWeightMedium,paper,1845,1009,1,1);
            CGContextRestoreGState(c);
        }
        type([NSString stringWithFormat:@"%02d    /    %s",page+1,p.section],21,NSFontWeightBold,teal,76,183,2.9);
        type(@(p.title),48,NSFontWeightSemibold,paper,74,112,.7f);
        type(@(p.caption),27,NSFontWeightMedium,white,76,56,.35f);
        for(int i=0;i<int(std::size(pages));i++){
            float x=1512.f+42*i;
            bar(color(1,1,1,.34),x,63,32,4);
            bar(teal,x,63,32*(i<page?1.f:i==page?progress:0.f),4);
        }
        if(proof){
            auto image=CGBitmapContextCreateImage(c);
            auto url=[NSURL fileURLWithPath:proof];
            auto file=CGImageDestinationCreateWithURL((__bridge CFURLRef)url,CFSTR("public.png"),1,nullptr);
            if(!file||!image)throw std::runtime_error("Proof output");
            CGImageDestinationAddImage(file,image,nullptr);
            bool ok=CGImageDestinationFinalize(file);CFRelease(file);CGImageRelease(image);
            if(!ok)throw std::runtime_error("Proof save");
        }
        CGContextRelease(c);CGColorSpaceRelease(space);
    }
};
}
