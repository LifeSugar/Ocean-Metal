// Generates all macOS icon resolutions from the same Bézier silhouettes.
// swift Tools/Artwork.swift .build/Ocean.iconset
import CoreGraphics
import ImageIO
import Foundation

private let space = CGColorSpace(name: CGColorSpace.sRGB)!
func rgb(_ h: Int, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: space, components: [CGFloat(h>>16)/255, CGFloat((h>>8)&255)/255, CGFloat(h&255)/255, a])!
}
func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x:x,y:y) }
func shape(_ start: CGPoint, _ curves: [[CGFloat]]) -> CGPath {
    let p = CGMutablePath()
    p.move(to:start)
    for a in curves {
        if a.count==2 {p.addLine(to:pt(a[0],a[1]))}
        else {p.addCurve(to:pt(a[4],a[5]),control1:pt(a[0],a[1]),control2:pt(a[2],a[3]))}
    }
    p.closeSubpath()
    return p
}
func icon(_ size: Int, _ url: URL) {
    let c = CGContext(data:nil,width:size,height:size,bitsPerComponent:8,bytesPerRow:0,space:space,
                      bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)!
    c.translateBy(x:0,y:CGFloat(size))
    c.scaleBy(x:CGFloat(size)/1024,y:-CGFloat(size)/1024)
    let box = shape(pt(514,92),[
        [761,92,825,92,884,155],[942,217,933,295,933,512],
        [933,746,939,808,881,872],[821,938,743,932,512,932],
        [281,932,203,938,143,872],[85,808,91,746,91,512],
        [91,295,82,217,140,155],[199,92,263,92,514,92]])
    func fill(_ path: CGPath, _ color: CGColor){
        c.addPath(path);c.setFillColor(color);c.fillPath()
    }
    func ramp(_ path: CGPath, _ colors:[CGColor], _ a: CGPoint, _ b: CGPoint) {
        c.saveGState()
        c.addPath(path);c.clip()
        c.drawLinearGradient(CGGradient(colorsSpace:space,colors:colors as CFArray,locations:nil)!,
                             start:a,end:b,options:[.drawsAfterEndLocation,.drawsBeforeStartLocation])
        c.restoreGState()
    }
    func disk(_ x: CGFloat,_ y: CGFloat,_ r: CGFloat) -> CGPath {
        CGPath(ellipseIn:CGRect(x:x-r,y:y-r,width:r*2,height:r*2),transform:nil)
    }
    c.saveGState()
    let s=CGFloat(size)/1024
    c.setShadow(offset:CGSize(width:0,height:-9*s),blur:21*s,color:rgb(0x03162d,0.29))
    fill(box,rgb(0x1B4866))
    c.restoreGState()
    c.saveGState();c.addPath(box);c.clip()
    ramp(box,[rgb(0x102A4B),rgb(0x09637B),rgb(0x03B7BE)],pt(380,99),pt(700,827))
    c.drawRadialGradient(CGGradient(colorsSpace:space,colors:[rgb(0xF7966A,0.45),rgb(0xF4B473,0)] as CFArray,
                         locations:nil)!, startCenter:pt(735,355),startRadius:35,endCenter:pt(735,355),
                         endRadius:300,options:[])
    ramp(disk(733,325,84),[rgb(0xfff4c8),rgb(0xffb776)],pt(726,253),pt(749,408))
    let back=shape(pt(56,618),[[301,633,548,476,782,524],[882,545,940,491,987,468],[980,973],[44,975]])
    ramp(back,[rgb(0x28c7c3),rgb(0x0A526C)],pt(722,512),pt(744,721))
    let surf=shape(pt(55,612),[
        [251,552,279,302,481,292],[568,288,629,326,657,391],
        [589,344,515,357,481,429],[424,549,552,691,756,640],
        [836,620,897,568,993,510],[992,940],[42,967]])
    ramp(surf,[rgb(0xe4fffa),rgb(0x47e5d5),rgb(0x047e98),rgb(0x064D72)],pt(375,301),pt(508,853))
    let tube=shape(pt(68,790),[
        [349,729,290,372,531,347],[508,379,436,426,494,535],
        [586,702,784,660,977,523],[973,966],[56,968]])
    ramp(tube,[rgb(0x008aa6),rgb(0x095577),rgb(0x082341)],pt(435,336),pt(462,830))
    let lip=shape(pt(55,609),[
        [246,550,295,289,482,289],[576,289,636,330,657,391],
        [592,338,503,368,491,439],[474,525,550,565,605,535],
        [538,616,388,533,429,410],[452,342,531,324,580,343],
        [439,286,343,460,250,560],[184,630,108,650,55,662]])
    ramp(lip,[rgb(0xffffff),rgb(0xb2fff2)],pt(391,284),pt(548,564))
    let spray=shape(pt(314,325),[[342,264,407,245,475,265],[392,268,374,303,314,325]])
    fill(spray,rgb(0x98fff2))
    for (x,y,r) in [(264,333,11),(355,241,12),(415,218,6),(302,290,7),(605,438,14),(634,471,7)] {
        if size>=64 {fill(disk(CGFloat(x),CGFloat(y),CGFloat(r)),rgb(0xe7fffd))}
    }
    let line = shape(pt(87,775),[[243,741,298,586,381,463],[339,567,257,791,87,808]])
    fill(line,rgb(0x06a4b9))
    let under = shape(pt(250,879),[[405,669,510,705,671,714],[815,722,908,648,980,582],
                                   [871,760,756,801,601,769],[442,735,346,780,250,879]])
    ramp(under,[rgb(0x56f5e3),rgb(0x009cb9)],pt(884,640),pt(368,805))
    let dash = shape(pt(488,843),[[602,797,679,885,796,784],[698,922,585,815,488,843]])
    fill(dash,rgb(0x227997,0.77))
    c.addPath(box);c.setLineWidth(12);c.setStrokeColor(rgb(0xffffff,0.19));c.strokePath()
    c.restoreGState()
    let dest=CGImageDestinationCreateWithURL(url as CFURL,"public.png" as CFString,1,nil)!
    CGImageDestinationAddImage(dest,c.makeImage()!,nil)
    precondition(CGImageDestinationFinalize(dest))
}
let out=URL(fileURLWithPath:CommandLine.arguments[1])
try FileManager.default.createDirectory(at:out,withIntermediateDirectories:true)
for n in [16,32,128,256,512] {
    for scale in 1...2 {
        let suffix=scale==2 ? "@2x" : ""
        icon(n*scale,out.appendingPathComponent("icon_\(n)x\(n)\(suffix).png"))
    }
}
