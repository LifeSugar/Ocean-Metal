// Surface nets on a warped lattice. Positive Y points up. Angles and distances are
// world-space so the visual reef and the shallow-water obstacle share one shape.
#include "../Source/Shared.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <dispatch/dispatch.h>
using std::vector;
using std::min;
using std::max;
using u32=uint32_t;
using simd::cross; using simd::normalize; using simd::length;
static inline float lerp(float a,float b,float t){return a+(b-a)*t;}
static inline float smooth(float a,float b,float x) {
    x=std::clamp((x-a)/(b-a),0.f,1.f); return x*x*(3-2*x);
}
static inline float hash(u32 i){
    i^=i>>16;i*=0x7feb352du;i^=i>>15;i*=0x846ca68bu;i^=i>>16;
    return (i>>8)*(2.f/16777216.f)-1.f;
}
static inline float noise(float x,float y,float z){
    int a=floorf(x),b=floorf(y),c=floorf(z); x-=a;y-=b;z-=c;
    x=x*x*(3-2*x);y=y*y*(3-2*y);z=z*z*(3-2*z);
    u32 h=a+3571u*b+805321u*c;
    auto line=[&](u32 n){return lerp(hash(n),hash(n+1),x);};
    return lerp(lerp(line(h),line(h+3571),y),lerp(line(h+805321),line(h+808892),y),z);
}
static inline float rock(float x,float y,float z, float cx,float cz,float ex,float ez,
                         float top,float r,float turn=0.f) {
    x-=cx; z-=cz; float X=fabsf(x-z*turn)-ex, Z=fabsf(z+x*turn)-ez;
    float a=max(X+r,0.f),b=max(Z+r,0.f);
    float d=sqrtf(a*a+b*b)+min(max(X,Z)+r,0.f)-r;
    return max(d,y-top);
}
static inline float field(float X,float Y,float Z) {
    float far=smooth(23,98,max(fabsf(Z),fabsf(X)));
    float x=X+noise(.26f*X+8,.18f*Y,.25f*Z)*.7f+noise(.075f*X+4,.08f*Y,.067f*Z)*(1.2f+3.f*far);
    float z=Z+noise(.29f*X,.22f*Y,.27f*Z+9)*.70f+noise(.086f*X,.084f*Y+101,.086f*Z)*(1.42f+4.f*far);
    float y=Y+far*std::max(0.f,3.f-.50f*x)*.55f-.75f*noise(.28f*X,.25f*Y,.28f*Z)-noise(.073f*X,.066f*Y,.083f*Z)*(1.6f+4.3f*far);
    // The two headlands leave a pocket of white water between them.
    float d=rock(x,y,z,10,-20.37f,13.7f,11.38f,7.25f,4,.12f);
    d=min(d,rock(x,y,z,12,-15.9,12.5,7.4,9.8,3,.09));
    d=min(d,rock(x,y,z,6,-21,5,8,12.4,2,-.08));
    d=min(d,rock(x,y,z,18.8,4.86,10.13,3.27,3.38,2.24,-.091));
    // Joined terrace at the right of the 4632 frame. Its low spur is
    // washed over while the limestone lip above still catches the light.
    d=min(d,rock(x,y,z,13.8,6.04,4.18,2.04,1.63,1.49,-.125));
    d=min(d,rock(x,y,z,25,8,9.05,8.3,7.1,4.3,-.02));
    d=min(d,rock(x,y,z,21,-4,8.1,6.1,6.1,3,.21));
    d=min(d,rock(x,y,z,29,22,12,10.1,9.5,4.3,-.06));
    d=min(d,rock(x,y,z,20.5,18,6,5.4,5.8,2.8,.28));
    d=min(d,rock(x,y,z,34,-4,12,45,15.3,7,.03));
    d=min(d,rock(x,y,z,33,-67,14,55,18.5,7,-.07));
    d=min(d,rock(x,y,z,15,-53,17,13,13.4,6,-.22));
    d=min(d,rock(x,y,z,7,-59,9,14,4.4,5,-.17));
    d=min(d,rock(x,y,z,1,-95,26,24,16.4,8,.10));
    d=min(d,rock(x,y,z,-14,-101,21,15,5.4,7,-.10));
    d=min(d,rock(x,y,z,53,-153,39,115,22,17,.01));
    d=min(d,rock(x,y,z,69,49,46,120,21,18,-.05));
    d=min(d,rock(x,y,z,16,74,17,32,13,13,.13));
    d=min(d,rock(x,y,z,23,169,57,62,26,22,-.06));
    d=min(d,rock(x,y,z,6,-208,76,60,32,42,-.05));
    d=min(d,rock(x,y,z,-50,-220,31,27,15,13,.25));
    // Offshore skerries.
    d=min(d,rock(x,y,z,-9,-38,3,5,1.25f,2.5f,.3));
    d=min(d,rock(x,y,z,-16,-44,1.9,2,1.5f,1.9f,-.3));
    d=min(d,rock(x,y,z,-24,42,3.1,5.9,2.7,2.8,.21));
    // Fractured shelf near the viewer and outlying blocks at the
    // openings. The first shelf sits below the surface at mean tide.
    d=min(d,rock(x,y,z,15.9f,20.1f,3.8f,3.85f,2.1f,2.8f,.34f));
    d=min(d,rock(x,y,z,18.75f,16.3f,3.7f,4.35f,4.75f,2.7f,-.16f));
    d=min(d,rock(x,y,z,8.88f,5.78f,1.05f,1.55f,1.01f,.89f,.28f));
    // More gradual, eroded scarps above the basin. Preserve waterline
    // undercuts and high outcrops, but break the silhouette at a larger scale.
    float crown=smooth(4.f,17.f,Y)*smooth(15,52,max(fabsf(Z),fabsf(X)));
    float cut=noise(X*.038f+10,Y*.029f,Z*.034f);
    d+=crown*(2.05f+3.64f*cut+.93f*noise(X*.18f,Y*.045f,Z*.22f));
    d-=far*.81f*noise(X*.18f+7,Y*.085f,Z*.21f);
    // Low rough intertidal rim, recessed section and a resistant cap.
    d-=1.32f*(1-smooth(-.7f,2.15f,Y+noise(.48f*x,.21f*y,.55f*z)*.44f));
    d+=.56f*smooth(1.1f,2.42f,y)*(1-smooth(2.45f,3.29f,y));
    float strat=Y+.078f*X-.055f*Z+.3f*noise(.6f*x,.51f*y,.7f*z);
    d+=.26f*noise(.61f*x,1.8f*strat,.54f*z);
    d+=.22f*noise(1.5f*x,1.31f*y,1.49f*z);
    d+=.149f*noise(3.43f*x,3.14f*strat,3.31f*z);
    d+=.089f*noise(7.41f*x,7.61f*y,7.72f*z);
    d+=.048f*noise(9.82f*x,10.36f*y,11.2f*z);
    float grooves=fabsf(noise(.65f*x,.29f*y,.75f*z)+.19f*noise(3.1f*x,2.2f*y,3.2f*z));
    return d+.21f*(1-smooth(.0f,.11f,grooves));
}
static vector<float> axis(float start,float end,float fineStart,float fineEnd,float step,float growth) {
    vector<float> a;
    for(float v=0;v>=start;v-=std::min(3.2f,step+max(0.f,fineStart-v)*growth))a.push_back(v);
    std::reverse(a.begin(),a.end());
    for(float v=step;v<=end;v+=std::min(3.2f,step+max(0.f,v-fineEnd)*growth))a.push_back(v);
    return a;
}
static constexpr int E[12][2]={{0,1},{2,3},{4,5},{6,7},{0,2},{1,3},{4,6},{5,7},{0,4},{1,5},{2,6},{3,7}};
static float heightAt(float x,float z){
    float last=field(x,4,z);
    if(last<0)return 4;
    for(float h=3.75;h>=-5.5;h-=.25f){
        float v=field(x,h,z);
        if(v<0)return h+.25f*v/(v-last);
        last=v;
    }
    return -5.5;
}
int main(int argc,char**argv) {
    if(argc!=2)return 1;
    FILE* out=fopen(argv[1],"wb"); if(!out)return 2;
    auto xs=axis(-100,95,-7,16,.105f,.049f);
    auto ys=axis(-6,51,-1.5,7.5,.105f,.056f);
    auto zs=axis(-290,240,-14,9,.105f,.039f);
    int X=int(xs.size()),Y=int(ys.size()),Z=int(zs.size()),S=X*Y;
    printf("coast %dx%dx%d\n",X,Y,Z);
    vector<float> f(S*Z);
    vector<int> q(S*Z,-1);
    float *fs=f.data(),*x=xs.data(),*y=ys.data(),*z=zs.data();
    dispatch_apply(Z,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t k){
        for(int j=0;j<Y;j++) for(int i=0;i<X;i++) fs[i+X*j+S*k]=field(x[i],y[j],z[k]);
    });
    vector<LandVertex> mesh;
    vector<u32> indices;
    const int offsets[]={0,1,X,X+1,S,S+1,S+X,S+X+1};
    for(int k=0;k<Z-1;k++)for(int j=0;j<Y-1;j++)for(int i=0;i<X-1;i++){
        int p=i+j*X+k*S,mask=0;
        for(int l=0;l<8;l++)mask|=int(f[p+offsets[l]]<0)<<l;
        if(mask==0||mask==255)continue;
        float3 pt={0,0,0}; int count=0;
        for(auto&e:E){
            int a=e[0],b=e[1];if(((mask>>a)^(mask>>b))%2==0)continue;
            float va=f[p+offsets[a]],vb=f[p+offsets[b]];
            float t=va/(va-vb);
            pt+=float3{lerp(x[i+(a&1)],x[i+(b&1)],t),lerp(y[j+(a>>1&1)],y[j+(b>>1&1)],t),lerp(z[k+(a>>2)],z[k+(b>>2)],t)};
            count++;
        }
        pt/=float(count);
        q[p]=int(mesh.size());
        mesh.push_back({{pt.x,pt.y,pt.z,1},{0,0,0,0}});
        auto face=[&](int b,int c,int bit){
            if(!((mask^(mask>>bit))&1))return;
            int a0=q[p],a1=q[p-b],a2=q[p-b-c],a3=q[p-c];
            if(min(min(a0,a1),min(a2,a3))<0)abort();
            if(!(mask&1))std::swap(a1,a3);
            auto tri=[&](int a,int b,int c){
                float3 n=cross(mesh[b].p.xyz-mesh[a].p.xyz,mesh[c].p.xyz-mesh[a].p.xyz);
                n/=max(length(n),.00001f);
                for(int v:{a,b,c}){indices.push_back(v);mesh[v].n.xyz+=n;}
            };
            tri(a0,a1,a2); tri(a0,a2,a3);
        };
        if(j&&k)face(X,S,1);
        if(k&&i)face(S,1,2);
        if(i&&j)face(1,X,4);
    }
    for(auto&v:mesh)v.n.xyz=length(v.n.xyz)>.0001f?normalize(v.n.xyz):float3{0,1,0};
    printf("%zu vertices, %zu triangles\n",mesh.size(),indices.size()/3);
    u32 sizes[4]={0x42414c49,(u32)mesh.size(),(u32)indices.size(),GRID};
    fwrite(sizes,4,4,out);fwrite(mesh.data(),sizeof(LandVertex),mesh.size(),out);fwrite(indices.data(),4,indices.size(),out);
    vector<float4> bed(GRID*GRID);float4* bb=bed.data();
    dispatch_apply(GRID,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t j){
        for(int i=0;i<GRID;i++){
           float a=(i+.5f)*DX-BASIN*.5f,b=(j+.5f)*DX-BASIN*.5f;
           float h=heightAt(a,b), d=field(a,.24,b);
           float shoal=expf(-((a+4)*(a+4)*.007f+(b-1.8f)*(b-1.8f)*.021f));
           // A secondary tongue of the shelf turns the bore as it shoals.
           float tongue=expf(-.016f*(a+3.f)*(a+3.f)-.14f*(b-7.2f)*(b-7.2f));
           float pool=expf(-.32f*(a+3.8f)*(a+3.8f)-.23f*(b-4.8f)*(b-4.8f));
           float terrace=expf(-.013f*(a-3.f)*(a-3.f)-.042f*(b+2.5f)*(b+2.5f));
           float shelf=-4.8f+1.58f*shoal+1.56f*terrace+.86f*tongue-.61f*pool+1.3f*(1-smooth(.2f,7.f,d))+.18f*noise(a*.39,b*.25,0);
           float dd=.22f;
           float2 grad=float2{field(a+dd,.24,b)-field(a-dd,.24,b),field(a,.24,b+dd)-field(a,.24,b-dd)};
           grad/=max(.04f,length(grad));
           bb[i+GRID*j]=float4{max(shelf,h),d,grad.x,grad.y};
        }
    });
    fwrite(bb,sizeof(float4),bed.size(),out);
    vector<float> far(512*512);float* ff=far.data();
    dispatch_apply(512,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t j){
        for(int i=0;i<512;i++)ff[i+512*j]=field(i-255.5f,0,j-255.5f);
    });
    fwrite(ff,4,far.size(),out);fclose(out);
}
