#pragma once
// A reproducible screen-space diagnostic for a fixed camera. It does not
// compensate for advection: moving features contribute to this statistic too.
struct Shimmer {
    std::vector<unsigned char> prior,earlier,bgra;
    double diff=0,square=0,flash=0,count=0,mean=0,bright=0;
    int received=0;
    void sample(Tex tex) {
        size_t w=tex.width,h=tex.height,top=2*h/5;
        bgra.resize(w*(h-top)*4);prior.resize(bgra.size()/4);earlier.resize(prior.size());
        [tex getBytes:bgra.data() bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,top,w,h-top) mipmapLevel:0];
        for(size_t i=0;i<prior.size();i++){
            const auto* p=bgra.data()+4*i;
            int y=(54*p[2]+183*p[1]+19*p[0])>>8;
            if(received>=2){
                double hpf=prior[i]-.5*(y+earlier[i]);
                square+=hpf*hpf;flash+=std::abs(hpf)>36;diff+=abs(int(prior[i])-y);
                mean+=y;bright+=y>=224;count++;
            }
            earlier[i]=prior[i];prior[i]=uint8_t(y);
        }
        received++;
    }
    void report(){
        if(count>0)printf("Fixed camera Y %.3f  Y>=224 %.4f%%  |dY| %.3f  temporal RMS %.3f  |residual|>36 %.4f%%\n",
          mean/count,bright/count*100,diff/count,std::sqrt(square/count),flash/count*100);
    }
};
