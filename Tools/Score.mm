#include "../Source/Forecaster.h"
#include <vector>
#include <cmath>
#include <algorithm>
using namespace ocean;
struct Score{
    double squared=0,absolute=0,cells=0,overlap=0,unionN=0;
    void add(const __fp16* y,const __fp16* t){
        for(int i=0;i<Pixels;i++){
            double d=float(y[i])-float(t[i]);
            absolute+=std::abs(d);squared+=d*d;cells++;
            overlap+=(float(y[i])>.2 && float(t[i])>.2);
            unionN+=(float(y[i])>.2 || float(t[i])>.2);
        }
    }
    void print(const char* label){printf("%s  MAE %.7f  RMSE %.7f  IoU@.2 %.5f\n",label,absolute/cells,sqrt(squared/cells),overlap/unionN);}
};
int main(int argc,char**argv){
 if(argc<3)return 1;
 @autoreleasepool{
    NSData* samples=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
               options:NSDataReadingMappedIfSafe error:nil];
    auto x=(const __fp16*)samples.bytes;
    int n=int(samples.length/(sizeof(__fp16)*InputCount))-5;
    if(n<20)return 2;
    for(bool cpu:{false,true}){
        Forecaster m([NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]],cpu);
        if(!m.available())return 3;
        printf("Core ML policy %s, %d/%d operations prefer ANE. %d samples.\n",cpu?"CPU":"CPU + Neural Engine",m.preferredOps,m.computeOps,n);
        Score predicted,baseline;
        std::vector<double> ms;
        Field out;
        for(int i=-12;i<n;i++)@autoreleasepool{
            auto input=x+std::max(i,0)*InputCount;
            double start=CACurrentMediaTime();
            if(!m.infer(input,out))return 4;
            double dt=(CACurrentMediaTime()-start)*1e3;
            if(i>=0){
                ms.push_back(dt);
                auto target=input+5*InputCount+7*Pixels;
                predicted.add((const __fp16*)out.data(),target);
                baseline.add(input+7*Pixels,target);
            }
        }
        std::sort(ms.begin(),ms.end());
        baseline.print("Hold last");predicted.print("Forecast");
        printf("Prediction p50 %.4f ms p95 %.4f ms\n",ms[n/2],ms[n*95/100]);
    }
 }
}
