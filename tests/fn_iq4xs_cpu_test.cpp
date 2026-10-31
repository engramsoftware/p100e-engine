// From the project root, g++ -std=c++17 -O2 -pthread -mavx2 -mfma -mf16c -Isrc -Ithird_party/ggml tests/fn_iq4xs_cpu_test.cpp -o iqcpu_test
#include "fn_cpu_pool.cpp"
#include <random>
using namespace p100e;
int main() {
    if (!fn_cpu_pool::supports(FNCPU_IQ4XS,FNCPU_Q5KR) ||
        !fn_cpu_pool::supports(FNCPU_IQ4XS,FNCPU_IQ4XS) ||
        fn_cpu_pool::supports(6,FNCPU_Q5KR)) return 1;
    std::mt19937 gen(821);
    double worst=0;
    for (int n : {256,512,2048}) for (int trial=0; trial<128; ++trial) {
        uint8_t row[1088];
        fn_cpu_q8 act[8][64];
        const fn_cpu_q8 *a[8];
        float y[8];
        double ref[8]={}, norm[8]={};
        for (int t=0;t<8;++t) {
            a[t]=act[t];
            for (int g=0;g<n/32;++g) {
                auto &v=act[t][g];
                v.d=(1+gen()%128)*0x1p-20f;
                for (auto &q:v.q) q=int(gen()%65535)-32767;
            }
        }
        for (int b=0;b<n/256;++b) {
            auto p=row+b*136;
            std::fill(p,p+8,0);
            p[1]=trial%2 ? 0x90 : 0x10; // +/- 2^-11
            const double d=trial%2 ? -0x1p-11 : 0x1p-11;
            for (int g=0;g<8;++g) {
                int s=(trial+17*g+7*b)%64;
                p[2+g/4]|=(s>>4)<<(2*(g%4));
                p[4+g/2]|=(s&15)<<(4*(g%2));
                auto q=p+8+g*16;
                for (int i=0;i<16;++i) q[i]=uint8_t(gen());
                for (int t=0;t<8;++t) {
                    const auto &v=a[t][8*b+g];
                    for (int i=0;i<32;++i) {
                        int ix=(q[i%16]>>(i/16*4))&15;
                        double term=d*(s-32)*kvalues_iq4nl[ix]*v.q[i]*v.d;
                        ref[t]+=term;
                        norm[t]+=fabs(term);
                    }
                }
            }
        }
        dot_any<8>(FNCPU_IQ4XS,row,n,a,nullptr,nullptr,y);
        for (int t=0;t<8;++t) {
            double rel=fabs(y[t]-ref[t])/std::max(norm[t],1e-9);
            if (!(rel<1e-6)) return 2;
            worst=std::max(worst,rel);
        }
    }
    printf("3072 AVX2 vs scalar dots, max abs error / sum abs terms %.9g\n",worst);
    fn_cpu_pool pool(2);
    constexpr int E=2048,F=512,T=8;
    std::vector<uint8_t> buf(E*F/256*136);
    for (auto &v:buf) v=uint8_t(gen());
    for (size_t i=0;i<buf.size();i+=136) {buf[i]=0;buf[i+1]=0x04;}
    std::vector<float> x(E*T),y(E*T),ref;
    for (auto &v:x) v=(int(gen()%1024)-512)/1024.f;
    int32_t tok[T]={0,3,2,7,5,1,4,6};
    fn_cpu_job j{buf.data(),buf.data(),buf.data(),136*E/256,136*F/256,FNCPU_IQ4XS,FNCPU_IQ4XS,T,tok,y.data()};
    for(int mode=0;mode<10;++mode) {
        pool.set_mode(mode%5<3?mode%5:0,mode%5==3,mode%5==4,2048);
        pool.set_sched(mode>=5);
        std::fill(y.begin(),y.end(),NAN);
        pool.submit(x.data(),T,E,F,&j,1);
        pool.wait();
        for(float v:y) if(!std::isfinite(v)) return 3;
        if(!mode) ref=y;
        if(y!=ref || *std::max_element(y.begin(),y.end())<=0) return 4;
    }
    puts("IQ4_XS CPU expert 2048x512, 8 routed tokens, 10 mode combinations identical");
}
