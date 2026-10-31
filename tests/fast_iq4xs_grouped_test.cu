#include "matvec_internal.cuh"
#include <random>
#include <cstdio>
#include <cstring>
#include <cmath>
namespace p100e::fast {
// Use the production decoder settings from matvec.cu.
bool wrm_run_iq4xs(const char *,const a16_args &,int,int,int,cudaStream_t);
}
using namespace p100e::fast;
#define CHECK(op) do{auto e=(op);if(e!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
template<class T> T* alloc(size_t n){T* ptr;CHECK(cudaMallocManaged(&ptr,n*sizeof(T)));return ptr;}
int main(){
 std::mt19937 gen(115);
 for(int width:{2048,512,256}){
  const int rows=width==2048?512:width==512?2048:68, ng=width/32, rb=136*(width/256), G=5, cols=G*8;
  auto weights=alloc<char>(G*rows*rb);
  auto tab=alloc<mv_group>(G);
  auto aq=alloc<half2>(cols*ng*16), ads=alloc<half2>(cols*ng);
  auto ref=alloc<float>(cols*rows), y=alloc<float>(cols*rows);
  for(int i=0;i<G*rows*rb;i+=136){
    for(int j=2;j<136;++j)weights[i+j]=gen();
    half d=__float2half(float(1+gen()%25)/4096);memcpy(weights+i,&d,2);
  }
  for(int i=0;i<cols*ng*16;++i)aq[i]=__floats2half2_rn((int(gen()%2049)-1024)/1024.f,(int(gen()%2049)-1024)/1024.f);
  for(int i=0;i<cols*ng;++i)ads[i]=__floats2half2_rn((gen()%123+1)/128.f,0);
  for(int i=0;i<G;i++)tab[i]={weights+i*rows*rb,8*((i+1)%G),8*(G-1-i)};
  for(int nc=1;nc<=8;++nc){
    CHECK(cudaMemset(ref,0,cols*rows*sizeof(float)));CHECK(cudaMemset(y,0,cols*rows*sizeof(float)));
    CHECK(cudaDeviceSynchronize());
    for(int i=0;i<G;i++){
      int b=8*((i+1)%G)*ng;
      a16_args a{aq+16*b,ads+b,ref+8*(G-1-i)*rows,ng,rows,rb};
      if(!wrm_run_iq4xs(weights+i*rows*rb,a,nc,0,0,nullptr))return 2;
    }
    a16_args a{aq,ads,y,ng,rows,rb};
    launch_iq4xs_grouped_nc(tab,G,a,nc,nullptr);
    CHECK(cudaDeviceSynchronize());
    for(int i=0;i<cols*rows;i++)if(!std::isfinite(y[i])||memcmp(y+i,ref+i,4)){
      printf("mismatch %d nc%d at %d %g %g\n",width,nc,i,y[i],ref[i]);return 3;
    }
  }
  printf("PASS %d x %d, NC=1..8, bitwise dense WRM including shuffled offsets and untouched columns\n",width,rows);
  for(void* p:{(void*)weights,(void*)tab,(void*)aq,(void*)ads,(void*)ref,(void*)y})CHECK(cudaFree(p));
 }
}
