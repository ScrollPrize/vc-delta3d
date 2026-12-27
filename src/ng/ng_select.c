#include "ng_select.h"
#include "residual_bridge.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
/* Four independent 4x4x4 block sums via scalar table loads (zero vgatherdpd
 * microcode stalls on Zen/Haswell+, portable across all ISAs). Each lane sums
 * in exact raster order with unchanged IEEE-754 rounding. */
static void ng_score_four_blocks(const uint8_t* restrict candidate,const uint8_t* restrict classes,
    const uint32_t* restrict block,size_t count,const double* restrict cost,double* restrict sums){
    for(size_t i=0;i<count;i+=16){
        double* dst=sums+block[i];
        double s0=dst[0], s1=dst[1], s2=dst[2], s3=dst[3];
        for(unsigned x=0;x<4;x++){
            s0+=cost[((unsigned)classes[i+x]<<8)|candidate[i+x]];
            s1+=cost[((unsigned)classes[i+4+x]<<8)|candidate[i+4+x]];
            s2+=cost[((unsigned)classes[i+8+x]<<8)|candidate[i+8+x]];
            s3+=cost[((unsigned)classes[i+12+x]<<8)|candidate[i+12+x]];
        }
        dst[0]=s0; dst[1]=s1; dst[2]=s2; dst[3]=s3;
    }
}

int vc_ng_select(const uint8_t*const* symbols,const uint8_t*const* classes,
    const double*const* costs,unsigned count,const uint32_t *block,size_t n,
    uint8_t *choices,size_t blocks)
{
    if(!count||count>3)return 0;
    size_t frequencies[3]={0};double prior[3];
    for(size_t b=0;b<blocks;++b){if(choices[b]>=count)return 0;++frequencies[choices[b]];}
    double *scores=calloc(blocks*count,sizeof(*scores));if(!scores)return 0;
    int fast4=(n%16==0);
    if(fast4)for(size_t i=0;i<n;i+=16){
        const uint32_t b0=block[i];
        if(block[i+1]!=b0||block[i+2]!=b0||block[i+3]!=b0||
           block[i+4]!=b0+1||block[i+5]!=b0+1||block[i+6]!=b0+1||block[i+7]!=b0+1||
           block[i+8]!=b0+2||block[i+9]!=b0+2||block[i+10]!=b0+2||block[i+11]!=b0+2||
           block[i+12]!=b0+3||block[i+13]!=b0+3||block[i+14]!=b0+3||block[i+15]!=b0+3){fast4=0;break;}
    }
    for(unsigned k=0;k<count;++k){
        double *sums=scores+k*blocks;
        if(fast4)ng_score_four_blocks(symbols[k],classes[k],block,n,costs[k],sums);
        else
        for(size_t i=0;i<n;){
            unsigned b=block[i];double sum=sums[b];
            do{sum+=costs[k][(unsigned)classes[k][i]*256+symbols[k][i]];++i;}
            while(i<n&&block[i]==b);
            sums[b]=sum;
        }
        prior[k]=log2(blocks+(double)count)-log2(frequencies[k]+1.);
    }
    for(size_t b=0;b<blocks;++b){
        unsigned best=0;double score=scores[b]+prior[0];
        for(unsigned k=1;k<count;++k){double c=scores[k*blocks+b]+prior[k];if(c<score){score=c;best=k;}}
        choices[b]=(uint8_t)best;
    }
    free(scores);return 1;
}
