/* Preserve candidate order, strict tie comparisons and floating-point sum order
 * of the original threshold search. No approximate logarithms or reassociation. */
#include "ng_thresholds.h"
#include "residual_bridge.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(VCN_NO_AVX2)
#include <immintrin.h>
#define NG_THR_AVX2 1
#else
#define NG_THR_AVX2 0
#endif

double vc_ng_histogram_cost(const uint32_t *counts,int bits) {
    static _Thread_local double logs[4097];
    static _Thread_local int ready;
    if(!ready) { for(unsigned i=1;i<=4096;++i)logs[i]=log2((double)i);ready=1; }
    return ng_hist_cost_logs(counts,bits,logs);
}
int vc_ng_quantiles(const uint32_t hist[2560],unsigned K,uint16_t *out) {
    if(!hist || !out || K<2 || K>2560)return 0;
    uint64_t total=0,sum=0;for(unsigned v=0;v<2560;++v)total+=hist[v];
    if(!total)return 0;
    unsigned count=0;
    for(unsigned v=0;v<2560&&count+1<K;++v) {
        sum+=hist[v];while(count+1<K&&sum*K>=(count+1)*total)out[count++]=(uint16_t)v;
    }
    return count==K-1;
}
static unsigned lower(const uint16_t *values,unsigned count,unsigned v) {
    unsigned first=0;
    while(first<count) {unsigned mid=first+(count-first)/2;if(values[mid]<v)first=mid+1;else count=mid;}
    return first;
}
#if NG_THR_AVX2
__attribute__((target("avx2")))
static int ng_classify_avx2(const uint16_t *restrict a, size_t n, const uint16_t *thr, unsigned K, uint8_t *restrict out) {
    const unsigned nk = K - 1;
    uint16_t tmax = 0;
    for (unsigned k = 0; k < nk; ++k) if (thr[k] > tmax) tmax = thr[k];
    const __m256i lim = _mm256_set1_epi16(2559);
    size_t i = 0;
    if (tmax < 255) {
        __m256i t8[15];
        const __m256i kx = _mm256_set1_epi8((char)0x80);
        const __m256i k255 = _mm256_set1_epi16(255);
        for (unsigned k = 0; k < nk; ++k) t8[k] = _mm256_set1_epi8((char)(thr[k] ^ 0x80));
        for (; i + 32 <= n; i += 32) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(a + i + 16));
            __m256i mx = _mm256_max_epu16(v0, v1);
            if (!_mm256_testz_si256(_mm256_cmpgt_epi16(mx, lim), _mm256_set1_epi32(-1))) return 0;
            __m256i s0 = _mm256_min_epu16(v0, k255);
            __m256i s1 = _mm256_min_epu16(v1, k255);
            __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(s0, s1), 0xD8);
            __m256i px = _mm256_xor_si256(p, kx);
            __m256i c = _mm256_setzero_si256();
            for (unsigned k = 0; k < nk; ++k) c = _mm256_sub_epi8(c, _mm256_cmpgt_epi8(px, t8[k]));
            _mm256_storeu_si256((__m256i *)(out + i), c);
        }
    } else {
        __m256i th[15];
        for (unsigned k = 0; k < nk; ++k) th[k] = _mm256_set1_epi16((short)thr[k]);
        for (; i + 32 <= n; i += 32) {
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(a + i + 16));
            __m256i mx = _mm256_max_epu16(v0, v1);
            if (!_mm256_testz_si256(_mm256_cmpgt_epi16(mx, lim), _mm256_set1_epi32(-1))) return 0;
            __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();
            for (unsigned k = 0; k < nk; ++k) {
                c0 = _mm256_sub_epi16(c0, _mm256_cmpgt_epi16(v0, th[k]));
                c1 = _mm256_sub_epi16(c1, _mm256_cmpgt_epi16(v1, th[k]));
            }
            __m256i c = _mm256_permute4x64_epi64(_mm256_packus_epi16(c0, c1), 0xD8);
            _mm256_storeu_si256((__m256i *)(out + i), c);
        }
    }
    for (; i < n; ++i) {
        if (a[i] >= 2560) return 0;
        out[i] = (uint8_t)lower(thr, nk, a[i]);
    }
    return 1;
}
#endif
int vc_ng_classify(const uint16_t *a,size_t n,const uint16_t *thr,unsigned K,uint8_t *out) {
    if(!a||!thr||!out||K<2||K>256)return 0;
#if NG_THR_AVX2
    if (K <= 16 && n >= 32 && !ng_disable_avx2 && __builtin_cpu_supports("avx2")) {
        int sorted = 1;
        for (unsigned k = 1; k + 1 < K; ++k) if (thr[k] < thr[k - 1]) { sorted = 0; break; }
        if (sorted) return ng_classify_avx2(a, n, thr, K, out);
    }
#endif
    uint8_t lut[2560];for(unsigned v=0;v<2560;++v)lut[v]=(uint8_t)lower(thr,K-1,v);
    for(size_t i=0;i<n;++i) {if(a[i]>=2560)return 0;out[i]=lut[a[i]];}return 1;
}
typedef struct {uint32_t *prefix;double *cache;unsigned edges,groups;} costs;
static double interval(costs *c,unsigned l,unsigned r) {
    double *result=&c->cache[(size_t)l*(c->edges+1)+r];
    if(*result>=0)return *result;
    *result=0;
    for(unsigned g=0;g<c->groups;++g) {
        uint32_t hist[256];
        const uint32_t *a=c->prefix+((size_t)l*c->groups+g)*256,*b=c->prefix+((size_t)r*c->groups+g)*256;
        for(unsigned s=0;s<256;++s)hist[s]=b[s]-a[s];
        *result+=vc_ng_histogram_cost(hist,12);
    }
    return *result;
}
static int compare(const void *a,const void *b) {return (int)*(const uint16_t*)a-(int)*(const uint16_t*)b;}
int vc_ng_refine_thresholds_hist(const uint8_t *raw,const uint16_t *a,size_t n,const uint16_t *old,unsigned K,
    const uint32_t *block,const uint8_t *choices,size_t choice_count,unsigned groups,
    int global,const uint32_t *ready_hist,uint16_t *out) {
    if(!raw||!a||!old||!out||K<2||K>256||!groups||groups>256||(groups>1&&(!block||!choices)))return 0;
    uint16_t *edges=NULL;uint32_t *prefix=NULL;double *cache=NULL,*dp=NULL;unsigned *prev=NULL;
    int ok=0;unsigned E=0;
    const unsigned grid=64;
    size_t capacity=grid+K;
    edges=malloc(capacity*sizeof(*edges));if(!edges)goto done;
    if(ready_hist) {
        if(!vc_ng_quantiles(ready_hist,grid,edges))goto done;E=grid-1;
    } else {
        uint32_t hist[2560]={0};for(size_t i=0;i<n;++i) {if(a[i]>=2560)goto done;++hist[a[i]];}
        if(!vc_ng_quantiles(hist,grid,edges))goto done;E=grid-1;
    }
    for(unsigned k=0;k<K-1;++k) {if(old[k]>2559)goto done;edges[E++]=old[k];}
    edges[E++]=2559;qsort(edges,E,sizeof(*edges),compare);
    unsigned unique=0;for(unsigned i=0;i<E;++i)if(!i||edges[i]!=edges[i-1])edges[unique++]=edges[i];E=unique;
    size_t bins=(size_t)E+1,pc=bins*groups*256,cc=bins*bins;
    prefix=calloc(pc,sizeof(*prefix));cache=malloc(cc*sizeof(*cache));if(!prefix||!cache)goto done;
    for(size_t i=0;i<cc;++i)cache[i]=-1;
    uint8_t bin[2560];for(unsigned v=0;v<2560;++v)bin[v]=(uint8_t)(lower(edges,E,v)+1);
    if(groups==1) {
        for(size_t i=0;i<n;++i) {
            unsigned av=a[i];
            if(av>=2560)goto done;
            ++prefix[((size_t)bin[av]<<8)|raw[i]];
        }
    } else {
        for(size_t i=0;i<n;++i) {
            unsigned av=a[i];
            if(av>=2560)goto done;
            if(block[i]>=choice_count)goto done;
            unsigned g=choices[block[i]];if(g>=groups)goto done;
            ++prefix[((size_t)bin[av]*groups+g)*256+raw[i]];
        }
    }
    for(unsigned e=1;e<=E;++e)for(unsigned g=0;g<groups;++g)for(unsigned s=0;s<256;++s)
        prefix[((size_t)e*groups+g)*256+s]+=prefix[((size_t)(e-1)*groups+g)*256+s];
    costs cost={prefix,cache,E,groups};
    if(global) {
        size_t cells=(K+1)*bins;dp=malloc(cells*sizeof(*dp));prev=calloc(cells,sizeof(*prev));if(!dp||!prev)goto done;
        for(size_t i=0;i<cells;++i)dp[i]=INFINITY;dp[0]=0;
        for(unsigned k=1;k<=K;++k)for(unsigned b=1;b<=E;++b)for(unsigned l=k==1?0:1;l<=b;++l) {
            double before=dp[(k-1)*bins+l];if(!isfinite(before))continue;
            double score=before+interval(&cost,l,b);
            if(score<dp[k*bins+b]) {dp[k*bins+b]=score;prev[k*bins+b]=l;}
        }
        unsigned b=E;
        for(unsigned k=K;k>1;--k) {b=prev[k*bins+b];if(!b)goto done;out[k-2]=edges[b-1];}
    } else {
        unsigned cuts[257];cuts[0]=0;cuts[K]=E;
        for(unsigned k=0;k<K-1;++k)cuts[k+1]=lower(edges,E,old[k])+1;
        for(unsigned pass=0;pass<2;++pass)for(unsigned k=1;k<K;++k) {
            unsigned best=cuts[k];double score=interval(&cost,cuts[k-1],best)+interval(&cost,best,cuts[k+1]);
            for(unsigned v=cuts[k-1]>1?cuts[k-1]:1;v<=cuts[k+1];++v) {
                double s=interval(&cost,cuts[k-1],v)+interval(&cost,v,cuts[k+1]);if(s<score) {score=s;best=v;}
            }
            cuts[k]=best;
        }
        for(unsigned k=1;k<K;++k)out[k-1]=edges[cuts[k]-1];
    }
    ok=1;
done:
    free(prev);free(dp);free(cache);free(prefix);free(edges);return ok;
}
int vc_ng_refine_thresholds(const uint8_t *raw,const uint16_t *a,size_t n,const uint16_t *old,unsigned K,
    const uint32_t *block,const uint8_t *choices,size_t choice_count,unsigned groups,
    int global,uint16_t *out) {
    return vc_ng_refine_thresholds_hist(raw,a,n,old,K,block,choices,choice_count,groups,global,NULL,out);
}
