/* Fixed processing tiles, not independently compressed chunks.
 * The outer scheduler and entropy reader retain their original ordering.
 * Each tile shares predictor/history state with its neighbors. Geometry is
 * captured once per wave; all tile workspace strides are compile-time 32. */
#if defined(NG_HYBRID_DECODE) && (VCN_HAVE_AVX2 || VCN_HAVE_NEON)
#if VCN_HAVE_AVX2
#define NG_TILE_ATTR __attribute__((target("avx2")))
#define NG_TILE_TRANSPOSE ng_tr_a_span
#define NG_TILE_PUBLISH ng_tr_v_span
#define NG_TILE_RECUR ng_bank_compact_avx2_impl
#define NG_TILE_BLOCKS ng_bank_compact_blocks_avx2_impl
#define NG_TILE_PREP(R,S,C,P,Y,Z,F,FAST,ORIGIN,RP,SP) \
    ng_bank_prepare_avx2_impl(R,S,C,P,Y,Z,h->p,w->feature[j],F,1,FAST,!w->multi,4,ORIGIN,32,RP,SP)
#else
#define NG_TILE_ATTR
#define NG_TILE_TRANSPOSE ng_tr_a_neon_span
#define NG_TILE_PUBLISH ng_tr_v_neon_span
#define NG_TILE_RECUR ng_bank_compact_gv_impl
#define NG_TILE_BLOCKS ng_bank_compact_blocks_gv_impl
#define NG_TILE_PREP(R,S,C,P,Y,Z,F,FAST,ORIGIN,RP,SP) \
    ng_bank_prepare_neon4_span(R,S,C,P,Y,Z,F,FAST,ORIGIN,32,RP,SP)
#endif
/* Residual symbols and absolute-error history share the same input. Capture
 * the real row width once, then expand exactly32 symbols per SIMD step. */
NG_TILE_ATTR static void ng_hybrid_unmap(int width,const uint8_t*symbols,uint8_t*dst,uint8_t*error){
#if VCN_HAVE_AVX2
    const __m256i zero=_mm256_setzero_si256(),one=_mm256_set1_epi8(1),mask=_mm256_set1_epi8(127);
    for(int x=0;x<width;x+=32){
        const __m256i s=_mm256_loadu_si256((const __m256i*)(symbols+x));
        const __m256i sign=_mm256_sub_epi8(zero,_mm256_and_si256(s,one));
        const __m256i half=_mm256_and_si256(_mm256_srli_epi16(s,1),mask);
        _mm256_storeu_si256((__m256i*)(dst+x),_mm256_xor_si256(half,sign));
        _mm256_storeu_si256((__m256i*)(error+x),_mm256_avg_epu8(s,zero));
    }
#else
    for(int x=0;x<width;x+=16){
        const uint8x16_t s=vld1q_u8(symbols+x);
        const uint8x16_t sign=vsubq_u8(vdupq_n_u8(0),vandq_u8(s,vdupq_n_u8(1)));
        vst1q_u8(dst+x,veorq_u8(vshrq_n_u8(s,1),sign));
        vst1q_u8(error+x,vrhaddq_u8(s,vdupq_n_u8(0)));
    }
#endif
}

typedef struct {
    int width,height,depth,lanes,multi,fast;
    ptrdiff_t row_pitch,slice_pitch;
    ng_causal_state *state;
    const ng_multi_plan *plan;
    const int *ys,*zs;
    const size_t *ri,*offset;
    const uint8_t *const *selected;
    const uint8_t *raw;
    const uint16_t *pre;
    uint16_t (*prev)[32],(*weights)[32],*feature;
    uint8_t *output;
} ng_hybrid_wave;

NG_TILE_ATTR static void ng_hybrid_reconstruct(const ng_hybrid_wave*w){
    const int width=w->width,nl=w->lanes,nb=width/4,ny=w->height/4,nz=w->depth/4;
    const ptrdiff_t rp=w->row_pitch,sp=w->slice_pitch;
    ng_causal_state*h=w->state;
    int pure=w->multi;
    for(int j=0;j<nl&&pure;j++)pure&=w->plan->rows[(w->zs[j]/4)*ny+w->ys[j]/4].simple;
    _Alignas(32) uint16_t fields[4][32][32],block_rows[32][32],block_w[32][32];
    _Alignas(32) ng_bank_compact_column cols[32];
    _Alignas(32) uint8_t values[32][32];
    const size_t offsets[]={offsetof(ng_bank_compact_column,pre),offsetof(ng_bank_compact_column,constant),
                            offsetof(ng_bank_compact_column,flags),offsetof(ng_bank_compact_column,bounds)};
    /* Full waves overwrite every lane; only partial waves need dummy rows. */
    if(nl<32){
        memset(fields,0,sizeof(fields));memset(cols,0,sizeof(cols));
        if(w->multi){memset(block_rows,0,sizeof(block_rows));memset(block_w,0,sizeof(block_w));}
    }
    for(int first=0;first<width;first+=32){
        int homogeneous=!w->multi;
        if(homogeneous)for(int j=0;j<nl&&homogeneous;j++)
            for(int k=first/4;k<(first+32)/4;k++)homogeneous&=w->selected[j][k]==13;
        for(int j=0;j<nl;j++){
            const int y=w->ys[j],z=w->zs[j],br=(z/4)*ny+y/4;
            const uint8_t*choice=w->multi?w->plan->local+(size_t)br*nb:w->selected[j];
            const uint8_t*raw=w->multi?w->output+w->offset[j]:w->raw+(size_t)j*width;
            uint16_t*fp[11]={fields[0][j],fields[1][j],fields[2][j],fields[3][j]};
            if(w->multi){
                const uint16_t*bw=w->plan->weights+(size_t)(z?br:ny*nz+y/4)*width;
                for(int k=0;k<4;k++)memcpy(block_rows[j]+k*8,bw+k*nb+first/4,16);
                if(pure){
                    memcpy(fields[0][j],w->pre+(size_t)j*width+first,64);
                    for(int x=0;x<32;x++)fields[2][j][x]=(uint16_t)raw[first+x]<<8;
                }else NG_TILE_PREP(h->b+w->ri[j],raw,choice,w->pre+(size_t)j*width,
                        y,z,fp,0,first,rp,sp);
            }else{
                if(homogeneous){
                    memcpy(fields[0][j],w->pre+(size_t)j*width+first,64);
                    for(int x=0;x<32;x++)fields[2][j][x]=((uint16_t)raw[first+x]<<8)|11;
                }else NG_TILE_PREP(h->b+w->ri[j],raw,choice,w->pre+(size_t)j*width,
                        y,z,fp,w->fast,first,rp,sp);
            }
        }
        for(int f=0;f<4;f++)if(!(homogeneous||pure)||f==0||f==2)NG_TILE_TRANSPOSE(nl,fields[f][0],32,
                (uint16_t*)((uint8_t*)cols+offsets[f]),sizeof(*cols)/2,32);
        if(w->multi){
            NG_TILE_TRANSPOSE(nl,block_rows[0],32,block_w[0],32,32);
            if(pure)NG_TILE_BLOCKS(32,cols,NULL,NULL,w->prev,values[0],1,(const uint16_t(*)[32])block_w);
            else NG_TILE_BLOCKS(32,cols,NULL,NULL,w->prev,values[0],0,(const uint16_t(*)[32])block_w);
        }else if(homogeneous)
            NG_TILE_RECUR(32,cols,w->weights,w->feature,w->prev,values[0],first?2:1);
        else NG_TILE_RECUR(32,cols,w->weights,w->feature,w->prev,values[0],0);
        uint8_t*rows[32];for(int j=0;j<nl;j++)rows[j]=h->b+w->ri[j]+first;
        NG_TILE_PUBLISH(nl,(const uint8_t(*)[32])values,rows,32);
        for(int j=0;j<nl;j++)memcpy(w->output+w->offset[j]+first,rows[j],32);
    }
}
#undef NG_TILE_ATTR
#undef NG_TILE_TRANSPOSE
#undef NG_TILE_PUBLISH
#undef NG_TILE_RECUR
#undef NG_TILE_BLOCKS
#undef NG_TILE_PREP
#endif
