/* Shared exact activity -> predictor bias / entropy class lookup.
 * Keep the complete lookup for noisy rows. For small activities, select
 * the two outputs with vector shuffles in place of indexed memory loads. */
typedef struct {
    uint32_t packed[VCN_LC_AMAX];
#ifdef NG_HAVE_WIDE_PRE
    uint16_t bias[64], group[64];
#endif
    uint8_t lo[16], hi[16], cls[16];
} ng_class_table;
#if VCN_HAVE_AVX2
static void ng_build_class_table(ng_class_table *table, const vcn_lc_par *model,
                                 const vcn_lc_par *entropy) {
    for (int i=0; i<VCN_LC_AMAX; ++i)
        table->packed[i]=(uint16_t)model->cb[model->lut[i]]|((uint32_t)entropy->lut[i]<<16);
    /* AVX2 byte shuffles address 16 entries per lane. */
    for (int i=0; i<16; ++i) {
        table->lo[i]=(uint8_t)table->packed[i];
        table->hi[i]=(uint8_t)(table->packed[i]>>8);
        table->cls[i]=(uint8_t)(table->packed[i]>>16);
    }
#ifdef NG_HAVE_WIDE_PRE
    /* A pair of 512-bit vectors holds 64 exact 16-bit results. */
    for (int i=0; i<64; ++i) {
        table->bias[i]=(uint16_t)table->packed[i];
        table->group[i]=(uint16_t)(table->packed[i]>>16);
    }
#endif
}
#endif
#if VCN_HAVE_AVX2
__attribute__((target("avx2"))) static void ng_bank_class_lookup(const uint8_t*e,size_t ri,const ng_class_table*table,uint16_t*restrict pre,uint8_t*restrict entropy_class){
    const __m256i zero=_mm256_setzero_si256(),mask=_mm256_set1_epi32(65535);
    for(int x=0;x<VCN_LC_D;x+=16){
        __m256i act=vcn_lc_activity16(e,ri+x);
        __m256i bias;
        __m128i cls;
        if(_mm256_testz_si256(act,_mm256_set1_epi16(-16))){
            __m128i ix=_mm_packus_epi16(_mm256_castsi256_si128(act),_mm256_extracti128_si256(act,1));
            __m128i lo=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)table->lo),ix);
            __m128i hi=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)table->hi),ix);
            bias=_mm256_set_m128i(_mm_unpackhi_epi8(lo,hi),_mm_unpacklo_epi8(lo,hi));
            cls=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)table->cls),ix);
        }else{
            /* Unpack and repack within each 128-bit half. */
            __m256i lo=_mm256_i32gather_epi32((const int*)table->packed,_mm256_unpacklo_epi16(act,zero),4);
            __m256i hi=_mm256_i32gather_epi32((const int*)table->packed,_mm256_unpackhi_epi16(act,zero),4);
            bias=_mm256_packus_epi32(_mm256_and_si256(lo,mask),_mm256_and_si256(hi,mask));
            __m256i group=_mm256_packus_epi32(_mm256_srli_epi32(lo,16),_mm256_srli_epi32(hi,16));
            cls=_mm_packus_epi16(_mm256_castsi256_si128(group),_mm256_extracti128_si256(group,1));
        }
        _mm_storeu_si128((__m128i*)(entropy_class+x),cls);
        __m256i sum=_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(pre+x)),bias);
        _mm256_storeu_si256((__m256i*)(pre+x),sum);
    }
}
#ifdef NG_HAVE_WIDE_PRE
__attribute__((target("avx512f,avx512bw"),always_inline)) static inline __m512i ng_bank_class_wide32(const uint8_t*e,size_t ri,const ng_class_table*table,__m512i pre,uint8_t*cls){
        __m512i a=vcn_lc_activity32(e,ri);
        if(!_mm512_cmp_epu16_mask(a,_mm512_set1_epi16(64),_MM_CMPINT_GE)){
            __m512i bias=_mm512_permutex2var_epi16(_mm512_loadu_si512(table->bias),a,
                                                  _mm512_loadu_si512(table->bias+32));
            __m512i group=_mm512_permutex2var_epi16(_mm512_loadu_si512(table->group),a,
                                                   _mm512_loadu_si512(table->group+32));
            _mm256_storeu_si256((__m256i*)cls,_mm512_cvtepi16_epi8(group));
            return _mm512_add_epi16(pre,bias);
        }
        __m512i lo=_mm512_i32gather_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(a)),table->packed,4);
        __m512i hi=_mm512_i32gather_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(a,1)),table->packed,4);
        __m512i bias=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(lo)),_mm512_cvtepi32_epi16(hi),1);
        _mm_storeu_si128((__m128i*)cls,_mm512_cvtepi32_epi8(_mm512_srli_epi32(lo,16)));
        _mm_storeu_si128((__m128i*)(cls+16),_mm512_cvtepi32_epi8(_mm512_srli_epi32(hi,16)));
        return _mm512_add_epi16(pre,bias);
}
__attribute__((target("avx512f,avx512bw"))) static void ng_bank_class_wide(const uint8_t*e,size_t ri,const ng_class_table*table,uint16_t*pre,uint8_t*cls){
    for(int x=0;x<VCN_LC_D;x+=32){
        _mm512_storeu_si512(pre+x,ng_bank_class_wide32(e,ri+x,table,_mm512_loadu_si512(pre+x),cls+x));
    }
}
#endif
#endif
