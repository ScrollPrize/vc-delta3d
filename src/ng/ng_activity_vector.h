#define NG_ACAT_(a,b) a##b
#define NG_ACAT(a,b) NG_ACAT_(a,b)
NG_AATTR static inline NG_AV NG_ACAT(NG_ANAME,_strided)(const uint8_t*e,size_t ri,size_t rp,size_t sp){
  const uint8_t*n=e+ri-rp,*u=e+ri-sp;
#define VCN_ACT_LOAD(q) NG_ALOAD(q)
  NG_AV a=NG_ASHIFT(NG_AADD(VCN_ACT_LOAD(n),VCN_ACT_LOAD(u)),1);
  a=NG_AADD(a,NG_AADD(VCN_ACT_LOAD(n-1),VCN_ACT_LOAD(n+1)));
  a=NG_AADD(a,NG_AADD(VCN_ACT_LOAD(u-1),VCN_ACT_LOAD(u+1)));
  a=NG_AADD(a,NG_AADD(VCN_ACT_LOAD(u-rp),VCN_ACT_LOAD(u+rp)));
  a=NG_AADD(a,NG_AADD(VCN_ACT_LOAD(n-rp),VCN_ACT_LOAD(u-sp)));
#undef VCN_ACT_LOAD
  return a;
}
NG_AATTR static inline NG_AV NG_ANAME(const uint8_t*e,size_t ri){
  return NG_ACAT(NG_ANAME,_strided)(e,ri,VCN_LC_RP,VCN_LC_SP);
}
#undef NG_ACAT
#undef NG_ACAT_
#undef NG_AATTR
#undef NG_AV
#undef NG_ANAME
#undef NG_ALOAD
#undef NG_AADD
#undef NG_ASHIFT
