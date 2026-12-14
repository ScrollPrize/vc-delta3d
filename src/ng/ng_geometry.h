#pragma once
#include <stddef.h>
#include <stdint.h>
/* Fixed specializations use the same kernels as arbitrary geometry. */
#define NG_FIXED_SIZES(M) M(32) M(64) M(128) M(256)
/* Specialize row width and slice pitch, not depth: one shared instantiation
 * covers every valid Z extent. Cubes keep their original full specialization. */
#define NG_RECT_SIZES(M) M(32,32) M(64,64) M(128,128) M(256,256)
#ifndef NG_BLOCK_DIM
#define NG_BLOCK_DIM 128
#endif
/* Private, scoped kernel geometry. Public rectangular entrypoints save/restore
 * it on every path; each worker has independent state. No shape in global codec
 * metadata and no cross-call mutable shared state. */
typedef struct { int x,y,z; } ng_geometry;
static inline size_t ng_voxels(ng_geometry g) { return (size_t)g.x*g.y*g.z; }
static inline ng_geometry ng_cube(unsigned d) { return (ng_geometry){(int)d,(int)d,(int)d}; }
extern _Thread_local ng_geometry ng_current_geometry;
extern _Thread_local int ng_disable_avx512, ng_disable_avx2;
extern _Thread_local double ng_fit_intercept_weight;
int ng_geometry_valid(uint32_t x,uint32_t y,uint32_t z);
#ifdef NG_FIXED_GEOMETRY
#define NG_X NG_FIXED_GEOMETRY
#define NG_Y NG_FIXED_GEOMETRY
#define NG_Z NG_FIXED_GEOMETRY
#elif defined(NG_FIXED_X)
#define NG_X NG_FIXED_X
#define NG_Y NG_FIXED_Y
#define NG_Z (ng_current_geometry.z)
#else
#define NG_X (ng_current_geometry.x)
#define NG_Y (ng_current_geometry.y)
#define NG_Z (ng_current_geometry.z)
#endif
#define NG_N ((size_t)NG_X*NG_Y*NG_Z)
/* Independent ISA ceiling preserves all
 * fixed-size specializations and AVX2 kernels. Scoped per calling thread.
 * ng_disable_avx2 selects the plain C kernels, as on x86 without AVX2. */
static inline int ng_use_avx512(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return !ng_disable_avx512 && __builtin_cpu_supports("avx512f");
#else
    return 0;
#endif
}
