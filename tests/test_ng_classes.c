/* SPDX-License-Identifier: MIT
 * Exercise VC-Delta3D's internal NEON classifier against a direct integer count.
 * Upstream https://github.com/ScrollPrize/vc-delta3d (see its LICENSE).
 * Build separately, without linking the codec.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ng_geometry.h"
#include "residual_bridge.h"
#include "ng_kernel_decode.h"
#include "ng_causal_state.h"
#include "ng_bank_reconstruct.h"

#if !VCN_HAVE_NEON
int main(void) { puts("NEON classifier unavailable"); return 77; }
#else
_Thread_local ng_geometry ng_current_geometry;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { MAX_W = 256, MAX_A = 12 * 255 };
static uint8_t input[3 * (MAX_W + 8) * (MAX_W + 8)], seen[2][MAX_A + 1];
static unsigned counts[2], lanes, wrap_up, wrap_down, above_table;
static unsigned seed = 1729;

static unsigned next(void) { return seed = 1664525u * seed + 1013904223u; }

static void params(vcn_lc_par *p, int k, int cut, int mode) {
    static const int bias[] = {-32768, 32767, -1, 1, 0, 255, -256, 1579};
    p->K = k;
    for (int j = 0; j < k; ++j) p->cb[j] = bias[(mode + j) % 8];
    for (int j = 0; j < k - 1; ++j) {
        const int t[] = {cut - 1, cut, j ? 0 : cut, j % 3 ? cut - 2 : 0,
                         254, 255, 256, VCN_LC_AMAX - 1, 0, (int)(next() % cut)};
        p->thr[j] = (uint16_t)t[mode];
    }
    vcn_lc_mklut(p);
}

/* Select independent centers four columns apart. Each of the first two
 * taps has weight two, and eight taps have unit weight. This constructs
 * any byte-input activity from 0 through 3060 without touching other centers. */
static void set_activity(size_t i, unsigned a) {
    const size_t r = VCN_LC_RP, s = VCN_LC_SP;
    const size_t taps[] = {i-r, i-s, i-r-1, i-r+1, i-s-1, i-s+1, i-s-r, i-s+r, i-2*r, i-2*s};
    for (int j = 0; j < 10; ++j) {
        unsigned weight = j < 2 ? 2 : 1, value = a / weight;
        if (value > 255) value = 255;
        input[taps[j]] = (uint8_t)value;
        a -= value * weight;
    }
    CHECK(a == 0);
}

static unsigned count(const vcn_lc_par *p, unsigned a) {
    unsigned c = 0;
    for (int j = 0; j < p->K - 1; ++j) c += a > p->thr[j];
    return c;
}

static void compare(const vcn_lc_par *p, const vcn_lc_par *q, int sweep) {
    const size_t r = VCN_LC_RP, s = VCN_LC_SP, start = 2*s + 3*r + 4;
    uint8_t classes[MAX_W];
    uint16_t before[MAX_W], after[MAX_W];
    const int small = count(p, 32) == (unsigned)p->K-1 && count(q, 64) == (unsigned)q->K-1;
    unsigned t = 0;
    do {
        for (int x = 0; x < VCN_LC_D; x += 4) {
            unsigned a = sweep ? (t <= MAX_A ? t++ : 0) : (next() >> 8) % 300;
            set_activity(start + x, a);
        }
        for (int x = 0; x < VCN_LC_D; ++x)
            before[x] = after[x] = x % 3 == 0 ? 0 : x % 3 == 1 ? UINT16_MAX : (uint16_t)next();
        ng_cls2_neon(input, start, p, after, q, classes);
        ++counts[small];
        for (int x = 0; x < VCN_LC_D; ++x) {
            size_t i = start + x;
            unsigned a = 2*input[i-r] + 2*input[i-s] + input[i-r-1] + input[i-r+1]
                       + input[i-s-1] + input[i-s+1] + input[i-s-r] + input[i-s+r]
                       + input[i-2*r] + input[i-2*s];
            int sum = (int)before[x] + p->cb[count(p, a)];
            CHECK(after[x] == (uint16_t)sum && classes[x] == count(q, a));
            seen[small][a] = 1;
            wrap_up += sum > 65535;
            wrap_down += sum < 0;
            above_table += a >= VCN_LC_AMAX;
            ++lanes;
        }
    } while (sweep && t <= MAX_A);
}

int main(void) {
    vcn_lc_par p = {0}, q = {0};
    for (int width = 32; width <= MAX_W; width *= 2) {
#ifdef NG_FIXED_GEOMETRY
        if (width != NG_FIXED_GEOMETRY) continue;
#endif
        ng_current_geometry = (ng_geometry){width, width, width};
        for (int i = 1; i <= 16; ++i) for (int j = 1; j <= 16; ++j)
            for (int mode = 0; mode < 10; ++mode) {
                params(&p, i, 32, mode);
                params(&q, j, 64, (mode + i + j) % 10);
                compare(&p, &q, 0);
            }
        /* Exercise both cutoffs independently and together, including
         * single-class tables, ties, and unordered thresholds. */
        const int modes[][2] = {{0,0},{0,1},{1,0},{1,1},{2,3},{3,2},{4,5},{5,6},{7,7},{8,9}};
        for (int k = 0; k < 10; ++k) {
            params(&p, 16, 32, modes[k][0]);
            params(&q, 16, 64, modes[k][1]);
            compare(&p, &q, 1);
        }
        params(&p, 1, 32, 0);
        params(&q, 1, 64, 0);
        compare(&p, &q, 1);
    }
    for (unsigned i = 0; i <= MAX_A; ++i) CHECK(seen[0][i] && seen[1][i]);
    CHECK(wrap_up && wrap_down && above_table);
    printf("lanes=%u small_rows=%u other_rows=%u wrap_up=%u wrap_down=%u large_activity=%u\n",
           lanes, counts[1], counts[0], wrap_up, wrap_down, above_table);
    return 0;
}
#endif
