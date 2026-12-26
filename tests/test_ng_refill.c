/* SPDX-License-Identifier: MIT
 * Standalone test of the internal 32-state rANS symbol reader.
 * Upstream https://github.com/ScrollPrize/vc-delta3d (see its LICENSE).
 * No external data, libraries, or serialized frames are required.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define NG_FIXED_GEOMETRY 128
#include "ng_kernel_decode.h"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { LANES = 32, STEPS = 37, MAX_N = LANES * STEPS, CLASSES = 3 };
static uint32_t table[CLASSES * 4096];
static unsigned masks[8], tails[4], streams, groups, symbols;

#if VCN_HAVE_NEON
#define READER vcn_lc_syms_neon
#define READER_TAG "SIMD128"
#else
#define READER vcn_lc_syms_c
#define READER_TAG "scalar"
#endif

static unsigned words(unsigned mask) {
    unsigned count = 0;
    for (unsigned i = 0; i < 4; ++i) count += (mask >> i) & 1u;
    return count;
}

/* Encode with integer division, independently of the reciprocal encoder.
 * A dense class consumes exactly eight bits per symbol. A singleton
 * class leaves the state unchanged. A skewed binary class exercises
 * frequencies 1 and M-1 in the longer streams. */
static void exercise(unsigned tb, unsigned group, unsigned mask, unsigned extra, unsigned steps) {
    const unsigned M = 1u << tb, n = steps * LANES;
    unsigned freq[CLASSES][256] = {{0}}, base[CLASSES][256];
    uint8_t header[CLASSES * 512], cl[MAX_N], src[MAX_N], payload[2 * MAX_N];
    uint8_t emitted[MAX_N / 4] = {0}, scalar[MAX_N], vector[MAX_N], whole[MAX_N];
    uint32_t previous[STEPS][LANES];
    unsigned after[STEPS];
    for (unsigned j = 0; j < 256; ++j) freq[0][j] = M / 256;
    freq[1][213] = M;
    freq[2][0] = 1;
    freq[2][42] = M - 1;
    for (unsigned c = 0; c < CLASSES; ++c) {
        unsigned sum = 0;
        for (unsigned j = 0; j < 256; ++j) {
            base[c][j] = sum;
            sum += freq[c][j];
            vcn_wr16(header + 2 * (256 * c + j), freq[c][j]);
        }
        REQUIRE(sum == M);
    }
    const uint8_t *head = header;
    REQUIRE(!vcn_lc_read_tables(&head, header + sizeof header, table, CLASSES, M));
    REQUIRE(head == header + sizeof header);

    for (unsigned i = 0; i < n; ++i) {
        /* Each lane starts at 2^15. Uniform coding first raises it to
         * at least 2^23, so a second uniform symbol emits one word.
         * A singleton leaves the state untouched. Two extra uniform
         * steps supply another 32 words behind the chosen group. */
        unsigned c = 0;
        if (steps != STEPS && i < LANES) {
            const unsigned first = 4 * group;
            c = 1;
            if (i / 4 == group && ((mask >> (i % 4)) & 1u)) c = 0;
            if (i >= first + 4 && i < first + 4 + extra) c = 0;
        }
        if (steps == STEPS) c = (i / 7 + i / LANES + i * 5) % CLASSES;
        cl[i] = (uint8_t)c;
        src[i] = c == 1 ? 213 : c == 2 ? (i % 5 ? 42 : 0) : (uint8_t)(73 * i + 19 * tb);
    }

    uint32_t state[LANES];
    for (unsigned i = 0; i < LANES; ++i) state[i] = VCN_LC_RL;
    unsigned pos = sizeof payload;
    for (unsigned i = n; i-- > 0;) {
        if (i % LANES == LANES - 1) {
            memcpy(previous[i / LANES], state, sizeof state);
            after[i / LANES] = pos;
        }
        unsigned lane = i % LANES, f = freq[cl[i]][src[i]];
        uint32_t x = state[lane];
        REQUIRE(f != 0);
        if (x >= ((VCN_LC_RL >> tb) << 16) * f) {
            pos -= 2;
            payload[pos] = (uint8_t)x;
            payload[pos + 1] = (uint8_t)(x >> 8);
            x >>= 16;
            emitted[i / 4] |= (uint8_t)(1u << (i % 4));
        }
        state[lane] = (x / f) * M + base[cl[i]][src[i]] + x % f;
        REQUIRE(state[lane] >= VCN_LC_RL && state[lane] < (1u << 31));
    }
    if (steps != STEPS) {
        unsigned len = sizeof payload - pos;
        for (unsigned h = 0; h < group; ++h) REQUIRE(emitted[h] == 0);
        REQUIRE(emitted[group] == mask);
        REQUIRE(len == 2 * (words(mask) + extra + (steps == 4 ? LANES : 0)));
        if (len >= 8) masks[group] |= 1u << mask;
        else tails[len / 2] |= 1u << mask;
    }
    vcn_lc_dec a = {0};
    a.T = table; a.tb = (int)tb; a.p = payload + pos; a.end = payload + sizeof payload;
    memcpy(a.S, state, sizeof state);
    vcn_lc_dec b = a, all = a;
    READER((int)n, cl, &all, whole);
    REQUIRE(!memcmp(whole, src, n) && !all.over && all.p == all.end);
    for (unsigned r = 0; r < steps; ++r) {
        unsigned i = r * LANES;
        vcn_lc_syms_c(LANES, cl + i, &a, scalar + i);
        READER(LANES, cl + i, &b, vector + i);
        REQUIRE(!memcmp(scalar + i, src + i, LANES));
        REQUIRE(!memcmp(vector + i, src + i, LANES));
        REQUIRE(!memcmp(a.S, previous[r], sizeof state) && !memcmp(a.S, b.S, sizeof state));
        REQUIRE(a.p == payload + after[r] && a.p == b.p && !a.over && !b.over);
        ++groups;
    }
    REQUIRE(a.p == a.end && !memcmp(all.S, a.S, sizeof state));
    for (unsigned j = 0; j < LANES; ++j) REQUIRE(a.S[j] == VCN_LC_RL);
    symbols += n; ++streams;
}

int main(void) {
    for (unsigned tb = 10; tb <= 12; ++tb) {
        memset(masks, 0, sizeof masks);
        memset(tails, 0, sizeof tails);
        for (unsigned h = 0; h < 8; ++h) for (unsigned m = 0; m < 16; ++m) {
            exercise(tb, h, m, 0, 4);
            exercise(tb, h, m, 0, 2);
            /* Remaining words may also belong to a later group. */
            if (h < 7) for (unsigned extra = 1; extra <= 3; ++extra)
                if (words(m) + extra < 4) exercise(tb, h, m, extra, 2);
        }
        for (unsigned h = 0; h < 8; ++h) REQUIRE(masks[h] == 0xffffu);
        for (unsigned r = 0; r < 4; ++r) for (unsigned m = 0; m < 16; ++m)
            REQUIRE(((tails[r] >> m) & 1u) == (words(m) <= r));
        exercise(tb, 0, 0, 0, STEPS);
    }
    printf("reader=%s streams=%u groups32=%u symbols=%u tail_masks=%04x/%04x/%04x/%04x\n",
           READER_TAG, streams, groups, symbols, tails[0], tails[1], tails[2], tails[3]);
    return 0;
}
