/*
 * vp_random.h - VectorPhile's random number generator (AVX2), written from scratch.
 *
 * Generator: Philox4x32-10 (Salmon, Moraes, Dror & Shaw, "Parallel random numbers: as easy as
 * 1, 2, 3", SC'11). It is counter based: block b of a stream is a pure function of (key, b), so
 *   - the same seed gives the same numbers on any number of threads,
 *   - a longer draw starts with exactly the values of a shorter one,
 *   - threads never share state.
 * vpr_selftest() checks it against the published known-answer vectors.
 *
 * One block = 8 counters = 32 words of 32 bits.
 */
#ifndef VP_RANDOM_H
#define VP_RANDOM_H

#include "vp_math.h"

#if defined(_MSC_VER) && !defined(__clang__)
#  pragma float_control(precise, on, push)
#  include <intrin.h>
#endif

#define VPR_WORDS 32
typedef struct { uint32_t key[2]; uint64_t ctr; } vpr_state;      /* ctr counts blocks */

/* 32x32 -> 64 bit products of all 8 lanes, split into high and low halves */
VPM_FN void vpr_mulhilo(__m256i a, __m256i m, __m256i *hi, __m256i *lo) {
    __m256i ev = _mm256_mul_epu32(a, m), od = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), m);
    *lo = _mm256_blend_epi32(ev, _mm256_slli_epi64(od, 32), 0xAA);
    *hi = _mm256_blend_epi32(_mm256_srli_epi64(ev, 32), od, 0xAA);
}
VPM_FN void vpr_block(const uint32_t key[2], uint64_t block, __m256i out[4]) {
    const __m256i M0 = _mm256_set1_epi32((int)0xD2511F53u), M1 = _mm256_set1_epi32((int)0xCD9E8D57u);
    uint64_t c = block * 8u;                                      /* low 3 bits are the lane, so no carry below */
    __m256i c0 = _mm256_add_epi32(_mm256_set1_epi32((int)(uint32_t)c), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256i c1 = _mm256_set1_epi32((int)(uint32_t)(c >> 32)), c2 = _mm256_setzero_si256(), c3 = c2;
    uint32_t k0 = key[0], k1 = key[1];
    int r;
    for (r = 0; r < 10; r++) {
        __m256i h0, l0, h1, l1;
        vpr_mulhilo(c0, M0, &h0, &l0);
        vpr_mulhilo(c2, M1, &h1, &l1);
        c0 = _mm256_xor_si256(_mm256_xor_si256(h1, c1), _mm256_set1_epi32((int)k0));
        c2 = _mm256_xor_si256(_mm256_xor_si256(h0, c3), _mm256_set1_epi32((int)k1));
        c1 = l1; c3 = l0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

/* uniform on [0, 1): 24 random bits, every value exact, never 1.0 */
VPM_FN __m256 vpr_u01(__m256i w) {
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(w, 8)), vF(5.9604644775390625e-08f));
}
/* Box-Muller. u1 in (0, 1] from 31 bits, so |z| reaches 6.55. The angle comes straight from the bits:
 * the top 2 give the quadrant, the other 30 an offset in [-pi/4, pi/4), so no range reduction is needed. */
VPM_FN void vpr_normal2(__m256i w1, __m256i w2, __m256 *z0, __m256 *z1) {
    __m256 u = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(w1, 1), vI(1))), vF(4.656612873077393e-10f));
    __m256 rad = _mm256_sqrt_ps(_mm256_mul_ps(vF(-2.0f), vpm_log(u)));
    __m256 r = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_slli_epi32(w2, 2)), vF(3.6572951981930487e-10f));  /* (pi/2) 2^-32 */
    __m256 z = _mm256_mul_ps(r, r), s = vpm_sin_poly(r, z), c = vpm_cos_poly(z);
    __m256 odd = _mm256_castsi256_ps(_mm256_slli_epi32(w2, 1));                    /* bit 30: swap sin and cos */
    __m256 neg = _mm256_and_ps(_mm256_castsi256_ps(w2), VPM_SIGNBIT);              /* bit 31: opposite point */
    __m256 a = _mm256_blendv_ps(c, vpm_neg(s), odd), b = _mm256_blendv_ps(s, c, odd);
    *z0 = _mm256_mul_ps(rad, _mm256_xor_ps(a, neg));
    *z1 = _mm256_mul_ps(rad, _mm256_xor_ps(b, neg));
}

/* Fill elements [start, end) of a draw that begins at st->ctr. start must be a multiple of 32. */
#define VPR_FILL(NAME, BODY)                                                                       \
static void NAME(const vpr_state *st, float *dst, ptrdiff_t start, ptrdiff_t end, float p0, float p1) { \
    const __m256 v0 = _mm256_set1_ps(p0), v1 = _mm256_set1_ps(p1);                                  \
    ptrdiff_t i;                                                                                    \
    (void)v0; (void)v1;                                                                             \
    for (i = start; i < end; i += VPR_WORDS) {                                                      \
        __m256i w[4]; __m256 o0, o1, o2, o3;                                                        \
        vpr_block(st->key, st->ctr + (uint64_t)(i / VPR_WORDS), w);                                 \
        BODY                                                                                        \
        if (i + VPR_WORDS <= end) {                                                                 \
            _mm256_storeu_ps(dst + i,      o0); _mm256_storeu_ps(dst + i + 8,  o1);                 \
            _mm256_storeu_ps(dst + i + 16, o2); _mm256_storeu_ps(dst + i + 24, o3);                 \
        } else {                                                                                    \
            float t[VPR_WORDS]; ptrdiff_t k;                                                        \
            _mm256_storeu_ps(t, o0); _mm256_storeu_ps(t + 8, o1);                                   \
            _mm256_storeu_ps(t + 16, o2); _mm256_storeu_ps(t + 24, o3);                             \
            for (k = 0; i + k < end; k++) dst[i + k] = t[k];                                        \
        }                                                                                           \
    }                                                                                               \
}
/* lo + (hi - lo) u, p0 = lo, p1 = hi - lo. Rounding can land on hi, which half-open ranges exclude. */
#define VPR_UNI(W) _mm256_fmadd_ps(vpr_u01(W), v1, v0)
VPR_FILL(vpr_fill_uniform, o0 = VPR_UNI(w[0]); o1 = VPR_UNI(w[1]); o2 = VPR_UNI(w[2]); o3 = VPR_UNI(w[3]);)
/* mean + std z */
VPR_FILL(vpr_fill_normal,
    vpr_normal2(w[0], w[1], &o0, &o1); vpr_normal2(w[2], w[3], &o2, &o3);
    o0 = _mm256_fmadd_ps(o0, v1, v0); o1 = _mm256_fmadd_ps(o1, v1, v0);
    o2 = _mm256_fmadd_ps(o2, v1, v0); o3 = _mm256_fmadd_ps(o3, v1, v0);)
/* value p1 with probability p0, else 0 (dropout masks use p1 = 1/keep) */
#define VPR_BER(W) _mm256_and_ps(_mm256_cmp_ps(vpr_u01(W), v0, _CMP_LT_OQ), v1)
VPR_FILL(vpr_fill_bernoulli, o0 = VPR_BER(w[0]); o1 = VPR_BER(w[1]); o2 = VPR_BER(w[2]); o3 = VPR_BER(w[3]);)

static uint64_t vpr_blocks_for(ptrdiff_t n) { return (uint64_t)((n + VPR_WORDS - 1) / VPR_WORDS); }

/* one-at-a-time 64-bit draws, for integers and shuffles */
typedef struct { vpr_state *st; uint64_t buf[VPR_WORDS / 2]; int pos; } vpr_stream;
static void vpr_stream_open(vpr_stream *s, vpr_state *st) { s->st = st; s->pos = VPR_WORDS / 2; }
static uint64_t vpr_next64(vpr_stream *s) {
    if (s->pos == VPR_WORDS / 2) {
        __m256i w[4]; int i;
        vpr_block(s->st->key, s->st->ctr++, w);
        for (i = 0; i < 4; i++) _mm256_storeu_si256((__m256i*)(s->buf + 4 * i), w[i]);
        s->pos = 0;
    }
    return s->buf[s->pos++];
}
static uint64_t vpr_mulhi64(uint64_t a, uint64_t b, uint64_t *lo) {
#if defined(_MSC_VER) && !defined(__clang__)
    uint64_t hi; *lo = _umul128(a, b, &hi); return hi;
#else
    unsigned __int128 p = (unsigned __int128)a * b; *lo = (uint64_t)p; return (uint64_t)(p >> 64);
#endif
}
/* unbiased integer in [0, range), Lemire's method; range 0 means the full 64 bits */
static uint64_t vpr_below(vpr_stream *s, uint64_t range) {
    uint64_t lo, hi;
    if (range == 0) return vpr_next64(s);
    hi = vpr_mulhi64(vpr_next64(s), range, &lo);
    if (lo < range) {
        uint64_t t = (0 - range) % range;
        while (lo < t) hi = vpr_mulhi64(vpr_next64(s), range, &lo);
    }
    return hi;
}
static double vpr_double(vpr_stream *s) { return (double)(vpr_next64(s) >> 11) * (1.0 / 9007199254740992.0); }

/* 0 if the generator reproduces Random123's philox4x32-10 known-answer vectors */
static int vpr_selftest(void) {
    static const uint32_t kat[3][10] = {
        {0,0,0,0, 0,0, 0x6627e8d5u,0xe169c58du,0xbc57ac4cu,0x9b00dbd8u},
        {0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu, 0xffffffffu,0xffffffffu, 0x408f276du,0x41c83b0eu,0xa20bc7c6u,0x6d5451fdu},
        {0x243f6a88u,0x85a308d3u,0x13198a2eu,0x03707344u, 0xa4093822u,0x299f31d0u, 0xd16cfe09u,0x94fdccebu,0x5001e420u,0x24126ea1u}};
    int t, r, bad = 0;
    for (t = 0; t < 3; t++) {                                     /* scalar rounds, all four counter words free */
        uint32_t c0 = kat[t][0], c1 = kat[t][1], c2 = kat[t][2], c3 = kat[t][3], k0 = kat[t][4], k1 = kat[t][5];
        for (r = 0; r < 10; r++) {
            uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
            uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
            c1 = (uint32_t)p1; c3 = (uint32_t)p0; c0 = n0; c2 = n2;
            k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
        }
        bad += c0 != kat[t][6] || c1 != kat[t][7] || c2 != kat[t][8] || c3 != kat[t][9];
    }
    for (t = 0; t < 64; t++) {                                    /* the vector code against the scalar rounds */
        uint32_t key[2]; uint64_t blk = ((uint64_t)t << 27) + (uint64_t)t * 977u; __m256i w[4]; uint32_t v[4][8]; int l;
        key[0] = 0x12345678u + (uint32_t)t * 7919u; key[1] = 0x9abcdef0u ^ ((uint32_t)t * 104729u);
        vpr_block(key, blk, w);
        for (l = 0; l < 4; l++) _mm256_storeu_si256((__m256i*)v[l], w[l]);
        for (l = 0; l < 8; l++) {
            uint64_t c = blk * 8u + (uint64_t)l;
            uint32_t c0 = (uint32_t)c, c1 = (uint32_t)(c >> 32), c2 = 0, c3 = 0, k0 = key[0], k1 = key[1];
            for (r = 0; r < 10; r++) {
                uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
                uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
                c1 = (uint32_t)p1; c3 = (uint32_t)p0; c0 = n0; c2 = n2;
                k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
            }
            bad += c0 != v[0][l] || c1 != v[1][l] || c2 != v[2][l] || c3 != v[3][l];
        }
    }
    return bad;
}

#if defined(_MSC_VER) && !defined(__clang__)
#  pragma float_control(pop)
#endif
#endif /* VP_RANDOM_H */
