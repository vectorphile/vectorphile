/* WebP: VP8 key frames (RFC 6386) and WebP lossless, VP8L (RFC 9649), included by vp_img.c.
 * The arithmetic (inverse transforms, loop filters, "fancy" chroma upsampling, fixed-point YUV to RGB) is that of the reference
 * decoder, so pixels equal libwebp's. All input is untrusted: every read is bounds-checked and errors are returned as text. */
#include "vp_webp_tables.h"

/* ------------------------------------------------------------------ VP8: boolean decoder */
typedef struct { const uint8_t *p, *e; uint64_t v; uint32_t r; int bits, eof; } Bool;
static __declspec(noinline) void wb_load(Bool *b) {
    if (b->e - b->p >= 8) { uint64_t x; memcpy(&x, b->p, 8); b->v = _byteswap_uint64(x) >> 8 | b->v << 56; b->bits += 56; b->p += 7; }
    else if (b->p < b->e) { b->bits += 8; b->v = *b->p++ | b->v << 8; }
    else if (!b->eof) { b->v <<= 8; b->bits += 8; b->eof = 1; }
    else b->bits = 0;
}
static void wb_init(Bool *b, const uint8_t *p, size_t n) { b->p = p; b->e = p + n; b->v = 0; b->r = 254; b->bits = -8; b->eof = 0; wb_load(b); }
static __forceinline int wb_bit(Bool *b, int prob) {
    uint32_t r = b->r, split = (r * (uint32_t)prob) >> 8, val; int bit, sh;
    if (b->bits < 0) wb_load(b);
    val = (uint32_t)(b->v >> b->bits);
    bit = val > split;
    if (bit) { r -= split; b->v -= (uint64_t)(split + 1) << b->bits; } else r = split + 1;
    sh = (int)_lzcnt_u32(r) - 24;
    b->bits -= sh; b->r = (r << sh) - 1;
    return bit;
}
static __forceinline int wb_sign(Bool *b, int v) {
    uint32_t split = b->r >> 1, val; int32_t m;
    if (b->bits < 0) wb_load(b);
    val = (uint32_t)(b->v >> b->bits);
    m = (int32_t)(split - val) >> 31;
    b->v -= (uint64_t)((split + 1) & (uint32_t)m) << b->bits;
    b->bits -= 1; b->r += (uint32_t)m; b->r |= 1;
    return (v ^ m) - m;
}
static int wb_val(Bool *b, int n) { int v = 0; while (n-- > 0) v |= wb_bit(b, 128) << n; return v; }
static int wb_sval(Bool *b, int n) { int v = wb_val(b, n); return wb_val(b, 1) ? -v : v; }
static int wb_opt(Bool *b, int n) { return wb_val(b, 1) ? wb_sval(b, n) : 0; }

/* ------------------------------------------------------------------ VP8: coefficients */
static const uint8_t WZZ[16] = {0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15}, WBAND[17] = {0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0};
static const uint8_t WCAT[4][12] = {{173, 148, 140, 0}, {176, 155, 140, 135, 0}, {180, 157, 141, 134, 130, 0}, {254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129, 0}};
typedef uint8_t WProb[17][3][11];                                        /* by coefficient position */
static int wb_large(Bool *b, const uint8_t *p) {
    int v;
    if (!wb_bit(b, p[3])) return !wb_bit(b, p[4]) ? 2 : 3 + wb_bit(b, p[5]);
    if (!wb_bit(b, p[6])) {
        if (!wb_bit(b, p[7])) return 5 + wb_bit(b, 159);
        v = 7 + 2 * wb_bit(b, 165); return v + wb_bit(b, 145);
    } else {
        int c = 2 * wb_bit(b, p[8]); const uint8_t *t; c += wb_bit(b, p[9 + (c >> 1)]);
        for (v = 0, t = WCAT[c]; *t; t++) v += v + wb_bit(b, *t);
        return v + 3 + (8 << c);
    }
}
static int wb_coeffs(Bool *b, WProb *pr, int ctx, const int *dq, int n, int16_t *o) {   /* last non-zero position + 1 */
    const uint8_t *p = (*pr)[n][ctx];
    for (; n < 16; n++) {
        int v;
        if (!wb_bit(b, p[0])) return n;
        while (!wb_bit(b, p[1])) { p = (*pr)[++n][0]; if (n == 16) return 16; }
        if (!wb_bit(b, p[2])) { v = 1; p = (*pr)[n + 1][1]; } else { v = wb_large(b, p); p = (*pr)[n + 1][2]; }
        o[WZZ[n]] = (int16_t)(wb_sign(b, v) * dq[n > 0]);
    }
    return 16;
}
static void w_wht(const int16_t *in, int16_t *o) {
    int t[16], i;
    for (i = 0; i < 4; i++) { int a0 = in[i] + in[12 + i], a1 = in[4 + i] + in[8 + i], a2 = in[4 + i] - in[8 + i], a3 = in[i] - in[12 + i];
        t[i] = a0 + a1; t[8 + i] = a0 - a1; t[4 + i] = a3 + a2; t[12 + i] = a3 - a2; }
    for (i = 0; i < 4; i++, o += 64) { int dc = t[i * 4] + 3, a0 = dc + t[3 + i * 4], a1 = t[1 + i * 4] + t[2 + i * 4], a2 = t[1 + i * 4] - t[2 + i * 4], a3 = dc - t[3 + i * 4];
        o[0] = (int16_t)((a0 + a1) >> 3); o[16] = (int16_t)((a3 + a2) >> 3); o[32] = (int16_t)((a0 - a1) >> 3); o[48] = (int16_t)((a3 - a2) >> 3); }
}
#define WT4(a, b, c, d) { __m128i x0 = _mm_unpacklo_epi32(a, b), x1 = _mm_unpackhi_epi32(a, b), x2 = _mm_unpacklo_epi32(c, d), x3 = _mm_unpackhi_epi32(c, d); \
    a = _mm_unpacklo_epi64(x0, x2); b = _mm_unpackhi_epi64(x0, x2); c = _mm_unpacklo_epi64(x1, x3); d = _mm_unpackhi_epi64(x1, x3); }
#define WM1(a) _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(a, _mm_set1_epi32(20091)), 16), a)
#define WM2(a) _mm_srai_epi32(_mm_mullo_epi32(a, _mm_set1_epi32(35468)), 16)
static void w_idct(const int16_t *in, uint8_t *o, Py_ssize_t st, int code) {
    __m128i d0, d1, z = _mm_setzero_si128(), px, py; int k, y;
    if (code == 1) { d0 = d1 = _mm_set1_epi16((int16_t)((in[0] + 4) >> 3)); }
    else {
        __m128i r[4];
        for (k = 0; k < 4; k++) r[k] = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i*)(in + 4 * k)));
        for (k = 0; k < 2; k++) {
            __m128i a, b, c, d;
            if (k) r[0] = _mm_add_epi32(r[0], _mm_set1_epi32(4));
            a = _mm_add_epi32(r[0], r[2]); b = _mm_sub_epi32(r[0], r[2]);
            c = _mm_sub_epi32(WM2(r[1]), WM1(r[3])); d = _mm_add_epi32(WM1(r[1]), WM2(r[3]));
            r[0] = _mm_add_epi32(a, d); r[1] = _mm_add_epi32(b, c); r[2] = _mm_sub_epi32(b, c); r[3] = _mm_sub_epi32(a, d);
            WT4(r[0], r[1], r[2], r[3])
        }
        for (k = 0; k < 4; k++) r[k] = _mm_srai_epi32(r[k], 3);
        d0 = _mm_packs_epi32(r[0], r[1]); d1 = _mm_packs_epi32(r[2], r[3]);
    }
#define WLD(q) _mm_cvtsi32_si128(*(const int*)(q))
    px = _mm_unpacklo_epi8(_mm_unpacklo_epi32(WLD(o), WLD(o + st)), z); py = _mm_unpacklo_epi8(_mm_unpacklo_epi32(WLD(o + 2 * st), WLD(o + 3 * st)), z);
    px = _mm_packus_epi16(_mm_adds_epi16(px, d0), _mm_adds_epi16(py, d1));
    for (y = 0; y < 4; y++, o += st, px = _mm_srli_si128(px, 4)) { int v = _mm_cvtsi128_si32(px); memcpy(o, &v, 4); }
}

/* ------------------------------------------------------------------ VP8: prediction */
enum { W_DC, W_TM, W_VE, W_HE, W_RD, W_VR, W_LD, W_VL, W_HD, W_HU };
static void w_pred(uint8_t *d, Py_ssize_t st, int n, int mode, int left, int top) {     /* 16x16 luma, 8x8 chroma */
    const uint8_t *t = d - st; int x, y, s = 0;
    if (mode == W_VE) for (y = 0; y < n; y++) memcpy(d + y * st, t, (size_t)n);
    else if (mode == W_HE) for (y = 0; y < n; y++) memset(d + y * st, d[y * st - 1], (size_t)n);
    else if (mode == W_TM) {
        __m256i tt = _mm256_cvtepu8_epi16(n == 16 ? _mm_loadu_si128((const __m128i*)t) : _mm_loadl_epi64((const __m128i*)t));
        int c = t[-1];
        for (y = 0; y < n; y++) {
            __m256i v = _mm256_add_epi16(tt, _mm256_set1_epi16((int16_t)(d[y * st - 1] - c)));
            __m128i q = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            if (n == 16) _mm_storeu_si128((__m128i*)(d + y * st), q); else _mm_storel_epi64((__m128i*)(d + y * st), q);
        }
    } else {
        int sh = n == 16 ? 4 : 3;
        if (top) for (x = 0; x < n; x++) s += t[x];
        if (left) for (y = 0; y < n; y++) s += d[y * st - 1];
        s = top && left ? (s + n) >> (sh + 1) : top || left ? (s + n / 2) >> sh : 128;
        for (y = 0; y < n; y++) memset(d + y * st, s, (size_t)n);
    }
}
#define A3(a, b, c) (uint8_t)(((a) + 2 * (b) + (c) + 2) >> 2)
#define A2(a, b) (uint8_t)(((a) + (b) + 1) >> 1)
#define D(x, y) d[(x) + (y) * st]
static void w_pred4(uint8_t *d, Py_ssize_t st, int mode, const uint8_t *e) {            /* e: L K J I X A B C D E F G H */
    const int L = e[0], K = e[1], J = e[2], I = e[3], X = e[4], A = e[5], B = e[6], C = e[7], Q = e[8], E = e[9], F = e[10], G = e[11], H = e[12]; int x, y;
    switch (mode) {
    case W_DC: x = (A + B + C + Q + I + J + K + L + 4) >> 3; for (y = 0; y < 4; y++) memset(d + y * st, x, 4); break;
    case W_TM: for (y = 0; y < 4; y++) for (x = 0; x < 4; x++) D(x, y) = clamp8(e[3 - y] + e[5 + x] - X); break;
    case W_VE: { uint8_t v[4]; v[0] = A3(X, A, B); v[1] = A3(A, B, C); v[2] = A3(B, C, Q); v[3] = A3(C, Q, E); for (y = 0; y < 4; y++) memcpy(d + y * st, v, 4); break; }
    case W_HE: memset(d, A3(X, I, J), 4); memset(d + st, A3(I, J, K), 4); memset(d + 2 * st, A3(J, K, L), 4); memset(d + 3 * st, A3(K, L, L), 4); break;
    case W_RD: D(0, 3) = A3(J, K, L); D(1, 3) = D(0, 2) = A3(I, J, K); D(2, 3) = D(1, 2) = D(0, 1) = A3(X, I, J); D(3, 3) = D(2, 2) = D(1, 1) = D(0, 0) = A3(A, X, I);
        D(3, 2) = D(2, 1) = D(1, 0) = A3(B, A, X); D(3, 1) = D(2, 0) = A3(C, B, A); D(3, 0) = A3(Q, C, B); break;
    case W_LD: D(0, 0) = A3(A, B, C); D(1, 0) = D(0, 1) = A3(B, C, Q); D(2, 0) = D(1, 1) = D(0, 2) = A3(C, Q, E); D(3, 0) = D(2, 1) = D(1, 2) = D(0, 3) = A3(Q, E, F);
        D(3, 1) = D(2, 2) = D(1, 3) = A3(E, F, G); D(3, 2) = D(2, 3) = A3(F, G, H); D(3, 3) = A3(G, H, H); break;
    case W_VR: D(0, 0) = D(1, 2) = A2(X, A); D(1, 0) = D(2, 2) = A2(A, B); D(2, 0) = D(3, 2) = A2(B, C); D(3, 0) = A2(C, Q); D(0, 3) = A3(K, J, I); D(0, 2) = A3(J, I, X);
        D(0, 1) = D(1, 3) = A3(I, X, A); D(1, 1) = D(2, 3) = A3(X, A, B); D(2, 1) = D(3, 3) = A3(A, B, C); D(3, 1) = A3(B, C, Q); break;
    case W_VL: D(0, 0) = A2(A, B); D(1, 0) = D(0, 2) = A2(B, C); D(2, 0) = D(1, 2) = A2(C, Q); D(3, 0) = D(2, 2) = A2(Q, E); D(0, 1) = A3(A, B, C);
        D(1, 1) = D(0, 3) = A3(B, C, Q); D(2, 1) = D(1, 3) = A3(C, Q, E); D(3, 1) = D(2, 3) = A3(Q, E, F); D(3, 2) = A3(E, F, G); D(3, 3) = A3(F, G, H); break;
    case W_HU: D(0, 0) = A2(I, J); D(2, 0) = D(0, 1) = A2(J, K); D(2, 1) = D(0, 2) = A2(K, L); D(1, 0) = A3(I, J, K); D(3, 0) = D(1, 1) = A3(J, K, L);
        D(3, 1) = D(1, 2) = A3(K, L, L); D(3, 2) = D(2, 2) = D(0, 3) = D(1, 3) = D(2, 3) = D(3, 3) = (uint8_t)L; break;
    default: D(0, 0) = D(2, 1) = A2(I, X); D(0, 1) = D(2, 2) = A2(J, I); D(0, 2) = D(2, 3) = A2(K, J); D(0, 3) = A2(L, K); D(3, 0) = A3(A, B, C); D(2, 0) = A3(X, A, B);
        D(1, 0) = D(3, 1) = A3(I, X, A); D(1, 1) = D(3, 2) = A3(J, I, X); D(1, 2) = D(3, 3) = A3(K, J, I); D(1, 3) = A3(L, K, J);
    }
}
#undef D

/* ------------------------------------------------------------------ VP8: loop filter, 16 pixels at a time; v = p3 p2 p1 p0 q0 q1 q2 q3 */
#define WAD(a, b) _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
static __forceinline __m128i w_sra3(__m128i a) { __m128i z = _mm_setzero_si128(); return _mm_packs_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(z, a), 11), _mm_srai_epi16(_mm_unpackhi_epi8(z, a), 11)); }
static __forceinline __m128i w_le(__m128i a, __m128i t) { return _mm_cmpeq_epi8(_mm_subs_epu8(a, t), _mm_setzero_si128()); }
static __forceinline __m128i w_edge(const __m128i *v, int t) {           /* 4|p0-q0| + |p1-q1| <= 2t + 1 */
    __m128i a = WAD(v[3], v[4]), b = _mm_and_si128(_mm_srli_epi16(WAD(v[2], v[5]), 1), _mm_set1_epi8(127));
    return w_le(_mm_adds_epu8(_mm_adds_epu8(a, a), b), _mm_set1_epi8((char)t));
}
/* kind 0: simple; 1: macroblock edge; 2: inner edge */
static __forceinline void w_filter(__m128i *v, int kind, int t, int il, int hv) {
    const __m128i sg = _mm_set1_epi8(-128); __m128i m = w_edge(v, t), hev, p1, p0, q0, q1, d, a, a1, a2;
    if (kind) {
        __m128i i1 = _mm_max_epu8(WAD(v[2], v[3]), WAD(v[5], v[4])), i2 = _mm_max_epu8(_mm_max_epu8(WAD(v[0], v[1]), WAD(v[1], v[2])), _mm_max_epu8(WAD(v[7], v[6]), WAD(v[6], v[5])));
        m = _mm_and_si128(m, w_le(_mm_max_epu8(i1, i2), _mm_set1_epi8((char)il)));
        hev = _mm_xor_si128(w_le(i1, _mm_set1_epi8((char)hv)), _mm_set1_epi8(-1));
    } else hev = _mm_set1_epi8(-1);
    if (!_mm_movemask_epi8(m)) return;
    p1 = _mm_xor_si128(v[2], sg); p0 = _mm_xor_si128(v[3], sg); q0 = _mm_xor_si128(v[4], sg); q1 = _mm_xor_si128(v[5], sg);
    d = _mm_subs_epi8(q0, p0); a = _mm_subs_epi8(p1, q1);
    if (kind == 2) a = _mm_and_si128(a, hev);
    a = _mm_and_si128(_mm_adds_epi8(_mm_adds_epi8(_mm_adds_epi8(a, d), d), d), m);
    if (kind == 1) {
        __m128i b = _mm_andnot_si128(hev, a), z = _mm_setzero_si128(), k9 = _mm_set1_epi16(9), r = _mm_set1_epi16(63), lo, hi, sl, sh, p2 = _mm_xor_si128(v[1], sg), q2 = _mm_xor_si128(v[6], sg), x;
        a = _mm_and_si128(a, hev);
        lo = _mm_mullo_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(z, b), 8), k9); hi = _mm_mullo_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(z, b), 8), k9);
        sl = _mm_add_epi16(lo, r); sh = _mm_add_epi16(hi, r);
        x = _mm_packs_epi16(_mm_srai_epi16(sl, 7), _mm_srai_epi16(sh, 7)); p2 = _mm_adds_epi8(p2, x); q2 = _mm_subs_epi8(q2, x);
        sl = _mm_add_epi16(sl, lo); sh = _mm_add_epi16(sh, hi);
        x = _mm_packs_epi16(_mm_srai_epi16(sl, 7), _mm_srai_epi16(sh, 7)); p1 = _mm_adds_epi8(p1, x); q1 = _mm_subs_epi8(q1, x);
        sl = _mm_add_epi16(sl, lo); sh = _mm_add_epi16(sh, hi);
        x = _mm_packs_epi16(_mm_srai_epi16(sl, 7), _mm_srai_epi16(sh, 7)); p0 = _mm_adds_epi8(p0, x); q0 = _mm_subs_epi8(q0, x);
        v[1] = _mm_xor_si128(p2, sg); v[6] = _mm_xor_si128(q2, sg);
    }
    a1 = w_sra3(_mm_adds_epi8(a, _mm_set1_epi8(4))); a2 = w_sra3(_mm_adds_epi8(a, _mm_set1_epi8(3)));
    p0 = _mm_adds_epi8(p0, a2); q0 = _mm_subs_epi8(q0, a1);
    if (kind == 2) {                                                     /* (a1 + 1) >> 1 where the edge is smooth */
        __m128i a3 = _mm_sub_epi8(_mm_avg_epu8(_mm_xor_si128(a1, sg), _mm_setzero_si128()), _mm_set1_epi8(64));
        a3 = _mm_andnot_si128(hev, a3); p1 = _mm_adds_epi8(p1, a3); q1 = _mm_subs_epi8(q1, a3);
    }
    if (kind) { v[2] = _mm_xor_si128(p1, sg); v[5] = _mm_xor_si128(q1, sg); }
    v[3] = _mm_xor_si128(p0, sg); v[4] = _mm_xor_si128(q0, sg);
}
static void w_vedge(uint8_t *p, Py_ssize_t st, int kind, int t, int il, int hv) {       /* edge between rows, 16 wide */
    __m128i v[8]; int i;
    for (i = 0; i < 8; i++) v[i] = _mm_loadu_si128((const __m128i*)(p + (i - 4) * st));
    w_filter(v, kind, t, il, hv);
    for (i = 1; i < 7; i++) _mm_storeu_si128((__m128i*)(p + (i - 4) * st), v[i]);
}
static void w_vedge_uv(uint8_t *a, uint8_t *b, Py_ssize_t st, int kind, int t, int il, int hv) {
    __m128i v[8]; int i;
    for (i = 0; i < 8; i++) v[i] = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(a + (i - 4) * st)), _mm_loadl_epi64((const __m128i*)(b + (i - 4) * st)));
    w_filter(v, kind, t, il, hv);
    for (i = 1; i < 7; i++) { _mm_storel_epi64((__m128i*)(a + (i - 4) * st), v[i]); _mm_storel_epi64((__m128i*)(b + (i - 4) * st), _mm_srli_si128(v[i], 8)); }
}
static __forceinline void w_t8(const __m128i *in, __m128i *o) {          /* 8 rows of 8 bytes -> 4 registers holding two columns each */
    __m128i a0 = _mm_unpacklo_epi8(in[0], in[1]), a1 = _mm_unpacklo_epi8(in[2], in[3]), a2 = _mm_unpacklo_epi8(in[4], in[5]), a3 = _mm_unpacklo_epi8(in[6], in[7]);
    __m128i b0 = _mm_unpacklo_epi16(a0, a1), b1 = _mm_unpackhi_epi16(a0, a1), b2 = _mm_unpacklo_epi16(a2, a3), b3 = _mm_unpackhi_epi16(a2, a3);
    o[0] = _mm_unpacklo_epi32(b0, b2); o[1] = _mm_unpackhi_epi32(b0, b2); o[2] = _mm_unpacklo_epi32(b1, b3); o[3] = _mm_unpackhi_epi32(b1, b3);
}
static void w_hedge(uint8_t *a, uint8_t *b, Py_ssize_t st, int kind, int t, int il, int hv) {   /* edge between columns: 8 rows at a, 8 at b */
    __m128i r[8], x[4], y[4], v[8]; int i;
    for (i = 0; i < 8; i++) r[i] = _mm_loadl_epi64((const __m128i*)(a + i * st - 4)); w_t8(r, x);
    for (i = 0; i < 8; i++) r[i] = _mm_loadl_epi64((const __m128i*)(b + i * st - 4)); w_t8(r, y);
    for (i = 0; i < 4; i++) { v[2 * i] = _mm_unpacklo_epi64(x[i], y[i]); v[2 * i + 1] = _mm_unpackhi_epi64(x[i], y[i]); }
    w_filter(v, kind, t, il, hv);
    w_t8(v, x); for (i = 0; i < 8; i++) r[i] = _mm_srli_si128(v[i], 8); w_t8(r, y);
    for (i = 0; i < 4; i++) { _mm_storel_epi64((__m128i*)(a + 2 * i * st - 4), x[i]); _mm_storel_epi64((__m128i*)(a + (2 * i + 1) * st - 4), _mm_srli_si128(x[i], 8));
        _mm_storel_epi64((__m128i*)(b + 2 * i * st - 4), y[i]); _mm_storel_epi64((__m128i*)(b + (2 * i + 1) * st - 4), _mm_srli_si128(y[i], 8)); }
}

/* ------------------------------------------------------------------ VP8: frame */
typedef struct { uint8_t limit, il, hv, inner; } WFilt;
typedef struct { uint8_t y[4], u[2], v[2], dc, m[4]; } WCtx;             /* non-zero flags and 4x4 modes along an edge */
typedef struct { int W, H; Py_ssize_t ys, cs; uint8_t *mem, *Y, *U, *V; const char *err; } WFrame;

static int vp8_size(const uint8_t *d, size_t n, int *W, int *H) {
    if (n < 10 || (d[0] & 1) || ((d[0] >> 1) & 7) > 3 || !(d[0] & 16) || d[3] != 0x9d || d[4] != 1 || d[5] != 0x2a) return 0;
    *W = (d[7] << 8 | d[6]) & 0x3fff; *H = (d[9] << 8 | d[8]) & 0x3fff;
    return *W && *H;
}
static int vp8_decode(const uint8_t *d, size_t n, WFrame *f) {
    Bool h, part[8]; WProb pr[4]; WFilt fs[4][2], *mbf = NULL; WCtx *top = NULL, L; int16_t co[400]; uint8_t code[24];
    int mw, mh, np, i, j, k, b, x, y, seg, map = 0, absd = 1, sq[4] = {0}, sl[4] = {0}, sp[3] = {255, 255, 255}, simple, level, sharp, lfd, ref = 0, mode0 = 0, q0, dq[5], Q[4][3][2], useskip, skipp = 0, ok = 0; size_t p0;
    f->err = "bad WebP (VP8) image"; f->mem = NULL;
    if (!vp8_size(d, n, &f->W, &f->H)) return 0;
    if ((long long)f->W * f->H > MAX_PIXELS) { f->err = "WebP image is too large"; return 0; }
    p0 = (size_t)(d[0] | d[1] << 8 | d[2] << 16) >> 5; d += 10; n -= 10;
    if (p0 > n) { f->err = "WebP image is truncated"; return 0; }
    wb_init(&h, d, p0); d += p0; n -= p0;
    wb_val(&h, 2);                                                       /* colour space, clamping type */
    seg = wb_val(&h, 1);
    if (seg) {
        map = wb_val(&h, 1);
        if (wb_val(&h, 1)) { absd = wb_val(&h, 1); for (i = 0; i < 4; i++) sq[i] = wb_opt(&h, 7); for (i = 0; i < 4; i++) sl[i] = wb_opt(&h, 6); }
        if (map) for (i = 0; i < 3; i++) sp[i] = wb_val(&h, 1) ? wb_val(&h, 8) : 255;
    }
    simple = wb_val(&h, 1); level = wb_val(&h, 6); sharp = wb_val(&h, 3); lfd = wb_val(&h, 1);
    if (lfd && wb_val(&h, 1)) for (i = 0; i < 8; i++) if (wb_val(&h, 1)) { j = wb_sval(&h, 6); if (i == 0) ref = j; if (i == 4) mode0 = j; }
    if (h.eof) return 0;
    np = 1 << wb_val(&h, 2);
    if (n < (size_t)3 * (np - 1)) return 0;
    { const uint8_t *s = d; d += 3 * (np - 1); n -= 3 * (np - 1);
      for (i = 0; i < np; i++, s += 3) { size_t z = n; if (i < np - 1) { z = (size_t)(s[0] | s[1] << 8 | s[2] << 16); if (z > n) z = n; } wb_init(&part[i], d, z); if (i == np - 1 && !n) { f->err = "WebP image is truncated"; return 0; } d += z; n -= z; } }
    q0 = wb_val(&h, 7); for (i = 0; i < 5; i++) dq[i] = wb_opt(&h, 4);   /* y1 dc, y2 dc, y2 ac, uv dc, uv ac */
#define QC(v, m) ((v) < 0 ? 0 : (v) > (m) ? (m) : (v))
    for (i = 0; i < 4; i++) {
        int q = seg ? sq[i] + (absd ? 0 : q0) : q0, lv = seg ? sl[i] + (absd ? 0 : level) : level;
        Q[i][0][0] = WP_DCQ[QC(q + dq[0], 127)]; Q[i][0][1] = WP_ACQ[QC(q, 127)];
        Q[i][1][0] = WP_DCQ[QC(q + dq[1], 127)] * 2; Q[i][1][1] = (WP_ACQ[QC(q + dq[2], 127)] * 101581) >> 16; if (Q[i][1][1] < 8) Q[i][1][1] = 8;
        Q[i][2][0] = WP_DCQ[QC(q + dq[3], 117)]; Q[i][2][1] = WP_ACQ[QC(q + dq[4], 127)];
        for (j = 0; j < 2; j++) {
            int l = lv + (lfd ? ref + (j ? mode0 : 0) : 0), il; WFilt *s = &fs[i][j];
            l = QC(l, 63); il = l; memset(s, 0, sizeof *s); s->inner = (uint8_t)j;
            if (!level || !l) continue;
            if (sharp) { il >>= sharp > 4 ? 2 : 1; if (il > 9 - sharp) il = 9 - sharp; }
            if (il < 1) il = 1;
            s->il = (uint8_t)il; s->limit = (uint8_t)(2 * l + il); s->hv = l >= 40 ? 2 : l >= 15 ? 1 : 0;
        }
    }
    wb_val(&h, 1);
    { uint8_t c[1056]; for (i = 0; i < 1056; i++) c[i] = (uint8_t)(wb_bit(&h, WP_COEFU[i]) ? wb_val(&h, 8) : WP_COEF0[i]);
      for (i = 0; i < 4; i++) for (b = 0; b < 17; b++) memcpy(pr[i][b], c + (i * 8 + WBAND[b]) * 33, 33); }
    useskip = wb_val(&h, 1); if (useskip) skipp = wb_val(&h, 8);

    mw = (f->W + 15) >> 4; mh = (f->H + 15) >> 4; f->ys = mw * 16 + 32; f->cs = mw * 8 + 32;
    { size_t ny = (size_t)f->ys * (mh * 16 + 1), nc = (size_t)f->cs * (mh * 8 + 1);
      f->mem = (uint8_t*)malloc(ny + 2 * nc + 64); top = (WCtx*)calloc((size_t)mw, sizeof *top); mbf = (WFilt*)malloc((size_t)mw * mh * sizeof *mbf);
      if (!f->mem || !top || !mbf) { f->err = "out of memory"; goto end; }
      f->Y = f->mem + f->ys + 16; f->U = f->mem + ny + f->cs + 16; f->V = f->U + nc;
      memset(f->Y - f->ys - 1, 127, (size_t)mw * 16 + 17 - 0); memset(f->U - f->cs - 1, 127, (size_t)mw * 8 + 1); memset(f->V - f->cs - 1, 127, (size_t)mw * 8 + 1);
      for (y = 0; y < mh * 16; y++) f->Y[y * f->ys - 1] = 129;
      for (y = 0; y < mh * 8; y++) f->U[y * f->cs - 1] = f->V[y * f->cs - 1] = 129; }
    for (y = 0; y < mh; y++) {
        Bool *tk = &part[y & (np - 1)];
        memset(&L, 0, sizeof L);
        for (x = 0; x < mw; x++) {
            WCtx *T = &top[x]; int s = 0, skip = 0, i4, ym = 0, uvm, any = 0; uint8_t md[16]; int16_t *c = co;
            uint8_t *Y = f->Y + y * 16 * f->ys + x * 16, *U = f->U + y * 8 * f->cs + x * 8, *V = f->V + y * 8 * f->cs + x * 8; WFilt *mf = &mbf[y * mw + x];
            if (map) s = !wb_bit(&h, sp[0]) ? wb_bit(&h, sp[1]) : wb_bit(&h, sp[2]) + 2;
            if (useskip) skip = wb_bit(&h, skipp);
            i4 = !wb_bit(&h, 145);
            if (!i4) { ym = wb_bit(&h, 156) ? (wb_bit(&h, 128) ? W_TM : W_HE) : (wb_bit(&h, 163) ? W_VE : W_DC); memset(T->m, ym, 4); memset(L.m, ym, 4); }
            else for (j = 0; j < 4; j++) for (i = 0; i < 4; i++) {
                const uint8_t *q = WP_BMODE + (T->m[i] * 10 + L.m[j]) * 9;
                int m = !wb_bit(&h, q[0]) ? W_DC : !wb_bit(&h, q[1]) ? W_TM : !wb_bit(&h, q[2]) ? W_VE :
                    !wb_bit(&h, q[3]) ? (!wb_bit(&h, q[4]) ? W_HE : !wb_bit(&h, q[5]) ? W_RD : W_VR) :
                    !wb_bit(&h, q[6]) ? W_LD : !wb_bit(&h, q[7]) ? W_VL : !wb_bit(&h, q[8]) ? W_HD : W_HU;
                md[j * 4 + i] = T->m[i] = L.m[j] = (uint8_t)m;
            }
            uvm = !wb_bit(&h, 142) ? W_DC : !wb_bit(&h, 114) ? W_VE : wb_bit(&h, 183) ? W_TM : W_HE;
            memset(code, 0, sizeof code);
            if (skip) { memset(T->y, 0, 8); memset(L.y, 0, 8); if (!i4) T->dc = L.dc = 0; }
            else {
                int first = 0; WProb *ac = &pr[3];
                memset(co, 0, 384 * sizeof *co);
                if (!i4) {
                    int16_t dc[16] = {0}; int nz = wb_coeffs(tk, &pr[1], T->dc + L.dc, Q[s][1], 0, dc);
                    T->dc = L.dc = nz > 0;
                    if (nz > 1) w_wht(dc, co); else { int v = (dc[0] + 3) >> 3; for (i = 0; i < 256; i += 16) co[i] = (int16_t)v; }
                    first = 1; ac = &pr[0];
                }
                for (j = 0, k = 0; j < 4; j++) for (i = 0; i < 4; i++, k++, c += 16) {
                    int nz = wb_coeffs(tk, ac, T->y[i] + L.y[j], Q[s][0], first, c);
                    T->y[i] = L.y[j] = nz > first; any |= code[k] = nz > 1 ? 2 : c[0] != 0;
                }
                for (b = 0; b < 2; b++) { uint8_t *t = b ? T->v : T->u, *l = b ? L.v : L.u;
                    for (j = 0; j < 2; j++) for (i = 0; i < 2; i++, k++, c += 16) {
                        int nz = wb_coeffs(tk, &pr[2], t[i] + l[j], Q[s][2], 0, c); t[i] = l[j] = nz > 0; any |= code[k] = nz > 1 ? 2 : c[0] != 0; } }
            }
            *mf = fs[s][i4]; mf->inner |= any != 0;
            if (tk->eof) { f->err = "WebP image is truncated"; goto end; }
            if (i4) {
                uint8_t tr[4];                                           /* above-right pixels, shared by all four rows */
                if (y > 0 && x == mw - 1) memset(tr, Y[15 - f->ys], 4); else if (y == 0) memset(tr, 127, 4); else memcpy(tr, Y + 16 - f->ys, 4);
                for (k = 0; k < 16; k++) {
                    uint8_t *q = Y + (k >> 2) * 4 * f->ys + (k & 3) * 4, e[13];
                    e[0] = q[3 * f->ys - 1]; e[1] = q[2 * f->ys - 1]; e[2] = q[f->ys - 1]; e[3] = q[-1];
                    if ((k & 3) == 3) { memcpy(e + 4, q - f->ys - 1, 5); memcpy(e + 9, tr, 4); } else memcpy(e + 4, q - f->ys - 1, 9);
                    w_pred4(q, f->ys, md[k], e);
                    if (code[k]) w_idct(co + 16 * k, q, f->ys, code[k]);
                }
            } else {
                w_pred(Y, f->ys, 16, ym, x > 0, y > 0);
                for (k = 0; k < 16; k++) if (code[k]) w_idct(co + 16 * k, Y + (k >> 2) * 4 * f->ys + (k & 3) * 4, f->ys, code[k]);
            }
            w_pred(U, f->cs, 8, uvm, x > 0, y > 0); w_pred(V, f->cs, 8, uvm, x > 0, y > 0);
            for (k = 0; k < 8; k++) if (code[16 + k]) w_idct(co + 256 + 16 * k, (k < 4 ? U : V) + ((k >> 1) & 1) * 4 * f->cs + (k & 1) * 4, f->cs, code[16 + k]);
        }
        if (h.eof) { f->err = "WebP image is truncated"; goto end; }
    }
    if (level) for (y = 0; y < mh; y++) for (x = 0; x < mw; x++) {       /* prediction used unfiltered pixels, so this comes last */
        WFilt m = mbf[y * mw + x]; uint8_t *Y = f->Y + y * 16 * f->ys + x * 16, *U = f->U + y * 8 * f->cs + x * 8, *V = f->V + y * 8 * f->cs + x * 8; int k1 = !simple, k2 = simple ? 0 : 2;
        if (!m.limit) continue;
        if (x) { w_hedge(Y, Y + 8 * f->ys, f->ys, k1, m.limit + 4, m.il, m.hv); if (!simple) w_hedge(U, V, f->cs, 1, m.limit + 4, m.il, m.hv); }
        if (m.inner) { for (i = 4; i < 16; i += 4) w_hedge(Y + i, Y + i + 8 * f->ys, f->ys, k2, m.limit, m.il, m.hv); if (!simple) w_hedge(U + 4, V + 4, f->cs, 2, m.limit, m.il, m.hv); }
        if (y) { w_vedge(Y, f->ys, k1, m.limit + 4, m.il, m.hv); if (!simple) w_vedge_uv(U, V, f->cs, 1, m.limit + 4, m.il, m.hv); }
        if (m.inner) { for (i = 4; i < 16; i += 4) w_vedge(Y + i * f->ys, f->ys, k2, m.limit, m.il, m.hv); if (!simple) w_vedge_uv(U + 4 * f->cs, V + 4 * f->cs, f->cs, 2, m.limit, m.il, m.hv); }
    }
    ok = 1;
end:
    free(top); free(mbf);
    return ok;
}
static void w_up(const uint8_t *n, const uint8_t *f, int w, uint8_t *o) {               /* one chroma row, twice as wide: near row n, far row f */
    int x = 1, last = (w - 1) >> 1;
    o[0] = (uint8_t)((3 * n[0] + f[0] + 2) >> 2);
    for (; x + 15 <= last; x += 16) {
#define U16(p) _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p)))
        __m256i a = U16(n + x - 1), b = U16(n + x), c = U16(f + x - 1), e = U16(f + x), bc = _mm256_add_epi16(b, c), ae = _mm256_add_epi16(a, e), s = _mm256_add_epi16(_mm256_add_epi16(bc, ae), _mm256_set1_epi16(8)), p, q;
        p = _mm256_srli_epi16(_mm256_add_epi16(_mm256_srli_epi16(_mm256_add_epi16(s, _mm256_add_epi16(bc, bc)), 3), a), 1);
        q = _mm256_srli_epi16(_mm256_add_epi16(_mm256_srli_epi16(_mm256_add_epi16(s, _mm256_add_epi16(ae, ae)), 3), b), 1);
        _mm256_storeu_si256((__m256i*)(o + 2 * x - 1), _mm256_or_si256(p, _mm256_slli_epi16(q, 8)));
    }
    for (; x <= last; x++) { int s = n[x - 1] + n[x] + f[x - 1] + f[x] + 8; o[2 * x - 1] = (uint8_t)((((s + 2 * (n[x] + f[x - 1])) >> 3) + n[x - 1]) >> 1); o[2 * x] = (uint8_t)((((s + 2 * (n[x - 1] + f[x])) >> 3) + n[x]) >> 1); }
    if (!(w & 1)) o[w - 1] = (uint8_t)((3 * n[last] + f[last] + 2) >> 2);
}
static __forceinline uint8_t w_c6(int v) { return v < 0 ? 0 : v > 16383 ? 255 : (uint8_t)(v >> 6); }
static void w_rgb(const uint8_t *y, const uint8_t *u, const uint8_t *v, const uint8_t *al, int w, uint8_t *o) {
    int i = 0, c = al ? 4 : 3;
    const __m128i pk = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    for (; i + 18 <= w; i += 16) {                                       /* (x * k) >> 8 is the high half of (x << 8) * k */
        __m256i Y = _mm256_mulhi_epu16(_mm256_slli_epi16(U16(y + i), 8), _mm256_set1_epi16(19077)), Us = _mm256_slli_epi16(U16(u + i), 8), Vs = _mm256_slli_epi16(U16(v + i), 8);
        __m256i R = _mm256_srli_epi16(_mm256_subs_epu16(_mm256_adds_epu16(Y, _mm256_mulhi_epu16(Vs, _mm256_set1_epi16(26149))), _mm256_set1_epi16(14234)), 6);
        __m256i G = _mm256_srai_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(Y, _mm256_set1_epi16(8708)), _mm256_mulhi_epu16(Us, _mm256_set1_epi16(6419))), _mm256_mulhi_epu16(Vs, _mm256_set1_epi16(13320))), 6);
        __m256i B = _mm256_srli_epi16(_mm256_subs_epu16(_mm256_adds_epu16(Y, _mm256_mulhi_epu16(Us, _mm256_set1_epi16((short)33050))), _mm256_set1_epi16(17685)), 6);
#define P8(m) _mm_packus_epi16(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1))
        __m128i r = P8(R), g = P8(G), b = P8(B), a = al ? _mm_loadu_si128((const __m128i*)(al + i)) : _mm_setzero_si128(), l0 = _mm_unpacklo_epi8(r, g), l1 = _mm_unpackhi_epi8(r, g), h0 = _mm_unpacklo_epi8(b, a), h1 = _mm_unpackhi_epi8(b, a), q[4]; int k;
        q[0] = _mm_unpacklo_epi16(l0, h0); q[1] = _mm_unpackhi_epi16(l0, h0); q[2] = _mm_unpacklo_epi16(l1, h1); q[3] = _mm_unpackhi_epi16(l1, h1);
        for (k = 0; k < 4; k++) _mm_storeu_si128((__m128i*)(o + (i + 4 * k) * c), al ? q[k] : _mm_shuffle_epi8(q[k], pk));
    }
    for (; i < w; i++) { int Y = (y[i] * 19077) >> 8; uint8_t *p = o + i * c;
        p[0] = w_c6(Y + ((v[i] * 26149) >> 8) - 14234); p[1] = w_c6(Y - ((u[i] * 6419) >> 8) - ((v[i] * 13320) >> 8) + 8708); p[2] = w_c6(Y + ((u[i] * 33050) >> 8) - 17685); if (al) p[3] = al[i]; }
}
static int vp8_pixels(const WFrame *f, const uint8_t *al, uint8_t *o) {
    int y, bad = 0, W = f->W, H = f->H, ch = (H + 1) >> 1, c = al ? 4 : 3;
#pragma omp parallel if ((long long)W * H > 200000) reduction(|:bad)
    { uint8_t *t = (uint8_t*)malloc((size_t)2 * (W + 64));
      if (!t) bad = 1;
#pragma omp for schedule(static)
      for (y = 0; y < H; y++) if (t) {
          int a = y >> 1, b = y & 1 ? a + 1 : a - 1; uint8_t *u = t, *v = t + W + 64;
          if (b < 0) b = 0; if (b >= ch) b = ch - 1;
          w_up(f->U + a * f->cs, f->U + b * f->cs, W, u); w_up(f->V + a * f->cs, f->V + b * f->cs, W, v);
          w_rgb(f->Y + y * f->ys, u, v, al ? al + (size_t)y * W : NULL, W, o + (size_t)y * W * c);
      }
      free(t); }
    return !bad;
}

/* ------------------------------------------------------------------ VP8L */
typedef struct { const uint8_t *p, *e; uint64_t v; int n, pad; } LBits;  /* pad: zero bits supplied after the end */
static __forceinline void lb_fill(LBits *b) {
    if (b->e - b->p >= 8) { uint64_t x; memcpy(&x, b->p, 8); b->v |= x << b->n; b->p += (63 - b->n) >> 3; b->n |= 56; }
    else while (b->n <= 56) { if (b->p < b->e) b->v |= (uint64_t)*b->p++ << b->n; else b->pad += 8; b->n += 8; }
}
#define LEND(b) ((b)->n < (b)->pad)
static __forceinline void lb_skip(LBits *b, int k) { b->v >>= k; b->n -= k; }
static __forceinline int lb_get(LBits *b, int k) { int r; if (b->n < k) lb_fill(b); r = (int)(b->v & ((1u << k) - 1)); lb_skip(b, k); return r; }

typedef struct { uint16_t val; uint8_t bits, sub; } LCode;               /* sub: index bits of the second-level table at val */
typedef struct { LCode *t; uint32_t mask; int root; } LTree;
typedef struct { LTree t[5]; int plain; uint32_t arb; } LGroup;          /* plain: red, blue and alpha are constant */
typedef struct { LBits b; const char *err; } LDec;
static __forceinline int lt_read(const LTree *t, LBits *b) {
    LCode c = t->t[b->v & t->mask];
    if (c.sub) { lb_skip(b, t->root); c = t->t[c.val + (b->v & ((1u << c.sub) - 1))]; }
    lb_skip(b, c.bits);
    return c.val;
}
static uint32_t l_rev(uint32_t c, int n) { uint32_t r = 0; while (n--) { r = r << 1 | (c & 1); c >>= 1; } return r; }
static int lt_build(LTree *t, const uint8_t *len, int n) {
    int cnt[16] = {0}, i, l, mx = 0, used = 0, one = 0, root; uint32_t code = 0, next[16], size; uint8_t deep[256] = {0};
    for (i = 0; i < n; i++) if (len[i]) { cnt[len[i]]++; used++; one = i; if (len[i] > mx) mx = len[i]; }
    if (!used) return 0;
    if (used == 1) { if (!(t->t = (LCode*)malloc(sizeof(LCode)))) return 0; t->t[0].val = (uint16_t)one; t->t[0].bits = t->t[0].sub = 0; t->mask = 0; t->root = 0; return 1; }
    for (l = 1; l <= 15; l++) { code = (code + (l > 1 ? cnt[l - 1] : 0)) << 1; next[l] = code; if (code + cnt[l] > (1u << l)) return 0; }
    if (next[mx] + cnt[mx] != (1u << mx)) return 0;                      /* incomplete */
    root = mx < 8 ? mx : 8; size = 1u << root;
    if (mx > 8) {
        uint32_t nx[16]; memcpy(nx, next, sizeof nx);
        for (i = 0; i < n; i++) if (len[i]) { uint32_t r = l_rev(nx[len[i]]++, len[i]); if (len[i] > 8 && len[i] - 8 > deep[r & 255]) deep[r & 255] = (uint8_t)(len[i] - 8); }
        for (i = 0; i < 256; i++) if (deep[i]) size += 1u << deep[i];
    }
    if (!(t->t = (LCode*)calloc(size, sizeof(LCode)))) return 0;
    t->root = root; t->mask = (1u << root) - 1; size = 1u << root;
    if (mx > 8) for (i = 0; i < 256; i++) if (deep[i]) { t->t[i].val = (uint16_t)size; t->t[i].sub = deep[i]; size += 1u << deep[i]; }
    for (i = 0; i < n; i++) if (len[i]) {
        uint32_t r = l_rev(next[len[i]]++, len[i]), k, step; LCode c; c.val = (uint16_t)i; c.sub = 0;
        if (len[i] <= root) { c.bits = len[i]; step = 1u << len[i]; for (k = r; k <= t->mask; k += step) t->t[k] = c; }
        else { LCode s = t->t[r & 255]; c.bits = (uint8_t)(len[i] - 8); step = 1u << c.bits; for (k = r >> 8; k < (1u << s.sub); k += step) t->t[s.val + k] = c; }
    }
    return 1;
}
static int lt_parse(LDec *D, LTree *t, uint8_t *len, int n) {
    static const uint8_t ord[19] = {17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    LBits *b = &D->b; int i;
    memset(len, 0, (size_t)(n < 256 ? 256 : n));
    if (lb_get(b, 1)) { int two = lb_get(b, 1), wide = lb_get(b, 1); len[lb_get(b, wide ? 8 : 1)] = 1; if (two) len[lb_get(b, 8)] = 1; }
    else {
        uint8_t cl[19] = {0}; LTree ct = {0}; int k = lb_get(b, 4) + 4, max = n, prev = 8;
        for (i = 0; i < k; i++) cl[ord[i]] = (uint8_t)lb_get(b, 3);
        if (!lt_build(&ct, cl, 19)) { free(ct.t); return 0; }
        if (lb_get(b, 1)) { k = 2 + 2 * lb_get(b, 3); max = 2 + lb_get(b, k); if (max > n) { free(ct.t); return 0; } }
        for (i = 0; i < n && max-- > 0;) {
            int c; if (b->n < 24) lb_fill(b); c = lt_read(&ct, b);
            if (c < 16) { len[i++] = (uint8_t)c; if (c) prev = c; }
            else { int r = c == 16 ? 3 + lb_get(b, 2) : c == 17 ? 3 + lb_get(b, 3) : 11 + lb_get(b, 7); if (i + r > n) { free(ct.t); return 0; } memset(len + i, c == 16 ? prev : 0, (size_t)r); i += r; }
        }
        free(ct.t);
    }
    return !LEND(b) && lt_build(t, len, n);
}
#define LSUB(v, b) (((v) + (1 << (b)) - 1) >> (b))
static __forceinline int l_dist(LBits *b, int s) { int x; if (s < 4) return s + 1; x = (s - 2) >> 1; return ((2 + (s & 1)) << x) + lb_get(b, x) + 1; }
static uint32_t* l_stream(LDec *D, int w, int h, int level0) {           /* entropy-coded image; NULL on error */
    LBits *b = &D->b; int cb = 0, hb = 0, ng = 1, mg = 1, i, j, hw = 0, ok = 0; uint32_t *im = NULL, *o = NULL, *cache = NULL; int *map = NULL; LGroup *g = NULL; uint8_t *len = NULL;
    static const int alpha[5] = {280, 256, 256, 256, 40};
    if (lb_get(b, 1)) { cb = lb_get(b, 4); if (cb < 1 || cb > 11) return NULL; }
    if (level0 && lb_get(b, 1)) {
        int hn; hb = lb_get(b, 3) + 2; hw = LSUB(w, hb); hn = hw * LSUB(h, hb);
        if (!(im = l_stream(D, hw, LSUB(h, hb), 0))) return NULL;
        for (i = 0; i < hn; i++) { im[i] = (im[i] >> 8) & 0xffff; if ((int)im[i] >= mg) mg = (int)im[i] + 1; }
        if (!(map = (int*)malloc((size_t)mg * sizeof *map))) goto end;
        memset(map, 255, (size_t)mg * sizeof *map);
        for (ng = 0, i = 0; i < hn; i++) { if (map[im[i]] < 0) map[im[i]] = ng++; im[i] = (uint32_t)map[im[i]]; }
    }
    g = (LGroup*)calloc((size_t)ng, sizeof *g); len = (uint8_t*)malloc(280 + 2048);
    if (!g || !len) goto end;
    for (i = 0; i < mg; i++) {
        LGroup tmp, *q = map && map[i] < 0 ? &tmp : &g[map ? map[i] : 0]; int good = 1;
        if (q == &tmp) memset(&tmp, 0, sizeof tmp);
        for (j = 0; j < 5 && good; j++) good = lt_parse(D, &q->t[j], len, alpha[j] + (j == 0 && cb ? 1 << cb : 0));
        if (q == &tmp) for (j = 0; j < 5; j++) free(tmp.t[j].t);
        if (!good) goto end;
        if (q != &tmp) { q->plain = !q->t[1].root && !q->t[2].root && !q->t[3].root; if (q->plain) q->arb = (uint32_t)q->t[3].t[0].val << 24 | (uint32_t)q->t[1].t[0].val << 16 | q->t[2].t[0].val; }
    }
    if (!(o = (uint32_t*)malloc((size_t)w * h * 4)) || (cb && !(cache = (uint32_t*)calloc((size_t)1 << cb, 4)))) goto end;
    { size_t p = 0, n = (size_t)w * h, done = 0; int x = 0, y = 0, mask = im ? (1 << hb) - 1 : ~0; const LGroup *q = g;
      while (p < n) {
          int c;
          if (!(x & mask) && im) q = &g[im[(y >> hb) * hw + (x >> hb)]];
          if (b->n < 48) { if (LEND(b)) goto end; lb_fill(b); }
          c = lt_read(&q->t[0], b);
          if (c < 256) {
              if (q->plain) o[p++] = q->arb | (uint32_t)c << 8;
              else { uint32_t r = (uint32_t)lt_read(&q->t[1], b), bl = (uint32_t)lt_read(&q->t[2], b); if (b->n < 15) lb_fill(b); o[p++] = (uint32_t)lt_read(&q->t[3], b) << 24 | r << 16 | (uint32_t)c << 8 | bl; }
              if (++x == w) { x = 0; y++; }
          } else if (c < 280) {
              int ln = l_dist(b, c - 256), ds, k; if (b->n < 15) lb_fill(b);
              ds = l_dist(b, lt_read(&q->t[4], b));
              if (ds > 120) ds -= 120; else { int pc = WP_PLANE[ds - 1]; ds = (pc >> 4) * w + 8 - (pc & 15); if (ds < 1) ds = 1; }
              if ((size_t)ds > p || (size_t)ln > n - p) goto end;
              if (ds >= ln) memcpy(o + p, o + p - ds, (size_t)ln * 4); else for (k = 0; k < ln; k++) o[p + k] = o[p + k - ds];
              p += ln; x += ln; while (x >= w) { x -= w; y++; }
              if (im && p < n) q = &g[im[(y >> hb) * hw + (x >> hb)]];
          } else {
              for (; done < p; done++) cache[(o[done] * 0x1e35a7bdu) >> (32 - cb)] = o[done];
              o[p++] = cache[c - 280]; if (++x == w) { x = 0; y++; }
          }
      }
      ok = !LEND(b); }
end:
    if (g) for (i = 0; i < ng; i++) for (j = 0; j < 5; j++) free(g[i].t[j].t);
    free(g); free(len); free(map); free(im); free(cache);
    if (!ok) { free(o); return NULL; }
    return o;
}
#define AV2(a, b) (((((a) ^ (b)) & 0xfefefefeu) >> 1) + ((a) & (b)))
static __forceinline uint32_t l_add(uint32_t a, uint32_t b) { return (((a & 0xff00ff00u) + (b & 0xff00ff00u)) & 0xff00ff00u) | (((a & 0x00ff00ffu) + (b & 0x00ff00ffu)) & 0x00ff00ffu); }
static __forceinline uint32_t l_select(uint32_t L, uint32_t T, uint32_t C) {            /* nearer of top and left by the gradient */
    __m128i c = _mm_cvtsi32_si128((int)C), z = _mm_setzero_si128();
#define SAD4(q) _mm_cvtsi128_si32(_mm_sad_epu8(WAD(_mm_cvtsi32_si128((int)(q)), c), z))
    return SAD4(L) <= SAD4(T) ? T : L;
}
static __forceinline uint32_t l_full(uint32_t L, uint32_t T, uint32_t C) {
#define W4(q) _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)(q)))
    __m128i v = _mm_sub_epi16(_mm_add_epi16(W4(L), W4(T)), W4(C)); return (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(v, v));
}
static __forceinline uint32_t l_half(uint32_t L, uint32_t T, uint32_t C) {
    __m128i a = W4(AV2(L, T)), d = _mm_sub_epi16(a, W4(C)), v = _mm_add_epi16(a, _mm_srai_epi16(_mm_add_epi16(d, _mm_srli_epi16(d, 15)), 1));
    return (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(v, v));
}
static void l_unpredict(uint32_t *o, int w, int h, int bits, const uint32_t *md) {
    int x, y, tw = LSUB(w, bits);
    o[0] = l_add(o[0], 0xff000000u);
    for (x = 1; x < w; x++) o[x] = l_add(o[x], o[x - 1]);
    for (y = 1; y < h; y++) {
        uint32_t *r = o + (size_t)y * w; const uint32_t *t = r - w, *m = md + (size_t)(y >> bits) * tw;
        r[0] = l_add(r[0], t[0]);
        for (x = 1; x < w;) {
            int e = ((x >> bits) + 1) << bits, k = (m[x >> bits] >> 8) & 15; uint32_t L = r[x - 1]; if (e > w) e = w;
#define LP(expr) for (; x < e; x++) r[x] = L = l_add(r[x], expr); break
            switch (k) {
            case 1: LP(L); case 2: LP(t[x]); case 3: LP(t[x + 1]); case 4: LP(t[x - 1]);
            case 5: LP(AV2(AV2(L, t[x + 1]), t[x])); case 6: LP(AV2(L, t[x - 1])); case 7: LP(AV2(L, t[x])); case 8: LP(AV2(t[x - 1], t[x])); case 9: LP(AV2(t[x], t[x + 1]));
            case 10: LP(AV2(AV2(L, t[x - 1]), AV2(t[x], t[x + 1]))); case 11: LP(l_select(L, t[x], t[x - 1])); case 12: LP(l_full(L, t[x], t[x - 1])); case 13: LP(l_half(L, t[x], t[x - 1]));
            default: LP(0xff000000u);
            }
        }
    }
}
static uint32_t* vp8l_image(LDec *D, int W, int H) {                     /* transforms + image, after the 5-byte header */
    struct { int type, bits, w; uint32_t *d; } tr[4]; int nt = 0, seen = 0, w = W, i, x, y, ok = 1; uint32_t *o = NULL;
    D->err = "corrupt WebP (lossless) image";
    while (ok && lb_get(&D->b, 1)) {
        int t = lb_get(&D->b, 2); if (seen & 1 << t) { ok = 0; break; }
        seen |= 1 << t; tr[nt].type = t; tr[nt].bits = 0; tr[nt].w = w; tr[nt].d = NULL;
        if (t < 2) { int b = tr[nt].bits = lb_get(&D->b, 3) + 2; ok = (tr[nt].d = l_stream(D, LSUB(w, b), LSUB(H, b), 0)) != NULL; }
        else if (t == 3) {
            int n = lb_get(&D->b, 8) + 1, b = n > 16 ? 0 : n > 4 ? 1 : n > 2 ? 2 : 3; uint32_t *c = l_stream(D, n, 1, 0), *m = (uint32_t*)calloc(256, 4);
            if (c && m) { m[0] = c[0]; for (i = 1; i < n; i++) m[i] = l_add(c[i], m[i - 1]); } else ok = 0;
            free(c); tr[nt].d = m; tr[nt].bits = b; w = LSUB(w, b);
        }
        nt++;
    }
    if (ok) o = l_stream(D, w, H, 1);
    while (nt--) {
        int b = tr[nt].bits, tw = tr[nt].w; uint32_t *m = tr[nt].d;
        if (o && tr[nt].type == 0) l_unpredict(o, tw, H, b, m);
        else if (o && tr[nt].type == 3) {
            uint32_t *n = (uint32_t*)malloc((size_t)tw * H * 4); int pw = LSUB(tw, b), bp = 8 >> b, cm = (1 << b) - 1, im = (1 << bp) - 1;
            if (n)
#pragma omp parallel for private(x) if ((long long)tw * H > 500000)
                for (y = 0; y < H; y++) { const uint32_t *s = o + (size_t)y * pw; uint32_t *q = n + (size_t)y * tw; for (x = 0; x < tw; x++) q[x] = m[(s[x >> b] >> (8 + (x & cm) * bp)) & im]; }
            else D->err = "out of memory";
            free(o); o = n;
        } else if (o)
#pragma omp parallel for private(x) if ((long long)tw * H > 500000)
            for (y = 0; y < H; y++) { uint32_t *q = o + (size_t)y * tw;
                if (tr[nt].type == 2) for (x = 0; x < tw; x++) { uint32_t p = q[x], g = (p >> 8) & 255; q[x] = (p & 0xff00ff00u) | (((p & 0x00ff00ffu) + (g << 16 | g)) & 0x00ff00ffu); }
                else for (x = 0; x < tw; x++) { uint32_t c = m[(size_t)(y >> b) * LSUB(tw, b) + (x >> b)], p = q[x]; int g = (int8_t)(p >> 8), r = (int)(p >> 16), l = (int)p;
                    r = (r + (((int8_t)c * g) >> 5)) & 255; l += ((int8_t)(c >> 8) * g) >> 5; l += ((int8_t)(c >> 16) * (int8_t)r) >> 5; q[x] = (p & 0xff00ff00u) | (uint32_t)r << 16 | (uint32_t)(l & 255); }
            }
        free(m);
    }
    return o;
}
static uint8_t* w_alpha(const uint8_t *d, size_t n, int W, int H, const char **err) {
    size_t N = (size_t)W * H, i; uint8_t *o; int y, x, f;
    *err = "corrupt WebP alpha channel";
    if (n < 2 || (d[0] & 3) > 1 || (d[0] >> 4 & 3) > 1 || d[0] >> 6) return NULL;
    f = d[0] >> 2 & 3;
    if (!(d[0] & 3) && n - 1 < N) return NULL;
    if (!(o = (uint8_t*)malloc(N))) { *err = "out of memory"; return NULL; }
    if (!(d[0] & 3)) memcpy(o, d + 1, N);
    else { LDec D; uint32_t *p; memset(&D, 0, sizeof D); D.b.p = d + 1; D.b.e = d + n; if (!(p = vp8l_image(&D, W, H))) { free(o); return NULL; } for (i = 0; i < N; i++) o[i] = (uint8_t)(p[i] >> 8); free(p); }
    if (f) for (y = 0; y < H; y++) {
        uint8_t *r = o + (size_t)y * W, *t = r - W; int l = y ? t[0] : 0, tl = l;
        if (!y || f == 1) for (x = 0; x < W; x++) r[x] = (uint8_t)(l = (l + r[x]) & 255);
        else if (f == 2) for (x = 0; x < W; x++) r[x] = (uint8_t)(r[x] + t[x]);
        else for (x = 0; x < W; x++) { r[x] = (uint8_t)(l = (r[x] + clamp8(l + t[x] - tl)) & 255); tl = t[x]; }
    }
    return o;
}
static PyObject* py_webp_decode(PyObject *self, PyObject *args) {        /* (frame data, lossless, alpha data) -> (w, h, channels, pixels) */
    Py_buffer b, a = {0}; int ll, W = 0, H = 0, c = 3, ok = 0; const char *err = "bad WebP (lossless) image"; PyObject *res = NULL; const uint8_t *d; (void)self;
    if (!PyArg_ParseTuple(args, "y*pz*", &b, &ll, &a)) return NULL;
    d = (const uint8_t*)b.buf;
    if (ll) {
        LDec D; uint32_t *p = NULL; memset(&D, 0, sizeof D);
        if (b.len >= 5 && d[0] == 0x2f && !(d[4] >> 5)) {
            uint32_t v = d[1] | d[2] << 8 | d[3] << 16 | (uint32_t)d[4] << 24; W = (v & 0x3fff) + 1; H = (v >> 14 & 0x3fff) + 1; c = v >> 28 & 1 ? 4 : 3;
            if ((long long)W * H > MAX_PIXELS) err = "WebP image is too large";
            else { D.b.p = d + 5; D.b.e = d + b.len; Py_BEGIN_ALLOW_THREADS p = vp8l_image(&D, W, H); Py_END_ALLOW_THREADS err = D.err; }
        }
        if (p && (res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)W * H * c))) {
            uint8_t *o = (uint8_t*)PyBytes_AS_STRING(res); size_t i, n = (size_t)W * H;
            if (c == 4) for (i = 0; i < n; i++) { uint32_t v = p[i]; v = (v & 0xff00ff00u) | (v >> 16 & 255) | (v & 255) << 16; memcpy(o + 4 * i, &v, 4); }
            else for (i = 0; i < n; i++, o += 3) { uint32_t v = p[i]; o[0] = (uint8_t)(v >> 16); o[1] = (uint8_t)(v >> 8); o[2] = (uint8_t)v; }
        }
        ok = p != NULL; free(p);
    } else {
        WFrame f; uint8_t *al = NULL; memset(&f, 0, sizeof f);
        Py_BEGIN_ALLOW_THREADS
        ok = vp8_decode(d, (size_t)b.len, &f); err = f.err;
        if (ok && a.buf) { ok = (al = w_alpha((const uint8_t*)a.buf, (size_t)a.len, f.W, f.H, &err)) != NULL; c = 4; }
        Py_END_ALLOW_THREADS
        W = f.W; H = f.H;
        if (ok && (res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)W * H * c))) { uint8_t *o = (uint8_t*)PyBytes_AS_STRING(res); Py_BEGIN_ALLOW_THREADS ok = vp8_pixels(&f, al, o); Py_END_ALLOW_THREADS if (!ok) { err = "out of memory"; Py_CLEAR(res); } }
        free(f.mem); free(al);
    }
    if (!ok) PyErr_SetString(PyExc_ValueError, err);
    if (a.obj) PyBuffer_Release(&a);
    PyBuffer_Release(&b);
    if (res) res = Py_BuildValue("iiiN", W, H, c, res);
    return res;
}
