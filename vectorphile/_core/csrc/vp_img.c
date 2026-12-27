/* vectorphile._core._vp_img: image decoding and resampling for vectorphile.PIL.
 *
 * jpeg_decode   baseline, extended and progressive Huffman JPEG, 8 bits, 1/3/4 components. The integer IDCT, the triangle
 *               ("fancy") chroma upsampling and the fixed-point colour conversion follow the JPEG reference arithmetic, so
 *               pixels equal those of the usual decoders.
 * png_unfilter  undoes PNG row filters.   lzw_decode  GIF and TIFF LZW.   resize  Pillow's fixed-point two-pass resampler.
 * webp_decode   lossy and lossless WebP (vp_webp.h).
 * All input is untrusted: every read is bounds-checked and bad data raises ValueError. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#ifndef _MSC_VER
#define __forceinline inline __attribute__((always_inline))
#define __declspec(x) __attribute__((x))
#define _byteswap_uint64 __builtin_bswap64
#endif

#define MAX_PIXELS 178956970LL            /* Pillow's decompression-bomb limit */
static inline uint8_t clamp8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }

/* ===================================================================== JPEG */
static const uint8_t ZZ[80] = {0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,
    43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63,63,63,63,63,63,63,63,63,63,63,63,63,63,63,63,63};
typedef struct { int ok; uint16_t look[512]; int maxcode[18], delta[17]; uint8_t vals[256]; int nvals; } Huff;
typedef struct { int id, h, v, tq, td, ta, pred; int w, hh, bw, bh, pbw, pbh; int latched; uint16_t q[64]; int16_t *coef; uint8_t *pix; } Comp;
typedef struct {
    const uint8_t *d; Py_ssize_t n, p; uint64_t acc; int cnt, marker, trunc;
    uint16_t q[4][64]; int qok[4]; Huff dc[4], ac[4]; Comp c[4]; int nc, W, H, hmax, vmax, prog, restart, eobrun;
    int jfif, adobe, transform; const char *err;
} Jpg;

static int huff_build(Huff *h, const uint8_t *bits, const uint8_t *vals, int n) {
    int code = 0, k = 0, l, i;
    memset(h, 0, sizeof *h);
    memcpy(h->vals, vals, (size_t)n); h->nvals = n;
    for (l = 1; l <= 16; l++) {
        h->delta[l] = k - code;
        if (code + bits[l - 1] > (1 << l)) return 0;
        for (i = 0; i < bits[l - 1]; i++, code++, k++)
            if (l <= 9) { int f = code << (9 - l), e = f + (1 << (9 - l)); for (; f < e; f++) h->look[f] = (uint16_t)(l << 8 | vals[k]); }
        h->maxcode[l] = bits[l - 1] ? code - 1 : -1;
        code <<= 1;
    }
    h->ok = 1;
    return 1;
}
static __forceinline int fill_fast(Jpg *j) {                              /* whole bytes at once when no 0xFF is near */
    uint64_t v; int k = (64 - j->cnt) >> 3;
    if (j->marker || j->p + 8 > j->n) return 0;
    memcpy(&v, j->d + j->p, 8); v = _byteswap_uint64(v);
    if ((~v - 0x0101010101010101ULL) & v & 0x8080808080808080ULL) return 0;
    if (k == 8) j->acc = v; else if (k) j->acc = j->acc << (8 * k) | v >> (64 - 8 * k);
    j->cnt += 8 * k; j->p += k;
    return 1;
}
static void fill(Jpg *j) {
    if (fill_fast(j)) return;
    while (j->cnt <= 48) {
        int b = 0;
        if (!j->marker) {
            if (j->p >= j->n) { j->marker = -1; j->trunc = 1; }
            else {
                b = j->d[j->p++];
                if (b == 0xFF) {
                    Py_ssize_t q = j->p;
                    while (q < j->n && j->d[q] == 0xFF) q++;
                    if (q >= j->n) { j->marker = -1; j->trunc = 1; b = 0; }
                    else if (j->d[q] == 0) j->p = q + 1;
                    else { j->marker = j->d[q]; j->p = q + 1; b = 0; }
                }
            }
        }
        j->acc = j->acc << 8 | (uint64_t)b; j->cnt += 8;
    }
}
static inline int getbits(Jpg *j, int n) { if (!n) return 0; if (j->cnt < n) fill(j); j->cnt -= n; return (int)(j->acc >> j->cnt) & ((1 << n) - 1); }
static inline int hdec(Jpg *j, const Huff *h) {
    int e, l, code;
    if (j->cnt < 16) fill(j);
    e = h->look[(j->acc >> (j->cnt - 9)) & 511];
    if (e) { j->cnt -= e >> 8; return e & 255; }
    code = (int)(j->acc >> (j->cnt - 16)) & 0xFFFF;
    for (l = 10; l <= 16; l++) { int c = code >> (16 - l);
        if (h->maxcode[l] >= 0 && c <= h->maxcode[l]) { int i = c + h->delta[l]; j->cnt -= l; return i >= 0 && i < h->nvals ? h->vals[i] : 0; } }
    j->cnt -= 16;
    return 0;
}
static inline int extend(int v, int s) { return s && v < (1 << (s - 1)) ? v - (1 << s) + 1 : v; }

static void block_seq(Jpg *j, Comp *c, int16_t *b) {
    const Huff *a = &j->ac[c->ta]; int k, s = hdec(j, &j->dc[c->td]) & 15;
    c->pred += extend(getbits(j, s), s); b[0] = (int16_t)c->pred;
    for (k = 1; k < 64; k++) {
        int rs, e, r;
        if (j->cnt < 32) fill(j);                                       /* a code and its value: at most 31 bits */
        e = a->look[(j->acc >> (j->cnt - 9)) & 511];
        if (e) { j->cnt -= e >> 8; rs = e & 255; } else rs = hdec(j, a);
        s = rs & 15;
        if (s) { int v, neg; k += rs >> 4; j->cnt -= s; v = (int)(j->acc >> j->cnt) & ((1 << s) - 1);
            neg = (v >> (s - 1)) - 1; v += neg & (1 - (1 << s));        /* extend() without a branch */
            if (k > 63) break;
            b[ZZ[k]] = (int16_t)v; }
        else { r = rs >> 4; if (r != 15) break; k += 15; } }
}
static void block_prog(Jpg *j, Comp *c, int16_t *b, int ss, int se, int ah, int al) {
    int k, s, r, rs;
    if (ss == 0) {
        if (ah) { if (getbits(j, 1)) b[0] |= (int16_t)(1 << al); return; }
        s = hdec(j, &j->dc[c->td]) & 15; c->pred += extend(getbits(j, s), s); b[0] = (int16_t)((unsigned)c->pred << al); return;
    }
    if (!ah) {
        if (j->eobrun > 0) { j->eobrun--; return; }
        for (k = ss; k <= se; k++) { rs = hdec(j, &j->ac[c->ta]); r = rs >> 4; s = rs & 15;
            if (s) { k += r; r = extend(getbits(j, s), s); if (k > 63) break; b[ZZ[k]] = (int16_t)((unsigned)r << al); }
            else if (r == 15) k += 15;
            else { j->eobrun = (1 << r) - 1 + getbits(j, r); break; } }
        return;
    }
    {
        int p1 = 1 << al, m1 = -(1 << al);
        k = ss;
        if (!j->eobrun) for (; k <= se; k++) {
            rs = hdec(j, &j->ac[c->ta]); r = rs >> 4; s = rs & 15;
            if (s) s = getbits(j, 1) ? p1 : m1;
            else if (r != 15) { j->eobrun = (1 << r) + getbits(j, r); break; }
            for (; k <= se; k++) { int16_t *q = b + ZZ[k];
                if (*q) { if (getbits(j, 1) && !(*q & p1)) *q = (int16_t)(*q + (*q >= 0 ? p1 : m1)); }
                else if (--r < 0) break; }
            if (s && k <= se) b[ZZ[k]] = (int16_t)s;
        }
        if (j->eobrun > 0) {
            for (; k <= se; k++) { int16_t *q = b + ZZ[k]; if (*q && getbits(j, 1) && !(*q & p1)) *q = (int16_t)(*q + (*q >= 0 ? p1 : m1)); }
            j->eobrun--;
        }
    }
}
static int scan(Jpg *j, Comp **sc, int ns, int ss, int se, int ah, int al) {
    int mx, my, x, y, i, bx, by, left = j->restart;
    j->acc = 0; j->cnt = 0; j->marker = 0; j->eobrun = 0;
    for (i = 0; i < ns; i++) sc[i]->pred = 0;
    if (ns == 1) { mx = sc[0]->bw; my = sc[0]->bh; } else { mx = (j->W + 8 * j->hmax - 1) / (8 * j->hmax); my = (j->H + 8 * j->vmax - 1) / (8 * j->vmax); }
    for (y = 0; y < my; y++) {
        for (x = 0; x < mx; x++) {
            if (j->restart && !left) {
                j->acc = 0; j->cnt = 0; j->eobrun = 0;
                if (!j->marker) {                                       /* look for the marker the bit reader has not reached */
                    while (j->p + 1 < j->n && !(j->d[j->p] == 0xFF && j->d[j->p + 1] != 0 && j->d[j->p + 1] != 0xFF)) j->p++;
                    if (j->p + 1 >= j->n) { j->trunc = 1; return 0; }
                    j->marker = j->d[j->p + 1]; j->p += 2;
                }
                if (j->marker >= 0xD0 && j->marker <= 0xD7) j->marker = 0;      /* another marker: the rest decodes as zeros */
                for (i = 0; i < ns; i++) sc[i]->pred = 0;
                left = j->restart;
            }
            for (i = 0; i < ns; i++) { Comp *c = sc[i]; int nh = ns == 1 ? 1 : c->h, nv = ns == 1 ? 1 : c->v;
                for (by = 0; by < nv; by++) for (bx = 0; bx < nh; bx++) {
                    int16_t *b = c->coef + 64 * ((size_t)(y * nv + by) * c->pbw + (x * nh + bx));
                    if (j->prog) block_prog(j, c, b, ss, se, ah, al); else block_seq(j, c, b); } }
            left--;
        }
        if (j->trunc) return 0;
    }
    if (j->marker > 0) j->p -= 2;                                       /* let the marker loop read it */
    return 1;
}
/* The accurate integer inverse DCT (13-bit constants, 2 extra bits after the first pass), eight columns at a time. */
static inline void idct_pass(__m256i *v, int sh, int add) {
#define K(x, c) _mm256_mullo_epi32(x, _mm256_set1_epi32(c))
#define A(x, y) _mm256_add_epi32(x, y)
#define S(x, y) _mm256_sub_epi32(x, y)
    __m256i rnd = _mm256_set1_epi32((1 << (sh - 1)) + add), z1, z2, z3, z4, z5, t0, t1, t2, t3, t10, t11, t12, t13; __m128i n = _mm_cvtsi32_si128(sh);
    z1 = K(A(v[2], v[6]), 4433); t2 = S(z1, K(v[6], 15137)); t3 = A(z1, K(v[2], 6270));
    t0 = A(_mm256_slli_epi32(A(v[0], v[4]), 13), rnd); t1 = A(_mm256_slli_epi32(S(v[0], v[4]), 13), rnd);
    t10 = A(t0, t3); t13 = S(t0, t3); t11 = A(t1, t2); t12 = S(t1, t2);
    z1 = K(A(v[7], v[1]), -7373); z2 = K(A(v[5], v[3]), -20995); z3 = A(v[7], v[3]); z4 = A(v[5], v[1]); z5 = K(A(z3, z4), 9633);
    z3 = A(K(z3, -16069), z5); z4 = A(K(z4, -3196), z5);
    t0 = A(K(v[7], 2446), A(z1, z3)); t1 = A(K(v[5], 16819), A(z2, z4)); t2 = A(K(v[3], 25172), A(z2, z3)); t3 = A(K(v[1], 12299), A(z1, z4));
    v[0] = _mm256_sra_epi32(A(t10, t3), n); v[7] = _mm256_sra_epi32(S(t10, t3), n); v[1] = _mm256_sra_epi32(A(t11, t2), n); v[6] = _mm256_sra_epi32(S(t11, t2), n);
    v[2] = _mm256_sra_epi32(A(t12, t1), n); v[5] = _mm256_sra_epi32(S(t12, t1), n); v[3] = _mm256_sra_epi32(A(t13, t0), n); v[4] = _mm256_sra_epi32(S(t13, t0), n);
#undef K
#undef A
#undef S
}
static inline void transpose8(__m256i *v) {
    __m256i a[8], b[8]; int i;
    for (i = 0; i < 8; i += 2) { a[i] = _mm256_unpacklo_epi32(v[i], v[i + 1]); a[i + 1] = _mm256_unpackhi_epi32(v[i], v[i + 1]); }
    for (i = 0; i < 8; i += 4) { b[i] = _mm256_unpacklo_epi64(a[i], a[i + 2]); b[i + 1] = _mm256_unpackhi_epi64(a[i], a[i + 2]);
        b[i + 2] = _mm256_unpacklo_epi64(a[i + 1], a[i + 3]); b[i + 3] = _mm256_unpackhi_epi64(a[i + 1], a[i + 3]); }
    for (i = 0; i < 4; i++) { v[i] = _mm256_permute2x128_si256(b[i], b[i + 4], 0x20); v[i + 4] = _mm256_permute2x128_si256(b[i], b[i + 4], 0x31); }
}
static inline __m128i pack8(__m256i a, __m256i b) {                      /* 16 int32 -> 16 clamped bytes, in order */
    __m256i w = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8);
    return _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
}
static void idct(const int16_t *in, const uint16_t *q, uint8_t *out, Py_ssize_t stride) {
    __m256i v[8]; int i, ac = 0;
    for (i = 1; i < 64; i++) ac |= in[i];
    if (!ac) {                                                          /* only a mean: a flat block */
        int d = clamp8(((((int)in[0] * q[0]) * 4 + 16) >> 5) + 128);
        for (i = 0; i < 8; i++) memset(out + i * stride, d, 8);
        return;
    }
    for (i = 0; i < 8; i++) v[i] = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(in + 8 * i))), _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(q + 8 * i))));
    idct_pass(v, 11, 0); transpose8(v); idct_pass(v, 18, 128 << 18); transpose8(v);
    for (i = 0; i < 8; i += 2) { __m128i r = pack8(v[i], v[i + 1]); _mm_storel_epi64((__m128i*)(out + i * stride), r); _mm_storel_epi64((__m128i*)(out + (i + 1) * stride), _mm_srli_si128(r, 8)); }
}
/* one full-size row of a component, by the triangle filter for 2:1 and by repetition for other ratios */
static int up_row(const Jpg *j, const Comp *c, int y, uint8_t *o, uint8_t *tmp) {
    int hx = j->hmax / c->h, vx = j->vmax / c->v, w = c->w, x; Py_ssize_t st = (Py_ssize_t)c->pbw * 8; const uint8_t *r = c->pix + st * (y / vx);
    if (j->hmax % c->h || j->vmax % c->v) return 0;
    if (hx == 1 && vx == 1) { memcpy(o, r, (size_t)j->W); return 1; }
    if (vx == 2 && (hx == 1 || (hx == 2 && w > 2))) {
        int cy = y / 2, ny = y & 1 ? cy + 1 : cy - 1; const uint8_t *s;
        if (ny < 0) ny = 0;
        if (ny >= c->hh) ny = c->hh - 1;
        s = c->pix + st * ny;
        if (hx == 1) { int bias = y & 1 ? 2 : 1; for (x = 0; x < j->W; x++) o[x] = (uint8_t)((r[x] * 3 + s[x] + bias) >> 2); return 1; }
        { uint16_t *t = (uint16_t*)tmp; const __m256i k3 = _mm256_set1_epi16(3), k8 = _mm256_set1_epi16(8), k7 = _mm256_set1_epi16(7);
          for (x = 0; x + 16 <= w; x += 16)
              _mm256_storeu_si256((__m256i*)(t + x), _mm256_add_epi16(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r + x))), k3), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(s + x)))));
          for (; x < w; x++) t[x] = (uint16_t)(r[x] * 3 + s[x]);
          o[0] = (uint8_t)((t[0] * 4 + 8) >> 4); o[1] = (uint8_t)((t[0] * 3 + t[1] + 7) >> 4);
          for (x = 1; x + 17 <= w; x += 16) {
              __m256i c3 = _mm256_mullo_epi16(_mm256_loadu_si256((const __m256i*)(t + x)), k3);
              __m256i e = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, _mm256_loadu_si256((const __m256i*)(t + x - 1))), k8), 4);
              __m256i d = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, _mm256_loadu_si256((const __m256i*)(t + x + 1))), k7), 4);
              _mm256_storeu_si256((__m256i*)(o + 2 * x), _mm256_or_si256(e, _mm256_slli_epi16(d, 8))); }
          for (; x < w - 1; x++) { o[2 * x] = (uint8_t)((t[x] * 3 + t[x - 1] + 8) >> 4); o[2 * x + 1] = (uint8_t)((t[x] * 3 + t[x + 1] + 7) >> 4); }
          o[2 * w - 2] = (uint8_t)((t[w - 1] * 3 + t[w - 2] + 8) >> 4); o[2 * w - 1] = (uint8_t)((t[w - 1] * 4 + 7) >> 4); }
        return 1;
    }
    if (hx == 2 && vx == 1 && w > 2) {
        o[0] = r[0]; o[1] = (uint8_t)((r[0] * 3 + r[1] + 2) >> 2);
        for (x = 1; x < w - 1; x++) { o[2 * x] = (uint8_t)((r[x] * 3 + r[x - 1] + 1) >> 2); o[2 * x + 1] = (uint8_t)((r[x] * 3 + r[x + 1] + 2) >> 2); }
        o[2 * w - 2] = (uint8_t)((r[w - 1] * 3 + r[w - 2] + 1) >> 2); o[2 * w - 1] = r[w - 1];
        return 1;
    }
    for (x = 0; x < j->W; x++) o[x] = r[x / hx];
    return 1;
}
static int jpg_parse(Jpg *j) {
    int i, seen = 0;
#define FAIL(m) do { j->err = m; return 0; } while (0)
    if (j->n < 4 || j->d[0] != 0xFF || j->d[1] != 0xD8) FAIL("not a JPEG file");
    j->p = 2;
    for (;;) {
        int m; Py_ssize_t len, e; const uint8_t *s;
        while (j->p < j->n && j->d[j->p] != 0xFF) j->p++;
        while (j->p < j->n && j->d[j->p] == 0xFF) j->p++;
        if (j->p >= j->n) FAIL("JPEG file is truncated");
        m = j->d[j->p++];
        if (m == 0xD9) { if (!seen) FAIL("JPEG file has no image data"); return 1; }
        if (m == 0 || m == 1 || (m >= 0xD0 && m <= 0xD8)) continue;
        if (j->p + 2 > j->n) FAIL("JPEG file is truncated");
        len = j->d[j->p] << 8 | j->d[j->p + 1]; e = j->p + len; s = j->d + j->p + 2;
        if (len < 2 || e > j->n) FAIL("JPEG file is truncated");
        len -= 2; j->p = e;
        if (m == 0xE0 && len >= 5 && !memcmp(s, "JFIF", 5)) j->jfif = 1;
        else if (m == 0xEE && len >= 12 && !memcmp(s, "Adobe", 5)) { j->adobe = 1; j->transform = s[11]; }
        else if (m == 0xDD) { if (len < 2) FAIL("bad JPEG restart interval"); j->restart = s[0] << 8 | s[1]; }
        else if (m == 0xDB) while (len > 0) { int pr = s[0] >> 4, t = s[0] & 15, sz = pr ? 129 : 65;
            if (t > 3 || pr > 1 || len < sz) FAIL("bad JPEG quantization table");
            for (i = 0; i < 64; i++) j->q[t][ZZ[i]] = pr ? (uint16_t)(s[1 + 2 * i] << 8 | s[2 + 2 * i]) : s[1 + i];
            j->qok[t] = 1; s += sz; len -= sz; }
        else if (m == 0xC4) while (len > 0) { int t = s[0] & 15, n = 0;
            if (len < 17 || t > 3 || s[0] > 0x1F) FAIL("bad JPEG Huffman table");
            for (i = 0; i < 16; i++) n += s[1 + i];
            if (n > 256 || len < 17 + n || !huff_build(s[0] >> 4 ? &j->ac[t] : &j->dc[t], s + 1, s + 17, n)) FAIL("bad JPEG Huffman table");
            s += 17 + n; len -= 17 + n; }
        else if (m == 0xC0 || m == 0xC1 || m == 0xC2) {
            if (j->nc) FAIL("JPEG file has two frames");
            if (len < 6 || len < 6 + 3 * s[5]) FAIL("bad JPEG frame header");
            if (s[0] != 8) FAIL("only 8-bit JPEG files are supported");
            j->prog = m == 0xC2; j->H = s[1] << 8 | s[2]; j->W = s[3] << 8 | s[4];
            if (!j->W || !j->H || (long long)j->W * j->H > MAX_PIXELS) FAIL("bad JPEG image size");
            if (s[5] != 1 && s[5] != 3 && s[5] != 4) FAIL("unsupported number of JPEG components");
            j->nc = s[5]; j->hmax = j->vmax = 1;
            for (i = 0; i < j->nc; i++) { Comp *c = &j->c[i]; c->id = s[6 + 3 * i]; c->h = s[7 + 3 * i] >> 4; c->v = s[7 + 3 * i] & 15; c->tq = s[8 + 3 * i];
                if (!c->h || !c->v || c->h > 4 || c->v > 4 || c->tq > 3) FAIL("bad JPEG sampling factors");
                if (c->h > j->hmax) j->hmax = c->h;
                if (c->v > j->vmax) j->vmax = c->v; }
            for (i = 0; i < j->nc; i++) { Comp *c = &j->c[i];
                c->w = (j->W * c->h + j->hmax - 1) / j->hmax; c->hh = (j->H * c->v + j->vmax - 1) / j->vmax;
                c->bw = (c->w + 7) / 8; c->bh = (c->hh + 7) / 8;
                c->pbw = (j->W + 8 * j->hmax - 1) / (8 * j->hmax) * c->h; c->pbh = (j->H + 8 * j->vmax - 1) / (8 * j->vmax) * c->v;
                if (c->pbw < c->bw) c->pbw = c->bw;
                if (c->pbh < c->bh) c->pbh = c->bh;
                c->coef = (int16_t*)calloc((size_t)c->pbw * c->pbh * 64, 2);
                if (!c->coef) FAIL("out of memory"); }
        }
        else if (m >= 0xC3 && m <= 0xCF && m != 0xC8 && m != 0xCC) FAIL("this kind of JPEG (lossless, hierarchical or arithmetic) is not supported");
        else if (m == 0xDA) { Comp *sc[4]; int ns, k, ss, se, ah, al, blocks = 0;
            if (!j->nc) FAIL("JPEG scan before its frame");
            if (len < 1 || (ns = s[0]) < 1 || ns > 4 || len < 4 + 2 * ns) FAIL("bad JPEG scan header");
            for (i = 0; i < ns; i++) { sc[i] = NULL;
                for (k = 0; k < j->nc; k++) if (j->c[k].id == s[1 + 2 * i]) { sc[i] = &j->c[k]; break; }
                if (!sc[i]) FAIL("bad JPEG scan component");
                for (k = 0; k < i; k++) if (sc[k] == sc[i]) FAIL("bad JPEG scan component");
                sc[i]->td = s[2 + 2 * i] >> 4; sc[i]->ta = s[2 + 2 * i] & 15; blocks += sc[i]->h * sc[i]->v;
                if (sc[i]->td > 3 || sc[i]->ta > 3) FAIL("bad JPEG table number"); }
            if (ns > 1 && blocks > 10) FAIL("bad JPEG sampling factors");
            ss = s[1 + 2 * ns]; se = s[2 + 2 * ns]; ah = s[3 + 2 * ns] >> 4; al = s[3 + 2 * ns] & 15;
            if (!j->prog) { ss = 0; se = 63; ah = al = 0; }
            else if (ss > se || se > 63 || al > 13 || (ss == 0 && se != 0) || (ss && ns != 1)) FAIL("bad progressive JPEG scan");
            for (i = 0; i < ns; i++) {
                if ((ss == 0 && !ah && !j->dc[sc[i]->td].ok) || (se > 0 && !j->ac[sc[i]->ta].ok)) FAIL("JPEG Huffman table missing");
                if (!sc[i]->latched) { if (!j->qok[sc[i]->tq]) FAIL("JPEG quantization table missing");
                    memcpy(sc[i]->q, j->q[sc[i]->tq], sizeof sc[i]->q); sc[i]->latched = 1; } }
            if (!scan(j, sc, ns, ss, se, ah, al)) FAIL("JPEG file is truncated");
            seen = 1;
        }
    }
}
static void ycc_rgb(const uint8_t *Y, const uint8_t *cb, const uint8_t *cr, uint8_t *o, int n) {
    int x = 0; const __m256i h = _mm256_set1_epi32(32768), m = _mm256_set1_epi32(128);
    const __m128i sr0 = _mm_setr_epi8(0,-1,-1,1,-1,-1,2,-1,-1,3,-1,-1,4,-1,-1,5), sr1 = _mm_setr_epi8(-1,-1,6,-1,-1,7,-1,-1,8,-1,-1,9,-1,-1,10,-1), sr2 = _mm_setr_epi8(-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1,-1),
        sg0 = _mm_setr_epi8(-1,0,-1,-1,1,-1,-1,2,-1,-1,3,-1,-1,4,-1,-1), sg1 = _mm_setr_epi8(5,-1,-1,6,-1,-1,7,-1,-1,8,-1,-1,9,-1,-1,10), sg2 = _mm_setr_epi8(-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1);
    for (; x + 16 <= n; x += 16) {
        __m256i R[2], G[2], B[2]; __m128i r, g, b; int i;
        for (i = 0; i < 2; i++) {
            __m256i y = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(Y + x + 8 * i)));
            __m256i u = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(cb + x + 8 * i))), m), v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(cr + x + 8 * i))), m);
            R[i] = _mm256_add_epi32(y, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(v, _mm256_set1_epi32(91881)), h), 16));
            G[i] = _mm256_add_epi32(y, _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u, _mm256_set1_epi32(-22554)), _mm256_mullo_epi32(v, _mm256_set1_epi32(-46802))), h), 16));
            B[i] = _mm256_add_epi32(y, _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(u, _mm256_set1_epi32(116130)), h), 16));
        }
        r = pack8(R[0], R[1]); g = pack8(G[0], G[1]); b = pack8(B[0], B[1]);
        /* blue sits one byte after green: green's shuffles shifted by one */
#define PUT(k, s1, s2, bb) _mm_storeu_si128((__m128i*)(o + 3 * x + 16 * k), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r, s1), _mm_shuffle_epi8(g, s2)), bb))
        PUT(0, sr0, sg0, _mm_shuffle_epi8(b, _mm_setr_epi8(-1,-1,0,-1,-1,1,-1,-1,2,-1,-1,3,-1,-1,4,-1)));
        PUT(1, sr1, sg1, _mm_shuffle_epi8(b, _mm_setr_epi8(-1,5,-1,-1,6,-1,-1,7,-1,-1,8,-1,-1,9,-1,-1)));
        PUT(2, sr2, sg2, _mm_shuffle_epi8(b, _mm_setr_epi8(10,-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15)));
#undef PUT
    }
    for (; x < n; x++) { int y = Y[x], u = cb[x] - 128, v = cr[x] - 128;
        o[3 * x] = clamp8(y + ((91881 * v + 32768) >> 16)); o[3 * x + 1] = clamp8(y + ((-22554 * u - 46802 * v + 32768) >> 16)); o[3 * x + 2] = clamp8(y + ((116130 * u + 32768) >> 16)); }
}
static int jpg_pixels(Jpg *j, uint8_t *out) {
    int i, x, y, ycc, bad = 0, big = (long long)j->W * j->H > 500000;
    for (i = 0; i < j->nc; i++) { Comp *c = &j->c[i]; Py_ssize_t st = (Py_ssize_t)c->pbw * 8; int by;
        if (j->hmax % c->h || j->vmax % c->v) { j->err = "unsupported JPEG sampling factors"; return 0; }
        c->pix = (uint8_t*)malloc((size_t)st * c->pbh * 8);
        if (!c->pix) { j->err = "out of memory"; return 0; }
        #pragma omp parallel for if(big) schedule(static)
        for (by = 0; by < c->pbh; by++) { int bx; for (bx = 0; bx < c->pbw; bx++) idct(c->coef + 64 * ((size_t)by * c->pbw + bx), c->q, c->pix + st * by * 8 + bx * 8, st); }
        free(c->coef); c->coef = NULL; }
    if (j->nc == 3) ycc = j->jfif ? 1 : j->adobe ? j->transform != 0 : !(j->c[0].id == 'R' && j->c[1].id == 'G' && j->c[2].id == 'B');
    else ycc = j->nc == 4 && j->adobe && j->transform != 0;
    #pragma omp parallel if(big) private(i, x)
    {
        size_t rw = (size_t)j->W + 64; uint8_t *rows = (uint8_t*)malloc(rw * 6);       /* 4 rows and the upsampler's uint16 row */
        if (!rows) {
            #pragma omp atomic
            bad++;
        }
        #pragma omp for schedule(static)
        for (y = 0; y < j->H; y++) {
            uint8_t *o = out + (size_t)y * j->W * j->nc, *r[4];
            if (!rows) continue;
            for (i = 0; i < j->nc; i++) { r[i] = rows + i * rw; up_row(j, &j->c[i], y, r[i], rows + 4 * rw); }
            if (j->nc == 1) memcpy(o, r[0], (size_t)j->W);
            else if (j->nc == 3 && ycc) ycc_rgb(r[0], r[1], r[2], o, j->W);
            else if (ycc) for (x = 0; x < j->W; x++, o += 4) { int Y = r[0][x], u = r[1][x] - 128, v = r[2][x] - 128;
                o[0] = clamp8(255 - (Y + ((91881 * v + 32768) >> 16))); o[1] = clamp8(255 - (Y + ((-22554 * u - 46802 * v + 32768) >> 16)));
                o[2] = clamp8(255 - (Y + ((116130 * u + 32768) >> 16))); o[3] = r[3][x]; }
            else for (x = 0; x < j->W; x++) for (i = 0; i < j->nc; i++) *o++ = r[i][x];
        }
        free(rows);
    }
    if (bad) { j->err = "out of memory"; return 0; }
    return 1;
}
static PyObject* py_jpeg_decode(PyObject *self, PyObject *arg) {
    Py_buffer b; Jpg *j; PyObject *res = NULL; int ok, i; (void)self;
    if (PyObject_GetBuffer(arg, &b, PyBUF_SIMPLE) < 0) return NULL;
    j = (Jpg*)calloc(1, sizeof *j);
    if (!j) { PyBuffer_Release(&b); return PyErr_NoMemory(); }
    j->d = (const uint8_t*)b.buf; j->n = b.len;
    Py_BEGIN_ALLOW_THREADS ok = jpg_parse(j); Py_END_ALLOW_THREADS
    if (ok) for (i = 0; i < j->nc; i++) if (!j->c[i].latched) { j->err = "JPEG component without data"; ok = 0; }
    if (ok && (res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)j->W * j->H * j->nc))) {
        uint8_t *o = (uint8_t*)PyBytes_AS_STRING(res);
        Py_BEGIN_ALLOW_THREADS ok = jpg_pixels(j, o); Py_END_ALLOW_THREADS
        if (!ok) Py_CLEAR(res);
    }
    if (!ok) PyErr_SetString(PyExc_ValueError, j->err ? j->err : "bad JPEG file");
    if (res) res = Py_BuildValue("iiiN", j->W, j->H, j->nc, res);
    for (i = 0; i < 4; i++) { free(j->c[i].coef); free(j->c[i].pix); }
    free(j); PyBuffer_Release(&b);
    return res;
}

/* ===================================================================== PNG, LZW */
static PyObject* py_png_unfilter(PyObject *self, PyObject *args) {       /* (data, row bytes, bytes per pixel, rows) */
    Py_buffer b; Py_ssize_t st, bpp, h, y, x; PyObject *res; uint8_t *o, *up = NULL; const uint8_t *s; (void)self;
    if (!PyArg_ParseTuple(args, "y*nnn", &b, &st, &bpp, &h)) return NULL;
    if (st < 1 || bpp < 1 || bpp > 8 || h < 0 || h > b.len / (st + 1)) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "PNG image data is truncated"); return NULL; }
    if (!(res = PyBytes_FromStringAndSize(NULL, st * h))) { PyBuffer_Release(&b); return NULL; }
    o = (uint8_t*)PyBytes_AS_STRING(res); s = (const uint8_t*)b.buf;
    for (y = 0; y < h; y++, up = o, o += st, s += st) {
        int f = *s++;
        if (f > 4) { Py_DECREF(res); PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad PNG filter"); return NULL; }
        if (f == 0 || (f == 2 && !up)) { memcpy(o, s, (size_t)st); continue; }
        for (x = 0; x < st; x++) { int a = x >= bpp ? o[x - bpp] : 0, u = up ? up[x] : 0, p;
            if (f == 1) p = a; else if (f == 2) p = u; else if (f == 3) p = (a + u) >> 1;
            else { int c = up && x >= bpp ? up[x - bpp] : 0, pa = abs(u - c), pb = abs(a - c), pc = abs(a + u - 2 * c); p = pa <= pb && pa <= pc ? a : pb <= pc ? u : c; }
            o[x] = (uint8_t)(s[x] + p); }
    }
    PyBuffer_Release(&b);
    return res;
}
static PyObject* py_lzw_decode(PyObject *self, PyObject *args) {         /* (data, literal bits, size, tiff) */
    Py_buffer b; int lit, tiff; Py_ssize_t size, o = 0, p = 0; PyObject *res; uint8_t *out, *st = NULL, *suf = NULL; uint16_t *pre = NULL; const uint8_t *d;
    uint32_t acc = 0; int cnt = 0, w, clear, next, prev = -1, first = 0; (void)self;
    if (!PyArg_ParseTuple(args, "y*inp", &b, &lit, &size, &tiff)) return NULL;
    if (lit < 1 || lit > 8 || size < 0 || size > MAX_PIXELS * 8) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad LZW parameters"); return NULL; }
    res = PyBytes_FromStringAndSize(NULL, size); st = (uint8_t*)malloc(4097); suf = (uint8_t*)malloc(4096); pre = (uint16_t*)malloc(4096 * 2);
    if (!res || !st || !suf || !pre) { Py_XDECREF(res); free(st); free(suf); free(pre); PyBuffer_Release(&b); return PyErr_NoMemory(); }
    out = (uint8_t*)PyBytes_AS_STRING(res); d = (const uint8_t*)b.buf; clear = 1 << lit; next = clear + 2; w = lit + 1;
    while (o < size) {
        int code, c, sp = 0;
        while (cnt < w) { if (p >= b.len) goto done; if (tiff) acc = acc << 8 | d[p++]; else acc |= (uint32_t)d[p++] << cnt; cnt += 8; }
        if (tiff) code = (acc >> (cnt - w)) & ((1 << w) - 1); else { code = acc & ((1 << w) - 1); acc >>= w; }
        cnt -= w;
        if (code == clear) { next = clear + 2; w = lit + 1; prev = -1; continue; }
        if (code == clear + 1) break;
        if (prev < 0) { if (code >= clear) goto bad; out[o++] = (uint8_t)code; prev = first = code; continue; }
        if (code > next || (code == next && next >= 4096)) goto bad;
        c = code;
        if (code == next) { st[sp++] = (uint8_t)first; c = prev; }
        while (c >= clear) { if (sp > 4095) goto bad; st[sp++] = suf[c]; c = pre[c]; }
        st[sp++] = (uint8_t)c; first = c;
        while (sp && o < size) out[o++] = st[--sp];
        if (next < 4096) { pre[next] = (uint16_t)prev; suf[next] = (uint8_t)first; next++; if (next + (tiff ? 1 : 0) >= (1 << w) && w < 12) w++; }
        prev = code;
    }
done:
    free(st); free(suf); free(pre); PyBuffer_Release(&b);
    if (o < size) { Py_DECREF(res); PyErr_SetString(PyExc_ValueError, "LZW image data is truncated"); return NULL; }
    return res;
bad:
    free(st); free(suf); free(pre); PyBuffer_Release(&b); Py_DECREF(res); PyErr_SetString(PyExc_ValueError, "corrupt LZW image data"); return NULL;
}

/* ===================================================================== resize */
static double sinc(double x) { if (x == 0.0) return 1.0; x *= 3.14159265358979323846; return sin(x) / x; }
static double kern(int f, double x) {
    if (f == 4) return x > -0.5 && x <= 0.5 ? 1.0 : 0.0;
    if (f == 1) return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3) : 0.0;
    if (x < 0) x = -x;
    if (f == 2) return x < 1.0 ? 1.0 - x : 0.0;
    if (f == 5) { if (x == 0.0) return 1.0; if (x >= 1.0) return 0.0; x *= 3.14159265358979323846; return sin(x) / x * (0.54 + 0.46 * cos(x)); }
    if (x < 1.0) return ((-0.5 + 2.0) * x - (-0.5 + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * -0.5;
    return 0.0;
}
static int coeffs(int in, int out, int f, int **bounds, int **kk) {
    static const double sup[6] = {0, 3, 1, 2, 0.5, 1};
    double scale = (double)in / out, fs = scale < 1 ? 1 : scale, support = sup[f] * fs, *k; int ks = (int)ceil(support) * 2 + 1, xx, x;
    k = (double*)malloc((size_t)ks * sizeof *k); *bounds = (int*)malloc((size_t)out * 2 * sizeof(int)); *kk = (int*)calloc((size_t)out * ks, sizeof(int));
    if (!k || !*bounds || !*kk) { free(k); free(*bounds); free(*kk); *bounds = *kk = NULL; return 0; }
    for (xx = 0; xx < out; xx++) {
        double c = (xx + 0.5) * scale, ww = 0, ss = 1.0 / fs; int a = (int)(c - support + 0.5), e = (int)(c + support + 0.5);
        if (a < 0) a = 0;
        if (e > in) e = in;
        e -= a;
        for (x = 0; x < e; x++) { k[x] = kern(f, (x + a - c + 0.5) * ss); ww += k[x]; }
        for (x = 0; x < e; x++) { double v = ww != 0.0 ? k[x] / ww : k[x]; (*kk)[(size_t)xx * ks + x] = (int)((v < 0 ? -0.5 : 0.5) + v * (1 << 22)); }
        (*bounds)[xx * 2] = a; (*bounds)[xx * 2 + 1] = e;
    }
    free(k);
    return ks;
}
static int pass_h(const uint8_t *s, int w, int h, int c, int nw, int f, uint8_t *out) {
    int *bd, *kk, ks = coeffs(w, nw, f, &bd, &kk), y; const uint8_t *end = s + (size_t)w * h * c;
    if (!ks) return 0;
    #pragma omp parallel for if((long long)w * h > 500000) schedule(static)
    for (y = 0; y < h; y++) { const uint8_t *r = s + (size_t)y * w * c; uint8_t *o = out + (size_t)y * nw * c; int x, i, k;
        for (x = 0; x < nw; x++, o += c) { const int *q = kk + (size_t)x * ks; const uint8_t *a = r + (size_t)bd[2 * x] * c; int n = bd[2 * x + 1];
            if (c >= 3) { __m128i t = _mm_set1_epi32(1 << 21); int32_t v; uint8_t px[4];
                for (k = 0; k < n; k++, a += c) { if (a + 4 <= end) memcpy(&v, a, 4); else { v = 0; memcpy(&v, a, (size_t)c); }
                    t = _mm_add_epi32(t, _mm_mullo_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(v)), _mm_set1_epi32(q[k]))); }
                t = _mm_srai_epi32(t, 22); t = _mm_packus_epi16(_mm_packs_epi32(t, t), t); v = _mm_cvtsi128_si32(t); memcpy(px, &v, 4); memcpy(o, px, (size_t)c); }
            else for (i = 0; i < c; i++) { int t = 1 << 21; for (k = 0; k < n; k++) t += a[k * c + i] * q[k]; o[i] = clamp8(t >> 22); } } }
    free(bd); free(kk);
    return 1;
}
static int pass_v(const uint8_t *s, int w, int h, int c, int nh, int f, uint8_t *out) {
    int *bd, *kk, ks = coeffs(h, nh, f, &bd, &kk), y; Py_ssize_t st = (Py_ssize_t)w * c;
    if (!ks) return 0;
    #pragma omp parallel for if((long long)w * h > 500000) schedule(static)
    for (y = 0; y < nh; y++) { const int *q = kk + (size_t)y * ks; int n = bd[2 * y + 1], k; Py_ssize_t z = 0; uint8_t *o = out + st * y; const uint8_t *a = s + st * bd[2 * y];
        for (; z + 16 <= st; z += 16) { __m256i t0 = _mm256_set1_epi32(1 << 21), t1 = t0;
            for (k = 0; k < n; k++) { __m128i p = _mm_loadu_si128((const __m128i*)(a + st * k + z)); __m256i m = _mm256_set1_epi32(q[k]);
                t0 = _mm256_add_epi32(t0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(p), m)); t1 = _mm256_add_epi32(t1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(p, 8)), m)); }
            _mm_storeu_si128((__m128i*)(o + z), pack8(_mm256_srai_epi32(t0, 22), _mm256_srai_epi32(t1, 22))); }
        for (; z < st; z++) { int t = 1 << 21; for (k = 0; k < n; k++) t += a[st * k + z] * q[k]; o[z] = clamp8(t >> 22); } }
    free(bd); free(kk);
    return 1;
}
static PyObject* py_resize(PyObject *self, PyObject *args) {             /* (pixels, w, h, channels, new w, new h, filter) */
    Py_buffer b; int w, h, c, nw, nh, f, x, y, i, ok = 1; PyObject *res; uint8_t *out, *mid = NULL; const uint8_t *s; (void)self;
    if (!PyArg_ParseTuple(args, "y*iiiiii", &b, &w, &h, &c, &nw, &nh, &f)) return NULL;
    if (w < 1 || h < 1 || nw < 1 || nh < 1 || c < 1 || c > 4 || f < 0 || f > 5 || (long long)nw * nh > MAX_PIXELS || (long long)nw * h > MAX_PIXELS * 4
        || (long long)w * nh > MAX_PIXELS * 4 || b.len < (Py_ssize_t)w * h * c) {
        PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "resize: bad size"); return NULL; }
    if (!(res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)nw * nh * c))) { PyBuffer_Release(&b); return NULL; }
    out = (uint8_t*)PyBytes_AS_STRING(res); s = (const uint8_t*)b.buf;
    Py_BEGIN_ALLOW_THREADS
    if (nw == w && nh == h) memcpy(out, s, (size_t)w * h * c);
    else if (f == 0) {                                                   /* nearest; positions accumulate as in Pillow */
        double sx = (double)w / nw, sy = (double)h / nh, xo, yo = sy * 0.5; int *xi = (int*)malloc((size_t)nw * sizeof(int));
        if (!xi) ok = 0;
        else {
            for (x = 0, xo = sx * 0.5; x < nw; x++, xo += sx) xi[x] = (int)xo < w ? (int)xo : w - 1;
            for (y = 0; y < nh; y++, yo += sy) { const uint8_t *r = s + (size_t)((int)yo < h ? (int)yo : h - 1) * w * c; uint8_t *o = out + (size_t)y * nw * c;
                for (x = 0; x < nw; x++) for (i = 0; i < c; i++) *o++ = r[xi[x] * c + i]; }
            free(xi);
        }
    }
    else if (nw == w) ok = pass_v(s, w, h, c, nh, f, out);
    else if (nh == h) ok = pass_h(s, w, h, c, nw, f, out);
    else if (h > nh && h - nh > (w - nw) * 2)                            /* Pillow's rule for doing the vertical pass first */
        ok = (mid = (uint8_t*)malloc((size_t)w * nh * c)) && pass_v(s, w, h, c, nh, f, mid) && pass_h(mid, w, nh, c, nw, f, out);
    else ok = (mid = (uint8_t*)malloc((size_t)nw * h * c)) && pass_h(s, w, h, c, nw, f, mid) && pass_v(mid, nw, h, c, nh, f, out);
    free(mid);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&b);
    if (!ok) { Py_DECREF(res); return PyErr_NoMemory(); }
    return res;
}
/* luma(pixels, channels) -> L pixels (ITU-R 601, 16-bit fixed point) */
static PyObject* py_luma(PyObject *self, PyObject *args) {
    Py_buffer b; Py_ssize_t c, n, i; PyObject *res; (void)self;
    if (!PyArg_ParseTuple(args, "y*n", &b, &c)) return NULL;
    if (c < 3 || c > 4) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "luma: 3 or 4 channels"); return NULL; }
    n = b.len / c;
    if ((res = PyBytes_FromStringAndSize(NULL, n))) { const uint8_t *s = (const uint8_t*)b.buf; uint8_t *o = (uint8_t*)PyBytes_AS_STRING(res);
        for (i = 0; i < n; i++, s += c) o[i] = (uint8_t)((s[0] * 19595 + s[1] * 38470 + s[2] * 7471 + 0x8000) >> 16); }
    PyBuffer_Release(&b);
    return res;
}
#include "vp_webp.h"

static PyMethodDef methods[] = {
    {"webp_decode", py_webp_decode, METH_VARARGS, "webp_decode(frame, lossless, alpha) -> (width, height, channels, pixels)"},
    {"jpeg_decode", py_jpeg_decode, METH_O, "jpeg_decode(data) -> (width, height, channels, pixels)"},
    {"png_unfilter", py_png_unfilter, METH_VARARGS, "png_unfilter(data, row_bytes, bytes_per_pixel, rows) -> bytes"},
    {"lzw_decode", py_lzw_decode, METH_VARARGS, "lzw_decode(data, literal_bits, size, tiff) -> bytes"},
    {"resize", py_resize, METH_VARARGS, "resize(pixels, w, h, channels, new_w, new_h, filter) -> bytes"},
    {"luma", py_luma, METH_VARARGS, "luma(pixels, channels) -> bytes"},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_img", "Image decoding and resampling", -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__vp_img(void) { return PyModule_Create(&mod); }
