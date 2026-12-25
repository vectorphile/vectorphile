/*
 * vp_gemm.h - matrix products for every element type.
 *
 * C (M x N) = A (M x K) B (K x N) with any strides for A and B, so transposed operands need no copy. The inner kernel
 * multiplies up to 6 rows of A by NR columns of B. B is packed into slivers of NR columns, KC rows at a time, once for
 * all threads; small products read it where it is. A is read row by row; when its rows are not contiguous a block is
 * copied first. Each thread takes blocks of rows, and when none is left it helps to finish the blocks of the others.
 *
 * The part under VPG_T is a template, included once for float and once for double.
 */
#ifndef VPG_T
#ifndef VP_GEMM_H
#define VP_GEMM_H
#define VPG_BLOCKS 32                                   /* row blocks in one parallel job */
#define VPG_MR 6
#define VPG_KC 384
#define VPG_NC 4080
#define VPG_CAT_(a, b) a##_##b
#define VPG_CAT(a, b) VPG_CAT_(a, b)
#define VPG_N(name) VPG_CAT(name, VPG_S)
#define VPG_R1(F) F(0)
#define VPG_R2(F) VPG_R1(F) F(1)
#define VPG_R3(F) VPG_R2(F) F(2)
#define VPG_R4(F) VPG_R3(F) F(3)
#define VPG_R5(F) VPG_R4(F) F(4)
#define VPG_R6(F) VPG_R5(F) F(5)

/* scratch memory: [thread][0] packed B, [thread][1] copied A; kept for the next product */
static struct { char *p; size_t n; } vpg_mem[VP_POOL_MAX][2];
static void *vpg_scratch(int which, size_t n) {
    char **p = &vpg_mem[vp_tid][which].p; size_t *have = &vpg_mem[vp_tid][which].n;
    if (*have < n) {
        if (*p) vp_aligned_free(*p);
        *p = (char*)vp_aligned_alloc(64, n); *have = *p ? n : 0;
    }
    return *p;
}
static const int32_t vpg_mask_f[32] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
static const int64_t vpg_mask_d[16] = {-1,-1,-1,-1,-1,-1,-1,-1};
/* 8 x 8 floats, 4 x 4 doubles: d[j*ds + i] = s[i*ss + j] */
static void vpg_tr_f(const float *s, Py_ssize_t ss, float *d, Py_ssize_t ds) { vpo_tr8(s, ss, d, ds); }
static void vpg_tr_d(const double *s, Py_ssize_t ss, double *d, Py_ssize_t ds) {
    __m256d a = _mm256_loadu_pd(s), b = _mm256_loadu_pd(s + ss), c = _mm256_loadu_pd(s + 2*ss), e = _mm256_loadu_pd(s + 3*ss);
    __m256d p = _mm256_unpacklo_pd(a, b), q = _mm256_unpackhi_pd(a, b), r = _mm256_unpacklo_pd(c, e), t = _mm256_unpackhi_pd(c, e);
    _mm256_storeu_pd(d, _mm256_permute2f128_pd(p, r, 0x20)); _mm256_storeu_pd(d + ds, _mm256_permute2f128_pd(q, t, 0x20));
    _mm256_storeu_pd(d + 2*ds, _mm256_permute2f128_pd(p, r, 0x31)); _mm256_storeu_pd(d + 3*ds, _mm256_permute2f128_pd(q, t, 0x31));
}

#define VPG_T float
#define VPG_S f
#define VPG_NR 16
#define VPG_MC 192
#define VPG_V __m256
#define VPG_W 8
#define VPG_LOAD _mm256_loadu_ps
#define VPG_STORE _mm256_storeu_ps
#define VPG_MLOAD _mm256_maskload_ps
#define VPG_MSTORE _mm256_maskstore_ps
#define VPG_ADD _mm256_add_ps
#define VPG_FMA _mm256_fmadd_ps
#define VPG_BC _mm256_broadcast_ss
#define VPG_ZERO _mm256_setzero_ps
#include "vp_gemm.h"
#undef VPG_T
#undef VPG_S
#undef VPG_NR
#undef VPG_MC
#undef VPG_V
#undef VPG_W
#undef VPG_LOAD
#undef VPG_STORE
#undef VPG_MLOAD
#undef VPG_MSTORE
#undef VPG_ADD
#undef VPG_FMA
#undef VPG_BC
#undef VPG_ZERO
#define VPG_T double
#define VPG_S d
#define VPG_NR 8
#define VPG_MC 96
#define VPG_V __m256d
#define VPG_W 4
#define VPG_LOAD _mm256_loadu_pd
#define VPG_STORE _mm256_storeu_pd
#define VPG_MLOAD _mm256_maskload_pd
#define VPG_MSTORE _mm256_maskstore_pd
#define VPG_ADD _mm256_add_pd
#define VPG_FMA _mm256_fmadd_pd
#define VPG_BC _mm256_broadcast_sd
#define VPG_ZERO _mm256_setzero_pd
#include "vp_gemm.h"
#undef VPG_T

/* integers wrap, as everywhere */
typedef struct { const char *A, *B; char *C; Py_ssize_t ra, ca, rb, cb, M, K, N; } vpg_args;
#define VPG_INT(K_, T, U) \
static void vpg_rows_##K_(const vpg_args *g, Py_ssize_t s, Py_ssize_t e) { \
    Py_ssize_t i, p, j; \
    for (i = s; i < e; i++) { \
        T *c = (T*)g->C + i * g->N; const T *a = (const T*)g->A + i * g->ra; \
        memset(c, 0, g->N * sizeof(T)); \
        for (p = 0; p < g->K; p++) { const U v = (U)a[p * g->ca]; const T *b = (const T*)g->B + p * g->rb; if (!v) continue; \
            if (g->cb == 1) for (j = 0; j < g->N; j++) c[j] = (T)((U)c[j] + v * (U)b[j]); \
            else for (j = 0; j < g->N; j++) c[j] = (T)((U)c[j] + v * (U)b[j * g->cb]); } } }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4018 4146 4244 4245 4267)
#endif
VTY_INTS(VPG_INT)
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
static void vpg_one(int c, const vpg_args *g, int threads) {
    if (c == 'f') { vpg_gemm_f((const float*)g->A, g->ra, g->ca, (const float*)g->B, g->rb, g->cb, (float*)g->C, g->M, g->K, g->N, threads); return; }
    if (c == 'd') { vpg_gemm_d((const double*)g->A, g->ra, g->ca, (const double*)g->B, g->rb, g->cb, (double*)g->C, g->M, g->K, g->N, threads); return; }
#define X(K_, T, U) if (c == VTY_C(K_)) { vpg_rows_##K_(g, 0, g->M); return; }
    VTY_INTS(X)
#undef X
}
/* several products, or the rows of one integer product, as tasks */
static struct { vpg_args g; int c, nd, sz; Py_ssize_t n[33], sa[33], sb[33], part; } vpg_b;
static void vpg_batch_task(Py_ssize_t i) {
    vpg_args g = vpg_b.g; int d; Py_ssize_t q = i, a = 0, b = 0;
    for (d = vpg_b.nd - 1; d >= 0; d--) { a += q % vpg_b.n[d] * vpg_b.sa[d]; b += q % vpg_b.n[d] * vpg_b.sb[d]; q /= vpg_b.n[d]; }
    g.A += a * vpg_b.sz; g.B += b * vpg_b.sz; g.C += i * g.M * g.N * vpg_b.sz;
    vpg_one(vpg_b.c, &g, 1);
}
static void vpg_int_task(Py_ssize_t i) {
    vpg_args g = vpg_b.g; Py_ssize_t s = i * vpg_b.part, m = g.M - s < vpg_b.part ? g.M - s : vpg_b.part;
    g.A += s * g.ra * vpg_b.sz; g.C += s * g.N * vpg_b.sz; g.M = m; vpg_one(vpg_b.c, &g, 1);
}
/* C = A B for a batch of shape n[nd]: matrices A at strides sa (rows ra, columns ca apart), B alike; C is dense: n + (M, N) */
static void vpg_product(int c, const char *A, const Py_ssize_t *sa, Py_ssize_t ra, Py_ssize_t ca, const char *B, const Py_ssize_t *sb, Py_ssize_t rb, Py_ssize_t cb,
                        char *C, int nd, const Py_ssize_t *n, Py_ssize_t M, Py_ssize_t K, Py_ssize_t N) {
    int i; const int isf = c == 'f' || c == 'd'; Py_ssize_t batch = 1, k; vpg_args g; double w;
    vpg_b.sz = vty_size(c); vpg_b.c = c;
    for (i = 0; i < nd; i++) { vpg_b.n[i] = n[i]; vpg_b.sa[i] = sa[i]; vpg_b.sb[i] = sb[i]; batch *= n[i]; }
    if (batch * M * N == 0) return;
    if (!K) { memset(C, 0, batch * M * N * vpg_b.sz); return; }                /* sums over nothing */
    g.A = A; g.B = B; g.C = C; g.ra = ra; g.ca = ca; g.rb = rb; g.cb = cb; g.M = M; g.K = K; g.N = N;
    for (i = nd - 1; i >= 0; i--) {                                    /* one B for a run of A that lie behind each other: more rows of one product */
        if (vpg_b.n[i] != 1 && (vpg_b.sb[i] || vpg_b.sa[i] != g.M * g.ra)) break;
        g.M *= vpg_b.n[i]; batch /= vpg_b.n[i];
    }
    vpg_b.nd = i + 1; vpg_b.g = g; w = (double)g.M * g.N * g.K;
    if (batch > 1 && (w < 2e6 || batch >= 2 * vp_pool_size())) vp_run_work(vpg_batch_task, batch, w * batch * (isf ? 0.25 : 2));
    else for (k = 0; k < batch; k++) {
        if (isf) { vpg_args h = g; int d; Py_ssize_t q = k, a = 0, b = 0;
            for (d = vpg_b.nd - 1; d >= 0; d--) { a += q % vpg_b.n[d] * vpg_b.sa[d]; b += q % vpg_b.n[d] * vpg_b.sb[d]; q /= vpg_b.n[d]; }
            h.A += a * vpg_b.sz; h.B += b * vpg_b.sz; h.C += k * g.M * g.N * vpg_b.sz; vpg_one(c, &h, vp_pool_size()); }
        else if (batch > 1) vpg_batch_task(k);
        else { vpg_b.part = g.M / 64 + 1; vp_run_work(vpg_int_task, (g.M + vpg_b.part - 1) / vpg_b.part, w * 2); }
    }
}
#endif /* VP_GEMM_H */

#else  /* ═════════════ template ═════════════ */

/* C (mr x nr) = [C +] A (mr x kc, rows lda apart) B (kc x nr, rows ldb apart); k: nr = NR, m: any nr up to NR */
#define VPG_DECL(i) VPG_V a##i = VPG_ZERO(), b##i = VPG_ZERO();
#define VPG_MULADD(i) t = VPG_BC((i) < 3 ? A + (i)*lda : E + ((i) - 3)*lda); a##i = VPG_FMA(t, x, a##i); b##i = VPG_FMA(t, y, b##i);
#define VPG_SUM(i) a##i = VPG_ADD(a##i, VPG_LOAD(C + (i)*ldc)); b##i = VPG_ADD(b##i, VPG_LOAD(C + (i)*ldc + VPG_W));
#define VPG_SAVE(i) VPG_STORE(C + (i)*ldc, a##i); VPG_STORE(C + (i)*ldc + VPG_W, b##i);
#define VPG_MSUM(i) a##i = VPG_ADD(a##i, VPG_MLOAD(C + (i)*ldc, u)); b##i = VPG_ADD(b##i, VPG_MLOAD(C + (i)*ldc + VPG_W, v));
#define VPG_MSAVE(i) VPG_MSTORE(C + (i)*ldc, u, a##i); VPG_MSTORE(C + (i)*ldc + VPG_W, v, b##i);
#define VPG_FETCH(i) _mm_prefetch((const char*)(C + (i)*ldc), _MM_HINT_T0); _mm_prefetch((const char*)(C + (i)*ldc + VPG_NR - 1), _MM_HINT_T0);
#define VPG_KERN(n) \
static void VPG_CAT(VPG_N(vpg_k), n)(Py_ssize_t kc, const VPG_T *A, Py_ssize_t lda, const VPG_T *B, Py_ssize_t ldb, VPG_T *C, Py_ssize_t ldc, int add) { \
    const VPG_T *E = A + 3*lda; VPG_R##n(VPG_DECL) VPG_R##n(VPG_FETCH) \
    for (; kc; kc--, B += ldb, A++, E++) { VPG_V x = VPG_LOAD(B), y = VPG_LOAD(B + VPG_W), t; VPG_R##n(VPG_MULADD) } \
    if (add) { VPG_R##n(VPG_SUM) } VPG_R##n(VPG_SAVE) } \
static void VPG_CAT(VPG_N(vpg_m), n)(Py_ssize_t kc, const VPG_T *A, Py_ssize_t lda, const VPG_T *B, Py_ssize_t ldb, VPG_T *C, Py_ssize_t ldc, int add, __m256i u, __m256i v) { \
    const VPG_T *E = A + 3*lda; VPG_R##n(VPG_DECL) \
    for (; kc; kc--, B += ldb, A++, E++) { VPG_V x = VPG_MLOAD(B, u), y = VPG_MLOAD(B + VPG_W, v), t; VPG_R##n(VPG_MULADD) } \
    if (add) { VPG_R##n(VPG_MSUM) } VPG_R##n(VPG_MSAVE) }
VPG_KERN(1) VPG_KERN(2) VPG_KERN(3) VPG_KERN(4) VPG_KERN(5) VPG_KERN(6)
#undef VPG_DECL
#undef VPG_MULADD
#undef VPG_SUM
#undef VPG_SAVE
#undef VPG_MSUM
#undef VPG_MSAVE
#undef VPG_FETCH
#undef VPG_KERN
#define VPG_PICK(k, ...) switch (mr) { case 6: VPG_CAT(VPG_N(k), 6)(__VA_ARGS__); break; case 5: VPG_CAT(VPG_N(k), 5)(__VA_ARGS__); break; case 4: VPG_CAT(VPG_N(k), 4)(__VA_ARGS__); break; \
    case 3: VPG_CAT(VPG_N(k), 3)(__VA_ARGS__); break; case 2: VPG_CAT(VPG_N(k), 2)(__VA_ARGS__); break; default: VPG_CAT(VPG_N(k), 1)(__VA_ARGS__); }
/* rows of A by columns of B; the slivers of B start bstep apart */
static void VPG_N(vpg_block)(Py_ssize_t m, Py_ssize_t kc, Py_ssize_t n, const VPG_T *A, Py_ssize_t lda, const VPG_T *B, Py_ssize_t ldb, Py_ssize_t bstep, VPG_T *C, Py_ssize_t ldc, int add) {
    Py_ssize_t i, j;
    for (j = 0; j < n; j += VPG_NR, B += bstep) {
        Py_ssize_t nr = n - j;
        if (nr >= VPG_NR) for (i = 0; i < m; i += VPG_MR) { Py_ssize_t mr = m - i < VPG_MR ? m - i : VPG_MR; VPG_PICK(vpg_k, kc, A + i*lda, lda, B, ldb, C + i*ldc + j, ldc, add) }
        else {
            const __m256i u = _mm256_loadu_si256((const __m256i*)(VPG_N(vpg_mask) + VPG_NR - nr)), v = _mm256_loadu_si256((const __m256i*)(VPG_N(vpg_mask) + VPG_NR + VPG_W - nr));
            for (i = 0; i < m; i += VPG_MR) { Py_ssize_t mr = m - i < VPG_MR ? m - i : VPG_MR; VPG_PICK(vpg_m, kc, A + i*lda, lda, B, ldb, C + i*ldc + j, ldc, add, u, v) }
        }
    }
}
/* d (m x n, rows ldd apart) = s with strides rs, cs */
static void VPG_N(vpg_copy)(const VPG_T *s, Py_ssize_t rs, Py_ssize_t cs, VPG_T *d, Py_ssize_t ldd, Py_ssize_t m, Py_ssize_t n) {
    Py_ssize_t i, j = 0, k;
    if (cs == 1) { for (i = 0; i < m; i++) memcpy(d + i*ldd, s + i*rs, n * sizeof(VPG_T)); return; }
    if (rs == 1) for (; j + VPG_W <= n; j += VPG_W) {
        for (i = 0; i + VPG_W <= m; i += VPG_W) VPG_N(vpg_tr)(s + j*cs + i, cs, d + i*ldd + j, ldd);
        for (; i < m; i++) for (k = j; k < j + VPG_W; k++) d[i*ldd + k] = s[k*cs + i];
    }
    for (i = 0; i < m; i++) for (k = j; k < n; k++) d[i*ldd + k] = s[i*rs + k*cs];
}
static void VPG_N(vpg_pack)(const VPG_T *B, Py_ssize_t rb, Py_ssize_t cb, VPG_T *d, Py_ssize_t kc, Py_ssize_t n) {       /* slivers of NR columns, the last filled up with zeros */
    Py_ssize_t j, p;
    for (j = 0; j < n; j += VPG_NR, d += kc * VPG_NR) {
        const VPG_T *b = B + j*cb; Py_ssize_t nr = n - j;
        if (nr >= VPG_NR && cb == 1) { VPG_T *e = d; for (p = 0; p < kc; p++, b += rb, e += VPG_NR) { VPG_STORE(e, VPG_LOAD(b)); VPG_STORE(e + VPG_W, VPG_LOAD(b + VPG_W)); } }
        else if (nr >= VPG_NR) VPG_N(vpg_copy)(b, rb, cb, d, VPG_NR, kc, VPG_NR);
        else { memset(d, 0, kc * VPG_NR * sizeof(VPG_T)); VPG_N(vpg_copy)(b, rb, cb, d, VPG_NR, kc, nr); }
    }
}

/* ── matrix times vector: y (m) = S x, S (m x n) with strides rs, cs, one of them 1 ── */
static VPG_T VPG_N(vpg_dot)(const VPG_T *a, const VPG_T *b, Py_ssize_t n) {
    Py_ssize_t i = 0; int k; VPG_T s = 0, t[VPG_W]; VPG_V p = VPG_ZERO(), q = p, r = p, u = p;
    for (; i + 4*VPG_W <= n; i += 4*VPG_W) { p = VPG_FMA(VPG_LOAD(a+i), VPG_LOAD(b+i), p); q = VPG_FMA(VPG_LOAD(a+i+VPG_W), VPG_LOAD(b+i+VPG_W), q);
        r = VPG_FMA(VPG_LOAD(a+i+2*VPG_W), VPG_LOAD(b+i+2*VPG_W), r); u = VPG_FMA(VPG_LOAD(a+i+3*VPG_W), VPG_LOAD(b+i+3*VPG_W), u); }
    for (; i + VPG_W <= n; i += VPG_W) p = VPG_FMA(VPG_LOAD(a+i), VPG_LOAD(b+i), p);
    VPG_STORE(t, VPG_ADD(VPG_ADD(p, q), VPG_ADD(r, u))); for (k = 0; k < VPG_W; k++) s += t[k];
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
static struct { const VPG_T *S, *x; VPG_T *y, *sums; Py_ssize_t rs, cs, m, n, part; } VPG_N(vpg_v);
static void VPG_N(vpg_mv_part)(const VPG_T *S, Py_ssize_t rs, Py_ssize_t cs, const VPG_T *x, VPG_T *y, Py_ssize_t m, Py_ssize_t n) {
    Py_ssize_t i, k, b;
    if (cs == 1) { for (i = 0; i < m; i++) y[i] = VPG_N(vpg_dot)(S + i*rs, x, n); return; }
    for (b = 0; b < m; b += 2048) {                                   /* rs == 1: add up columns, a piece of y at a time */
        const VPG_T *s = S + b; VPG_T *z = y + b; Py_ssize_t l = m - b < 2048 ? m - b : 2048;
        memset(z, 0, l * sizeof(VPG_T));
        for (k = 0; k + 4 <= n; k += 4) {
            const VPG_T *s0 = s + k*cs, *s1 = s0 + cs, *s2 = s1 + cs, *s3 = s2 + cs; const VPG_T x0 = x[k], x1 = x[k+1], x2 = x[k+2], x3 = x[k+3];
            const VPG_V v0 = VPG_BC(x+k), v1 = VPG_BC(x+k+1), v2 = VPG_BC(x+k+2), v3 = VPG_BC(x+k+3);
            for (i = 0; i + VPG_W <= l; i += VPG_W)
                VPG_STORE(z+i, VPG_FMA(v3, VPG_LOAD(s3+i), VPG_FMA(v2, VPG_LOAD(s2+i), VPG_FMA(v1, VPG_LOAD(s1+i), VPG_FMA(v0, VPG_LOAD(s0+i), VPG_LOAD(z+i))))));
            for (; i < l; i++) z[i] += x0*s0[i] + x1*s1[i] + x2*s2[i] + x3*s3[i];
        }
        for (; k < n; k++) { const VPG_T *s0 = s + k*cs; const VPG_T x0 = x[k]; for (i = 0; i < l; i++) z[i] += x0 * s0[i]; }
    }
}
static void VPG_N(vpg_mv_task)(Py_ssize_t t) {
    Py_ssize_t s = t * VPG_N(vpg_v).part, m = VPG_N(vpg_v).m - s; if (m > VPG_N(vpg_v).part) m = VPG_N(vpg_v).part;
    VPG_N(vpg_mv_part)(VPG_N(vpg_v).S + s * VPG_N(vpg_v).rs, VPG_N(vpg_v).rs, VPG_N(vpg_v).cs, VPG_N(vpg_v).x, VPG_N(vpg_v).y + s, m, VPG_N(vpg_v).n);
}
static void VPG_N(vpg_mv_sum)(Py_ssize_t t) {                                       /* a range of columns of S into row t of sums */
    Py_ssize_t s = t * VPG_N(vpg_v).part, n = VPG_N(vpg_v).n - s; if (n > VPG_N(vpg_v).part) n = VPG_N(vpg_v).part;
    VPG_N(vpg_mv_part)(VPG_N(vpg_v).S + s * VPG_N(vpg_v).cs, 1, VPG_N(vpg_v).cs, VPG_N(vpg_v).x + s, VPG_N(vpg_v).sums + t * VPG_N(vpg_v).m, VPG_N(vpg_v).m, n);
}
static int VPG_N(vpg_mv)(const VPG_T *S, Py_ssize_t rs, Py_ssize_t cs, const VPG_T *x, Py_ssize_t ix, VPG_T *y, Py_ssize_t m, Py_ssize_t n, int threads) {
    Py_ssize_t k; double w = (double)m * n;
    if (ix != 1) { VPG_T *c = (VPG_T*)vpg_scratch(1, n * sizeof(VPG_T)); if (!c) return 0; for (k = 0; k < n; k++) c[k] = x[k*ix]; x = c; }
    if (threads < 2 || w < 2e5) { VPG_N(vpg_mv_part)(S, rs, cs, x, y, m, n); return 1; }
    VPG_N(vpg_v).S = S; VPG_N(vpg_v).x = x; VPG_N(vpg_v).y = y; VPG_N(vpg_v).rs = rs; VPG_N(vpg_v).cs = cs; VPG_N(vpg_v).m = m; VPG_N(vpg_v).n = n;
    if (cs != 1 && m <= 4096 && n >= 8 * threads && (VPG_N(vpg_v).sums = (VPG_T*)vpg_scratch(0, 2 * threads * m * sizeof(VPG_T))) != NULL) {
        Py_ssize_t i; k = (n / (2 * threads) + 4) & ~(Py_ssize_t)3; VPG_N(vpg_v).part = k; k = (n + k - 1) / k;
        vp_run_work(VPG_N(vpg_mv_sum), k, w * 0.5); memcpy(y, VPG_N(vpg_v).sums, m * sizeof(VPG_T));
        while (--k > 0) { const VPG_T *u = VPG_N(vpg_v).sums + k * m; for (i = 0; i < m; i++) y[i] += u[i]; }
        return 1;
    }
    k = m / (4 * threads) + 1; if (cs != 1) k = (k + 255) & ~(Py_ssize_t)255; VPG_N(vpg_v).part = k;
    vp_run_work(VPG_N(vpg_mv_task), (m + k - 1) / k, w * 0.5); return 1;
}

/* ── the general product ── */
typedef struct {
    const VPG_T *A, *B, *src; VPG_T *C, *bp, *ap; Py_ssize_t ra, ca, rb, cb, ldc, lda, ldb, bstep;
    Py_ssize_t m, kc, nc, mc, blocks, jstep, jparts, bparts, bslivers; int add; char pad0[64];
    volatile long long bnext; char pad1[56]; volatile long long bdone; char pad2[56]; volatile long long next; char pad3[56];
    struct { volatile long long j, ready; char pad[48]; } b[VPG_BLOCKS];
} VPG_N(vpg_job);
static VPG_N(vpg_job) VPG_N(vpg_g);
static void VPG_N(vpg_help)(VPG_N(vpg_job) *g, Py_ssize_t b) {                    /* columns of row block b, while there are any */
    const VPG_T *a = g->ap ? g->ap + b * g->mc * g->kc : g->A + b * g->mc * g->ra; long long j;
    const Py_ssize_t s = b * g->mc, m = g->m - s < g->mc ? g->m - s : g->mc;
    while ((j = VP_ADD(&g->b[b].j, 1)) < g->jparts) {
        const Py_ssize_t c = (Py_ssize_t)j * g->jstep, n = g->nc - c < g->jstep ? g->nc - c : g->jstep;
        VPG_N(vpg_block)(m, g->kc, n, a, g->ap ? g->kc : g->ra, g->src + c / VPG_NR * g->bstep, g->ldb, g->bstep, g->C + s * g->ldc + c, g->ldc, g->add);
    }
}
static void VPG_N(vpg_thread)(Py_ssize_t t) {
    VPG_N(vpg_job) *g = &VPG_N(vpg_g); long long i; Py_ssize_t b, k; int spin;
    if (g->bparts) {
        while ((i = VP_ADD(&g->bnext, 1)) < g->bparts) {
            const Py_ssize_t c = (Py_ssize_t)i * g->bslivers * VPG_NR, n = g->nc - c < g->bslivers * VPG_NR ? g->nc - c : g->bslivers * VPG_NR;
            VPG_N(vpg_pack)(g->B + c * g->cb, g->rb, g->cb, g->bp + c * g->kc, g->kc, n); VP_ADD(&g->bdone, 1);
        }
        for (spin = 0; VP_GET(&g->bdone) < g->bparts;) if (++spin < 4000) _mm_pause(); else VP_YIELD();
    }
    while ((i = VP_ADD(&g->next, 1)) < g->blocks) {
        const Py_ssize_t s = (Py_ssize_t)i * g->mc, m = g->m - s < g->mc ? g->m - s : g->mc;
        if (g->ap) VPG_N(vpg_copy)(g->A + s * g->ra, g->ra, g->ca, g->ap + s * g->kc, g->kc, m, g->kc);
        VP_SET(&g->b[i].ready, 1); VPG_N(vpg_help)(g, (Py_ssize_t)i);
    }
    for (k = 0; k < g->blocks; k++) {
        b = (k + t) % g->blocks;
        for (spin = 0; !VP_GET(&g->b[b].ready);) if (++spin < 4000) _mm_pause(); else VP_YIELD();
        if (VP_GET(&g->b[b].j) < g->jparts) VPG_N(vpg_help)(g, b);
    }
}
static struct { const VPG_T *A, *B; VPG_T *C; Py_ssize_t ra, ca, rb, cb, ldc, M, K, N, part; volatile long failed; } VPG_N(vpg_c);
static int VPG_N(vpg_mul)(const VPG_T *A, Py_ssize_t ra, Py_ssize_t ca, const VPG_T *B, Py_ssize_t rb, Py_ssize_t cb, VPG_T *C, Py_ssize_t ldc, Py_ssize_t M, Py_ssize_t K, Py_ssize_t N, int threads);
static void VPG_N(vpg_columns)(Py_ssize_t t) {
    const Py_ssize_t s = t * VPG_N(vpg_c).part, n = VPG_N(vpg_c).N - s < VPG_N(vpg_c).part ? VPG_N(vpg_c).N - s : VPG_N(vpg_c).part;
    if (!VPG_N(vpg_mul)(VPG_N(vpg_c).A, VPG_N(vpg_c).ra, VPG_N(vpg_c).ca, VPG_N(vpg_c).B + s * VPG_N(vpg_c).cb, VPG_N(vpg_c).rb, VPG_N(vpg_c).cb, VPG_N(vpg_c).C + s, VPG_N(vpg_c).ldc, VPG_N(vpg_c).M, VPG_N(vpg_c).K, n, 1)) VPG_N(vpg_c).failed = 1;
}
static int VPG_N(vpg_gemm)(const VPG_T *A, Py_ssize_t ra, Py_ssize_t ca, const VPG_T *B, Py_ssize_t rb, Py_ssize_t cb, VPG_T *C, Py_ssize_t M, Py_ssize_t K, Py_ssize_t N, int threads) {
    const double w = (double)M * N * K;
    if (!M || !N) return 1;
    if (!K) { memset(C, 0, M * N * sizeof(VPG_T)); return 1; }
    if (N == 1 && M > 1 && (ca == 1 || ra == 1)) return VPG_N(vpg_mv)(A, ra, ca, B, rb, C, M, K, threads);
    if (M == 1 && (cb == 1 || rb == 1)) return VPG_N(vpg_mv)(B, cb, rb, A, ca, C, N, K, threads);
    if (w / 300000 < threads) threads = (int)(w / 300000) + 1;
    if (vp_in_worker) threads = 1;
    if (threads > 1 && M < 12 * threads && N >= 2 * VPG_NR * threads) {          /* few rows: packing B would cost as much as the product, so each thread packs what it uses */
        VPG_N(vpg_c).A = A; VPG_N(vpg_c).ra = ra; VPG_N(vpg_c).ca = ca; VPG_N(vpg_c).B = B; VPG_N(vpg_c).rb = rb; VPG_N(vpg_c).cb = cb; VPG_N(vpg_c).C = C; VPG_N(vpg_c).ldc = N;
        VPG_N(vpg_c).M = M; VPG_N(vpg_c).K = K; VPG_N(vpg_c).N = N; VPG_N(vpg_c).part = (N / (3 * threads) + VPG_NR - 1) / VPG_NR * VPG_NR; VPG_N(vpg_c).failed = 0;
        vp_run(VPG_N(vpg_columns), (N + VPG_N(vpg_c).part - 1) / VPG_N(vpg_c).part, threads);
        return !VPG_N(vpg_c).failed;
    }
    return VPG_N(vpg_mul)(A, ra, ca, B, rb, cb, C, N, M, K, N, threads);
}
static int VPG_N(vpg_mul)(const VPG_T *A, Py_ssize_t ra, Py_ssize_t ca, const VPG_T *B, Py_ssize_t rb, Py_ssize_t cb, VPG_T *C, Py_ssize_t ldc, Py_ssize_t M, Py_ssize_t K, Py_ssize_t N, int threads) {
    const int direct = cb == 1 && (K * N <= 98304 / (Py_ssize_t)sizeof(VPG_T) || M <= VPG_MR);
    Py_ssize_t jc, pc, ic, mc; VPG_T *bp = NULL, *ap = NULL;
    if (!direct && !(bp = (VPG_T*)vpg_scratch(0, (size_t)(K < VPG_KC ? K : VPG_KC) * (((N < VPG_NC ? N : VPG_NC) + VPG_NR - 1) / VPG_NR * VPG_NR) * sizeof(VPG_T)))) return 0;
    mc = VPG_MC; if (threads > 1) { mc = (M / (2 * threads) + VPG_MR - 1) / VPG_MR * VPG_MR; if (mc < 4 * VPG_MR) mc = 4 * VPG_MR; if (mc > VPG_MC) mc = VPG_MC; }
    if (ca != 1 && !(ap = (VPG_T*)vpg_scratch(1, (size_t)(threads > 1 ? VPG_BLOCKS * mc : mc) * VPG_KC * sizeof(VPG_T)))) return 0;
    for (jc = 0; jc < N; jc += VPG_NC) {
        const Py_ssize_t nc = N - jc < VPG_NC ? N - jc : VPG_NC;
        for (pc = 0; pc < K; pc += VPG_KC) {
            const Py_ssize_t kc = K - pc < VPG_KC ? K - pc : VPG_KC; const VPG_T *b = B + pc*rb + jc*cb;
            if (threads < 2) {
                if (bp) VPG_N(vpg_pack)(b, rb, cb, bp, kc, nc);
                for (ic = 0; ic < M; ic += mc) {
                    const Py_ssize_t m = M - ic < mc ? M - ic : mc; const VPG_T *a = A + ic*ra + pc*ca;
                    if (ap) VPG_N(vpg_copy)(a, ra, ca, ap, kc, m, kc);
                    VPG_N(vpg_block)(m, kc, nc, ap ? ap : a, ap ? kc : ra, bp ? bp : b, bp ? VPG_NR : rb, bp ? kc * VPG_NR : VPG_NR, C + ic*ldc + jc, ldc, pc > 0);
                }
                continue;
            }
            for (ic = 0; ic < M; ic += VPG_BLOCKS * mc) {
                VPG_N(vpg_job) *g = &VPG_N(vpg_g); const Py_ssize_t sl = (nc + VPG_NR - 1) / VPG_NR; Py_ssize_t i, c;
                g->A = A + ic*ra + pc*ca; g->ra = ra; g->ca = ca; g->ap = ap; g->m = M - ic < VPG_BLOCKS * mc ? M - ic : VPG_BLOCKS * mc;
                g->B = b; g->rb = rb; g->cb = cb; g->bp = bp; g->src = bp ? bp : b; g->ldb = bp ? VPG_NR : rb; g->bstep = bp ? kc * VPG_NR : VPG_NR;
                g->C = C + ic*ldc + jc; g->ldc = ldc; g->kc = kc; g->nc = nc; g->mc = mc; g->add = pc > 0;
                g->blocks = (g->m + mc - 1) / mc; for (i = 0; i < g->blocks; i++) g->b[i].j = g->b[i].ready = 0;
                c = (Py_ssize_t)(250000.0 / ((double)mc * kc * VPG_NR)) + 1; if (c * 2 * threads < sl) { Py_ssize_t e = sl / (4 * threads); if (e > c) c = e; }
                g->jstep = c * VPG_NR; g->jparts = (nc + g->jstep - 1) / g->jstep;
                g->bslivers = sl / (4 * threads) + 1; if (g->bslivers * kc * VPG_NR < 8192) g->bslivers = 8192 / (kc * VPG_NR) + 1;
                g->bparts = bp && !ic ? (sl + g->bslivers - 1) / g->bslivers : 0; g->bnext = g->bdone = g->next = 0;
                vp_run(VPG_N(vpg_thread), threads, threads);
            }
        }
    }
    return 1;
}
#undef VPG_PICK
#endif
