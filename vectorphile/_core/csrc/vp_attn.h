/* Scaled dot-product attention that never holds the T x S score matrix.
 *
 * Q (B, H, T, d), K and V (B, Hkv, S, d): each key/value head serves H / Hkv query heads. Queries are taken in
 * blocks small enough for the L2 cache; for each block the scores, their softmax and the weighted values are
 * computed and only the values are kept. The gradient computes the weights again, block by block. Keys that
 * the causal or window limits rule out for a whole block are not looked at.
 * Extra memory: a copy of K and V, one block of scores for each thread, and for gradients up to 20 sums. */
#ifndef VP_ATTN_H
#define VP_ATTN_H
#include <immintrin.h>
#ifndef VPA_CELLS
#define VPA_CELLS 196608      /* scores in one block */
#endif
typedef struct { int B, H, Hkv, T, S, d, causal, off, window; } vpa_dims;   /* window: 0 none, else 1 + reach */
static vpa_dims vpa; static float vpa_scale; static int vpa_rows, vpa_parts; static Py_ssize_t vpa_Sp, vpa_Dp, vpa_blocks, vpa_ms[4];
static const float *vpa_q, *vpa_k, *vpa_v, *vpa_g, *vpa_slopes, *vpa_mask; static float *vpa_out, *vpa_dq, *vpa_dk, *vpa_dv;
static float *vpa_Kk, *vpa_Vd, *vpa_Kd, *vpa_Vk, *vpa_acc; static volatile int vpa_nomem;

/* C (r x 16) = or += A (r x kc, element [i][p] at i*rs + p*cs) times the packed panel B (kc x 16) */
#define VPA_KER(R, LOADC) static void vpa_k##R(Py_ssize_t kc, const float *A, Py_ssize_t rs, Py_ssize_t cs, const float *B, float *C, Py_ssize_t ldc, int add) { \
    __m256 c[2 * R]; Py_ssize_t p; int i; \
    for (i = 0; i < R; i++) { c[2*i] = add ? _mm256_loadu_ps(C + i*ldc) : _mm256_setzero_ps(); c[2*i+1] = add ? _mm256_loadu_ps(C + i*ldc + 8) : _mm256_setzero_ps(); } \
    LOADC \
    for (i = 0; i < R; i++) { _mm256_storeu_ps(C + i*ldc, c[2*i]); _mm256_storeu_ps(C + i*ldc + 8, c[2*i+1]); } }
#define VPA_ROW(i) { __m256 a = _mm256_broadcast_ss(A + i*rs); c##i##0 = _mm256_fmadd_ps(a, b0, c##i##0); c##i##1 = _mm256_fmadd_ps(a, b1, c##i##1); }
#define VPA_IN(i) __m256 c##i##0 = c[2*i], c##i##1 = c[2*i+1];
#define VPA_OUT(i) c[2*i] = c##i##0; c[2*i+1] = c##i##1;
#define VPA_LOOP(X) { X(VPA_IN) for (p = 0; p < kc; p++, A += cs, B += 16) { __m256 b0 = _mm256_loadu_ps(B), b1 = _mm256_loadu_ps(B + 8); X(VPA_ROW) } X(VPA_OUT) }
VPA_KER(1, VPA_LOOP(VPC_R1)) VPA_KER(2, VPA_LOOP(VPC_R2)) VPA_KER(3, VPA_LOOP(VPC_R3))
VPA_KER(4, VPA_LOOP(VPC_R4)) VPA_KER(5, VPA_LOOP(VPC_R5)) VPA_KER(6, VPA_LOOP(VPC_R6))
typedef void (*vpa_ker)(Py_ssize_t, const float*, Py_ssize_t, Py_ssize_t, const float*, float*, Py_ssize_t, int);
static const vpa_ker vpa_kers[7] = {0, vpa_k1, vpa_k2, vpa_k3, vpa_k4, vpa_k5, vpa_k6};

/* C (n x 16*np) = or += A (n x depth) times np packed panels, each `full` rows deep; the first `skip` rows of a panel are not used */
static void vpa_mul(Py_ssize_t n, Py_ssize_t depth, const float *A, Py_ssize_t rs, Py_ssize_t cs, const float *B, Py_ssize_t full, Py_ssize_t skip, Py_ssize_t np, float *C, Py_ssize_t ldc, int add) {
    Py_ssize_t i, j, p, kc;
    for (p = 0; p < depth; p += kc) {
        kc = depth - p > 256 ? 256 : depth - p;
        for (j = 0; j < np; j++) for (i = 0; i < n; i += 6)
            vpa_kers[n - i < 6 ? n - i : 6](kc, A + i*rs + p*cs, rs, cs, B + (j*full + skip + p) * 16, C + i*ldc + j*16, ldc, add || p);
    }
}
static void vpa_pack_rows(const float *X, Py_ssize_t n, Py_ssize_t d, float *P) {        /* panels of 16 rows, d deep */
    Py_ssize_t i, j; memset(P + n / 16 * 16 * d, 0, (n % 16 ? 16 * d : 0) * sizeof *P);
    for (i = 0; i < n; i++) { float *p = P + i / 16 * 16 * d + i % 16; for (j = 0; j < d; j++) p[j*16] = X[i*d + j]; }
}
static void vpa_pack_cols(const float *X, Py_ssize_t n, Py_ssize_t d, float *P) {        /* panels of 16 columns, n deep */
    Py_ssize_t i, j, w;
    for (j = 0; j < d; j += 16, P += 16 * n) for (w = d - j < 16 ? d - j : 16, i = 0; i < n; i++) {
        memcpy(P + i*16, X + i*d + j, w * sizeof *P); if (w < 16) memset(P + i*16 + w, 0, (16 - w) * sizeof *P);
    }
}
static void vpa_pack(Py_ssize_t g) {
    Py_ssize_t S = vpa.S, d = vpa.d; const float *k = vpa_k + g*S*d, *v = vpa_v + g*S*d;
    vpa_pack_rows(k, S, d, vpa_Kk + g*vpa_Sp*d);
    if (vpa_g) { vpa_pack_cols(k, S, d, vpa_Kd + g*S*vpa_Dp); vpa_pack_rows(v, S, d, vpa_Vk + g*vpa_Sp*d); }
    else vpa_pack_cols(v, S, d, vpa_Vd + g*S*vpa_Dp);
}
/* the softmax of one row of scores, over the keys lo to hi; p has the scores of key lo first */
static void vpa_softmax(float *p, Py_ssize_t b, Py_ssize_t h, Py_ssize_t t, Py_ssize_t lo, Py_ssize_t hi) {
    Py_ssize_t j, n = hi - lo, at = t + vpa.off, a = 0, z = n; float m = -INFINITY, s; __m256 vs = _mm256_set1_ps(vpa_scale), vm, va = _mm256_setzero_ps();
    if (vpa.causal && at + 1 - lo < z) z = at + 1 - lo;
    if (vpa.window) { if (at - (vpa.window - 1) - lo > a) a = at - (vpa.window - 1) - lo; if (at + vpa.window - lo < z) z = at + vpa.window - lo; }
    if (z < 0) z = 0; if (a > z) a = z;
    for (j = 0; j + 8 <= n; j += 8) _mm256_storeu_ps(p + j, _mm256_mul_ps(_mm256_loadu_ps(p + j), vs));
    for (; j < n; j++) p[j] *= vpa_scale;
    if (vpa_slopes) for (j = a; j < z; j++) { Py_ssize_t r = lo + j - at; p[j] -= vpa_slopes[h] * (float)(r < 0 ? -r : r); }
    if (vpa_mask) { const float *k = vpa_mask + b*vpa_ms[0] + h*vpa_ms[1] + t*vpa_ms[2] + lo*vpa_ms[3]; Py_ssize_t st = vpa_ms[3]; for (j = a; j < z; j++) p[j] += k[j*st]; }
    for (j = 0; j < a; j++) p[j] = 0; for (j = z; j < n; j++) p[j] = 0;
    vm = _mm256_set1_ps(m);
    for (j = a; j + 8 <= z; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(p + j));
    { float f[8]; int i; _mm256_storeu_ps(f, vm); for (i = 0; i < 8; i++) if (f[i] > m) m = f[i]; }
    for (; j < z; j++) if (p[j] > m) m = p[j];
    if (m == -INFINITY) { for (j = 0; j < n; j++) p[j] = NAN; return; }                /* nothing may be attended to: NaN, as softmax gives */
    vm = _mm256_set1_ps(m);
    for (j = a; j + 8 <= z; j += 8) { __m256 e = vpm_exp_nonpos(_mm256_sub_ps(_mm256_loadu_ps(p + j), vm)); _mm256_storeu_ps(p + j, e); va = _mm256_add_ps(va, e); }
    { float f[8]; int i; _mm256_storeu_ps(f, va); for (s = 0, i = 0; i < 8; i++) s += f[i]; }
    for (; j < z; j++) { p[j] = vpm_expf_1(p[j] - m); s += p[j]; }
    s = 1.0f / s; vs = _mm256_set1_ps(s);
    for (j = a; j + 8 <= z; j += 8) _mm256_storeu_ps(p + j, _mm256_mul_ps(_mm256_loadu_ps(p + j), vs));
    for (; j < z; j++) p[j] *= s;
}
/* working memory, kept between calls up to 64 MB (fresh pages are slow to touch) */
static float *vpa_room; static size_t vpa_have;
static float *vpa_get_room(size_t n) {
    if (n > vpa_have) { _mm_free(vpa_room); vpa_room = (float*)_mm_malloc(n * 4, 64); vpa_have = vpa_room ? n : 0; }
    return vpa_room;
}
/* task: part i % parts of the query blocks of key/value head i / parts */
static void vpa_task(Py_ssize_t i) {
    Py_ssize_t g = i / vpa_parts, S = vpa.S, d = vpa.d, T = vpa.T, Sp = vpa_Sp, Dp = vpa_Dp, R = vpa_rows, grp = vpa.H / vpa.Hkv, b = g / vpa.Hkv, h0 = g % vpa.Hkv * grp;
    Py_ssize_t tb = (T + R - 1) / R, nb = grp * tb, u = i % vpa_parts, r, j;
    size_t need = (size_t)(R * (2 * Sp + 2 * Dp)) * sizeof(float); float *P = (float*)_mm_malloc(need, 64), *D = P + R*Sp, *O = D + R*Sp, *G = O + R*Dp, *aK = NULL, *aV = NULL;
    if (!P) { vpa_nomem = 1; return; }
    if (vpa_g) { aK = vpa_acc + i * 2 * S * Dp; aV = aK + S * Dp; memset(aK, 0, 2 * S * Dp * sizeof *aK); }
    if (vpa_parts == 1) vpa_pack(g);
    for (; u < nb; u += vpa_parts) {                        /* every parts-th block: causal blocks grow, and the sums stay reproducible */
        Py_ssize_t h = h0 + u / tb, t = u % tb * R, n = T - t < R ? T - t : R, first = t + vpa.off, last = first + n - 1, lo = 0, hi = S, np, m;
        const float *q = vpa_q + ((b*vpa.H + h) * T + t) * d; Py_ssize_t oat = ((b*vpa.H + h) * T + t) * d;
        if (vpa.causal && last + 1 < hi) hi = last + 1;
        if (vpa.window) { if (first - (vpa.window - 1) > lo) lo = first - (vpa.window - 1); if (last + vpa.window < hi) hi = last + vpa.window; }
        if (lo > S) lo = S; if (hi < 1) hi = 1; if (hi <= lo) lo = hi - 1;
        lo = lo / 16 * 16; m = hi - lo; np = (m + 15) / 16;
        vpa_mul(n, d, q, d, 1, vpa_Kk + (g*Sp + lo) * d, d, 0, np, P, Sp, 0);
        for (r = 0; r < n; r++) vpa_softmax(P + r*Sp, b, h, t + r, lo, hi);
        if (!vpa_g) {
            vpa_mul(n, m, P, Sp, 1, vpa_Vd + g*S*Dp, S, lo, Dp / 16, O, Dp, 0);
            for (r = 0; r < n; r++) memcpy(vpa_out + oat + r*d, O + r*Dp, d * sizeof(float));
            continue;
        }
        vpa_pack_cols(vpa_g + oat, n, d, G);
        vpa_mul(m, n, P, 1, Sp, G, n, 0, Dp / 16, aV + lo*Dp, Dp, 1);                       /* dV += P' G */
        vpa_mul(n, d, vpa_g + oat, d, 1, vpa_Vk + (g*Sp + lo) * d, d, 0, np, D, Sp, 0);     /* G V' */
        for (r = 0; r < n; r++) {
            float *p = P + r*Sp, *e = D + r*Sp, f[8], s = 0; __m256 a = _mm256_setzero_ps(), sc = _mm256_set1_ps(vpa_scale); int k;
            for (j = 0; j + 8 <= m; j += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(p + j), _mm256_loadu_ps(e + j), a);
            _mm256_storeu_ps(f, a); for (k = 0; k < 8; k++) s += f[k]; for (; j < m; j++) s += p[j] * e[j];
            a = _mm256_set1_ps(s);
            for (j = 0; j + 8 <= m; j += 8) _mm256_storeu_ps(p + j, _mm256_mul_ps(sc, _mm256_mul_ps(_mm256_loadu_ps(p + j), _mm256_sub_ps(_mm256_loadu_ps(e + j), a))));
            for (; j < m; j++) p[j] = vpa_scale * (p[j] * (e[j] - s));
        }
        vpa_mul(n, m, P, Sp, 1, vpa_Kd + g*S*Dp, S, lo, Dp / 16, O, Dp, 0);                 /* dQ = dS K */
        for (r = 0; r < n; r++) memcpy(vpa_dq + oat + r*d, O + r*Dp, d * sizeof(float));
        vpa_pack_cols(q, n, d, G);
        vpa_mul(m, n, P, 1, Sp, G, n, 0, Dp / 16, aK + lo*Dp, Dp, 1);                       /* dK += dS' Q */
    }
    _mm_free(P);
}
static void vpa_sum(Py_ssize_t g) {
    Py_ssize_t S = vpa.S, d = vpa.d, Dp = vpa_Dp, s, j; int p, w;
    for (w = 0; w < 2; w++) { float *y = (w ? vpa_dv : vpa_dk) + g*S*d;
        for (p = 0; p < vpa_parts; p++) { const float *a = vpa_acc + ((g*vpa_parts + p) * 2 + w) * S * Dp;
            for (s = 0; s < S; s++) if (!p) memcpy(y + s*d, a + s*Dp, d * sizeof *y); else for (j = 0; j < d; j++) y[s*d + j] += a[s*Dp + j]; } }
}
/* attention(Q, K, V, out, G|None, dQ, dK, dV, slopes|None, mask|None, (B, H, Hkv, T, S, d, causal, offset, window), (mask strides), scale)
 * Without G it computes out; with G, the gradient of out, it computes dQ, dK and dV. Everything is float32. */
static PyObject* py_attention(PyObject *self, PyObject *args) {
    PyObject *o[10], *t, *ms; Py_buffer v[10]; Py_ssize_t need[10], gs, nq, nk; vpa_dims D; int i, st[4], have[10], bwd; float scale; double work; (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOf", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8], &o[9], &t, &ms, &scale) || !vpc_parse(t, (int*)&D, 9) || !vpc_parse(ms, st, 4)) return NULL;
    if (D.B < 1 || D.H < 1 || D.Hkv < 1 || D.H % D.Hkv || D.T < 1 || D.S < 1 || D.d < 1) { PyErr_SetString(PyExc_ValueError, "attention: invalid shape"); return NULL; }
    bwd = o[4] != Py_None; nq = (Py_ssize_t)D.B * D.H * D.T * D.d * 4; nk = (Py_ssize_t)D.B * D.Hkv * D.S * D.d * 4;
    need[0] = need[3] = need[4] = need[5] = nq; need[1] = need[2] = need[6] = need[7] = nk; need[8] = (Py_ssize_t)D.H * 4;
    need[9] = 4 * (1 + (Py_ssize_t)(D.B - 1) * st[0] + (Py_ssize_t)(D.H - 1) * st[1] + (Py_ssize_t)(D.T - 1) * st[2] + (Py_ssize_t)(D.S - 1) * st[3]);
    for (i = 0; i < 10; i++) have[i] = i < 3 || (i == 3 ? !bwd : i < 8 ? bwd : o[i] != Py_None);
    for (i = 0; i < 10; i++) if (have[i] && !vpr_get(o[i], &v[i], i == 3 || (i > 4 && i < 8), need[i])) { while (i--) if (have[i]) PyBuffer_Release(&v[i]); return NULL; }
#define VPA_B(i) (have[i] ? (float*)v[i].buf : NULL)
    vpa = D; vpa_scale = scale; vpa_q = VPA_B(0); vpa_k = VPA_B(1); vpa_v = VPA_B(2); vpa_out = VPA_B(3); vpa_g = VPA_B(4); vpa_dq = VPA_B(5); vpa_dk = VPA_B(6); vpa_dv = VPA_B(7); vpa_slopes = VPA_B(8); vpa_mask = VPA_B(9);
    for (i = 0; i < 4; i++) vpa_ms[i] = st[i];
    gs = (Py_ssize_t)D.B * D.Hkv; vpa_Sp = ((Py_ssize_t)D.S + 15) / 16 * 16; vpa_Dp = ((Py_ssize_t)D.d + 15) / 16 * 16;
    vpa_rows = (int)(VPA_CELLS / vpa_Sp / 6 * 6); if (vpa_rows > 48) vpa_rows = 48; if (vpa_rows < 6) vpa_rows = 6;
    { Py_ssize_t nb = (Py_ssize_t)(D.H / D.Hkv) * ((D.T + vpa_rows - 1) / vpa_rows), p = gs >= 32 ? 1 : bwd ? (gs >= 16 ? 1 : (20 + gs - 1) / gs) : (32 + gs - 1) / gs; vpa_parts = (int)(p > nb ? nb : p); }
    work = (double)D.B * D.H * D.T * D.S * (2.0 * D.d + 10) * (bwd ? 3 : 1); vpa_nomem = 0;
    { size_t nk1 = (size_t)(gs * vpa_Sp * D.d + 15) / 16 * 16, nd1 = (size_t)(gs * D.S * vpa_Dp);
      vpa_Kk = vpa_get_room(bwd ? 2 * nk1 + nd1 * (1 + 2 * (size_t)vpa_parts) : nk1 + nd1);
      if (vpa_Kk) {
        vpa_Vd = vpa_Kd = vpa_Kk + nk1; vpa_Vk = vpa_Kd + nd1; vpa_acc = vpa_Vk + nk1;
        if (vpa_parts > 1) vpc_run(vpa_pack, gs, (double)gs * D.S * D.d * 2);
        vpc_run(vpa_task, gs * vpa_parts, work);
        if (bwd && !vpa_nomem) vpc_run(vpa_sum, gs, (double)gs * vpa_parts * D.S * D.d * 2);
      } else vpa_nomem = 1; }
    if (vpa_have > ((size_t)16 << 20)) { _mm_free(vpa_room); vpa_room = NULL; vpa_have = 0; }
    for (i = 0; i < 10; i++) if (have[i]) PyBuffer_Release(&v[i]);
    if (vpa_nomem) { vpa_nomem = 0; return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}
/* ── linear recurrence: h[t] = a[t] * h[t-1] + u[t], elementwise, for B sequences of T vectors of n numbers ──
 * a has strides asb, ast, asn (0 where it is broadcast). h0 (B, n) may be missing: then it is 0.
 * mode 0 computes h; mode 1 takes g, the gradient of h, and computes the gradients of u, a (always B, T, n) and h0. */
static const float *vps_a, *vps_u, *vps_h0, *vps_hc, *vps_g; static float *vps_h, *vps_du, *vps_da, *vps_d0; static Py_ssize_t vps_T, vps_n, vps_s[3], vps_w;
static void vps_step(Py_ssize_t n, const float *a, Py_ssize_t sa, const float *x, const float *u, float *y) {     /* y = a x + u */
    Py_ssize_t i = 0;
    if (sa) for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(x + i), _mm256_loadu_ps(u + i)));
    else { __m256 v = _mm256_broadcast_ss(a); for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(v, _mm256_loadu_ps(x + i), _mm256_loadu_ps(u + i))); }
    for (; i < n; i++) y[i] = a[i * sa] * x[i] + u[i];
}
static void vps_task(Py_ssize_t k) {
    Py_ssize_t parts = (vps_n + vps_w - 1) / vps_w, b = k / parts, c = k % parts * vps_w, n = vps_n - c < vps_w ? vps_n - c : vps_w, T = vps_T, t, i, at = b*T*vps_n + c;
#define VPS_A(t) (vps_a + b*vps_s[0] + (t)*vps_s[1] + c*vps_s[2])
    if (!vps_g) {
        for (t = 0; t < T; t++) {
            const float *p = t ? vps_h + at + (t-1)*vps_n : vps_h0 ? vps_h0 + b*vps_n + c : NULL;
            if (p) vps_step(n, VPS_A(t), vps_s[2], p, vps_u + at + t*vps_n, vps_h + at + t*vps_n); else memcpy(vps_h + at, vps_u + at, n * sizeof(float));
        }
        return;
    }
    for (t = T - 1; t >= 0; t--) {
        const float *p = t ? vps_hc + at + (t-1)*vps_n : vps_h0 ? vps_h0 + b*vps_n + c : NULL; float *l = vps_du + at + t*vps_n, *d = vps_da + at + t*vps_n;
        if (t == T - 1) memcpy(l, vps_g + at + t*vps_n, n * sizeof(float)); else vps_step(n, VPS_A(t+1), vps_s[2], l + vps_n, vps_g + at + t*vps_n, l);
        for (i = 0; i < n; i++) d[i] = p ? l[i] * p[i] : 0;
    }
    if (vps_d0) { const float *a = VPS_A(0); for (i = 0; i < n; i++) vps_d0[b*vps_n + c + i] = a[i * vps_s[2]] * vps_du[at + i]; }
}
static PyObject* py_recurrence(PyObject *self, PyObject *args) {
    PyObject *o[8], *t; Py_buffer v[8]; int p[6], i, have[8], bwd; Py_ssize_t full, need[8]; (void)self;           /* a u h0 h g du da d0 */
    if (!PyArg_ParseTuple(args, "OOOOOOOOO", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &t) || !vpc_parse(t, p, 6)) return NULL;
    if (p[0] < 1 || p[1] < 1 || p[2] < 1 || p[5] > 1) { PyErr_SetString(PyExc_ValueError, "recurrence: invalid shape"); return NULL; }
    full = (Py_ssize_t)p[0] * p[1] * p[2] * 4; bwd = o[4] != Py_None; for (i = 0; i < 8; i++) { have[i] = o[i] != Py_None; need[i] = i == 2 || i == 7 ? (Py_ssize_t)p[0] * p[2] * 4 : full; }
    need[0] = 4 * (1 + (Py_ssize_t)(p[0]-1)*p[3] + (Py_ssize_t)(p[1]-1)*p[4] + (Py_ssize_t)(p[2]-1)*p[5]);
    if (!have[0] || !have[1] || !have[3] || (bwd && (!have[5] || !have[6])) || (have[7] && !have[2])) { PyErr_SetString(PyExc_ValueError, "recurrence: missing array"); return NULL; }
    for (i = 0; i < 8; i++) if (have[i] && !vpr_get(o[i], &v[i], i > 4 || (i == 3 && !bwd), need[i])) { while (i--) if (have[i]) PyBuffer_Release(&v[i]); return NULL; }
    vps_a = v[0].buf; vps_u = v[1].buf; vps_h0 = have[2] ? v[2].buf : NULL; vps_h = v[3].buf; vps_hc = v[3].buf; vps_g = bwd ? v[4].buf : NULL; vps_du = have[5] ? v[5].buf : NULL; vps_da = have[6] ? v[6].buf : NULL; vps_d0 = have[7] ? v[7].buf : NULL;
    vps_T = p[1]; vps_n = p[2]; for (i = 0; i < 3; i++) vps_s[i] = p[3+i]; vps_w = 512;
    vpc_run(vps_task, (Py_ssize_t)p[0] * ((vps_n + vps_w - 1) / vps_w), (double)full / 4 * (bwd ? 2 : 1));
    for (i = 0; i < 8; i++) if (have[i]) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
}
#define VPA_METHODS {"attention", py_attention, METH_VARARGS, "attention(Q, K, V, out, G, dQ, dK, dV, slopes, mask, dims, mask strides, scale)"}, \
    {"recurrence", py_recurrence, METH_VARARGS, "recurrence(a, u, h0, h, g, du, da, dh0, (B, T, n, stride of a in B, T, n)): h[t] = a[t] h[t-1] + u[t]"},
#endif
