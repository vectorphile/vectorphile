/* vp_fftk.h - the parts of vp_fft.h that exist for float and for double; included by it once per type.
 * FT is the element type, FN(x) makes a name, V and the V_ macros are its vectors of VW elements. */

/* y[(j*r + q)*m + k] = w^(j*q) * sum over p of x[(j + p*l)*m + k] * e^(-2 pi i p q / r): one Stockham pass of radix r.
 * tw holds (cos, sin) of w^(j*q) for q = 1 .. r-1, for each j. m is a multiple of VW, or anything with vec = 0. */
#define LD(p) (vec ? V_LD(p) : V_1(*(p)))
#define LOOP for (k = 0; k < m; k += vec ? VW : 1)
#define ST(p, v) { if (vec) V_ST(p, v); else *(p) = V_0(v); }
#define TWID(q, re, im) { const V r_ = (re), i_ = (im); ST(yr + ((j*r + (q))*m + k), V_SUB(V_MUL(r_, c[q]), V_MUL(i_, s[q]))) ST(yi + ((j*r + (q))*m + k), V_ADD(V_MUL(r_, s[q]), V_MUL(i_, c[q]))) }
#define VPF_IN(p) const V a##p = LD(xr + ((j + (p)*l)*m + k)), b##p = LD(xi + ((j + (p)*l)*m + k));
static void FN(pass)(const FT *xr, const FT *xi, FT *yr, FT *yi, int r, Py_ssize_t l, Py_ssize_t m, const FT *tw, int vec) {
    Py_ssize_t j, k; int q, p; V c[VPF_RADIX], s[VPF_RADIX];
    for (j = 0; j < l; j++, tw += 2 * (r - 1)) {
        c[0] = V_1((FT)1); s[0] = V_1((FT)0);
        for (q = 1; q < r; q++) { c[q] = V_1(tw[2*q-2]); s[q] = V_1(tw[2*q-1]); }
        if (r == 4) LOOP {
            VPF_IN(0) VPF_IN(1) VPF_IN(2) VPF_IN(3)
            const V t0 = V_ADD(a0, a2), u0 = V_ADD(b0, b2), t1 = V_SUB(a0, a2), u1 = V_SUB(b0, b2), t2 = V_ADD(a1, a3), u2 = V_ADD(b1, b3), t3 = V_SUB(b1, b3), u3 = V_SUB(a3, a1);
            ST(yr + ((j*4)*m + k), V_ADD(t0, t2)) ST(yi + ((j*4)*m + k), V_ADD(u0, u2))
            TWID(1, V_ADD(t1, t3), V_ADD(u1, u3)) TWID(2, V_SUB(t0, t2), V_SUB(u0, u2)) TWID(3, V_SUB(t1, t3), V_SUB(u1, u3))
        } else if (r == 2) LOOP {
            VPF_IN(0) VPF_IN(1)
            ST(yr + ((j*2)*m + k), V_ADD(a0, a1)) ST(yi + ((j*2)*m + k), V_ADD(b0, b1))
            TWID(1, V_SUB(a0, a1), V_SUB(b0, b1))
        } else if (r == 3) { const V h = V_1((FT)-0.5), g = V_1((FT)0.86602540378443864676); LOOP {
            VPF_IN(0) VPF_IN(1) VPF_IN(2)
            const V t = V_ADD(a1, a2), u = V_ADD(b1, b2), e = V_ADD(a0, V_MUL(h, t)), f = V_ADD(b0, V_MUL(h, u)), v = V_MUL(g, V_SUB(b1, b2)), w = V_MUL(g, V_SUB(a2, a1));
            ST(yr + ((j*3)*m + k), V_ADD(a0, t)) ST(yi + ((j*3)*m + k), V_ADD(b0, u))
            TWID(1, V_ADD(e, v), V_ADD(f, w)) TWID(2, V_SUB(e, v), V_SUB(f, w)) }
        } else if (r == 5) { const V c1 = V_1((FT)0.30901699437494742410), c2 = V_1((FT)-0.80901699437494742410), s1 = V_1((FT)0.95105651629515357212), s2 = V_1((FT)0.58778525229247312917); LOOP {
            VPF_IN(0) VPF_IN(1) VPF_IN(2) VPF_IN(3) VPF_IN(4)
            const V t1 = V_ADD(a1, a4), u1 = V_ADD(b1, b4), t2 = V_ADD(a2, a3), u2 = V_ADD(b2, b3), t3 = V_SUB(a1, a4), u3 = V_SUB(b1, b4), t4 = V_SUB(a2, a3), u4 = V_SUB(b2, b3);
            const V e1 = V_ADD(a0, V_ADD(V_MUL(c1, t1), V_MUL(c2, t2))), f1 = V_ADD(b0, V_ADD(V_MUL(c1, u1), V_MUL(c2, u2))), e2 = V_ADD(a0, V_ADD(V_MUL(c2, t1), V_MUL(c1, t2))), f2 = V_ADD(b0, V_ADD(V_MUL(c2, u1), V_MUL(c1, u2)));
            const V g1 = V_ADD(V_MUL(s1, u3), V_MUL(s2, u4)), h1 = V_ADD(V_MUL(s1, t3), V_MUL(s2, t4)), g2 = V_SUB(V_MUL(s2, u3), V_MUL(s1, u4)), h2 = V_SUB(V_MUL(s2, t3), V_MUL(s1, t4));
            ST(yr + ((j*5)*m + k), V_ADD(a0, V_ADD(t1, t2))) ST(yi + ((j*5)*m + k), V_ADD(b0, V_ADD(u1, u2)))
            TWID(1, V_ADD(e1, g1), V_SUB(f1, h1)) TWID(4, V_SUB(e1, g1), V_ADD(f1, h1)) TWID(2, V_ADD(e2, g2), V_SUB(f2, h2)) TWID(3, V_SUB(e2, g2), V_ADD(f2, h2)) }
        } else {                                                           /* any odd radix, from its table of cosines and sines */
            V cs[VPF_RADIX], sn[VPF_RADIX]; const int half = r / 2;
            for (q = 0; q < r; q++) { cs[q] = V_1((FT)vpf_unit[r][q][0]); sn[q] = V_1((FT)vpf_unit[r][q][1]); }
            LOOP {
                V sr[VPF_RADIX/2+1], si[VPF_RADIX/2+1], dr[VPF_RADIX/2+1], di[VPF_RADIX/2+1]; VPF_IN(0) V zr = a0, zi = b0;
                for (p = 1; p <= half; p++) {
                    const V ar = LD(xr + ((j + p*l)*m + k)), ai = LD(xi + ((j + p*l)*m + k)), br = LD(xr + ((j + (r-p)*l)*m + k)), bi = LD(xi + ((j + (r-p)*l)*m + k));
                    sr[p] = V_ADD(ar, br); si[p] = V_ADD(ai, bi); dr[p] = V_SUB(ar, br); di[p] = V_SUB(ai, bi); zr = V_ADD(zr, sr[p]); zi = V_ADD(zi, si[p]);
                }
                ST(yr + ((j*r)*m + k), zr) ST(yi + ((j*r)*m + k), zi)
                for (q = 1; q <= half; q++) {
                    V er = a0, ei = b0, fr = V_1((FT)0), fi = fr;
                    for (p = 1; p <= half; p++) { const int t = p * q % r; er = V_ADD(er, V_MUL(cs[t], sr[p])); ei = V_ADD(ei, V_MUL(cs[t], si[p])); fr = V_ADD(fr, V_MUL(sn[t], di[p])); fi = V_SUB(fi, V_MUL(sn[t], dr[p])); }
                    TWID(q, V_ADD(er, fr), V_ADD(ei, fi)) TWID(r - q, V_SUB(er, fr), V_SUB(ei, fi))
                }
            }
        }
    }
}
/* all passes of a direct plan on m interleaved sequences; x and t (both n*m) are used in turn, *out tells which has the result */
static int FN(passes)(const vpf_plan *P, FT *xr, FT *xi, FT *tr, FT *ti, Py_ssize_t m) {
    const FT *tw = (const FT*)P->tw; Py_ssize_t l = P->n; int i, flip = 0;
    for (i = 0; i < P->nf; i++) {
        const int r = P->f[i]; const int vec = m % VW == 0; l /= r;
        if (flip) FN(pass)(tr, ti, xr, xi, r, l, m, tw, vec); else FN(pass)(xr, xi, tr, ti, r, l, m, tw, vec);
        tw += 2 * (r - 1) * l; m *= r; flip ^= 1;
    }
    return flip;
}
static void FN(twiddles)(vpf_plan *P) {                                    /* of a direct plan */
    FT *w = (FT*)P->tw; Py_ssize_t l = P->n, j; int i, q;
    for (i = 0; i < P->nf; i++) { const int r = P->f[i]; const Py_ssize_t n = l; l /= r;
        for (j = 0; j < l; j++) for (q = 1; q < r; q++) { double c, s; vpf_cs(j * q, n, &c, &s); *w++ = (FT)c; *w++ = (FT)-s; } }
}
/* 8 (float) or 4 (double) rows of n, ld apart, become columns: y[i*VW + row]; rows beyond `have` are filled with zeros */
static void FN(gather)(const FT *x, Py_ssize_t ld, Py_ssize_t have, FT *y, Py_ssize_t n) {
    Py_ssize_t i = 0, k;
    if (have == VW) for (; i + VW <= n; i += VW) FN(square)(x + i, ld, y + i * VW, VW);
    for (; i < n; i++) for (k = 0; k < VW; k++) y[i * VW + k] = k < have ? x[k * ld + i] : (FT)0;
}
static void FN(scatter)(const FT *y, FT *x, Py_ssize_t ld, Py_ssize_t have, Py_ssize_t n) {
    Py_ssize_t i = 0, k;
    if (have == VW) for (; i + VW <= n; i += VW) FN(square)(y + i * VW, VW, x + i, ld);
    for (; i < n; i++) for (k = 0; k < have; k++) x[k * ld + i] = y[i * VW + k];
}

/* ── one long sequence as n1 x n2: transforms of the columns, twiddles, transforms of the rows ── */
/* columns s .. s+m of x go transformed and multiplied by w^(k1*i2) to the same places of t; u: 4 * n1 * (m rounded up to VW) */
static void FN(cols_part)(const vpf_plan *P, const FT *xr, const FT *xi, FT *tr, FT *ti, Py_ssize_t s, Py_ssize_t m, FT *u) {
    const Py_ssize_t n1 = P->n1, n2 = P->n2, w = (m + VW - 1) / VW * VW; Py_ssize_t i, k; FT *ar = u, *ai = u + n1*w, *br = ai + n1*w, *bi = br + n1*w;
    if (w > m || !xi) memset(u, 0, 2 * n1 * w * sizeof(FT));
    for (i = 0; i < n1; i++) { memcpy(ar + i*w, xr + i*n2 + s, m * sizeof(FT)); if (xi) memcpy(ai + i*w, xi + i*n2 + s, m * sizeof(FT)); }
    if (FN(passes)(P->p1, ar, ai, br, bi, w)) { ar = br; ai = bi; }
    for (i = 0; i < n1; i++) {
        const FT *c = (const FT*)P->tw + 2 * (i * P->ld + s); FT *r = ar + i*w, *q = ai + i*w, *yr = tr + i*n2 + s, *yi = ti + i*n2 + s;
        for (k = 0; k < w; k += VW) {
            const V cs = V_LD(c + 2*k), sn = V_LD(c + 2*k + VW), a = V_LD(r + k), b = V_LD(q + k), e = V_SUB(V_MUL(a, cs), V_MUL(b, sn)), f = V_ADD(V_MUL(a, sn), V_MUL(b, cs));
            if (k + VW <= m) { V_ST(yr + k, e); V_ST(yi + k, f); } else { V_ST(r + k, e); V_ST(q + k, f); memcpy(yr + k, r + k, (m - k) * sizeof(FT)); memcpy(yi + k, q + k, (m - k) * sizeof(FT)); }
        }
    }
}
/* rows s .. s+VW of t; result k2 of row k1 is y[k2*n1 + k1]; u: 4 * n2 * VW */
static void FN(rows_part)(const vpf_plan *P, const FT *tr, const FT *ti, FT *yr, FT *yi, Py_ssize_t s, FT *u) {
    const Py_ssize_t n1 = P->n1, n2 = P->n2, have = n1 - s < VW ? n1 - s : VW; Py_ssize_t i, k; FT *ar = u, *ai = u + n2*VW, *br = ai + n2*VW, *bi = br + n2*VW;
    FN(gather)(tr + s*n2, n2, have, ar, n2); FN(gather)(ti + s*n2, n2, have, ai, n2);
    if (FN(passes)(P->p2, ar, ai, br, bi, VW)) { ar = br; ai = bi; }
    if (have == VW) for (i = 0; i < n2; i++) { V_ST(yr + i*n1 + s, V_LD(ar + i*VW)); V_ST(yi + i*n1 + s, V_LD(ai + i*VW)); }
    else for (i = 0; i < n2; i++) for (k = 0; k < have; k++) { yr[i*n1 + s + k] = ar[i*VW + k]; yi[i*n1 + s + k] = ai[i*VW + k]; }
}
#define VPF_B (2 * VW)                                                     /* columns transformed together */
static struct { const vpf_plan *P; const FT *xr, *xi; FT *yr, *yi, *tr, *ti; } FN(two);
static void FN(two_cols)(Py_ssize_t t) {
    const vpf_plan *P = FN(two).P; const Py_ssize_t s = t * VPF_B; FT *u = (FT*)vpf_scratch(0, 4 * P->n1 * VPF_B * sizeof(FT));
    if (u) FN(cols_part)(P, FN(two).xr, FN(two).xi, FN(two).tr, FN(two).ti, s, P->n2 - s < VPF_B ? P->n2 - s : VPF_B, u); else vpf.bad = 1;
}
static void FN(two_rows)(Py_ssize_t t) {
    const vpf_plan *P = FN(two).P; FT *u = (FT*)vpf_scratch(0, 4 * P->n2 * VW * sizeof(FT));
    if (u) FN(rows_part)(P, FN(two).tr, FN(two).ti, FN(two).yr, FN(two).yi, t * VW, u); else vpf.bad = 1;
}
/* y = transform of one sequence x (xi may be NULL for zeros); y is not x; alone: it may use the pool */
static int FN(one)(const vpf_plan *P, const FT *xr, const FT *xi, FT *yr, FT *yi, int alone) {
    const Py_ssize_t n = P->n; Py_ssize_t i, s;
    if (P->kind == VPF_DIRECT) {
        FT *w = (FT*)vpf_scratch(1, 2 * n * sizeof(FT)), *a = P->nf & 1 ? w : yr, *b = P->nf & 1 ? w + n : yi; if (!w) return 0;
        memcpy(a, xr, n * sizeof(FT)); if (xi) memcpy(b, xi, n * sizeof(FT)); else memset(b, 0, n * sizeof(FT));
        if (P->nf & 1) FN(passes)(P, w, w + n, yr, yi, 1); else FN(passes)(P, yr, yi, w, w + n, 1);
        return 1;
    }
    if (P->kind == VPF_TWO) {
        const Py_ssize_t n1 = P->n1, n2 = P->n2, a = (n2 + VPF_B - 1) / VPF_B, b = (n1 + VW - 1) / VW; FT *w = (FT*)vpf_scratch(1, 2 * n * sizeof(FT)), *u; if (!w) return 0;
        if (alone && n >= 8192) {
            FN(two).P = P; FN(two).xr = xr; FN(two).xi = xi; FN(two).yr = yr; FN(two).yi = yi; FN(two).tr = w; FN(two).ti = w + n;
            vpc_run(FN(two_cols), a, (double)n * 8); vpc_run(FN(two_rows), b, (double)n * 8);
            return !vpf.bad;
        }
        if (!(u = (FT*)vpf_scratch(0, 4 * (n1 * VPF_B > n2 * VW ? n1 * VPF_B : n2 * VW) * sizeof(FT)))) return 0;
        for (s = 0; s < n2; s += VPF_B) FN(cols_part)(P, xr, xi, w, w + n, s, n2 - s < VPF_B ? n2 - s : VPF_B, u);
        for (s = 0; s < n1; s += VW) FN(rows_part)(P, w, w + n, yr, yi, s, u);
        return 1;
    }
    {   /* Bluestein: a convolution with a chirp, of a length that is easy */
        const vpf_plan *Q = P->p1; const Py_ssize_t M = Q->n; const FT *c = (const FT*)P->tw, *f = c + 2*n; FT *u = (FT*)malloc(4 * M * sizeof(FT)), *vr, *vi; const FT sc = (FT)(1.0 / (double)M); int ok;
        if (!u) return 0; vr = u + 2*M; vi = u + 3*M;
        for (i = 0; i < n; i++) { const FT a = xr[i], b = xi ? xi[i] : (FT)0; u[i] = a*c[2*i] - b*c[2*i+1]; u[M+i] = a*c[2*i+1] + b*c[2*i]; }
        for (; i < M; i++) u[i] = u[M+i] = 0;
        ok = FN(one)(Q, u, u + M, vr, vi, alone);
        for (i = 0; ok && i < M; i++) { const FT a = vr[i], b = vi[i]; vr[i] = a*f[2*i] - b*f[2*i+1]; vi[i] = a*f[2*i+1] + b*f[2*i]; }
        ok = ok && FN(one)(Q, vi, vr, u + M, u, alone);                    /* the inverse: real and imaginary part change places */
        for (i = 0; ok && i < n; i++) { const FT a = u[i] * sc, b = u[M+i] * sc; yr[i] = a*c[2*i] - b*c[2*i+1]; yi[i] = a*c[2*i+1] + b*c[2*i]; }
        free(u); return ok;
    }
}
static int FN(prepare)(vpf_plan *P) {                                      /* the tables of a plan */
    FT *w = (FT*)P->tw; Py_ssize_t i, k; const Py_ssize_t n = P->n; double c, s;
    if (P->kind == VPF_DIRECT) FN(twiddles)(P);
    else if (P->kind == VPF_HALF) for (i = 0; i <= n / 2; i++) { vpf_cs(i, n, &c, &s); w[2*i] = (FT)c; w[2*i+1] = (FT)-s; }
    else if (P->kind == VPF_TWO) {                                         /* w^(k1*i2): groups of VW cosines and VW sines; from two small tables, in double */
        Py_ssize_t h = 1; double *a, *b; while (h * h < n) h *= 2;
        if (!(a = (double*)malloc((2 * h + 2 * (n / h + 1)) * sizeof *a))) return 0;
        b = a + 2 * h; for (i = 0; i < h; i++) vpf_cs(i, n, a + 2*i, a + 2*i + 1); for (i = 0; i <= n / h; i++) vpf_cs(i * h, n, b + 2*i, b + 2*i + 1);
        memset(w, 0, 2 * P->n1 * P->ld * sizeof(FT));
        for (i = 0; i < P->n1; i++) for (k = 0; k < P->n2; k++) {
            FT *g = w + 2 * (i * P->ld + k / VW * VW) + k % VW; const Py_ssize_t t = i * k; const double *x = a + 2 * (t % h), *y = b + 2 * (t / h);
            g[0] = (FT)(x[0]*y[0] - x[1]*y[1]); g[VW] = (FT)-(x[0]*y[1] + x[1]*y[0]);
        }
        free(a);
    } else {
        const Py_ssize_t M = P->p1->n; FT *b = (FT*)calloc(4 * M, sizeof(FT)); int ok; if (!b) return 0;
        for (i = 0; i < n; i++) { vpf_cs((int64_t)((uint64_t)i * (uint64_t)i % (uint64_t)(2 * n)), 2 * n, &c, &s); w[2*i] = (FT)c; w[2*i+1] = (FT)-s; }
        for (i = 0; i < n; i++) { b[i] = w[2*i]; b[M+i] = -w[2*i+1]; if (i) { b[M-i] = b[i]; b[2*M-i] = b[M+i]; } }
        ok = FN(one)(P->p1, b, b + M, b + 2*M, b + 3*M, 0);
        for (i = 0; i < M; i++) { w[2*n + 2*i] = b[2*M+i]; w[2*n + 2*i + 1] = b[3*M+i]; }
        free(b); return ok;
    }
    return 1;
}

/* ── the whole array: (pre, n, post) over the middle axis ── */
static void FN(cols_task)(Py_ssize_t t) {                                  /* some neighbouring columns of one of the pre blocks */
    const vpf_plan *P = vpf.P; const Py_ssize_t n = P->n, post = vpf.post, parts = (post + VPF_B - 1) / VPF_B, p = t / parts, s = t % parts * VPF_B, m = post - s < VPF_B ? post - s : VPF_B, w = (m + VW - 1) / VW * VW; Py_ssize_t i, k;
    const FT *xr = (const FT*)vpf.xr + (p*vpf.nin*post + s), *xi = vpf.xi ? (const FT*)vpf.xi + (p*vpf.nin*post + s) : NULL; const FT sc = (FT)vpf.scale;
    FT *yr = (FT*)vpf.yr + (p*vpf.nout*post + s), *yi = (FT*)vpf.yi + (p*vpf.nout*post + s), *u = (FT*)vpf_scratch(2, 4 * n * w * sizeof(FT)), *ar = u, *ai = u + n*w, *br = ai + n*w, *bi = br + n*w;
    if (!u) { vpf.bad = 1; return; }
    if (P->kind != VPF_DIRECT) {                                           /* one column after the other */
        for (k = 0; k < m; k++) {
            for (i = 0; i < n; i++) { ar[i] = xr[i*post + k]; ai[i] = xi ? xi[i*post + k] : (FT)0; }
            if (!FN(one)(P, ar, ai, br, bi, 0)) { vpf.bad = 1; return; }
            for (i = 0; i < vpf.nout; i++) { yr[i*post + k] = br[i] * sc; yi[i*post + k] = bi[i] * sc; }
        }
        return;
    }
    if (w > m || !xi) memset(u, 0, 2 * n * w * sizeof(FT));
    for (i = 0; i < n; i++) { memcpy(ar + i*w, xr + i*post, m * sizeof(FT)); if (xi) memcpy(ai + i*w, xi + i*post, m * sizeof(FT)); }
    if (FN(passes)(P, ar, ai, br, bi, w)) { ar = br; ai = bi; }
    for (i = 0; i < vpf.nout; i++) for (k = 0; k < m; k++) { yr[i*post + k] = ar[i*w + k] * sc; yi[i*post + k] = ai[i*w + k] * sc; }
}
static void FN(lanes_task)(Py_ssize_t t) {                                 /* VW rows side by side; real ones as half as many complex numbers */
    const vpf_plan *P = vpf.P; const Py_ssize_t n = P->n, s = t * VW, have = vpf.pre - s < VW ? vpf.pre - s : VW, N = n * VW; Py_ssize_t i, k; const FT *w = (const FT*)vpf.w;
    FT *u = (FT*)vpf_scratch(2, (6 * n + 2) * VW * sizeof(FT)), *ar = u, *ai = u + N, *br = ai + N, *bi = br + N, *T = bi + N, *S = T + N + VW; const V sc = V_1((FT)vpf.scale), h = V_1((FT)0.5);
    if (!u) { vpf.bad = 1; return; }
    if (vpf.half == 0) {
        FN(gather)((const FT*)vpf.xr + s*n, n, have, ar, n); if (vpf.xi) FN(gather)((const FT*)vpf.xi + s*n, n, have, ai, n); else memset(ai, 0, N * sizeof(FT));
        if (FN(passes)(P, ar, ai, br, bi, VW)) { ar = br; ai = bi; }
        if (vpf.scale != 1) for (i = 0; i < vpf.nout * VW; i += VW) { V_ST(ar + i, V_MUL(V_LD(ar + i), sc)); V_ST(ai + i, V_MUL(V_LD(ai + i), sc)); }
        FN(scatter)(ar, (FT*)vpf.yr + s*vpf.nout, vpf.nout, have, vpf.nout); FN(scatter)(ai, (FT*)vpf.yi + s*vpf.nout, vpf.nout, have, vpf.nout);
    } else if (vpf.half == 1) {
        FN(gather)((const FT*)vpf.xr + s*2*n, 2*n, have, T, 2*n);
        for (i = 0; i < N; i += VW) { V_ST(ar + i, V_LD(T + 2*i)); V_ST(ai + i, V_LD(T + 2*i + VW)); }
        if (FN(passes)(P, ar, ai, br, bi, VW)) { ar = br; ai = bi; }
        V_ST(T, V_MUL(V_ADD(V_LD(ar), V_LD(ai)), sc)); V_ST(T + N, V_MUL(V_SUB(V_LD(ar), V_LD(ai)), sc)); V_ST(S, V_1((FT)0)); V_ST(S + N, V_1((FT)0));
        for (k = 1; k < n; k++) {
            const V zr = V_LD(ar + k*VW), zi = V_LD(ai + k*VW), qr = V_LD(ar + (n-k)*VW), qi = V_LD(ai + (n-k)*VW), c = V_1(w[2*k]), e = V_1(w[2*k+1]), g = V_MUL(h, sc);
            const V er = V_ADD(zr, qr), ei = V_SUB(zi, qi), dr = V_ADD(zi, qi), di = V_SUB(qr, zr);
            V_ST(T + k*VW, V_MUL(g, V_ADD(er, V_SUB(V_MUL(dr, c), V_MUL(di, e))))); V_ST(S + k*VW, V_MUL(g, V_ADD(ei, V_ADD(V_MUL(dr, e), V_MUL(di, c)))));
        }
        FN(scatter)(T, (FT*)vpf.yr + s*vpf.nout, vpf.nout, have, vpf.nout); FN(scatter)(S, (FT*)vpf.yi + s*vpf.nout, vpf.nout, have, vpf.nout);
    } else {
        FN(gather)((const FT*)vpf.xr + s*vpf.nin, vpf.nin, have, T, n + 1); FN(gather)((const FT*)vpf.xi + s*vpf.nin, vpf.nin, have, S, n + 1);
        V_ST(ar, V_ADD(V_LD(T), V_LD(T + N))); V_ST(ai, V_SUB(V_LD(T), V_LD(T + N)));
        for (k = 1; k < n; k++) {
            const V xr = V_LD(T + k*VW), xi = V_LD(S + k*VW), qr = V_LD(T + (n-k)*VW), qi = V_LD(S + (n-k)*VW), c = V_1(w[2*k]), e = V_1(-w[2*k+1]);
            const V er = V_ADD(xr, qr), ei = V_SUB(xi, qi), dr = V_SUB(xr, qr), di = V_ADD(xi, qi), pr = V_SUB(V_MUL(dr, c), V_MUL(di, e)), pi = V_ADD(V_MUL(dr, e), V_MUL(di, c));
            V_ST(ar + k*VW, V_SUB(er, pi)); V_ST(ai + k*VW, V_ADD(ei, pr));
        }
        if (FN(passes)(P, ai, ar, bi, br, VW)) { ar = br; ai = bi; }
        for (i = 0; i < N; i += VW) { V_ST(T + 2*i, V_MUL(V_LD(ar + i), sc)); V_ST(T + 2*i + VW, V_MUL(V_LD(ai + i), sc)); }
        FN(scatter)(T, (FT*)vpf.yr + s*2*n, 2*n, have, 2*n);
    }
}
static void FN(half_out)(const FT *zr, const FT *zi, FT *yr, FT *yi, Py_ssize_t h, const FT *w, FT sc) {      /* spectrum 0..h of 2h real numbers from that of their pairs */
    Py_ssize_t k;
    yr[0] = (zr[0] + zi[0]) * sc; yi[0] = 0; yr[h] = (zr[0] - zi[0]) * sc; yi[h] = 0;
    for (k = 1; k < h; k++) {
        const FT ar = zr[k], ai = zi[k], br = zr[h-k], bi = -zi[h-k], er = (ar + br) * (FT)0.5, ei = (ai + bi) * (FT)0.5, dr = (ai - bi) * (FT)0.5, di = (br - ar) * (FT)0.5, c = w[2*k], s = w[2*k+1];
        yr[k] = (er + dr*c - di*s) * sc; yi[k] = (ei + dr*s + di*c) * sc;
    }
}
static void FN(half_in)(const FT *xr, const FT *xi, FT *zr, FT *zi, Py_ssize_t h, const FT *w) {              /* and back; both without the factor 1/2 */
    Py_ssize_t k;
    zr[0] = xr[0] + xr[h]; zi[0] = xr[0] - xr[h];
    for (k = 1; k < h; k++) {
        const FT ar = xr[k], ai = xi[k], br = xr[h-k], bi = -xi[h-k], er = ar + br, ei = ai + bi, dr = ar - br, di = ai - bi, c = w[2*k], s = -w[2*k+1], or_ = dr*c - di*s, oi = dr*s + di*c;
        zr[k] = er - oi; zi[k] = ei + or_;
    }
}
static void FN(row)(Py_ssize_t t, int alone) {
    const vpf_plan *P = vpf.P; const Py_ssize_t n = P->n, h = n; const FT sc = (FT)vpf.scale; Py_ssize_t i; FT *u, *yr = (FT*)vpf.yr + t*vpf.nout, *yi = vpf.yi ? (FT*)vpf.yi + t*vpf.nout : NULL;
    const FT *xr = (const FT*)vpf.xr + t*vpf.nin, *xi = vpf.xi ? (const FT*)vpf.xi + t*vpf.nin : NULL;
    if (vpf.half == 1) {                                                   /* 2h real numbers in */
        if (!(u = (FT*)vpf_scratch(2, 4 * h * sizeof(FT)))) { vpf.bad = 1; return; }
        FN(split)(xr, u, u + h, h);
        if (!FN(one)(P, u, u + h, u + 2*h, u + 3*h, alone)) vpf.bad = 1; else FN(half_out)(u + 2*h, u + 3*h, yr, yi, h, (const FT*)vpf.w, sc);
        return;
    }
    if (vpf.half == 2) {                                                   /* 2h real numbers out */
        if (!(u = (FT*)vpf_scratch(2, 4 * h * sizeof(FT)))) { vpf.bad = 1; return; }
        FN(half_in)(xr, xi, u, u + h, h, (const FT*)vpf.w);
        if (!FN(one)(P, u + h, u, u + 3*h, u + 2*h, alone)) { vpf.bad = 1; return; }
        for (i = 0; i < h; i++) { yr[2*i] = u[2*h + i] * sc; yr[2*i+1] = u[3*h + i] * sc; }
        return;
    }
    if (vpf.half == 3) {                                                   /* an odd number of real numbers out: the other half of the spectrum mirrors the first */
        if (!(u = (FT*)vpf_scratch(2, 4 * n * sizeof(FT)))) { vpf.bad = 1; return; }
        u[0] = xr[0]; u[n] = 0; for (i = 1; i <= n / 2; i++) { u[i] = u[n-i] = xr[i]; u[n+i] = xi[i]; u[2*n-i] = -xi[i]; }
        if (!FN(one)(P, u + n, u, u + 3*n, u + 2*n, alone)) { vpf.bad = 1; return; }
        for (i = 0; i < n; i++) yr[i] = u[2*n + i] * sc;
        return;
    }
    if (vpf.nout == n) { if (!FN(one)(P, xr, xi, yr, yi, alone)) vpf.bad = 1; if (sc != 1) for (i = 0; i < n; i++) { yr[i] *= sc; yi[i] *= sc; } return; }
    if (!(u = (FT*)vpf_scratch(2, 2 * n * sizeof(FT))) || !FN(one)(P, xr, xi, u, u + n, alone)) { vpf.bad = 1; return; }
    for (i = 0; i < vpf.nout; i++) { yr[i] = u[i] * sc; yi[i] = u[n + i] * sc; }
}
static void FN(row_task)(Py_ssize_t t) { const Py_ssize_t e = (t + 1) * vpf.rows < vpf.pre ? (t + 1) * vpf.rows : vpf.pre; for (t *= vpf.rows; t < e; t++) FN(row)(t, 0); }
static void FN(all)(void) {
    const vpf_plan *P = vpf.P; const double work = (double)vpf.pre * vpf.post * P->n * 4; Py_ssize_t t;
    if (vpf.post > 1) vpc_run(FN(cols_task), vpf.pre * ((vpf.post + VPF_B - 1) / VPF_B), work);
    else if (P->kind == VPF_DIRECT && vpf.half < 3 && vpf.pre > 3) vpc_run(FN(lanes_task), (vpf.pre + VW - 1) / VW, work);
    else if (vpf.pre > 3) { vpf.rows = 16384 / P->n + 1; vpc_run(FN(row_task), (vpf.pre + vpf.rows - 1) / vpf.rows, work * 2); }
    else for (t = 0; t < vpf.pre; t++) FN(row)(t, 1);
}
#undef VPF_B
#undef LD
#undef LOOP
#undef ST
#undef TWID
#undef VPF_IN
