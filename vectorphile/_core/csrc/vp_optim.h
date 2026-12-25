/* One step of an optimizer in one pass over memory: SGD, Adam and the two pieces most of the others are made of.
 *
 * fused(kind, x, g, a, b, w, c0, c1, ...) changes x (and a, b, w) in place. The arrays have equally many elements in C order; g, a, b, w
 * are of the type x is computed in, which is float32 when x is a half type. It returns False, and does nothing, when they are not.
 *
 *   0  SGD     a: momentum or None        c: lr, momentum, 1 - dampening, weight decay, nesterov, first step, sign of g
 *   1  Adam    a, b: moments, w: largest b or None
 *                                         c: lr / (1 - beta1^t), beta1, beta2, eps, weight decay added to g, factor for x, 1 / sqrt(1 - beta2^t), sign of g
 *   2  mean    x = c0 x + c1 g            or x = c0 x + c1 g^2 when c2 is not 0
 *   3  ratio   x -= c0 g / (c1 sqrt(a) + c2)
 */
#ifndef VP_OPTIM_H
#define VP_OPTIM_H

#define VO_MAKE(T, V, W, S)                                                                                                             \
static void vo_##S(int kind, T *x, const T *g, T *a, T *b, T *w, Py_ssize_t n, const double *c) {                                       \
    const V c0 = _mm256_set1_##S((T)c[0]), c1 = _mm256_set1_##S((T)c[1]), c2 = _mm256_set1_##S((T)c[2]), c3 = _mm256_set1_##S((T)c[3]), \
            c5 = _mm256_set1_##S((T)c[5]), c6 = _mm256_set1_##S((T)c[6]); Py_ssize_t i = 0;                                             \
    if (kind == 0) {                                                                                                                    \
        const V flip = _mm256_set1_##S((T)(c[6] < 0 ? -0.0 : 0.0)); const int decay = c[3] != 0, nesterov = c[4] != 0, first = c[5] != 0; \
        for (; i + W <= n; i += W) {                                                                                                    \
            V X = _mm256_loadu_##S(x + i), G = _mm256_xor_##S(_mm256_loadu_##S(g + i), flip);                                           \
            if (decay) G = _mm256_fmadd_##S(c3, X, G);                                                                                  \
            if (a) {                                                                                                                    \
                V A = first ? G : _mm256_fmadd_##S(c1, _mm256_loadu_##S(a + i), _mm256_mul_##S(c2, G));                                 \
                _mm256_storeu_##S(a + i, A); G = nesterov ? _mm256_fmadd_##S(c1, A, G) : A;                                             \
            }                                                                                                                           \
            _mm256_storeu_##S(x + i, _mm256_fnmadd_##S(c0, G, X));                                                                      \
        }                                                                                                                               \
    } else if (kind == 1) {                                                                                                             \
        const V flip = _mm256_set1_##S((T)(c[7] < 0 ? -0.0 : 0.0)), k1 = _mm256_set1_##S((T)(1 - c[1])), k2 = _mm256_set1_##S((T)(1 - c[2])), \
                l2 = _mm256_set1_##S((T)c[4]); const int decay = c[4] != 0, shrink = c[5] != 1;                                         \
        for (; i + W <= n; i += W) {                                                                                                    \
            V X = _mm256_loadu_##S(x + i), G = _mm256_xor_##S(_mm256_loadu_##S(g + i), flip), A, B;                                     \
            if (decay) G = _mm256_fmadd_##S(l2, X, G);                                                                                  \
            A = _mm256_fmadd_##S(c1, _mm256_loadu_##S(a + i), _mm256_mul_##S(k1, G)); _mm256_storeu_##S(a + i, A);                      \
            B = _mm256_fmadd_##S(c2, _mm256_loadu_##S(b + i), _mm256_mul_##S(k2, _mm256_mul_##S(G, G))); _mm256_storeu_##S(b + i, B);   \
            if (w) { B = _mm256_max_##S(_mm256_loadu_##S(w + i), B); _mm256_storeu_##S(w + i, B); }                                     \
            if (shrink) X = _mm256_mul_##S(X, c5);                                                                                      \
            _mm256_storeu_##S(x + i, _mm256_fnmadd_##S(c0, _mm256_div_##S(A, _mm256_fmadd_##S(_mm256_sqrt_##S(B), c6, c3)), X));        \
        }                                                                                                                               \
    } else if (kind == 2) {                                                                                                             \
        const int square = c[2] != 0;                                                                                                   \
        for (; i + W <= n; i += W) {                                                                                                    \
            V G = _mm256_loadu_##S(g + i); if (square) G = _mm256_mul_##S(G, G);                                                        \
            _mm256_storeu_##S(x + i, _mm256_fmadd_##S(c0, _mm256_loadu_##S(x + i), _mm256_mul_##S(c1, G)));                             \
        }                                                                                                                               \
    } else for (; i + W <= n; i += W)                                                                                                   \
        _mm256_storeu_##S(x + i, _mm256_fnmadd_##S(c0, _mm256_div_##S(_mm256_loadu_##S(g + i),                                          \
            _mm256_fmadd_##S(_mm256_sqrt_##S(_mm256_loadu_##S(a + i)), c1, c2)), _mm256_loadu_##S(x + i)));                             \
    if (i < n) {                                                               /* the rest, in a full vector */                         \
        T t[5][W] = {{0}}; const size_t k = (size_t)(n - i) * sizeof(T);                                                                \
        memcpy(t[0], x + i, k); memcpy(t[1], g + i, k); if (a) memcpy(t[2], a + i, k); if (b) memcpy(t[3], b + i, k); if (w) memcpy(t[4], w + i, k); \
        vo_##S(kind, t[0], t[1], a ? t[2] : NULL, b ? t[3] : NULL, w ? t[4] : NULL, W, c);                                              \
        memcpy(x + i, t[0], k); if (a) memcpy(a + i, t[2], k); if (b) memcpy(b + i, t[3], k); if (w) memcpy(w + i, t[4], k);            \
    }                                                                                                                                   \
}
VO_MAKE(float, __m256, 8, ps)
VO_MAKE(double, __m256d, 4, pd)

static struct { int kind, code; char *p[5]; double c[8]; Py_ssize_t n, part; } vo_j;
static void vo_task(Py_ssize_t t) {
    const Py_ssize_t lo = t * vo_j.part, hi = lo + vo_j.part < vo_j.n ? lo + vo_j.part : vo_j.n; Py_ssize_t i; const int size = vo_j.code == 'd' ? 8 : 4;
#define VO_P(k, at) (vo_j.p[k] ? vo_j.p[k] + (at) * size : NULL)
    if (vo_j.code == 'd') vo_pd(vo_j.kind, (double*)VO_P(0, lo), (double*)VO_P(1, lo), (double*)VO_P(2, lo), (double*)VO_P(3, lo), (double*)VO_P(4, lo), hi - lo, vo_j.c);
    else if (vo_j.code == 'f') vo_ps(vo_j.kind, (float*)VO_P(0, lo), (float*)VO_P(1, lo), (float*)VO_P(2, lo), (float*)VO_P(3, lo), (float*)VO_P(4, lo), hi - lo, vo_j.c);
    else for (i = lo; i < hi; i += 1024) {
        float f[1024]; const Py_ssize_t m = hi - i < 1024 ? hi - i : 1024; char *x = vo_j.p[0] + 2 * i;
        vty_convert(x, vo_j.code, f, 'f', m);
        vo_ps(vo_j.kind, f, (float*)VO_P(1, i), (float*)VO_P(2, i), (float*)VO_P(3, i), (float*)VO_P(4, i), m, vo_j.c);
        vty_convert(f, 'f', x, vo_j.code, m);
    }
#undef VO_P
}
static PyObject *vo_f_fused(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {
    va *a[5]; Py_ssize_t n = 0; int i; (void)self;
    VA_NARGS(9, 14, "fused(kind, x, g, a, b, w, c0, ...)")
    vo_j.kind = (int)PyLong_AsLong(args[0]);
    for (i = 0; i < 5; i++) {
        PyObject *o = args[i + 1];
        if (o == Py_None && i > 1) { a[i] = NULL; continue; }
        if (!VA_IS(o) || !((va*)o)->buf) Py_RETURN_FALSE;
        a[i] = (va*)o;
        if (i == 0) { n = VA_N(a[0]->buf); if (a[0]->code != 'f' && a[0]->code != 'd' && !VA_HALF(a[0]->code)) Py_RETURN_FALSE; }
        else if (VA_N(a[i]->buf) != n || a[i]->code != VA_CALC(a[0]->code)) Py_RETURN_FALSE;
    }
    memset(vo_j.c, 0, sizeof vo_j.c);
    for (i = 6; i < cnt; i++) vo_j.c[i - 6] = PyFloat_AsDouble(args[i]);
    if (PyErr_Occurred()) return NULL;
    if ((vo_j.kind == 1 && (!a[2] || !a[3])) || (vo_j.kind == 3 && !a[2]) || vo_j.kind < 0 || vo_j.kind > 3) { PyErr_SetString(PyExc_ValueError, "fused: an array is missing, or the kind is unknown"); return NULL; }
    for (i = 0; i < 5; i++) { vo_j.p[i] = a[i] ? VA_P(a[i]->buf) : NULL; if (a[i] && i != 1) va_touch(a[i]->buf); }
    vo_j.code = a[0]->code; vo_j.n = n; vo_j.part = 16384;
    if (n) vp_run_work(vo_task, (n + vo_j.part - 1) / vo_j.part, (double)n * (vo_j.kind == 1 || vo_j.kind == 3 ? 4 : 1) * (vo_j.code == 'f' ? 1 : 2));
    Py_RETURN_TRUE;
}
#define VO_METHODS VA_F("fused", vo_f_fused, "fused(kind, x, g, a, b, w, c0, ...): one step of an optimizer in place; False when the arrays do not fit")
#endif
