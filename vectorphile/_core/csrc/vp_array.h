/*
 * vp_array.h - the storage and the operators of NDArray.
 *
 * An array is dense: `buf`, an array.array that holds exactly its elements in C order; or a view: `base`, an array.array
 * with its elements somewhere in it, `steps`, their strides there, and `off`, the position of the first; or it lives in
 * device memory: `cuda`. Half-precision arrays keep 16-bit codes, are always views, and compute in float32.
 *
 * An operation finds the common type of its operands by PyTorch's rules (an array outranks a 0-d array, which outranks a
 * Python number, unless the lower one is of a higher kind: bool < integer < float), converts, and runs one kernel.
 */
#ifndef VP_ARRAY_H
#define VP_ARRAY_H
#define VA_ND 32
#define VA_HALF(c) ((c) == 'e' || (c) == 'E')                              /* float16, bfloat16 */
#define VA_CALC(c) (VA_HALF(c) ? 'f' : (c))                                /* the type to compute in */

/* ── buffers. array.array has no C interface; its layout is checked when the module loads ── */
typedef struct { PyObject_VAR_HEAD char *p; Py_ssize_t allocated; const void *kind; PyObject *weak; Py_ssize_t exports; } va_buf;
static char va_nothing[8];                                                 /* what empty buffers point to */
#define VA_P(o) (((va_buf*)(o))->p ? ((va_buf*)(o))->p : va_nothing)
#define VA_N(o) Py_SIZE(o)
static PyTypeObject *va_buf_t;
static struct { PyObject *one, *dtype; const void *kind; int size; } va_ty[128];   /* per type: a buffer with one 0, the dtype object, the item size */
static const char va_codes[] = "fdqiB?hbHIQeE";

#define VA_SLOTS 1024
#define VA_HOLD ((size_t)256 << 20)                                        /* most memory kept for later */
static struct { const void *kind; Py_ssize_t n; int count, size; PyObject *b[4]; } va_pool[VA_SLOTS];
static size_t va_held;
static int va_slot(const void *kind, Py_ssize_t n) { return (int)((((uint64_t)n ^ ((uint64_t)(uintptr_t)kind << 24)) * 0x9E3779B97F4A7C15ull) >> 54); }
/* a buffer of n elements with any contents (*zero: whether they are 0) */
static PyObject *va_new2(int code, Py_ssize_t n, int *zero) {
    const int i = va_slot(va_ty[code].kind, n);
    if (va_pool[i].count && va_pool[i].n == n && va_pool[i].kind == va_ty[code].kind) { va_held -= (size_t)n * va_ty[code].size; *zero = 0; return va_pool[i].b[--va_pool[i].count]; }
    *zero = 1; return PySequence_Repeat(va_ty[code].one, n);
}
static PyObject *va_new(int code, Py_ssize_t n) { int z; return va_new2(code, n, &z); }
static void va_pool_empty(int i) { while (va_pool[i].count) { va_held -= (size_t)va_pool[i].n * va_pool[i].size; Py_DECREF(va_pool[i].b[--va_pool[i].count]); } }
static void va_pool_clear(void) { int i; for (i = 0; i < VA_SLOTS; i++) va_pool_empty(i); }
/* gives up a reference to a buffer; the last one keeps the memory for the next array of that size */
static void va_drop(PyObject *b, int size) {
    va_buf *v = (va_buf*)b; Py_ssize_t n; size_t bytes; int i;
    if (Py_REFCNT(b) != 1 || Py_TYPE(b) != va_buf_t || v->exports || v->weak || (n = VA_N(b)) == 0) { Py_DECREF(b); return; }
    bytes = (size_t)n * size; i = va_slot(v->kind, n);
    if (va_pool[i].n != n || va_pool[i].kind != v->kind) { va_pool_empty(i); va_pool[i].n = n; va_pool[i].kind = v->kind; va_pool[i].size = size; }
    if (va_pool[i].count == 4 || bytes > VA_HOLD / 2) { Py_DECREF(b); return; }
    if (va_held + bytes > VA_HOLD) va_pool_clear();
    va_held += bytes; va_pool[i].b[va_pool[i].count++] = b;
}
static int va_code_of(PyObject *b) {                                       /* the type code of an array.array */
    static const char all[] = "fdqiBhbHIQ"; int i;
    for (i = 0; all[i]; i++) if (((va_buf*)b)->kind == va_ty[(int)all[i]].kind) return all[i];
    return VA_N(b) == 0 ? 'B' : 0;
}

/* ── the type ── */
typedef struct {
    PyObject_HEAD
    PyObject *buf, *shape, *strides, *dtype, *base, *steps, *dense, *cuda, *weak;
    Py_ssize_t off; char code, owns;
} va;
static PyTypeObject va_base_t;
static PyTypeObject *va_t = &va_base_t;                                    /* NDArray once Python has defined it */
static struct { PyObject *operand, *dtype, *getitem, *setitem, *matmul; } va_py;   /* what Python does: unusual operands, names of types, index arrays */
#define VA_IS(o) (Py_TYPE(o) == va_t || PyObject_TypeCheck(o, &va_base_t))

/* When storage was last written to in place. Kept only while operations with saved values are recorded (va_watch counts them), for the
 * check that these values are still what they were. Entries of freed storage do no harm: they are older than anything saved later. */
static uint64_t va_clock;
static Py_ssize_t va_watch;
static struct { PyObject **key; uint64_t *time; size_t size, used; } va_log;
static size_t va_log_at(PyObject *const *key, size_t size, PyObject *store) {
    size_t i = (size_t)(((uint64_t)(uintptr_t)store * 0x9E3779B97F4A7C15ull) >> 32) & (size - 1);
    while (key[i] && key[i] != store) i = (i + 1) & (size - 1);
    return i;
}
static void va_log_write(PyObject *store) {
    size_t i, n;
    if (2 * va_log.used >= va_log.size) {
        const size_t size = va_log.size ? 2 * va_log.size : 256; PyObject **key = (PyObject**)calloc(size, sizeof *key); uint64_t *time = (uint64_t*)malloc(size * sizeof *time);
        if (!key || !time) { free(key); free(time); return; }
        for (n = 0; n < va_log.size; n++) if (va_log.key[n]) { i = va_log_at(key, size, va_log.key[n]); key[i] = va_log.key[n]; time[i] = va_log.time[n]; }
        free(va_log.key); free(va_log.time); va_log.key = key; va_log.time = time; va_log.size = size;
    }
    i = va_log_at(va_log.key, va_log.size, store);
    if (!va_log.key[i]) { va_log.key[i] = store; va_log.used++; }
    va_log.time[i] = ++va_clock;
}
#define va_touch(store) do { if (va_watch) va_log_write(store); } while (0)
static uint64_t va_written(const va *a) {
    PyObject *store = a->buf ? a->buf : a->base; size_t i;
    if (!store || !va_log.used) return 0;
    i = va_log_at(va_log.key, va_log.size, store); return va_log.key[i] ? va_log.time[i] : 0;
}
static void va_unwatch(void) { if (--va_watch == 0 && va_log.used) { memset(va_log.key, 0, va_log.size * sizeof *va_log.key); va_log.used = 0; } }

static int va_kind(int c) { return c == '?' ? 0 : c == 'f' || c == 'd' || VA_HALF(c) ? 2 : 1; }
static int va_unsigned(int c) { return c == 'B' || c == 'H' || c == 'I' || c == 'Q'; }
static Py_ssize_t va_count(int nd, const Py_ssize_t *n) { Py_ssize_t t = 1; int i; for (i = 0; i < nd; i++) t *= n[i]; return t; }
static int va_ints(PyObject *t, Py_ssize_t *n) {                           /* a tuple of at most VA_ND integers; -1 with an error */
    int i, nd = t ? (int)PyTuple_GET_SIZE(t) : 0;
    if (!t || nd > VA_ND) { PyErr_SetString(PyExc_ValueError, t ? "an array has at most 32 axes" : "the array has no shape"); return -1; }
    for (i = 0; i < nd; i++) if ((n[i] = PyLong_AsSsize_t(PyTuple_GET_ITEM(t, i))) == -1 && PyErr_Occurred()) return -1;
    return nd;
}
static void va_steps_of(int nd, const Py_ssize_t *n, Py_ssize_t *st) { Py_ssize_t s = 1; while (nd-- > 0) { st[nd] = s; s *= n[nd]; } }
static PyObject *va_tuple(int nd, const Py_ssize_t *n) {
    PyObject *t = PyTuple_New(nd), *v; int i;
    for (i = 0; t && i < nd; i++) { if (!(v = PyLong_FromSsize_t(n[i]))) { Py_CLEAR(t); break; } PyTuple_SET_ITEM(t, i, v); }
    return t;
}
/* shape and C strides as tuples (new references); the last ones made are kept */
static struct { PyObject *shape, *strides; Py_ssize_t n[5]; int nd; } va_seen[512];
static int va_tuples(int nd, const Py_ssize_t *n, PyObject **shape, PyObject **strides) {
    uint64_t h = (uint64_t)nd; int i, k = -1; Py_ssize_t st[VA_ND];
    if (nd <= 5) {
        for (i = 0; i < nd; i++) h = (h ^ (uint64_t)n[i]) * 0x9E3779B97F4A7C15ull;
        k = (int)((h * 0x9E3779B97F4A7C15ull) >> 55);
        if (va_seen[k].shape && va_seen[k].nd == nd) {
            for (i = 0; i < nd && va_seen[k].n[i] == n[i]; i++) ;
            if (i == nd) { *shape = Py_NewRef(va_seen[k].shape); *strides = Py_NewRef(va_seen[k].strides); return 1; }
        }
    }
    va_steps_of(nd, n, st);
    if (!(*shape = va_tuple(nd, n))) return 0;
    if (!(*strides = va_tuple(nd, st))) { Py_CLEAR(*shape); return 0; }
    if (k >= 0) {
        Py_XSETREF(va_seen[k].shape, Py_NewRef(*shape)); Py_XSETREF(va_seen[k].strides, Py_NewRef(*strides));
        va_seen[k].nd = nd; for (i = 0; i < nd; i++) va_seen[k].n[i] = n[i];
    }
    return 1;
}
static int va_code(PyObject *dtype) {                                      /* the type code of a dtype object; 0 when it has none (complex), -1 with an error */
    int i; PyObject *d; const char *c = va_codes;
    for (i = 0; c[i]; i++) if (va_ty[(int)c[i]].dtype == dtype) return c[i];
    if (!va_py.dtype) { PyErr_SetString(PyExc_TypeError, "unknown dtype"); return -1; }
    if (!(d = PyObject_CallOneArg(va_py.dtype, dtype))) return -1;
    for (i = 0; c[i]; i++) if (va_ty[(int)c[i]].dtype == d) { Py_DECREF(d); return c[i]; }
    Py_DECREF(d); return 0;
}
/* a dense array over a buffer (codes for the half types); takes over the reference to buf */
static PyObject *va_wrap(int code, PyObject *buf, int nd, const Py_ssize_t *n) {
    PyObject *sh, *st; va *a;
    if (!buf) return NULL;
    if (!va_tuples(nd, n, &sh, &st)) { Py_DECREF(buf); return NULL; }
    if (!(a = (va*)va_t->tp_alloc(va_t, 0))) { Py_DECREF(buf); Py_DECREF(sh); Py_DECREF(st); return NULL; }
    a->shape = sh; a->strides = st; a->dtype = Py_NewRef(va_ty[code].dtype); a->code = (char)code; a->owns = 1;
    if (VA_HALF(code)) { a->base = buf; a->steps = Py_NewRef(st); } else a->buf = buf;
    return (PyObject*)a;
}
/* a view of the storage of a; dense when it covers a whole dense buffer in order */
static PyObject *va_view(va *a, int nd, const Py_ssize_t *n, const Py_ssize_t *st, Py_ssize_t off) {
    PyObject *store = a->buf ? a->buf : a->base; va *v; Py_ssize_t s = 1; int i, dense = off == 0;
    if (!store) { PyErr_SetString(PyExc_RuntimeError, "the array is in device memory or has no buffer"); return NULL; }
    for (i = nd - 1; i >= 0 && dense; i--) { if (n[i] != 1 && st[i] != s) dense = 0; s *= n[i]; }
    if (dense && s != VA_N(store)) dense = 0;
    if (!(v = (va*)va_wrap(a->code, Py_NewRef(store), nd, n))) return NULL;
    v->owns = 0;
    if (dense) return (PyObject*)v;
    if (v->buf) { v->base = v->buf; v->buf = NULL; }
    v->off = off; Py_XSETREF(v->steps, va_tuple(nd, st));
    if (!v->steps) { Py_DECREF(v); return NULL; }
    return (PyObject*)v;
}
/* where the storage of a is: a pointer to its first element and the strides; NULL with an error for device memory */
static char *va_geom(const va *a, int nd, const Py_ssize_t *n, Py_ssize_t *st) {
    if (a->buf) { va_steps_of(nd, n, st); return VA_P(a->buf); }
    if (a->base) return va_ints(a->steps, st) < 0 ? NULL : VA_P(a->base) + a->off * va_ty[(int)a->code].size;
    PyErr_SetString(PyExc_RuntimeError, a->cuda ? "the array is in device memory; move it to the CPU first" : "the array has no buffer"); return NULL;
}
/* the elements in C order as an array.array, float32 for the half types (new reference). A view keeps its last copy, so an
 * address taken from it stays valid while the view lives; the copy is refreshed in place when nobody else holds it. */
static PyObject *va_dense(va *a) {
    Py_ssize_t n[VA_ND], st[VA_ND], cs[VA_ND], total; int nd; const char *p; const int half = VA_HALF(a->code);
    if (a->buf) return Py_NewRef(a->buf);
    if ((nd = va_ints(a->shape, n)) < 0 || !(p = va_geom(a, nd, n, st))) return NULL;
    total = va_count(nd, n); va_steps_of(nd, n, cs);
    if (a->dense && Py_REFCNT(a->dense) > 1) Py_CLEAR(a->dense);
    if (!a->dense && !(a->dense = va_new(VA_CALC(a->code), total))) return NULL;
    if (!half) vpo_copy(p, st, VA_P(a->dense), cs, nd, n, va_ty[(int)a->code].size);
    else if (total) {
        PyObject *t = NULL; int i;
        for (i = 0; i < nd && (n[i] == 1 || st[i] == cs[i]); i++) ;
        if (i < nd) { if (!(t = va_new('H', total))) return NULL; vpo_copy(p, st, VA_P(t), cs, nd, n, 2); p = VA_P(t); }
        vph_run(p, VA_P(a->dense), total, a->code == 'E', 1);
        if (t) va_drop(t, 2);
    }
    return Py_NewRef(a->dense);
}
/* buf, n values in the computing type of code, becomes the storage for that type; takes over the reference */
static PyObject *va_stored(int code, PyObject *buf, Py_ssize_t n) {
    PyObject *h;
    if (!VA_HALF(code) || !buf) return buf;
    if ((h = va_new('H', n)) != NULL && n) vph_run(VA_P(buf), VA_P(h), n, code == 'E', 0);
    va_drop(buf, 4); return h;
}
/* the values of a in C order in the computing type of t, a fresh buffer or a shared one */
static PyObject *va_values(va *a, int t, Py_ssize_t total) {
    PyObject *d = va_dense(a), *o; const int c = VA_CALC(a->code), k = VA_CALC(t);
    if (!d || c == k) return d;
    if ((o = va_new(k, total)) != NULL && total) vty_convert(VA_P(d), c, VA_P(o), k, total);
    Py_DECREF(d); return o;
}
static PyObject *va_cast(va *a, int t) {                                   /* a copy in type t */
    Py_ssize_t n[VA_ND], st[VA_ND], cs[VA_ND], total; int nd = va_ints(a->shape, n); PyObject *o; const char *p;
    if (nd < 0) return NULL;
    total = va_count(nd, n);
    if (a->code == t) {
        if (!(p = va_geom(a, nd, n, st)) || !(o = va_new(t, total))) return NULL;
        va_steps_of(nd, n, cs); vpo_copy(p, st, VA_P(o), cs, nd, n, va_ty[t].size); return va_wrap(t, o, nd, n);
    }
    if ((o = va_values(a, t, total)) && VA_HALF(a->code) && t == 'f') {     /* the decoded copy belongs to the view */
        PyObject *c = va_new('f', total); if (c) memcpy(VA_P(c), VA_P(o), total * 4);
        Py_DECREF(o); o = c;
    }
    return va_wrap(t, va_stored(t, o, total), nd, n);
}

/* ── numbers ── */
static float va_half1(int code, const void *p) { float f; vph_run(p, &f, 1, code == 'E', 1); return f; }
static PyObject *va_item(int c, const char *p) {                           /* one stored element as a Python number */
    switch (c) {
    case 'f': return PyFloat_FromDouble(*(const float*)p); case 'd': return PyFloat_FromDouble(*(const double*)p);
    case 'q': return PyLong_FromLongLong(*(const int64_t*)p); case 'i': return PyLong_FromLong(*(const int32_t*)p);
    case 'B': return PyLong_FromLong(*(const uint8_t*)p); case '?': return PyBool_FromLong(*(const uint8_t*)p != 0);
    case 'h': return PyLong_FromLong(*(const int16_t*)p); case 'b': return PyLong_FromLong(*(const int8_t*)p);
    case 'H': return PyLong_FromLong(*(const uint16_t*)p); case 'I': return PyLong_FromUnsignedLong(*(const uint32_t*)p);
    case 'Q': return PyLong_FromUnsignedLongLong(*(const uint64_t*)p); case 'e': case 'E': return PyFloat_FromDouble(va_half1(c, p));
    }
    PyErr_SetString(PyExc_TypeError, "array of an unknown type"); return NULL;
}
static int va_num_kind(PyObject *v) { return PyFloat_Check(v) ? 2 : PyBool_Check(v) ? 0 : PyLong_Check(v) ? 1 : -1; }
static void va_set_int(int c, int64_t v, char *o) { vty_convert(&v, 'q', o, c, 1); }
/* the Python number v as one element of the computing type c. 1: done; 0: an integer beyond the type (*sign tells the side); -1: error */
static int va_number(PyObject *v, int c, char *o, int *sign) {
    long long q; int over;
    if (c == 'f' || c == 'd') {
        const double d = PyFloat_Check(v) ? PyFloat_AS_DOUBLE(v) : PyLong_AsDouble(v);
        if (d == -1.0 && PyErr_Occurred()) return -1;
        if (c == 'f') *(float*)o = (float)d; else *(double*)o = d;
        return 1;
    }
    if (PyFloat_Check(v)) {
        const double d = PyFloat_AS_DOUBLE(v);
        if (c == '?') { *o = d != 0; return 1; }
        if (d != d || d - d != 0) { PyErr_SetString(d != d ? PyExc_ValueError : PyExc_OverflowError, d != d ? "cannot convert float NaN to integer" : "cannot convert float infinity to integer"); return -1; }
        if (!(v = PyLong_FromDouble(d))) return -1;
        over = va_number(v, c, o, sign); Py_DECREF(v); return over;
    }
    q = PyLong_AsLongLongAndOverflow(v, &over);
    if (c == '?') { *o = over || q; return 1; }
    if (c == 'Q') {
        if (over > 0) { const unsigned long long u = PyLong_AsUnsignedLongLong(v); if (u == (unsigned long long)-1 && PyErr_Occurred()) { PyErr_Clear(); *sign = 1; return 0; } *(uint64_t*)o = u; return 1; }
        if (over < 0 || q < 0) { *sign = -1; return 0; }
        *(uint64_t*)o = (uint64_t)q; return 1;
    }
    if (!over && c != 'q') {
        const int b = 8 * vty_size(c); const long long hi = va_unsigned(c) ? (1LL << b) - 1 : (1LL << (b - 1)) - 1, lo = va_unsigned(c) ? 0 : -hi - 1;
        over = q > hi ? 1 : q < lo ? -1 : 0;
    }
    if (over) { *sign = over; return 0; }
    va_set_int(c, q, o); return 1;
}
/* v as one stored element of type code, for assignments; 0 with an error */
static int va_element(PyObject *v, int code, char *o) {
    int sign, r = va_number(v, VA_CALC(code), o, &sign);
    if (r == 1 && VA_HALF(code)) { float f = *(float*)o; vph_run(&f, o, 1, code == 'E', 0); }
    if (!r) PyErr_Format(PyExc_OverflowError, "%R is out of range for %U", v, va_ty[code].dtype);
    return r == 1;
}

/* ── binary operations ── */
static const char *const va_opname[] = {"+", "-", "*", "/", "//", "%", "fmod", "**", "maximum", "minimum", "&", "|", "^", "<<", ">>", "atan2", "hypot", "", "", "", "==", "!=", "<", "<=", ">", ">="};
static int va_promote(int a, int b) {                                      /* the type that holds the values of two types of equal rank */
    const int ka = va_kind(a), kb = va_kind(b); int s, u;
    if (a == b) return a;
    if (ka != kb) return ka > kb ? a : b;
    if (ka == 2) return a == 'd' || b == 'd' ? 'd' : 'f';
    if (va_unsigned(a) == va_unsigned(b)) return vty_size(a) > vty_size(b) ? a : b;
    u = va_unsigned(a) ? a : b; s = u == a ? b : a;
    return vty_size(s) > vty_size(u) ? s : u == 'B' ? 'h' : u == 'H' ? 'i' : u == 'I' ? 'q' : 'd';
}
static int va_common(const va *x, const va *y) {
    const int a = x->code, b = y->code, rx = PyTuple_GET_SIZE(x->shape) > 0, ry = PyTuple_GET_SIZE(y->shape) > 0; int hi, lo;
    if (a == b) return a;
    if (rx == ry) return va_promote(a, b);
    hi = rx ? a : b; lo = rx ? b : a;
    return va_kind(hi) >= va_kind(lo) && va_kind(hi) ? hi : va_promote(hi, lo);
}
/* the kernel for op on type *t, which becomes float32 where integers have no answer; -1 with an error */
static int va_kernel(int op, int *t) {
    const int k = va_kind(*t);
    if (k < 2 && (op == VT_DIV || op == VT_ATAN2 || op == VT_HYPOT)) { *t = 'f'; return op; }
    if (!k && op < VT_EQ) switch (op) {
        case VT_ADD: case VT_MAX: case VT_OR: return VT_OR;
        case VT_MUL: case VT_MIN: case VT_AND: return VT_AND;
        case VT_XOR: return op;
        default: PyErr_Format(PyExc_TypeError, "'%s' is not defined for booleans%s", va_opname[op], op == VT_SUB ? " (use ^ or ~)" : ""); return -1; }
    if (k == 2 && op >= VT_AND && op <= VT_SHR) { PyErr_Format(PyExc_TypeError, "'%s' is not defined for %U", va_opname[op], va_ty[*t].dtype); return -1; }
    return op;
}
static int va_broadcast(int na, const Py_ssize_t *a, int nb, const Py_ssize_t *b, Py_ssize_t *o) {
    const int nd = na > nb ? na : nb; int i;
    for (i = 1; i <= nd; i++) {
        const Py_ssize_t p = i <= na ? a[na-i] : 1, q = i <= nb ? b[nb-i] : 1;
        if (p != q && p != 1 && q != 1) {
            PyObject *s = va_tuple(na, a), *t = va_tuple(nb, b);
            if (s && t) PyErr_Format(PyExc_ValueError, "shapes %R and %R cannot be broadcast together", s, t);
            Py_XDECREF(s); Py_XDECREF(t); return -1;
        }
        o[nd-i] = p == 1 ? q : p;
    }
    return nd;
}
/* strides st of an array m[k] as seen from the shape n[nd] it is broadcast to */
static void va_stretch(int k, const Py_ssize_t *m, Py_ssize_t *st, int nd, const Py_ssize_t *n) {
    int i; if (k == nd) { for (i = 0; i < nd; i++) if (m[i] == 1) st[i] = 0; return; }
    for (i = nd - 1; i >= 0; i--) { const int j = i - (nd - k); st[i] = j < 0 || m[j] == 1 ? 0 : st[j]; }
    (void)n;
}
/* where a kernel reads a (shape m[k]) as type t, broadcast to n[nd]. *hold is what to drop afterwards. */
static const char *va_read(va *a, int t, int k, const Py_ssize_t *m, int nd, const Py_ssize_t *n, Py_ssize_t *st, PyObject **hold) {
    const char *p = NULL; const int c = a->code; Py_ssize_t total; int i;
    if (c == t && !VA_HALF(c)) {
        if (a->buf) { va_steps_of(k, m, st); p = VA_P(a->buf); }
        else {                                                             /* in place when it is laid out like the result, else gathered: that is faster than striding */
            Py_ssize_t low = 0;
            if (!(p = va_geom(a, k, m, st))) return NULL;
            for (i = k - 1; i >= 0; i--) if (m[i] != 1) { if (st[i] < low) break; if (st[i]) low = st[i]; }
            if (i >= 0) p = NULL;
        }
    }
    if (!p) {
        total = va_count(k, m);
        if (!(*hold = va_values(a, t, total))) return NULL;
        if (VA_HALF(t) && !VA_HALF(c) && k && va_kind(c) < 2) {            /* integers become values the half type has */
            PyObject *h = va_new('H', total), *f = h ? va_new('f', total) : NULL;
            if (!f) { Py_XDECREF(h); Py_CLEAR(*hold); return NULL; }
            vph_run(VA_P(*hold), VA_P(h), total, t == 'E', 0); vph_run(VA_P(h), VA_P(f), total, t == 'E', 1);
            va_drop(h, 2); Py_DECREF(*hold); *hold = f;
        }
        p = VA_P(*hold); va_steps_of(k, m, st);
    }
    va_stretch(k, m, st, nd, n); return p;
}
static void va_unhold(PyObject *b, int size) { if (b) va_drop(b, size); }
static int va_put(va *a, int nd, const Py_ssize_t *n, const Py_ssize_t *st, Py_ssize_t off, va *v);

static int va_shares(const va *a, const va *b) { PyObject *p = a->buf ? a->buf : a->base; return p && (p == b->buf || p == b->base); }
/* l op r; one of them an array. With `into` (which is l) the result is written there and its shape and kind must fit. */
static int va_region(va *a, PyObject *key, int *nd, Py_ssize_t *n, Py_ssize_t *st, Py_ssize_t *off);
static int va_folds(int nd, const Py_ssize_t *n, const Py_ssize_t *st) { int i; for (i = 0; i < nd; i++) if (n[i] > 1 && !st[i]) return va_count(nd, n) != 0; return 0; }
static int va_no_folds(int nd, const Py_ssize_t *n, const Py_ssize_t *st) {   /* 0 with an error for writes where several elements are one place in memory */
    if (!va_folds(nd, n, st)) return 1;
    PyErr_SetString(PyExc_RuntimeError, "several elements of the array written to are one place in memory (it was expanded); make a copy first"); return 0;
}
/* The type two arrays are computed in by NumPy's rules, given PyTorch's answer t: a 0-d array counts like any other, and an integer needs a
 * float wide enough for it. Tensors keep PyTorch's rules. */
static int va_numpy_common(const va *x, const va *y) {
    const int a = x->code, b = y->code, ka = va_kind(a), kb = va_kind(b), t = va_promote(a, b);
    if (a == b) return a;
    if (ka == 1 && kb == 1) return (a == 'Q' && !va_unsigned(b)) || (b == 'Q' && !va_unsigned(a)) ? 'd' : t;
    if ((ka == 2) != (kb == 2) && ka && kb) {
        const int i = vty_size(ka == 2 ? b : a), f = ka == 2 ? a : b;
        if (f == 'd' || i == 1) return f;
        return i >= 4 ? 'd' : 'f';
    }
    return t;
}
static int va_numpy_type(int op, int t) { return op == VT_DIV && va_kind(t) < 2 ? 'd' : t == '?' && (op == VT_FDIV || op == VT_MOD || op == VT_POW || op == VT_SHL || op == VT_SHR) ? 'b' : t; }
/* rules: 0 PyTorch's types, 1 NumPy's */
static PyObject *va_binary_by(int op, PyObject *l, PyObject *r, va *into, const int rules) {
    va *x = VA_IS(l) ? (va*)l : NULL, *y = VA_IS(r) ? (va*)r : NULL, *a = x ? x : y; PyObject *hx = NULL, *hy = NULL, *buf = NULL, *res = NULL;
    Py_ssize_t m[VA_ND], q[VA_ND], n[VA_ND], sa[VA_ND], sb[VA_ND], total; int k, j = 0, nd, t, c, ko, direct, i, sz; const char *pa, *pb; char num[8];
    if (op < 0 || op > VT_GE || (op > VT_HYPOT && op < VT_EQ)) { PyErr_SetString(PyExc_ValueError, "unknown operation"); return NULL; }
    if (!a || !a->shape || !a->dtype || (x && y && (!y->shape || !y->dtype))) { PyErr_SetString(PyExc_TypeError, "an operand is not an array"); return NULL; }
    if (x && y) t = rules ? va_numpy_common(x, y) : va_common(x, y);
    else {
        PyObject *v = x ? r : l; const int vk = va_num_kind(v); int sign = 0, ok;
        if (vk < 0) {                                                      /* a list, a NumPy scalar or array, ... */
            PyObject *o = va_py.operand ? PyObject_CallOneArg(va_py.operand, v) : Py_NewRef(Py_None);
            if (!o) return NULL;
            if (o == Py_None || (!VA_IS(o) && va_num_kind(o) < 0)) { Py_DECREF(o); Py_RETURN_NOTIMPLEMENTED; }
            res = x ? va_binary_by(op, l, o, into, rules) : va_binary_by(op, o, r, into, rules); Py_DECREF(o); return res;
        }
        t = vk <= va_kind(a->code) ? a->code : vk == 2 ? (rules ? 'd' : 'f') : 'q';
        if (op >= VT_EQ && vk == 2 && va_kind(a->code) == 1) t = 'd';       /* exact, unlike float32 */
        if (rules) t = va_numpy_type(op, t);
        c = t; if (va_kernel(op, &c) < 0) return NULL;
        if ((ok = va_number(v, VA_CALC(c), num, &sign)) < 0) return NULL;
        if (!ok) {                                                         /* an integer beyond the type */
            if (op == VT_ADD || op == VT_SUB || op == VT_MUL || op == VT_AND || op == VT_OR || op == VT_XOR || (!x && (op == VT_SHL || op == VT_SHR))) {
                const uint64_t w = PyLong_AsUnsignedLongLongMask(v); vty_convert(&w, 'Q', num, c, 1);     /* exact in modular arithmetic */
            } else if ((op == VT_SHL || op == VT_SHR) && x) va_set_int(c, sign > 0 ? 8 * vty_size(c) : va_unsigned(c) ? 8 * vty_size(c) : -1, num);
            else if (op >= VT_EQ) {                                        /* the same answer for every element */
                const int o2 = x ? op : op == VT_LT ? VT_GT : op == VT_GT ? VT_LT : op == VT_LE ? VT_GE : op == VT_GE ? VT_LE : op;
                const int hit = o2 == VT_NE || (sign > 0 ? o2 == VT_LT || o2 == VT_LE : o2 == VT_GT || o2 == VT_GE);
                if ((nd = va_ints(a->shape, n)) < 0 || !(buf = va_new('?', va_count(nd, n)))) return NULL;
                memset(VA_P(buf), hit, VA_N(buf)); return va_wrap('?', buf, nd, n);
            } else { PyErr_Format(PyExc_OverflowError, "%R is out of range for %U, the type of this operation", v, va_ty[c].dtype); return NULL; }
        }
        if (op == VT_POW && x && va_kind(c) == 1 && !va_unsigned(c)) {
            int64_t e; vty_convert(num, c, &e, 'q', 1);
            if (e < 0) { PyErr_SetString(PyExc_ValueError, "integers to negative integer powers are not allowed"); return NULL; }
        }
        if (op >= VT_EQ && VA_HALF(c)) { uint16_t h; vph_run(num, &h, 1, c == 'E', 0); *(float*)num = va_half1(c, &h); }
    }
    if (rules) t = va_numpy_type(op, t);
    if ((ko = va_kernel(op, &t)) < 0) return NULL;
    if (into && va_kind(t) > va_kind(into->code)) { PyErr_Format(PyExc_TypeError, "a result of type %U cannot be stored in an array of type %U", va_ty[t].dtype, into->dtype); return NULL; }
    if ((k = va_ints(a->shape, m)) < 0) return NULL;
    if (x && y) { if ((j = va_ints(y->shape, q)) < 0 || (nd = va_broadcast(k, m, j, q, n)) < 0) return NULL; }
    else { nd = k; memcpy(n, m, k * sizeof(Py_ssize_t)); }
    if (into) {
        for (i = 0; i < nd && nd == k && n[i] == m[i]; i++) ;
        if (nd != k || i < nd) { PyErr_SetString(PyExc_ValueError, "the result does not fit the shape of the array it is written to"); return NULL; }
        if (into->base) { int d; Py_ssize_t w[VA_ND], ws[VA_ND], wo; if (va_region(into, Py_Ellipsis, &d, w, ws, &wo) < 0 || !va_no_folds(d, w, ws)) return NULL; }
        if (y && into != y && va_shares(into, y)) {                        /* reads what it writes: fine element by element, else from a copy */
            if (!(into->buf && into->buf == y->buf && j == k && !memcmp(m, q, k * sizeof(Py_ssize_t)))) {
                if (!(res = va_cast(y, y->code))) return NULL;
                hx = va_binary_by(op, l, res, into, rules); Py_DECREF(res); return hx;
            }
        }
    }
    c = VA_CALC(t); total = va_count(nd, n); sz = vty_size(c); direct = into && into->buf && into->code == t;
    if (x) { if (!(pa = va_read(x, t, k, m, nd, n, sa, &hx))) return NULL; } else { pa = num; memset(sa, 0, sizeof sa); }
    if (y) { if (!(pb = va_read(y, t, x ? j : k, x ? q : m, nd, n, sb, &hy))) goto done; } else { pb = num; memset(sb, 0, sizeof sb); }
    if (!direct && !(buf = va_new(op >= VT_EQ ? '?' : c, total))) goto done;
    if (!y && op == VT_POW && c == 'd' && *(double*)num == 2) { if (!vty_binary(VT_MUL, c, pa, sa, pa, sa, direct ? VA_P(into->buf) : VA_P(buf), nd, n)) goto done; }
    else if (!y && op == VT_POW && c == 'f') {                                  /* the fast power; x * x for squares */
        const float e = *(float*)num; Py_ssize_t cs[VA_ND]; PyObject *g = NULL; va_steps_of(nd, n, cs);
        for (i = 0; i < nd && (n[i] == 1 || sa[i] == cs[i]); i++) ;
        if (i < nd) { if (!(g = va_new('f', total))) goto done; vpo_copy(pa, sa, VA_P(g), cs, nd, n, 4); pa = VA_P(g); }
        if (total) vty_apply(e == 2 ? VTYU_square : VTYU_pow, 'f', pa, NULL, direct ? VA_P(into->buf) : VA_P(buf), total, e, 0);
        if (g) va_drop(g, 4);
    } else if (!vty_binary(ko, c, pa, sa, pb, sb, direct ? VA_P(into->buf) : VA_P(buf), nd, n)) goto done;
    if (direct) { res = Py_NewRef(l); va_touch(into->buf); }
    else {
        if (op >= VT_EQ) t = '?';
        res = va_wrap(t, va_stored(t, buf, total), nd, n); buf = NULL;
        if (res && into) {
            Py_ssize_t st[VA_ND]; va *o = (va*)res; int good = into->buf ? (va_steps_of(k, m, st), 1) : va_ints(into->steps, st) >= 0;
            good = good && va_put(into, k, m, st, into->off, o); Py_DECREF(res); res = good ? Py_NewRef(l) : NULL;
        }
    }
done:
    va_unhold(hx, sz); va_unhold(hy, sz); if (buf) va_drop(buf, op >= VT_EQ ? 1 : sz);
    return res;
}
static PyObject *va_binary(int op, PyObject *l, PyObject *r, va *into) { return va_binary_by(op, l, r, into, 0); }
/* the elements of v, converted to the type of a and broadcast, go to the region (n, st, off) of the storage of a; 0 with an error */
static int va_put(va *a, int nd, const Py_ssize_t *n, const Py_ssize_t *st, Py_ssize_t off, va *v) {
    PyObject *store = a->buf ? a->buf : a->base, *hold = NULL, *copy = NULL; const int t = a->code, sz = va_ty[t].size; const char *p; Py_ssize_t m[VA_ND], s[VA_ND], *ms = m, *ss = s; int k, i;
    if (!store) { PyErr_SetString(PyExc_RuntimeError, "the array is in device memory or has no buffer"); return 0; }
    if (!va_no_folds(nd, n, st) || (k = va_ints(v->shape, m)) < 0) return 0;
    if (v->code == t) {
        if (va_shares(a, v)) { if (!(copy = va_cast(v, t))) return 0; v = (va*)copy; }
        if (!(p = va_geom(v, k, m, s))) { Py_XDECREF(copy); return 0; }
    } else {
        const Py_ssize_t total = va_count(k, m);
        if (!(hold = va_values(v, t, total)) || !(hold = va_stored(t, hold, total))) return 0;
        p = VA_P(hold); va_steps_of(k, m, s);
    }
    while (k > nd && ms[0] == 1) { ms++; ss++; k--; }
    for (i = 1; i <= k && k <= nd && (ms[k-i] == n[nd-i] || ms[k-i] == 1); i++) ;
    if (k > nd || i <= k) {
        PyObject *u = va_tuple(nd, n); if (u) PyErr_Format(PyExc_ValueError, "could not broadcast shape %R into %R", v->shape, u);
        Py_XDECREF(u); Py_XDECREF(copy); va_unhold(hold, sz); return 0;
    }
    { Py_ssize_t f[VA_ND]; memcpy(f, ss, k * sizeof(Py_ssize_t)); va_stretch(k, ms, f, nd, n); vpo_copy(p, f, VA_P(store) + off * sz, st, nd, n, sz); }
    va_touch(store); Py_XDECREF(copy); va_unhold(hold, sz); return 1;
}

/* ── functions of one variable ── */
static int va_keeps_int(int op) {                                          /* functions with integer results for integers */
    return op == VTYU_relu || op == VTYU_abs || op == VTYU_neg || op == VTYU_square || op == VTYU_sign || op == VTYU_floor || op == VTYU_ceil || op == VTYU_round
        || op == VTYU_trunc || op == VTYU_clamp || op == VTYU_hardtanh || op == VTYU_threshold;
}
/* f(a), or g * f'(a) */
static PyObject *va_unary(va *a, int op, double p, double q, va *g) {
    Py_ssize_t n[VA_ND], total; int nd = va_ints(a->shape, n), t = a->code, c; PyObject *x, *y = NULL, *o = NULL;
    if (nd < 0) return NULL;
    if (op < 0 || op >= VTYU_COUNT) { PyErr_SetString(PyExc_ValueError, "unknown function"); return NULL; }
    if (va_kind(t) < 2) {
        const int bounds = op == VTYU_clamp || op == VTYU_hardtanh || op == VTYU_threshold;
        if (t == '?' && op == VTYU_neg) { PyErr_SetString(PyExc_TypeError, "'-' is not defined for booleans (use ~)"); return NULL; }
        if (!va_keeps_int(op) || g || (bounds && ((p != floor(p)) || (q != floor(q))))) t = 'f';
        else if (t == '?') { if (!bounds && op != VTYU_square) return va_cast(a, t); t = 'q'; }
        p = p < -9.2e18 ? -9223372036854775808.0 : p > 9.2e18 ? 9223372036854774784.0 : p; q = q < -9.2e18 ? -9223372036854775808.0 : q > 9.2e18 ? 9223372036854774784.0 : q;
    }
    total = va_count(nd, n); c = VA_CALC(t);
    if (g) { Py_ssize_t m[VA_ND]; const int k = va_ints(g->shape, m); if (k < 0) return NULL; if (va_count(k, m) != total) { PyErr_SetString(PyExc_ValueError, "the gradient has another size than the input"); return NULL; } }
    if (!(x = va_values(a, t, total))) return NULL;
    if ((!g || (y = va_values(g, t, total)) != NULL) && (o = va_new(c, total)) != NULL && total) vty_apply(op, c, VA_P(x), y ? VA_P(y) : NULL, VA_P(o), total, p, q);
    va_drop(x, vty_size(c)); if (y) va_drop(y, vty_size(c));
    return va_wrap(t, va_stored(t, o, total), nd, n);
}

/* ── reductions ── */
enum { VA_MEAN = 16, VA_VAR, VA_STD };
static int va_axes(PyObject *axis, int nd, char *on) {                     /* None, an integer or several: on[i] is set for each */
    PyObject *s; Py_ssize_t i, k;
    memset(on, 0, VA_ND);
    if (!axis || axis == Py_None) { memset(on, 1, nd); return 1; }
    if (!(s = PyTuple_Check(axis) || PyList_Check(axis) ? PySequence_Tuple(axis) : PyTuple_Pack(1, axis))) return 0;
    for (i = 0; i < PyTuple_GET_SIZE(s); i++) {
        k = PyNumber_AsSsize_t(PyTuple_GET_ITEM(s, i), PyExc_IndexError);
        if (k == -1 && PyErr_Occurred()) break;
        if (nd == 0 && (k == 0 || k == -1)) continue;
        if (k < -nd || k >= nd) { PyErr_Format(PyExc_IndexError, "axis %zd is out of range for an array with %d axes", k, nd); break; }
        if (on[k < 0 ? k + nd : k]) { PyErr_Format(PyExc_ValueError, "axis %zd is given twice", k); break; }
        on[k < 0 ? k + nd : k] = 1;
    }
    Py_DECREF(s); return !PyErr_Occurred();
}
static PyObject *va_reduce(int op, va *a, PyObject *axis, int keep, double ddof) {
    char on[VA_ND]; Py_ssize_t n[VA_ND], m[VA_ND], count = 1, size = 1, pre, len, post, i; int nd = va_ints(a->shape, n), k = 0, first, last, c, t, acc, fl; PyObject *x, *o = NULL; double *mu = NULL;
    const int spread = op == VA_VAR || op == VA_STD, base = op == VA_MEAN || spread ? VR_SUM : op;
    if (nd < 0) return NULL;
    if (op < 0 || op > VA_STD || (op > VR_ALL && op < VA_MEAN)) { PyErr_SetString(PyExc_ValueError, "unknown reduction"); return NULL; }
    if (!va_axes(axis, nd, on)) return NULL;
    for (i = 0; i < nd; i++) if (on[i]) { count *= n[i]; if (keep) m[k++] = 1; } else { size *= n[i]; m[k++] = n[i]; }
    if (!count && size && base >= VR_MAX && base <= VR_ARGMIN) { PyErr_SetString(PyExc_ValueError, "the maximum or minimum of no elements"); return NULL; }
    c = VA_CALC(a->code); fl = c == 'f' || c == 'd';
    acc = base == VR_SUM || base == VR_PROD ? (fl ? 'd' : 'q') : base == VR_MAX || base == VR_MIN ? c : base == VR_ANY || base == VR_ALL ? '?' : 'q';
    t = op == VR_SUM || op == VR_PROD ? (fl ? a->code : 'q') : op >= VA_MEAN ? (fl ? a->code : 'f') : op == VR_MAX || op == VR_MIN ? a->code : acc;
    if (!(x = va_dense(a))) return NULL;
    if (spread) {                                                          /* neighbouring axes, else moved to the end */
        for (first = 0; first < nd && !(on[first] && n[first] != 1); first++) ;
        for (last = nd - 1; last > first && !(on[last] && n[last] != 1); last--) ;
        for (i = first; i <= last && i < nd && (on[i] || n[i] == 1); i++) ;
        if (i <= last && i < nd) {
            Py_ssize_t st[VA_ND], cs[VA_ND], d[VA_ND], s[VA_ND], tail = 1; int j = 0; PyObject *y; va_steps_of(nd, n, cs);
            for (i = 0; i < nd; i++) if (!on[i]) { d[j] = n[i]; s[j++] = cs[i]; }
            for (i = 0; i < nd; i++) if (on[i]) { d[j] = n[i]; s[j++] = cs[i]; }
            va_steps_of(nd, d, st);
            if (!(y = va_new(c, size * count))) { Py_DECREF(x); return NULL; }
            vpo_copy(VA_P(x), s, VA_P(y), st, nd, d, vty_size(c)); va_drop(x, vty_size(c)); x = y;
            for (i = 0, j = 0; i < nd; i++) if (!on[i]) { n[j] = n[i]; on[j++] = 0; }
            for (tail = count; j < nd; j++) { n[j] = tail; on[j] = 1; tail = 1; }
        }
    }
    for (;;) {                                                             /* the last run of reduced axes; most often there is only one */
        for (last = nd - 1; last >= 0 && !(on[last] && n[last] != 1); last--) ;
        for (first = last; first > 0 && (on[first-1] || n[first-1] == 1); first--) ;
        for (pre = 1, i = 0; i < first; i++) pre *= n[i];
        for (len = 1; i <= last; i++) len *= n[i];
        for (post = 1; i < nd; i++) post *= n[i];
        if (!(o = va_new(acc, pre * post))) { Py_DECREF(x); return NULL; }
        if (pre * post) vty_reduce(base, c, VA_P(x), VA_P(o), pre, len, post, NULL);
        for (i = first < 0 ? 0 : first; i <= last; i++) n[i] = 1;
        for (i = 0; i < nd && !(on[i] && n[i] != 1); i++) ;
        if (i == nd) break;
        if (base == VR_ARGMAX || base == VR_ARGMIN) { PyErr_SetString(PyExc_ValueError, "a position needs one axis, or all of them"); goto fail; }
        va_drop(x, vty_size(c)); x = o; c = acc;
    }
    if (op >= VA_MEAN) {                                                   /* sums become means, then squared distances from them */
        PyObject *d = o;
        if (!fl && size) { if (!(d = va_new('d', size))) goto fail; vty_convert(VA_P(o), 'q', VA_P(d), 'd', size); va_drop(o, 8); o = d; }
        mu = (double*)VA_P(o); for (i = 0; i < size; i++) mu[i] /= (double)count;
        if (spread) {
            const double w = (double)count - ddof;
            if (!(d = va_new('d', size))) goto fail;
            if (size) vty_reduce(VR_SQDEV, c, VA_P(x), VA_P(d), pre, len, post, mu);
            va_drop(o, 8); o = d; mu = (double*)VA_P(o); for (i = 0; i < size; i++) { mu[i] = mu[i] / (w > 0 ? w : 0.0); if (op == VA_STD) mu[i] = sqrt(mu[i]); }
        }
        acc = 'd';
    }
    va_drop(x, vty_size(c));
    if (acc != VA_CALC(t)) { PyObject *d = va_new(VA_CALC(t), size); if (d && size) vty_convert(VA_P(o), acc, VA_P(d), VA_CALC(t), size); va_drop(o, vty_size(acc)); o = d; }
    return va_wrap(t, va_stored(t, o, size), k, m);
fail:
    Py_DECREF(x); Py_DECREF(o); return NULL;
}

/* ── selection ── */
/* the elements of a (or the number a) in stored form of type t: spread over n[nd], or a single one (*one) */
static const char *va_spread(PyObject *v, int t, int nd, const Py_ssize_t *n, int *one, char *num, PyObject **hold) {
    Py_ssize_t m[VA_ND], st[VA_ND], cs[VA_ND], total; va *a = (va*)v; const char *p; int k, i; PyObject *h = NULL; const int sz = va_ty[t].size;
    if (!VA_IS(v)) { *one = 1; return va_element(v, t, num) ? num : NULL; }
    if ((k = va_ints(a->shape, m)) < 0) return NULL;
    total = va_count(k, m); *one = total == 1;
    if (a->code == t) { if (!(p = va_geom(a, k, m, st))) return NULL; }
    else { if (!(h = va_values(a, t, total)) || !(h = va_stored(t, h, total))) return NULL; p = VA_P(h); va_steps_of(k, m, st); }
    va_steps_of(nd, n, cs); va_stretch(k, m, st, nd, n);
    for (i = 0; i < nd && (n[i] == 1 || st[i] == cs[i]); i++) ;
    if (*one || i == nd) { *hold = h; return p; }
    if (!(*hold = va_new(t, va_count(nd, n)))) { va_unhold(h, sz); return NULL; }
    vpo_copy(p, st, VA_P(*hold), cs, nd, n, sz); va_unhold(h, sz); return VA_P(*hold);
}
static PyObject *va_where(va *m, PyObject *a, PyObject *b) {
    const int x = VA_IS(a), y = VA_IS(b), ka = x ? 0 : va_num_kind(a), kb = y ? 0 : va_num_kind(b); int t, nd, k, one[3], sz; char num[2][8]; const char *p[3]; PyObject *h[3] = {NULL, NULL, NULL}, *o = NULL;
    Py_ssize_t n[VA_ND], q[VA_ND], u[VA_ND], total;
    if (ka < 0 || kb < 0) { PyErr_SetString(PyExc_TypeError, "where: arrays or numbers are needed"); return NULL; }
    if (x && y) t = va_common((va*)a, (va*)b);
    else if (x || y) { const int c = ((va*)(x ? a : b))->code, v = x ? kb : ka; t = v <= va_kind(c) ? c : v == 2 ? 'f' : 'q'; }
    else t = ka == 2 || kb == 2 ? 'f' : ka == 1 || kb == 1 ? 'q' : '?';
    if ((nd = va_ints(m->shape, n)) < 0) return NULL;
    for (k = 0; k < 2; k++) if (k ? y : x) { int j = va_ints(((va*)(k ? b : a))->shape, q); if (j < 0 || (nd = va_broadcast(nd, n, j, q, u)) < 0) return NULL; memcpy(n, u, nd * sizeof(Py_ssize_t)); }
    total = va_count(nd, n); sz = va_ty[t].size;
    if ((p[0] = va_spread((PyObject*)m, '?', nd, n, &one[0], NULL, &h[0])) && (p[1] = va_spread(a, t, nd, n, &one[1], num[0], &h[1])) && (p[2] = va_spread(b, t, nd, n, &one[2], num[1], &h[2])) && (o = va_new(t, total)) && total) {
        if (one[0] && total > 1) {                                         /* one mask element for all */
            const int s = *p[0] ? 1 : 2; Py_ssize_t st[VA_ND], cs[VA_ND]; va_steps_of(nd, n, cs); if (one[s]) memset(st, 0, sizeof st); else memcpy(st, cs, sizeof st);
            vpo_copy(p[s], st, VA_P(o), cs, nd, n, sz);
        } else vty_select((const uint8_t*)p[0], p[1], !one[1] || total == 1, p[2], !one[2] || total == 1, VA_P(o), total, sz);
    }
    va_unhold(h[0], 1); va_unhold(h[1], sz); va_unhold(h[2], sz);
    return va_wrap(t, o, nd, n);
}

/* ── matrix products ── */
static PyObject *va_matmul(va *x, va *y) {
    Py_ssize_t m[VA_ND], q[VA_ND], n[VA_ND], sa[VA_ND], sb[VA_ND], M, K, N, ra, ca, rb, cb; int j, k, nd, t = va_promote(x->code, y->code), c = t == '?' ? 'i' : VA_CALC(t), one, two; const char *a, *b; PyObject *ha = NULL, *hb = NULL, *o = NULL;
    if ((j = va_ints(x->shape, m)) < 0 || (k = va_ints(y->shape, q)) < 0) return NULL;
    one = j == 1; two = k == 1;
    if (!j || !k || m[j-1] != q[two ? 0 : k-2]) { PyErr_Format(PyExc_ValueError, "matmul: shapes %R and %R do not fit", x->shape, y->shape); return NULL; }
    if (x->code == c) { if (!(a = va_geom(x, j, m, sa))) return NULL; } else { if (!(ha = va_values(x, c, va_count(j, m)))) return NULL; a = VA_P(ha); va_steps_of(j, m, sa); }
    if (y->code == c) { if (!(b = va_geom(y, k, q, sb))) goto done; } else { if (!(hb = va_values(y, c, va_count(k, q)))) goto done; b = VA_P(hb); va_steps_of(k, q, sb); }
    K = m[j-1]; ca = sa[j-1]; M = one ? 1 : m[j-2]; ra = one ? K * ca : sa[j-2]; N = two ? 1 : q[k-1]; cb = two ? 1 : sb[k-1]; rb = two ? sb[0] : sb[k-2];
    if (two) cb = K * rb;
    j = one ? 0 : j - 2; k = two ? 0 : k - 2;
    if ((nd = va_broadcast(j, m, k, q, n)) < 0) goto done;
    va_stretch(j, m, sa, nd, n); va_stretch(k, q, sb, nd, n);
    if (!(o = va_new(c, va_count(nd, n) * M * N))) goto done;
    vpg_product(c, a, sa, ra, ca, b, sb, rb, cb, VA_P(o), nd, n, M, K, N);
    if (!one) n[nd++] = M;
    if (!two) n[nd++] = N;
    if (t == '?') { PyObject *z = va_new('?', VA_N(o)); if (z && VA_N(o)) vty_convert(VA_P(o), c, VA_P(z), '?', VA_N(o)); Py_DECREF(o); o = z; }
    o = va_wrap(t, va_stored(t, o, o ? VA_N(o) : 0), nd, n);
done:
    va_unhold(ha, vty_size(c)); va_unhold(hb, vty_size(c)); return o;
}

/* ── subscripts, shapes ── */
/* the region a[key] for a key of integers, slices, None and Ellipsis: 1; 0 for any other key; -1 with an error */
static int va_region(va *a, PyObject *key, int *nd, Py_ssize_t *n, Py_ssize_t *st, Py_ssize_t *off) {
    PyObject *const *ks = &key; Py_ssize_t cnt = 1, i, m[VA_ND], s[VA_ND]; int used = 0, fresh = 0, an, ax = 0, o = 0, seen = 0;
    if (PyTuple_Check(key)) { cnt = PyTuple_GET_SIZE(key); ks = cnt ? &PyTuple_GET_ITEM(key, 0) : NULL; }
    for (i = 0; i < cnt; i++) {
        PyObject *k = ks[i];
        if (k == Py_None) fresh++; else if (PySlice_Check(k) || (PyLong_Check(k) && !PyBool_Check(k))) used++;
        else if (k != Py_Ellipsis) return 0;
    }
    if ((an = va_ints(a->shape, m)) < 0 || !va_geom(a, an, m, s)) return -1;
    if (used > an) { PyErr_Format(PyExc_IndexError, "too many indices: the array has %d axes, %d were indexed", an, used); return -1; }
    if (an + fresh > VA_ND) { PyErr_SetString(PyExc_IndexError, "an array has at most 32 axes"); return -1; }
    *off = a->buf ? 0 : a->off;
    for (i = 0; i < cnt; i++) {
        PyObject *k = ks[i];
        if (k == Py_None) { n[o] = 1; st[o++] = 0; }
        else if (k == Py_Ellipsis) {
            int j; if (seen++) { PyErr_SetString(PyExc_IndexError, "an index can only have a single ellipsis"); return -1; }
            for (j = an - used; j > 0; j--) { n[o] = m[ax]; st[o++] = s[ax++]; }
        } else if (PySlice_Check(k)) {
            Py_ssize_t b, e, w, len; if (PySlice_Unpack(k, &b, &e, &w) < 0) return -1;
            len = PySlice_AdjustIndices(m[ax], &b, &e, w); if (len) *off += b * s[ax];
            n[o] = len; st[o++] = s[ax++] * w;
        } else {
            Py_ssize_t v = PyLong_AsSsize_t(k); if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); v = PY_SSIZE_T_MAX; }
            if (v < -m[ax] || v >= m[ax]) { PyErr_Format(PyExc_IndexError, "index %R is out of bounds for axis %d with size %zd", k, ax, m[ax]); return -1; }
            *off += (v < 0 ? v + m[ax] : v) * s[ax]; ax++;
        }
    }
    while (ax < an) { n[o] = m[ax]; st[o++] = s[ax++]; }
    *nd = o; return 1;
}
static PyObject *va_subscript(PyObject *self, PyObject *key) {
    va *a = (va*)self; int nd, r; Py_ssize_t n[VA_ND], st[VA_ND], off; PyObject *store = a->buf ? a->buf : a->base;
    if ((r = va_region(a, key, &nd, n, st, &off)) < 0) return NULL;
    if (!r) { if (va_py.getitem) return PyObject_CallFunctionObjArgs(va_py.getitem, self, key, NULL); PyErr_SetString(PyExc_IndexError, "unsupported index"); return NULL; }
    if (!nd) return va_item(a->code, VA_P(store) + off * va_ty[(int)a->code].size);
    return va_view(a, nd, n, st, off);
}
static int va_ass_subscript(PyObject *self, PyObject *key, PyObject *v) {
    va *a = (va*)self; int nd, r; Py_ssize_t n[VA_ND], st[VA_ND], off, z[VA_ND]; PyObject *store = a->buf ? a->buf : a->base, *o; char num[8];
    if (!v) { PyErr_SetString(PyExc_TypeError, "elements of an array cannot be deleted"); return -1; }
    if ((r = va_region(a, key, &nd, n, st, &off)) < 0) return -1;
    if (!r) {
        if (!va_py.setitem) { PyErr_SetString(PyExc_IndexError, "unsupported index"); return -1; }
        if (!(o = PyObject_CallFunctionObjArgs(va_py.setitem, self, key, v, NULL))) return -1;
        Py_DECREF(o); return 0;
    }
    if (va_num_kind(v) >= 0) {
        const int sz = va_ty[(int)a->code].size;
        if (!va_element(v, a->code, num)) return -1;
        memset(z, 0, sizeof z); vpo_copy(num, z, VA_P(store) + off * sz, st, nd, n, sz); va_touch(store); return 0;
    }
    if (VA_IS(v)) return va_put(a, nd, n, st, off, (va*)v) ? 0 : -1;
    if (!(o = va_py.operand ? PyObject_CallOneArg(va_py.operand, v) : Py_NewRef(Py_None))) return -1;
    if (o == Py_None || (!VA_IS(o) && va_num_kind(o) < 0)) { PyErr_Format(PyExc_TypeError, "cannot store an object of type %s in an array", Py_TYPE(v)->tp_name); r = -1; }
    else r = va_ass_subscript(self, key, o);
    Py_DECREF(o); return r;
}
/* strides of the same elements in another shape, when they can be had without a copy */
static int va_refit(int on, const Py_ssize_t *oldn, const Py_ssize_t *olds, int nd, const Py_ssize_t *n, Py_ssize_t *st) {
    Py_ssize_t m[VA_ND], s[VA_ND]; int k = 0, i, oi = 0, oj = 1, ni = 0, nj = 1;
    for (i = 0; i < on; i++) if (oldn[i] != 1) { m[k] = oldn[i]; s[k++] = olds[i]; }
    while (ni < nd && oi < k) {
        Py_ssize_t a = n[ni], b = m[oi];
        while (a != b) if (a < b) a *= n[nj++]; else b *= m[oj++];
        for (i = oi; i < oj - 1; i++) if (s[i] != m[i+1] * s[i+1]) return 0;
        st[nj-1] = s[oj-1]; for (i = nj - 1; i > ni; i--) st[i-1] = st[i] * n[i];
        ni = nj++; oi = oj++;
    }
    for (i = ni; i < nd; i++) st[i] = 1;
    return 1;
}
static PyObject *va_reshaped(va *a, int nd, const Py_ssize_t *n) {         /* a view where possible, else a copy */
    Py_ssize_t m[VA_ND], s[VA_ND], st[VA_ND]; int k = va_ints(a->shape, m); va *r;
    if (k < 0) return NULL;
    if (va_count(k, m) != va_count(nd, n)) { PyObject *t = va_tuple(nd, n); if (t) PyErr_Format(PyExc_ValueError, "cannot reshape an array of shape %R into %R", a->shape, t); Py_XDECREF(t); return NULL; }
    if (a->cuda) {
        PyObject *sh, *cs; if (!va_tuples(nd, n, &sh, &cs)) return NULL;
        if (!(r = (va*)va_t->tp_alloc(va_t, 0))) { Py_DECREF(sh); Py_DECREF(cs); return NULL; }
        r->shape = sh; r->strides = cs; r->dtype = Py_XNewRef(a->dtype); r->code = a->code; r->cuda = Py_NewRef(a->cuda); return (PyObject*)r;
    }
    if (a->buf) { va_steps_of(nd, n, st); return va_view(a, nd, n, st, 0); }
    if (!va_geom(a, k, m, s)) return NULL;
    if (!va_count(k, m)) return va_wrap(a->code, va_new(a->code, 0), nd, n);
    if (va_refit(k, m, s, nd, n, st)) return va_view(a, nd, n, st, a->off);
    if ((r = (va*)va_cast(a, a->code)) != NULL) {
        PyObject *sh, *cs; if (!va_tuples(nd, n, &sh, &cs)) { Py_DECREF(r); return NULL; }
        Py_XSETREF(r->shape, sh); Py_XSETREF(r->strides, cs); if (r->steps) Py_XSETREF(r->steps, Py_NewRef(cs));
    }
    return (PyObject*)r;
}
/* integers given one by one or as one sequence; -1 with an error */
static int va_sizes(PyObject *const *args, Py_ssize_t cnt, Py_ssize_t *n) {
    PyObject *s = NULL; Py_ssize_t i;
    if (cnt == 1 && !PyLong_Check(args[0]) && PySequence_Check(args[0])) { if (!(s = PySequence_Tuple(args[0]))) return -1; cnt = PyTuple_GET_SIZE(s); args = cnt ? &PyTuple_GET_ITEM(s, 0) : NULL; }
    if (cnt > VA_ND) { PyErr_SetString(PyExc_ValueError, "an array has at most 32 axes"); cnt = -1; }
    for (i = 0; i < cnt; i++) if ((n[i] = PyNumber_AsSsize_t(args[i], PyExc_OverflowError)) == -1 && PyErr_Occurred()) { cnt = -1; break; }
    Py_XDECREF(s); return (int)cnt;
}
static PyObject *va_m_reshape(va *a, PyObject *const *args, Py_ssize_t cnt) {
    Py_ssize_t n[VA_ND], m[VA_ND], total, known = 1; int i, hole = -1, k, nd = va_sizes(args, cnt, n);
    if (nd < 0 || (k = va_ints(a->shape, m)) < 0) return NULL;
    total = va_count(k, m);
    for (i = 0; i < nd; i++) if (n[i] == -1 && hole < 0) hole = i; else if (n[i] < 0) { PyErr_SetString(PyExc_ValueError, "reshape: sizes cannot be negative (-1 once stands for what is left)"); return NULL; } else known *= n[i];
    if (hole >= 0) { if (!known || total % known) { PyErr_Format(PyExc_ValueError, "cannot reshape an array of shape %R: %zd elements are no multiple of %zd", a->shape, total, known); return NULL; } n[hole] = total / known; }
    return va_reshaped(a, nd, n);
}
static PyObject *va_m_transpose(va *a, PyObject *const *args, Py_ssize_t cnt) {
    Py_ssize_t p[VA_ND], m[VA_ND], s[VA_ND], n[VA_ND], st[VA_ND]; int i, nd = va_ints(a->shape, m), k; unsigned long long seen = 0; va *r;
    if (nd < 0) return NULL;
    if (cnt == 1 && args[0] == Py_None) cnt = 0;
    if (!cnt) for (k = nd, i = 0; i < nd; i++) p[i] = nd - 1 - i; else if ((k = va_sizes(args, cnt, p)) < 0) return NULL;
    for (i = 0; i < k && k == nd; i++) { if (p[i] < 0) p[i] += nd; if (p[i] < 0 || p[i] >= nd || (seen >> p[i] & 1)) break; seen |= 1ull << p[i]; }
    if (k != nd || i < k) { PyErr_Format(PyExc_ValueError, "transpose: every axis of an array of shape %R is needed once", a->shape); return NULL; }
    if (a->cuda) { if (va_ints(a->strides, s) < 0) return NULL; } else if (!va_geom(a, nd, m, s)) return NULL;
    for (i = 0; i < nd; i++) { n[i] = m[p[i]]; st[i] = s[p[i]]; }
    if (!a->cuda) return va_view(a, nd, n, st, a->buf ? 0 : a->off);
    if (!(r = (va*)va_t->tp_alloc(va_t, 0))) return NULL;                  /* device memory: only the description changes */
    r->dtype = Py_XNewRef(a->dtype); r->code = a->code; r->cuda = Py_NewRef(a->cuda);
    if (!(r->shape = va_tuple(nd, n)) || !(r->strides = va_tuple(nd, st))) Py_CLEAR(r);
    return (PyObject*)r;
}
static PyObject *va_nested(int c, const char *p, int nd, const Py_ssize_t *n, const Py_ssize_t *st, int sz) {
    PyObject *l, *v; Py_ssize_t i;
    if (!nd) return va_item(c, p);
    if (!(l = PyList_New(*n))) return NULL;
    for (i = 0; i < *n; i++) { if (!(v = va_nested(c, p + i * *st * sz, nd - 1, n + 1, st + 1, sz))) { Py_DECREF(l); return NULL; } PyList_SET_ITEM(l, i, v); }
    return l;
}

/* ── what Python sees of the type ── */
static int va_init(va *a, PyObject *args, PyObject *kw) {                  /* (buf, shape, strides=None, dtype='float32', offset=0, owns_buf=True) */
    static char *names[] = {"buf", "shape", "strides", "dtype", "offset", "owns_buf", NULL};
    PyObject *buf, *shape, *strides = Py_None, *dtype = Py_None, *sh, *cs, *data = NULL; Py_ssize_t off = 0, n[VA_ND], st[VA_ND], cst[VA_ND], total, lo, hi; int owns = 1, nd, i, code, same = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|OOnp", names, &buf, &shape, &strides, &dtype, &off, &owns)) return -1;
    if ((nd = va_sizes(&shape, 1, n)) < 0 || (code = dtype == Py_None ? 'f' : va_code(dtype)) < 0) return -1;
    if (!code) { PyErr_Format(PyExc_TypeError, "an array cannot hold elements of type %S", dtype); return -1; }
    if (!va_tuples(nd, n, &sh, &cs)) return -1;
    Py_XSETREF(a->shape, sh); Py_XSETREF(a->strides, cs); Py_XSETREF(a->dtype, Py_NewRef(va_ty[code].dtype)); a->code = (char)code; a->owns = (char)owns;
    Py_CLEAR(a->buf); Py_CLEAR(a->base); Py_CLEAR(a->steps); Py_CLEAR(a->dense); a->off = 0;
    if (buf == Py_None) return 0;
    va_steps_of(nd, n, cst); total = va_count(nd, n);
    if (strides == Py_None) memcpy(st, cst, sizeof st);
    else if ((i = va_sizes(&strides, 1, st)) != nd) { if (i >= 0) PyErr_SetString(PyExc_ValueError, "one stride per axis is needed"); return -1; }
    if (Py_TYPE(buf) == va_buf_t) {
        const int k = va_code_of(buf);
        if (((va_buf*)buf)->kind == va_ty[code].kind) data = Py_NewRef(buf);
        else {                                                             /* another type: converted */
            const int item = k ? k : 'l'; const Py_ssize_t len = VA_N(buf);
            if (!k && ((va_buf*)buf)->kind != va_ty['l'].kind && ((va_buf*)buf)->kind != va_ty['L'].kind) { PyErr_SetString(PyExc_TypeError, "a buffer of numbers is needed"); return -1; }
            if (!(data = va_new(VA_CALC(code), len))) return -1;
            if (len) vty_convert(VA_P(buf), k ? item : vty_code(((va_buf*)buf)->kind == va_ty['l'].kind ? 'l' : 'L'), VA_P(data), VA_CALC(code), len);
            if (!(data = va_stored(code, data, len))) return -1;
        }
    } else {                                                               /* raw memory: copied */
        Py_buffer b; const int sz = va_ty[code].size;
        if (PyObject_GetBuffer(buf, &b, PyBUF_SIMPLE) < 0) return -1;
        if (b.len % sz) PyErr_Format(PyExc_ValueError, "%zd bytes are no whole number of elements", b.len);
        else if ((data = va_new(code, b.len / sz)) != NULL && b.len) memcpy(VA_P(data), b.buf, b.len);
        PyBuffer_Release(&b); if (!data) return -1;
    }
    for (lo = hi = off, i = 0; i < nd; i++) { if (n[i] != 1 && st[i] != cst[i]) same = 0; if (st[i] < 0) lo += (n[i]-1) * st[i]; else hi += (n[i]-1) * st[i]; }
    if (total && (lo < 0 || hi >= VA_N(data))) { PyErr_Format(PyExc_ValueError, "an array of shape %R does not fit its buffer of %zd elements", a->shape, VA_N(data)); Py_DECREF(data); return -1; }
    if (!VA_HALF(code) && off == 0 && same && VA_N(data) == total) { a->buf = data; return 0; }
    if (!total) { Py_DECREF(data); if (!(data = va_new(code, 0))) return -1; if (!VA_HALF(code)) { a->buf = data; return 0; } off = 0; }
    a->base = data; a->off = off; a->owns = 0;
    return (a->steps = va_tuple(nd, st)) ? 0 : -1;
}
static void va_dealloc(va *a) {
    const int c = a->code, sz = c ? va_ty[c].size : 0; PyTypeObject *t = Py_TYPE(a);
    if (a->weak) PyObject_ClearWeakRefs((PyObject*)a);
    if (a->buf) { if (sz) va_drop(a->buf, sz); else Py_DECREF(a->buf); }
    if (a->base) { if (sz) va_drop(a->base, sz); else Py_DECREF(a->base); }
    if (a->dense) { if (sz) va_drop(a->dense, vty_size(VA_CALC(c))); else Py_DECREF(a->dense); }
    Py_XDECREF(a->shape); Py_XDECREF(a->strides); Py_XDECREF(a->dtype); Py_XDECREF(a->steps); Py_XDECREF(a->cuda);
    t->tp_free((PyObject*)a);
    if (va_t != &va_base_t && (t == va_t || PyType_IsSubtype(t, va_t))) Py_DECREF(t);     /* see va_f_setup */
}
enum { VG_BUF, VG_SHAPE, VG_STRIDES, VG_DTYPE, VG_OFFSET, VG_OWNS, VG_NP, VG_CUDA, VG_VIEW, VG_NDIM, VG_SIZE, VG_NBYTES, VG_ITEMSIZE, VG_T };
static PyObject *va_get(va *a, void *what) {
    Py_ssize_t n[VA_ND]; int nd; PyObject *o = NULL;
    switch ((int)(intptr_t)what) {
    case VG_BUF: if (a->buf) return Py_NewRef(a->buf); if (a->base) return va_dense(a); Py_RETURN_NONE;
    case VG_SHAPE: o = a->shape; break;
    case VG_STRIDES: o = a->strides; break;
    case VG_DTYPE: o = a->dtype; break;
    case VG_OFFSET: return PyLong_FromLong(0);
    case VG_OWNS: return PyBool_FromLong(a->owns);
    case VG_NP: Py_RETURN_NONE;
    case VG_CUDA: return Py_NewRef(a->cuda ? a->cuda : Py_None);
    case VG_VIEW: if (!a->base) Py_RETURN_NONE; return Py_BuildValue("(OOnO)", a->base, a->steps, a->off, a->dense ? a->dense : Py_None);
    case VG_ITEMSIZE: return PyLong_FromLong(a->code ? va_ty[(int)a->code].size : 8);
    case VG_T: return va_m_transpose(a, NULL, 0);
    default:
        if ((nd = va_ints(a->shape, n)) < 0) return NULL;
        return (int)(intptr_t)what == VG_NDIM ? PyLong_FromLong(nd) : PyLong_FromSsize_t(va_count(nd, n) * ((int)(intptr_t)what == VG_NBYTES ? (a->code ? va_ty[(int)a->code].size : 8) : 1));
    }
    if (o) return Py_NewRef(o);
    PyErr_SetString(PyExc_AttributeError, "the array has not been given a shape or type yet"); return NULL;
}
/* Arrays may also be put together attribute by attribute after NDArray.__new__ */
static int va_set(va *a, PyObject *v, void *what) {
    Py_ssize_t n[VA_ND]; int nd, c; PyObject *sh, *cs;
    if (!v) { PyErr_SetString(PyExc_AttributeError, "attributes of an array cannot be deleted"); return -1; }
    switch ((int)(intptr_t)what) {
    case VG_BUF:
        if (v != Py_None && Py_TYPE(v) != va_buf_t) { PyErr_Format(PyExc_TypeError, "the buffer of an array is an array.array, not %s", Py_TYPE(v)->tp_name); return -1; }
        Py_CLEAR(a->base); Py_CLEAR(a->steps); Py_CLEAR(a->dense); a->off = 0;
        Py_XSETREF(a->buf, v == Py_None ? NULL : Py_NewRef(v)); break;
    case VG_SHAPE:
        if ((nd = va_sizes(&v, 1, n)) < 0 || !va_tuples(nd, n, &sh, &cs)) return -1;
        Py_XSETREF(a->shape, sh); Py_XSETREF(a->strides, cs); if (a->steps) Py_XSETREF(a->steps, Py_NewRef(cs)); return 0;
    case VG_STRIDES: if (a->cuda) { if (!PyTuple_Check(v)) { PyErr_SetString(PyExc_TypeError, "strides are a tuple"); return -1; } Py_XSETREF(a->strides, Py_NewRef(v)); } return 0;
    case VG_DTYPE: if ((c = va_code(v)) < 0) return -1; a->code = (char)c; Py_XSETREF(a->dtype, Py_NewRef(c ? va_ty[c].dtype : v)); break;
    case VG_OWNS: a->owns = (char)(PyObject_IsTrue(v) == 1); return 0;
    case VG_CUDA: Py_XSETREF(a->cuda, v == Py_None ? NULL : Py_NewRef(v)); return 0;
    case VG_VIEW:                                                          /* from pickles of older versions: [base, strides, offset, ...] */
        if (v == Py_None) { Py_CLEAR(a->base); Py_CLEAR(a->steps); Py_CLEAR(a->dense); return 0; }
        { PyObject *t = PySequence_Tuple(v); int ok = t && PyTuple_GET_SIZE(t) >= 3 && Py_TYPE(PyTuple_GET_ITEM(t, 0)) == va_buf_t && PyTuple_Check(PyTuple_GET_ITEM(t, 1));
          if (ok) { Py_CLEAR(a->buf); Py_XSETREF(a->base, Py_NewRef(PyTuple_GET_ITEM(t, 0))); Py_XSETREF(a->steps, Py_NewRef(PyTuple_GET_ITEM(t, 1))); a->off = PyLong_AsSsize_t(PyTuple_GET_ITEM(t, 2)); }
          Py_XDECREF(t); if (!ok && !PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "not a view"); return ok ? 0 : -1; }
    default: return 0;                                                     /* offset and _np_buf: always 0 and None */
    }
    if (a->buf && VA_HALF(a->code) && a->strides) { a->base = a->buf; a->buf = NULL; Py_XSETREF(a->steps, Py_NewRef(a->strides)); a->off = 0; }
    return 0;
}
static PyGetSetDef va_getset[] = {
#define G(N, W, D) {N, (getter)va_get, (setter)va_set, D, (void*)(intptr_t)W}
#define R(N, W, D) {N, (getter)va_get, NULL, D, (void*)(intptr_t)W}
    G("shape", VG_SHAPE, "sizes of the axes"), G("dtype", VG_DTYPE, "type of the elements"), G("strides", VG_STRIDES, "strides of a dense array of this shape, in elements"),
    G("_buf", VG_BUF, "array.array with the elements in C order; for a view a dense copy, made at every read"), G("_view", VG_VIEW, "None, or (base, strides, offset, last dense copy)"),
    G("_cuda_buf", VG_CUDA, "device memory"), G("_np_buf", VG_NP, "always None"), G("offset", VG_OFFSET, "always 0"), G("_owns_buf", VG_OWNS, "made for this array"),
    R("ndim", VG_NDIM, "number of axes"), R("size", VG_SIZE, "number of elements"), R("nbytes", VG_NBYTES, "bytes of all elements"), R("itemsize", VG_ITEMSIZE, "bytes of one element"),
    R("T", VG_T, "view with the axes in reverse order"), {NULL}
#undef G
#undef R
};
static PyObject *va_m_geom(va *a, PyObject *no) {
    PyObject *s = a->buf ? a->buf : a->base; (void)no;
    if (!s) { PyErr_SetString(PyExc_ValueError, "the array is in device memory or has no buffer"); return NULL; }
    return Py_BuildValue("(OOn)", s, a->buf ? a->strides : a->steps, a->buf ? 0 : a->off);
}
static PyObject *va_m_codes(va *a, PyObject *no) {                         /* the stored elements in C order: 16-bit codes for the half types */
    Py_ssize_t n[VA_ND], st[VA_ND], cs[VA_ND]; int nd = va_ints(a->shape, n), i; const char *p; PyObject *o; (void)no;
    if (nd < 0) return NULL;
    if (a->buf) return Py_NewRef(a->buf);
    if (!(p = va_geom(a, nd, n, st))) return NULL;
    va_steps_of(nd, n, cs); for (i = 0; i < nd && (n[i] == 1 || st[i] == cs[i]); i++) ;
    if (i == nd && a->off == 0 && VA_N(a->base) == va_count(nd, n)) return Py_NewRef(a->base);
    if ((o = va_new(a->code, va_count(nd, n))) != NULL) vpo_copy(p, st, VA_P(o), cs, nd, n, va_ty[(int)a->code].size);
    return o;
}
static PyObject *va_m_getbuf(va *a, PyObject *no) { (void)no; if (a->buf || a->base) return va_dense(a); PyErr_SetString(PyExc_ValueError, "the array is in device memory or has no buffer"); return NULL; }
static PyObject *va_m_copy(va *a, PyObject *no) { (void)no; return va_cast(a, a->code); }
static PyObject *va_m_contiguous(va *a, PyObject *no) { (void)no; if (a->buf || a->cuda) return Py_NewRef((PyObject*)a); return va_cast(a, a->code); }
static PyObject *va_m_tolist(va *a, PyObject *no) {
    Py_ssize_t n[VA_ND], st[VA_ND]; int nd = va_ints(a->shape, n); const char *p; (void)no;
    if (nd < 0 || !(p = va_geom(a, nd, n, st))) return NULL;
    return va_nested(a->code, p, nd, n, st, va_ty[(int)a->code].size);
}
static PyObject *va_only(va *a) {                                          /* the element of an array that has one */
    Py_ssize_t n[VA_ND], st[VA_ND]; int nd = va_ints(a->shape, n); const char *p;
    if (nd < 0) return NULL;
    if (va_count(nd, n) != 1) { PyErr_Format(PyExc_ValueError, "an array with %zd elements is not a single number", va_count(nd, n)); return NULL; }
    return (p = va_geom(a, nd, n, st)) ? va_item(a->code, p) : NULL;
}
static PyObject *va_m_item(va *a, PyObject *const *args, Py_ssize_t cnt) {
    PyObject *k, *r; if (!cnt) return va_only(a);
    if (cnt == 1) { va *f = NULL; Py_ssize_t n = 1, m[VA_ND]; int nd = va_ints(a->shape, m); if (nd < 0) return NULL; if (PyTuple_Check(args[0])) return va_subscript((PyObject*)a, args[0]);
        n = va_count(nd, m); if (!(f = (va*)va_reshaped(a, 1, &n))) return NULL; r = va_subscript((PyObject*)f, args[0]); Py_DECREF(f); return r; }
    if (!(k = PyTuple_New(cnt))) return NULL;
    while (cnt-- > 0) PyTuple_SET_ITEM(k, cnt, Py_NewRef(args[cnt]));
    r = va_subscript((PyObject*)a, k); Py_DECREF(k); return r;
}
static PyObject *va_m_fill(va *a, PyObject *v) {
    PyObject *k = Py_Ellipsis; if (va_ass_subscript((PyObject*)a, k, v) < 0) return NULL; Py_RETURN_NONE;
}
static PyMethodDef va_methods[] = {
    {"reshape", (PyCFunction)(void*)va_m_reshape, METH_FASTCALL, "reshape(*shape): the same elements in another shape, as a view where possible"},
    {"transpose", (PyCFunction)(void*)va_m_transpose, METH_FASTCALL, "transpose(*axes): a view with the axes in another order, reversed by default"},
    {"copy", (PyCFunction)va_m_copy, METH_NOARGS, "a dense copy"}, {"contiguous", (PyCFunction)va_m_contiguous, METH_NOARGS, "the array itself when it is dense, else a copy"},
    {"tolist", (PyCFunction)va_m_tolist, METH_NOARGS, "nested lists of Python numbers"}, {"item", (PyCFunction)(void*)va_m_item, METH_FASTCALL, "one element as a Python number"},
    {"fill", (PyCFunction)va_m_fill, METH_O, "set every element"},
    {"_geom", (PyCFunction)va_m_geom, METH_NOARGS, "(buffer, strides, offset) of the storage"}, {"_codes", (PyCFunction)va_m_codes, METH_NOARGS, "stored elements in C order"},
    {"_get_buf", (PyCFunction)va_m_getbuf, METH_NOARGS, "_buf, or ValueError"}, {NULL}
};

/* ── operators ── */
/* the operators of arrays follow NumPy; a Python complex number makes a complex array */
static PyObject *va_np(int op, PyObject *l, PyObject *r, va *into) {
    if (PyComplex_Check(l) || PyComplex_Check(r)) {
        PyObject *m = PyImport_ImportModule("vectorphile._core.complex"), *o;
        if (!m) return NULL;
        o = PyObject_CallMethod(m, "_with_number", "iOO", op, l, r); Py_DECREF(m); return o;
    }
    return va_binary_by(op, l, r, into, 1);
}
#define VA_OP(NAME, OP) static PyObject *va_nb_##NAME(PyObject *l, PyObject *r) { return va_np(OP, l, r, NULL); } \
    static PyObject *va_ib_##NAME(PyObject *l, PyObject *r) { return va_np(OP, l, r, (va*)l); }
VA_OP(add, VT_ADD) VA_OP(sub, VT_SUB) VA_OP(mul, VT_MUL) VA_OP(div, VT_DIV) VA_OP(fdiv, VT_FDIV) VA_OP(mod, VT_MOD) VA_OP(and, VT_AND) VA_OP(or, VT_OR) VA_OP(xor, VT_XOR) VA_OP(shl, VT_SHL) VA_OP(shr, VT_SHR)
static PyObject *va_nb_pow(PyObject *l, PyObject *r, PyObject *m) { (void)m; return va_np(VT_POW, l, r, NULL); }
static PyObject *va_ib_pow(PyObject *l, PyObject *r, PyObject *m) { (void)m; return va_np(VT_POW, l, r, (va*)l); }
static PyObject *va_nb_neg(PyObject *a) { return va_unary((va*)a, VTYU_neg, 0, 0, NULL); }
static PyObject *va_nb_abs(PyObject *a) { return va_unary((va*)a, VTYU_abs, 0, 0, NULL); }
static PyObject *va_nb_pos(PyObject *a) { return va_cast((va*)a, ((va*)a)->code); }
static PyObject *va_nb_inv(PyObject *a) {
    PyObject *k, *r; if (va_kind(((va*)a)->code) == 2) { PyErr_Format(PyExc_TypeError, "'~' is not defined for %U", ((va*)a)->dtype); return NULL; }
    if (((va*)a)->code == '?') return va_np(VT_XOR, a, Py_True, NULL);
    if (!(k = PyLong_FromLong(-1))) return NULL;
    r = va_np(VT_XOR, a, k, NULL); Py_DECREF(k); return r;
}
static int va_nb_bool(PyObject *a) {
    Py_ssize_t n[VA_ND]; const int nd = va_ints(((va*)a)->shape, n); PyObject *v; int r;
    if (nd < 0) return -1;
    if (va_count(nd, n) != 1) { PyErr_Format(PyExc_ValueError, "the truth value of an array with %zd elements is ambiguous; use any() or all()", va_count(nd, n)); return -1; }
    if (!(v = va_only((va*)a))) return -1;
    r = PyObject_IsTrue(v); Py_DECREF(v); return r;
}
static PyObject *va_nb_float(PyObject *a) { PyObject *v = va_only((va*)a), *r = v ? PyNumber_Float(v) : NULL; Py_XDECREF(v); return r; }
static PyObject *va_nb_int(PyObject *a) { PyObject *v = va_only((va*)a), *r = v ? PyNumber_Long(v) : NULL; Py_XDECREF(v); return r; }
static PyObject *va_nb_matmul(PyObject *l, PyObject *r) {
    PyObject *o, *x; const int left = VA_IS(l);
    if (left && VA_IS(r)) return va_matmul((va*)l, (va*)r);
    if (!(o = va_py.operand ? PyObject_CallOneArg(va_py.operand, left ? r : l) : Py_NewRef(Py_None))) return NULL;
    if (!VA_IS(o)) { Py_DECREF(o); Py_RETURN_NOTIMPLEMENTED; }
    x = left ? va_matmul((va*)l, (va*)o) : va_matmul((va*)o, (va*)r); Py_DECREF(o); return x;
}
static PyObject *va_compare(PyObject *l, PyObject *r, int op) {
    static const int k[] = {VT_LT, VT_LE, VT_EQ, VT_NE, VT_GT, VT_GE}; return va_np(k[op], l, r, NULL);
}
static Py_ssize_t va_len(PyObject *a) {
    Py_ssize_t n[VA_ND]; const int nd = va_ints(((va*)a)->shape, n); if (nd > 0) return n[0];
    if (!nd) PyErr_SetString(PyExc_TypeError, "len() of a 0-d array"); return -1;
}
static PyObject *va_sq_item(PyObject *a, Py_ssize_t i) {
    PyObject *k, *r; const Py_ssize_t n = va_len(a); if (n < 0) return NULL;
    if (i < 0 || i >= n) { PyErr_SetString(PyExc_IndexError, "index out of range"); return NULL; }
    if (!(k = PyLong_FromSsize_t(i))) return NULL;
    r = va_subscript(a, k); Py_DECREF(k); return r;
}
static PyObject *va_iter(PyObject *a) { if (va_len(a) < 0) { PyErr_SetString(PyExc_TypeError, "iteration over a 0-d array"); return NULL; } return PySeqIter_New(a); }

static PyNumberMethods va_number_methods = {
    .nb_add = va_nb_add, .nb_subtract = va_nb_sub, .nb_multiply = va_nb_mul, .nb_true_divide = va_nb_div, .nb_floor_divide = va_nb_fdiv, .nb_remainder = va_nb_mod, .nb_power = va_nb_pow,
    .nb_and = va_nb_and, .nb_or = va_nb_or, .nb_xor = va_nb_xor, .nb_lshift = va_nb_shl, .nb_rshift = va_nb_shr, .nb_matrix_multiply = va_nb_matmul,
    .nb_inplace_add = va_ib_add, .nb_inplace_subtract = va_ib_sub, .nb_inplace_multiply = va_ib_mul, .nb_inplace_true_divide = va_ib_div, .nb_inplace_floor_divide = va_ib_fdiv,
    .nb_inplace_remainder = va_ib_mod, .nb_inplace_power = va_ib_pow, .nb_inplace_and = va_ib_and, .nb_inplace_or = va_ib_or, .nb_inplace_xor = va_ib_xor, .nb_inplace_lshift = va_ib_shl, .nb_inplace_rshift = va_ib_shr,
    .nb_negative = va_nb_neg, .nb_positive = va_nb_pos, .nb_absolute = va_nb_abs, .nb_invert = va_nb_inv, .nb_bool = va_nb_bool, .nb_float = va_nb_float, .nb_int = va_nb_int };
static PyMappingMethods va_mapping = {va_len, va_subscript, va_ass_subscript};
static PySequenceMethods va_sequence = {.sq_length = va_len, .sq_item = va_sq_item};

/* ── the buffer protocol: NumPy, memoryview and others read an array where it is ── */
typedef struct { PyObject *store; Py_ssize_t n[2 * VA_ND]; } va_export;
static int va_getbuffer(PyObject *self, Py_buffer *v, int flags) {
    va *a = (va*)self; va_export *e; char *p; int nd, i, c = a->code, sz; static char fmt[128][2]; Py_ssize_t cs[VA_ND], *st;
    v->obj = NULL;
    if (c == 'E' || !c || (!a->buf && !a->base)) { PyErr_SetString(PyExc_BufferError, "this array has no buffer other programs understand"); return -1; }
    if (!(e = (va_export*)PyMem_Malloc(sizeof *e))) { PyErr_NoMemory(); return -1; }
    st = e->n + VA_ND; sz = va_ty[c].size;
    if ((nd = va_ints(a->shape, e->n)) < 0 || !(p = va_geom(a, nd, e->n, st))) { PyMem_Free(e); return -1; }
    va_steps_of(nd, e->n, cs); if (!va_count(nd, e->n)) memcpy(st, cs, nd * sizeof(Py_ssize_t));
    for (i = 0; i < nd && (e->n[i] == 1 || st[i] == cs[i]); i++) ;
    if ((i < nd && ((flags & PyBUF_STRIDES) != PyBUF_STRIDES || (flags & PyBUF_C_CONTIGUOUS) == PyBUF_C_CONTIGUOUS || (flags & PyBUF_ANY_CONTIGUOUS) == PyBUF_ANY_CONTIGUOUS))
        || (nd > 1 && (flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS)) { PyMem_Free(e); PyErr_SetString(PyExc_BufferError, "the array is not contiguous"); return -1; }
    for (i = 0; i < nd; i++) st[i] *= sz;
    fmt[c][0] = (char)c; e->store = Py_NewRef(a->buf ? a->buf : a->base);
    v->buf = p; v->len = va_count(nd, e->n) * sz; v->itemsize = sz; v->readonly = 0; v->ndim = nd; v->format = flags & PyBUF_FORMAT ? fmt[c] : NULL;
    v->shape = (flags & PyBUF_ND) == PyBUF_ND ? e->n : NULL; v->strides = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? st : NULL; v->suboffsets = NULL; v->internal = e; v->obj = Py_NewRef(self);
    return 0;
}
static void va_releasebuffer(PyObject *self, Py_buffer *v) { va_export *e = (va_export*)v->internal; (void)self; if (e) { Py_DECREF(e->store); PyMem_Free(e); v->internal = NULL; } }
static PyBufferProcs va_buffer_procs = {va_getbuffer, va_releasebuffer};

static PyTypeObject va_base_t = {
    PyVarObject_HEAD_INIT(NULL, 0) .tp_name = "vectorphile._core._vp_core.ArrayBase", .tp_basicsize = sizeof(va), .tp_dealloc = (destructor)va_dealloc, .tp_as_number = &va_number_methods,
    .tp_as_sequence = &va_sequence, .tp_as_mapping = &va_mapping, .tp_as_buffer = &va_buffer_procs, .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, .tp_doc = "Storage and operators of NDArray",
    .tp_richcompare = va_compare, .tp_weaklistoffset = offsetof(va, weak), .tp_iter = va_iter, .tp_methods = va_methods, .tp_getset = va_getset, .tp_init = (initproc)va_init, .tp_new = PyType_GenericNew };

/* ── functions of the module ── */
#define VA_ARRAY(o, what) if (!VA_IS(o)) { PyErr_Format(PyExc_TypeError, what ": an NDArray is needed, not %s", Py_TYPE(o)->tp_name); return NULL; }
#define VA_NARGS(lo, hi, what) if (cnt < (lo) || cnt > (hi)) { PyErr_SetString(PyExc_TypeError, what); return NULL; }
#define VA_DOUBLE(i, or_) (cnt > (i) ? PyFloat_AsDouble(args[i]) : (or_))
static PyObject *va_f_binary(PyObject *self, PyObject *const *args, Py_ssize_t cnt) { long op; (void)self; VA_NARGS(3, 3, "binary(op, x, y)") op = PyLong_AsLong(args[0]); if (!VA_IS(args[1])) VA_ARRAY(args[2], "binary") return va_binary((int)op, args[1], args[2], NULL); }
static PyObject *va_f_inplace(PyObject *self, PyObject *const *args, Py_ssize_t cnt) { (void)self; VA_NARGS(3, 3, "inplace(op, x, y)") VA_ARRAY(args[1], "inplace") return va_binary((int)PyLong_AsLong(args[0]), args[1], args[2], (va*)args[1]); }
static PyObject *va_f_unary(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {
    double p, q; (void)self; VA_NARGS(2, 4, "unary(function, x, p=0, q=0)") VA_ARRAY(args[1], "unary")
    p = VA_DOUBLE(2, 0.0); q = VA_DOUBLE(3, 0.0); if (PyErr_Occurred()) return NULL;
    return va_unary((va*)args[1], (int)PyLong_AsLong(args[0]), p, q, NULL);
}
static PyObject *va_f_unary_grad(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {
    double p, q; (void)self; VA_NARGS(3, 5, "unary_grad(function, x, g, p=0, q=0)") VA_ARRAY(args[1], "unary_grad") VA_ARRAY(args[2], "unary_grad")
    p = VA_DOUBLE(3, 0.0); q = VA_DOUBLE(4, 0.0); if (PyErr_Occurred()) return NULL;
    return va_unary((va*)args[1], (int)PyLong_AsLong(args[0]), p, q, (va*)args[2]);
}
static PyObject *va_f_reduce(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {
    double d; (void)self; VA_NARGS(2, 5, "reduce(op, x, axis=None, keepdims=False, ddof=0)") VA_ARRAY(args[1], "reduce")
    d = VA_DOUBLE(4, 0.0); if (PyErr_Occurred()) return NULL;
    return va_reduce((int)PyLong_AsLong(args[0]), (va*)args[1], cnt > 2 ? args[2] : Py_None, cnt > 3 && PyObject_IsTrue(args[3]) == 1, d);
}
static PyObject *va_f_where(PyObject *self, PyObject *const *args, Py_ssize_t cnt) { (void)self; VA_NARGS(3, 3, "where(mask, a, b)") VA_ARRAY(args[0], "where") return va_where((va*)args[0], args[1], args[2]); }
static PyObject *va_f_matmul(PyObject *self, PyObject *const *args, Py_ssize_t cnt) { (void)self; VA_NARGS(2, 2, "matmul(x, y)") VA_ARRAY(args[0], "matmul") VA_ARRAY(args[1], "matmul") return va_matmul((va*)args[0], (va*)args[1]); }
static PyObject *va_f_cast(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {
    int c; (void)self; VA_NARGS(2, 2, "cast(x, dtype)") VA_ARRAY(args[0], "cast")
    if ((c = va_code(args[1])) < 0) return NULL;
    if (!c) { PyErr_Format(PyExc_TypeError, "an array cannot hold elements of type %S", args[1]); return NULL; }
    return va_cast((va*)args[0], c);
}
static PyObject *va_f_full(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {   /* full(shape, value or None for anything, dtype) */
    Py_ssize_t n[VA_ND], total, z[VA_ND], cs[VA_ND]; int nd, c, zero, i; PyObject *b; char e[8]; (void)self; VA_NARGS(3, 3, "full(shape, value, dtype)")
    if ((nd = va_sizes(args, 1, n)) < 0 || (c = va_code(args[2])) < 0) return NULL;
    if (!c) { PyErr_Format(PyExc_TypeError, "an array cannot hold elements of type %S", args[2]); return NULL; }
    for (i = 0; i < nd; i++) if (n[i] < 0) { PyErr_SetString(PyExc_ValueError, "sizes cannot be negative"); return NULL; }
    if (args[1] != Py_None && !va_element(args[1], c, e)) return NULL;
    total = va_count(nd, n); if (!(b = va_new2(c, total, &zero))) return NULL;
    if (args[1] != Py_None && total) {
        const int sz = va_ty[c].size; for (i = 0; i < sz && !e[i]; i++) ;
        if (i < sz) { memset(z, 0, sizeof z); va_steps_of(nd, n, cs); vpo_copy(e, z, VA_P(b), cs, nd, n, sz); }
        else if (!zero) memset(VA_P(b), 0, total * sz);
    }
    return va_wrap(c, b, nd, n);
}
static struct { char *o; double a, d; int64_t ia, id; Py_ssize_t n; int c, whole; } va_rg;
static void va_range_task(Py_ssize_t t) {
    Py_ssize_t i, s = t * VTY_CHUNK, e = s + VTY_CHUNK < va_rg.n ? s + VTY_CHUNK : va_rg.n; const double a = va_rg.a, d = va_rg.d; const uint64_t ia = (uint64_t)va_rg.ia, id = (uint64_t)va_rg.id;
#define X(K, T, U) if (va_rg.c == VTY_C(K)) { T *o = (T*)va_rg.o; for (i = s; i < e; i++) o[i] = (T)(a + (double)i * d); return; }
    VTY_FLOATS(X)
#undef X
#define X(K, T, U) if (va_rg.c == VTY_C(K)) { T *o = (T*)va_rg.o; if (va_rg.whole) for (i = s; i < e; i++) o[i] = (T)(ia + (uint64_t)i * id); else for (i = s; i < e; i++) o[i] = (T)(int64_t)(a + (double)i * d); return; }
    VTY_INTS(X)
#undef X
}
static PyObject *va_f_arange(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {   /* arange(n, start, step, dtype): start + i * step, floats computed in double */
    Py_ssize_t n; int c, k; PyObject *b; (void)self; VA_NARGS(4, 4, "arange(n, start, step, dtype)")
    if ((n = PyLong_AsSsize_t(args[0])) < 0) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "arange: negative length"); return NULL; }
    if ((c = va_code(args[3])) < 0) return NULL;
    if (!c || c == '?') { PyErr_Format(PyExc_TypeError, "arange: no ranges of type %S", args[3]); return NULL; }
    va_rg.whole = PyLong_Check(args[1]) && PyLong_Check(args[2]); va_rg.ia = va_rg.id = 0;
    if (va_rg.whole) { va_rg.ia = PyLong_AsLongLong(args[1]); va_rg.id = PyLong_AsLongLong(args[2]); }
    va_rg.a = PyFloat_AsDouble(args[1]); va_rg.d = PyFloat_AsDouble(args[2]); if (PyErr_Occurred()) return NULL;
    k = VA_CALC(c); if (!(b = va_new(k, n))) return NULL;
    va_rg.o = (char*)VA_P(b); va_rg.n = n; va_rg.c = k; if (n) vpc_run(va_range_task, (n + VTY_CHUNK - 1) / VTY_CHUNK, 0.25 * (double)n);
    return va_wrap(c, va_stored(c, b, n), 1, &n);
}
static PyObject *va_f_expand(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {   /* expand(x, shape): a view broadcast to shape */
    Py_ssize_t n[VA_ND], m[VA_ND], st[VA_ND], o[VA_ND]; int nd, k, i; va *a; (void)self; VA_NARGS(2, 2, "expand(x, shape)") VA_ARRAY(args[0], "expand") a = (va*)args[0];
    if ((nd = va_sizes(args + 1, 1, n)) < 0 || (k = va_ints(a->shape, m)) < 0 || !va_geom(a, k, m, st)) return NULL;
    if ((i = va_broadcast(k, m, nd, n, o)) < 0) return NULL;
    if (i != nd || memcmp(o, n, nd * sizeof(Py_ssize_t))) { PyErr_Format(PyExc_ValueError, "cannot broadcast shape %R to %R", a->shape, args[1]); return NULL; }
    va_stretch(k, m, st, nd, n); return va_view(a, nd, n, st, a->buf ? 0 : a->off);
}
static PyObject *va_f_buf(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {      /* buf(type code, n): contents undefined */
    int c; Py_ssize_t n; (void)self; VA_NARGS(2, 2, "buf(type, n)")
    c = PyUnicode_Check(args[0]) && PyUnicode_GET_LENGTH(args[0]) == 1 ? (int)PyUnicode_READ_CHAR(args[0], 0) : 0; n = PyLong_AsSsize_t(args[1]);
    if (c < 1 || c > 127 || !va_ty[c].one || c == 'l' || c == 'L' || n < 0) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "buf: unknown type or negative size"); return NULL; }
    return va_new(c, n);
}
static PyObject *va_f_touch(PyObject *self, PyObject *x) {                  /* touch(x): the elements of x have been changed through its buffer */
    PyObject *store; (void)self; VA_ARRAY(x, "touch") store = ((va*)x)->buf ? ((va*)x)->buf : ((va*)x)->base;
    if (store) va_touch(store); Py_RETURN_NONE;
}
static PyObject *va_f_buf_clear(PyObject *self, PyObject *no) { (void)self; (void)no; va_pool_clear(); Py_RETURN_NONE; }
static PyObject *va_f_setup(PyObject *self, PyObject *args) {                /* setup(NDArray, {code: dtype}, operand, dtype, getitem, setitem) */
    PyObject *cls, *types, *h[4], *k, *v; Py_ssize_t pos = 0; (void)self;
    if (!PyArg_ParseTuple(args, "O!O!OOOO", &PyType_Type, &cls, &PyDict_Type, &types, &h[0], &h[1], &h[2], &h[3])) return NULL;
    if (!PyType_IsSubtype((PyTypeObject*)cls, &va_base_t) || ((PyTypeObject*)cls)->tp_basicsize != va_base_t.tp_basicsize) { PyErr_SetString(PyExc_TypeError, "a subclass of ArrayBase with empty __slots__ is needed"); return NULL; }
    while (PyDict_Next(types, &pos, &k, &v)) { const int c = (int)PyUnicode_READ_CHAR(k, 0); if (c < 128 && va_ty[c].one) Py_XSETREF(va_ty[c].dtype, Py_NewRef(v)); }
    va_t = (PyTypeObject*)Py_NewRef(cls); va_t->tp_dealloc = (destructor)va_dealloc;   /* the class adds nothing, so its instances need no more than this */
    va_py.operand = Py_NewRef(h[0]); va_py.dtype = Py_NewRef(h[1]); va_py.getitem = Py_NewRef(h[2]); va_py.setitem = Py_NewRef(h[3]);
    Py_RETURN_NONE;
}
#define VA_F(N, F, D) {N, (PyCFunction)(void*)F, METH_FASTCALL, D}
#define VA_METHODS VA_F("binary", va_f_binary, "binary(op, x, y): op is a VT_ code; NotImplemented for operands of other libraries' classes"), VA_F("inplace", va_f_inplace, "inplace(op, x, y): x op= y"), \
    VA_F("unary", va_f_unary, "unary(function, x, p=0, q=0)"), VA_F("unary_grad", va_f_unary_grad, "unary_grad(function, x, g, p=0, q=0): g * f'(x)"), \
    VA_F("reduce", va_f_reduce, "reduce(op, x, axis=None, keepdims=False, ddof=0)"), VA_F("where", va_f_where, "where(mask, a, b)"), VA_F("matmul", va_f_matmul, "matmul(x, y)"), \
    VA_F("cast", va_f_cast, "cast(x, dtype): a copy in another type"), VA_F("full", va_f_full, "full(shape, value or None, dtype)"), VA_F("expand", va_f_expand, "expand(x, shape): a broadcast view"), VA_F("arange", va_f_arange, "arange(n, start, step, dtype)"), \
    VA_F("buf", va_f_buf, "buf(type code, n): an array.array with undefined contents"), {"buf_clear", va_f_buf_clear, METH_NOARGS, "drop the buffers kept for reuse"}, {"touch", va_f_touch, METH_O, "touch(x): note that the elements of x were changed through its buffer"}, \
    {"setup", va_f_setup, METH_VARARGS, "setup(NDArray, {code: dtype}, operand, dtype, getitem, setitem)"},

static int va_module(PyObject *m) {                                         /* called when the module loads; 0 with an error */
    static const char like[][3] = {"ff", "dd", "qq", "ii", "BB", "?B", "hh", "bb", "HH", "II", "QQ", "eH", "EH", "ll", "LL"}; PyObject *mod, *cls = NULL, *t; Py_buffer v; int i, ok;
    if (!(mod = PyImport_ImportModule("array")) || !(cls = PyObject_GetAttrString(mod, "array"))) { Py_XDECREF(mod); return 0; }
    va_buf_t = (PyTypeObject*)cls; Py_DECREF(mod);
    for (i = 0; i < (int)(sizeof like / sizeof like[0]); i++) {
        const int c = like[i][0]; if (!(t = PyObject_CallFunction(cls, "C[i]", like[i][1], 0))) return 0;
        va_ty[c].one = t; va_ty[c].kind = ((va_buf*)t)->kind; va_ty[c].dtype = Py_NewRef(Py_None);
        va_ty[c].size = c == 'e' || c == 'E' ? 2 : c == 'l' || c == 'L' ? (int)sizeof(long) : vty_size(c);
    }
    if (!(t = PyObject_CallFunction(cls, "C[iii]", 'i', 7, 8, 9)) || PyObject_GetBuffer(t, &v, PyBUF_SIMPLE) < 0) return 0;
    ok = va_buf_t->tp_basicsize == sizeof(va_buf) && VA_N(t) == 3 && ((va_buf*)t)->p == (char*)v.buf && ((va_buf*)t)->exports == 1 && ((va_buf*)t)->kind == va_ty['i'].kind && ((int*)VA_P(t))[2] == 9;
    PyBuffer_Release(&v); ok = ok && ((va_buf*)t)->exports == 0; Py_DECREF(t);
    if (!ok) { PyErr_SetString(PyExc_ImportError, "this version of Python lays out array.array in a way vectorphile does not know"); return 0; }
    if (PyType_Ready(&va_base_t) < 0) return 0;
    return PyModule_AddObjectRef(m, "ArrayBase", (PyObject*)&va_base_t) == 0;
}
#endif /* VP_ARRAY_H */
