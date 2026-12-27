/* _vp_gpu: NVIDIA GPUs through the CUDA driver, which is loaded when first used: neither building nor running needs the CUDA toolkit.
 *   init(ptx) device_count() device_name(i) memory_info(i)   alloc(bytes) h2d d2h synchronize empty_cache cache_info
 *   gemm unary binary where reduce softmax                   the kernels of vp_gpu_kernels.cu, on float32 buffers
 * All work goes to one queue in order, so a buffer can be reused as soon as its Python object is gone. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <stdlib.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define API __stdcall
#else
#include <dlfcn.h>
#define API
#endif
typedef long long L;
typedef unsigned long long Ptr;
typedef void *H;
#define ND 6

#define FUNCS(X) \
    X(cuInit, "cuInit", (unsigned)) \
    X(cuDeviceGetCount, "cuDeviceGetCount", (int *)) \
    X(cuDeviceGet, "cuDeviceGet", (int *, int)) \
    X(cuDeviceGetName, "cuDeviceGetName", (char *, int, int)) \
    X(cuDeviceTotalMem, "cuDeviceTotalMem_v2", (size_t *, int)) \
    X(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain", (H *, int)) \
    X(cuCtxSetCurrent, "cuCtxSetCurrent", (H)) \
    X(cuCtxSynchronize, "cuCtxSynchronize", (void)) \
    X(cuModuleLoadDataEx, "cuModuleLoadDataEx", (H *, const void *, unsigned, int *, void **)) \
    X(cuModuleGetFunction, "cuModuleGetFunction", (H *, H, const char *)) \
    X(cuLaunchKernel, "cuLaunchKernel", (H, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, H, void **, void **)) \
    X(cuMemAlloc, "cuMemAlloc_v2", (Ptr *, size_t)) \
    X(cuMemFree, "cuMemFree_v2", (Ptr)) \
    X(cuMemGetInfo, "cuMemGetInfo_v2", (size_t *, size_t *)) \
    X(cuMemcpyHtoD, "cuMemcpyHtoD_v2", (Ptr, const void *, size_t)) \
    X(cuMemcpyDtoH, "cuMemcpyDtoH_v2", (void *, Ptr, size_t)) \
    X(cuGetErrorName, "cuGetErrorName", (int, const char **))
#define X(name, sym, args) static int (API *name) args;
FUNCS(X)
#undef X

static int loaded, ndev;          /* loaded: 0 not tried, 1 yes, -1 no driver */
static H ctx, module;

static int load(void) {
    if (loaded) return loaded;
    loaded = -1;
#ifdef _WIN32
    HMODULE lib = LoadLibraryExA("nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
#define SYM(s) (void *)GetProcAddress(lib, s)
#else
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
#define SYM(s) dlsym(lib, s)
#endif
    if (!lib) return -1;
#define X(name, sym, args) if (!(*(void **)&name = SYM(sym))) return -1;
    FUNCS(X)
#undef X
    if (cuInit(0) || cuDeviceGetCount(&ndev)) { ndev = 0; return -1; }
    return loaded = 1;
}

static int check(int e, const char *what) {
    const char *s = NULL;
    if (!e) return 0;
    cuGetErrorName(e, &s);
    PyErr_Format(e == 2 ? PyExc_MemoryError : PyExc_RuntimeError, "GPU: %s failed (%s)", what, s ? s : "unknown error");
    return -1;
}
static int ready(void) {
    if (!module) { PyErr_SetString(PyExc_RuntimeError, "GPU: init(ptx) has not been called"); return -1; }
    return check(cuCtxSetCurrent(ctx), "selecting the device");
}

/* ------------------------------------------------ memory: freed blocks are kept by size and handed out again */
typedef struct Block { struct Block *next; Ptr p; } Block;
typedef struct { size_t size; Block *free; } Bin;
static Bin bins[1024];
static int nbins;
static size_t used, held, peak;

static size_t rounded(size_t n) {           /* up to 1/8 of a power of two, so at most 12.5 % is wasted */
    size_t step = 512;
    while (step * 16 < n) step *= 2;
    return n ? (n + step - 1) / step * step : 512;
}
static Bin *bin(size_t size) {
    int i;
    for (i = 0; i < nbins; i++) if (bins[i].size == size) return bins + i;
    if (nbins == 1024) return NULL;
    bins[nbins].size = size; bins[nbins].free = NULL;
    return bins + nbins++;
}
static void drop_cache(void) {
    int i;
    for (i = 0; i < nbins; i++) while (bins[i].free) { Block *b = bins[i].free; bins[i].free = b->next; cuMemFree(b->p); held -= bins[i].size; free(b); }
}
typedef struct { PyObject_HEAD Ptr p; size_t nbytes, size; } Buf;
static PyTypeObject BufType;

static Buf *new_buf(size_t nbytes) {
    size_t size = rounded(nbytes);
    Bin *b = bin(size);
    Ptr p = 0;
    if (b && b->free) { Block *k = b->free; p = k->p; b->free = k->next; free(k); }
    else {
        int e = cuMemAlloc(&p, size);
        if (e == 2) { cuCtxSynchronize(); drop_cache(); e = cuMemAlloc(&p, size); }
        if (e) { PyErr_Format(PyExc_MemoryError, "GPU: no room for %zu bytes (%zu in use by this process)", nbytes, used); return NULL; }
        held += size;
    }
    Buf *o = PyObject_New(Buf, &BufType);
    if (!o) { cuMemFree(p); held -= size; return NULL; }
    o->p = p; o->nbytes = nbytes; o->size = size;
    used += size; if (used > peak) peak = used;
    return o;
}
static void buf_dealloc(Buf *o) {
    Bin *b = bin(o->size);
    Block *k = b ? malloc(sizeof *k) : NULL;
    used -= o->size;
    if (k) { k->p = o->p; k->next = b->free; b->free = k; }
    else { cuCtxSetCurrent(ctx); cuCtxSynchronize(); cuMemFree(o->p); held -= o->size; }
    PyObject_Free(o);
}
static PyObject *buf_nbytes(Buf *o, void *c) { return PyLong_FromSize_t(o->nbytes); }
static PyGetSetDef buf_get[] = {{"nbytes", (getter)buf_nbytes, NULL, "size in bytes", NULL}, {NULL}};
static PyTypeObject BufType = {PyVarObject_HEAD_INIT(NULL, 0).tp_name = "vectorphile._core._vp_gpu.Buffer", .tp_basicsize = sizeof(Buf),
    .tp_dealloc = (destructor)buf_dealloc, .tp_flags = Py_TPFLAGS_DEFAULT, .tp_getset = buf_get, .tp_doc = "Memory on the GPU"};

/* ------------------------------------------------ kernels */
static H kernel(const char *prefix, const char *name) {
    static struct { char name[40]; H f; } known[128];
    static int count;
    char full[40]; int i; H f;
    PyOS_snprintf(full, sizeof full, "%s%s", prefix, name);
    for (i = 0; i < count; i++) if (!strcmp(known[i].name, full)) return known[i].f;
    if (cuModuleGetFunction(&f, module, full)) { PyErr_Format(PyExc_ValueError, "GPU: no kernel named %s", full); return NULL; }
    if (count < 128) { strcpy(known[count].name, full); known[count++].f = f; }
    return f;
}
static int launch(H f, L gx, L gy, L gz, int threads, void **args) {
    if (gx > 2147483647 || gy > 65535 || gz > 65535) { PyErr_SetString(PyExc_ValueError, "GPU: array too large for one kernel"); return -1; }
    return check(cuLaunchKernel(f, (unsigned)gx, (unsigned)gy, (unsigned)gz, threads, 1, 1, 0, NULL, args, NULL), "starting a kernel");
}

typedef struct { int nd, pad; L shape[ND], a[ND], b[ND], c[ND]; } Pos;
/* The highest element used by strides must lie in the buffer */
static int fits(const Buf *o, L off, int nd, const L *shape, const L *st, const char *what) {
    L lo = off, hi = off; int i;
    if (!o) return 0;
    for (i = 0; i < nd; i++) { if (!shape[i]) return 0; if (st[i] > 0) hi += (shape[i] - 1) * st[i]; else lo += (shape[i] - 1) * st[i]; }
    if (lo < 0 || (size_t)(hi + 1) * 4 > o->nbytes) { PyErr_Format(PyExc_ValueError, "GPU: %s reaches outside its buffer", what); return -1; }
    return 0;
}
static int longs(PyObject *t, L *out, int nd, const char *what) {
    int i;
    if (!PyTuple_Check(t) || PyTuple_GET_SIZE(t) != nd) { PyErr_Format(PyExc_ValueError, "GPU: %s must be a tuple of %d numbers", what, nd); return -1; }
    for (i = 0; i < nd; i++) { out[i] = PyLong_AsLongLong(PyTuple_GET_ITEM(t, i)); if (out[i] == -1 && PyErr_Occurred()) return -1; }
    return 0;
}
/* Merges dimensions that every operand walks through without a gap */
static int merge(Pos *p, int nd, const L *shape, L *const st[3]) {
    int i, j, k, n = 0; L *to[3]; to[0] = p->a; to[1] = p->b; to[2] = p->c;
    for (i = 0; i < nd; i++) {
        if (shape[i] == 1) continue;
        if (n) {
            int joined = 1;
            for (k = 0; k < 3; k++) if (to[k][n - 1] != (st[k] ? st[k][i] : 0) * shape[i]) joined = 0;
            if (joined) { p->shape[n - 1] *= shape[i]; for (k = 0; k < 3; k++) to[k][n - 1] = st[k] ? st[k][i] : 0; continue; }
        }
        if (n == ND) { PyErr_SetString(PyExc_ValueError, "GPU: too many separate dimensions"); return -1; }
        p->shape[n] = shape[i]; for (k = 0; k < 3; k++) to[k][n] = st[k] ? st[k][i] : 0;
        n++;
    }
    if (!n) { p->shape[0] = 1; p->a[0] = p->b[0] = p->c[0] = 0; n = 1; }
    for (j = n; j < ND; j++) { p->shape[j] = 1; p->a[j] = p->b[j] = p->c[j] = 0; }
    p->nd = n; p->pad = 0;
    return 0;
}
#define MAXD 32
/* An operand: a number, or (buffer, offset, strides) */
static int operand(PyObject *o, int nd, const L *shape, Buf **b, L *off, L *st, float *num, const char *what) {
    PyObject *t;
    *b = NULL; *off = 0; *num = 0;
    if (!PyTuple_Check(o)) { double v = PyFloat_AsDouble(o); memset(st, 0, sizeof(L) * MAXD); *num = (float)v; return v == -1 && PyErr_Occurred() ? -1 : 0; }
    if (!PyArg_ParseTuple(o, "O!LO", &BufType, b, off, &t) || longs(t, st, nd, "strides")) return -1;
    return fits(*b, *off, nd, shape, st, what);
}
static L dims(PyObject *t, L *shape, int *nd) {
    L n = 1; int i;
    if (!PyTuple_Check(t) || PyTuple_GET_SIZE(t) > MAXD) { PyErr_SetString(PyExc_ValueError, "GPU: shape must be a tuple"); return -1; }
    *nd = (int)PyTuple_GET_SIZE(t);
    if (longs(t, shape, *nd, "shape")) return -1;
    for (i = 0; i < *nd; i++) { if (shape[i] < 0) { PyErr_SetString(PyExc_ValueError, "GPU: negative length"); return -1; } n *= shape[i]; }
    return n;
}
#define AT(b, off) ((b) ? (b)->p + 4 * (off) : 0)

static PyObject *elementwise(const char *prefix, const char *name, PyObject *shape_, int count, PyObject **in, const float *extra) {
    L shape[MAXD], st[3][MAXD], off[3] = {0}, n; int nd, i; Buf *b[3] = {0}, *out; float num[3] = {0}; Pos p; H f; Ptr at[3], to; L *walk[3] = {0};
    if (ready() || (n = dims(shape_, shape, &nd)) < 0) return NULL;
    for (i = 0; i < count; i++) { if (operand(in[i], nd, shape, b + i, off + i, st[i], num + i, "an operand")) return NULL; walk[i] = st[i]; at[i] = AT(b[i], off[i]); }
    if (!(f = kernel(prefix, name)) || merge(&p, nd, shape, walk) || !(out = new_buf(n * 4))) return NULL;
    if (!n) return (PyObject *)out;
    to = out->p;
    if (count == 1 && !b[0]) { PyErr_SetString(PyExc_TypeError, "GPU: the operand must be an array"); Py_DECREF(out); return NULL; }
    if (count == 3 && !b[2]) { PyErr_SetString(PyExc_TypeError, "GPU: the condition must be an array"); Py_DECREF(out); return NULL; }
    if (extra) { num[0] = extra[0]; num[1] = extra[1]; }
    void *u[] = {&at[0], &to, &num[0], &num[1], &n, &p}, *two[] = {&at[0], &at[1], &to, &num[0], &num[1], &n, &p}, *three[] = {&at[2], &at[0], &at[1], &to, &num[0], &num[1], &n, &p};
    if (launch(f, (n + 255) / 256, 1, 1, 256, count == 1 ? u : count == 2 ? two : three)) { Py_DECREF(out); return NULL; }
    return (PyObject *)out;
}
static PyObject *py_unary(PyObject *m, PyObject *args) {
    const char *name; PyObject *shape, *a; float e[2] = {0, 0};
    return PyArg_ParseTuple(args, "sOO|ff", &name, &shape, &a, e, e + 1) ? elementwise("vp_u_", name, shape, 1, &a, e) : NULL;
}
static PyObject *py_binary(PyObject *m, PyObject *args) {
    const char *name; PyObject *shape, *in[2];
    return PyArg_ParseTuple(args, "sOOO", &name, &shape, in, in + 1) ? elementwise("vp_b_", name, shape, 2, in, NULL) : NULL;
}
static PyObject *py_where(PyObject *m, PyObject *args) {
    PyObject *shape, *in[3];
    return PyArg_ParseTuple(args, "OOOO", &shape, in + 2, in, in + 1) ? elementwise("vp_", "where", shape, 3, in, NULL) : NULL;
}

/* reduce(name, shape, operand, kept): the dimensions after the first `kept` are reduced */
static PyObject *py_reduce(PyObject *m, PyObject *args) {
    const char *name; PyObject *shape_, *in; int kept, nd, i; L shape[MAXD], st[MAXD], off, n, outer = 1, len = 1; Buf *b, *tmp = NULL, *out; float num; Pos p; H big, small; L *walk[3] = {st, NULL, NULL};
    if (!PyArg_ParseTuple(args, "sOOi", &name, &shape_, &in, &kept) || ready() || (n = dims(shape_, shape, &nd)) < 0 || operand(in, nd, shape, &b, &off, st, &num, "the operand")) return NULL;
    if (!b || kept < 0 || kept > nd) { PyErr_SetString(PyExc_ValueError, "GPU: bad arguments to reduce"); return NULL; }
    for (i = 0; i < nd; i++) if (i < kept) outer *= shape[i]; else len *= shape[i];
    if (!(big = kernel("vp_r_", name)) || !(small = kernel("vp_s_", name)) || merge(&p, nd, shape, walk)) return NULL;
    Ptr from = AT(b, off);
    for (;;) {
        /* one thread a row is best for many short rows, one block a chunk otherwise */
        int one = len <= 32 || (len <= 1024 && outer >= 4096); L chunks = one ? 1 : (len + 8191) / 8192;
        if (!(out = new_buf(outer * chunks * 4))) { Py_XDECREF(tmp); return NULL; }
        void *a[] = {&from, &out->p, &outer, &len, &p};
        if (outer && launch(one ? small : big, one ? (outer + 255) / 256 : outer * chunks, 1, 1, 256, a)) { Py_XDECREF(tmp); Py_DECREF(out); return NULL; }
        Py_XDECREF(tmp);
        if (chunks <= 1) return (PyObject *)out;
        tmp = out; from = out->p; len = chunks;
        memset(&p, 0, sizeof p); p.nd = 1; p.shape[0] = outer * len; p.a[0] = 1;
    }
}

typedef struct { L ab, ar, ac, bb, br, bc; int m, k, n, batch; } Mat;
/* gemm(batch, m, k, n, (A, offset, (batch, row, column strides)), (B, ...)) */
static PyObject *py_gemm(PyObject *mod, PyObject *args) {
    Mat p; PyObject *a_, *b_; Buf *a, *b, *out; L oa, ob, sa[MAXD], sb[MAXD]; float x; H f;
    if (!PyArg_ParseTuple(args, "iiiiOO", &p.batch, &p.m, &p.k, &p.n, &a_, &b_) || ready()) return NULL;
    if (p.batch < 0 || p.m < 0 || p.k < 0 || p.n < 0) { PyErr_SetString(PyExc_ValueError, "GPU: negative length"); return NULL; }
    L da[3] = {p.batch, p.m, p.k}, db[3] = {p.batch, p.k, p.n};
    if (operand(a_, 3, da, &a, &oa, sa, &x, "the first matrix") || operand(b_, 3, db, &b, &ob, sb, &x, "the second matrix")) return NULL;
    if (!a || !b) { PyErr_SetString(PyExc_TypeError, "GPU: gemm needs two arrays"); return NULL; }
    p.ab = sa[0]; p.ar = sa[1]; p.ac = sa[2]; p.bb = sb[0]; p.br = sb[1]; p.bc = sb[2];
    /* the large tile unless it would compute much more padding than the small one */
    #define TILES(n, t) (((n) + (t) - 1) / (t))
    int tile = (double)TILES(p.m, 64) * TILES(p.n, 64) * 4096 < 0.6 * TILES(p.m, 128) * TILES(p.n, 128) * 16384 ? 64 : 128;
    if (!(f = kernel("vp_", tile == 64 ? "gemm64" : "gemm128")) || !(out = new_buf((size_t)p.batch * p.m * p.n * 4))) return NULL;
    Ptr pa = AT(a, oa), pb = AT(b, ob), pc = out->p;
    void *v[] = {&pa, &pb, &pc, &p};
    if (p.batch && p.m && p.n && launch(f, TILES(p.n, tile), TILES(p.m, tile), p.batch, tile, v)) { Py_DECREF(out); return NULL; }
    return (PyObject *)out;
}
/* softmax(A, rows, cols, log): contiguous rows */
static PyObject *py_softmax(PyObject *m, PyObject *args) {
    Buf *a, *out; L rows, cols, off; int logs; H f;
    if (!PyArg_ParseTuple(args, "O!LLLp", &BufType, &a, &off, &rows, &cols, &logs) || ready()) return NULL;
    if (rows < 0 || cols < 0 || off < 0 || (size_t)(off + rows * cols) * 4 > a->nbytes) { PyErr_SetString(PyExc_ValueError, "GPU: softmax reaches outside its buffer"); return NULL; }
    if (!(f = kernel("vp_", "softmax")) || !(out = new_buf(rows * cols * 4))) return NULL;
    Ptr p = AT(a, off);
    void *v[] = {&p, &out->p, &cols, &logs};
    if (rows && cols && launch(f, rows, 1, 1, 256, v)) { Py_DECREF(out); return NULL; }
    return (PyObject *)out;
}

/* ------------------------------------------------ device and copies */
static PyObject *py_count(PyObject *m, PyObject *a) { return PyLong_FromLong(load() > 0 ? ndev : 0); }
static int device(PyObject *args, int *d) {
    int i = 0;
    if (!PyArg_ParseTuple(args, "|i", &i)) return -1;
    if (load() < 0 || i < 0 || i >= ndev) { PyErr_Format(PyExc_ValueError, "GPU: there is no device %d", i); return -1; }
    return check(cuDeviceGet(d, i), "finding the device");
}
static PyObject *py_name(PyObject *m, PyObject *args) {
    int d; char s[256];
    if (device(args, &d) || check(cuDeviceGetName(s, 256, d), "reading the name")) return NULL;
    return PyUnicode_FromString(s);
}
static PyObject *py_total(PyObject *m, PyObject *args) {
    int d; size_t n;
    if (device(args, &d) || check(cuDeviceTotalMem(&n, d), "reading the memory size")) return NULL;
    return PyLong_FromSize_t(n);
}
static PyObject *py_init(PyObject *m, PyObject *args) {
    const char *ptx; int d, e; H c, mo;
    if (!PyArg_ParseTuple(args, "y", &ptx)) return NULL;
    if (module) Py_RETURN_NONE;
    if (load() < 0 || !ndev) { PyErr_SetString(PyExc_RuntimeError, "GPU: no NVIDIA driver with a device"); return NULL; }
    if (check(cuDeviceGet(&d, 0), "finding the device") || check(cuDevicePrimaryCtxRetain(&c, d), "opening the device") || check(cuCtxSetCurrent(c), "selecting the device")) return NULL;
    char log[2048] = ""; int keys[2] = {5, 6}; void *vals[2] = {log, (void *)(size_t)sizeof log};      /* error log and its size */
    Py_BEGIN_ALLOW_THREADS e = cuModuleLoadDataEx(&mo, ptx, 2, keys, vals); Py_END_ALLOW_THREADS
    if (e) { PyErr_Format(PyExc_RuntimeError, "GPU: the driver could not compile the kernels (error %d). %s", e, log); return NULL; }
    ctx = c; module = mo;
    Py_RETURN_NONE;
}
static PyObject *py_free(PyObject *m, PyObject *a) {
    size_t f, t;
    if (ready() || check(cuMemGetInfo(&f, &t), "reading the free memory")) return NULL;
    return PyLong_FromSize_t(f);
}
static PyObject *py_alloc(PyObject *m, PyObject *args) { Py_ssize_t n; if (!PyArg_ParseTuple(args, "n", &n) || ready()) return NULL; if (n < 0) { PyErr_SetString(PyExc_ValueError, "GPU: negative size"); return NULL; } return (PyObject *)new_buf(n); }
static PyObject *py_h2d(PyObject *m, PyObject *args) {
    Py_buffer v; Buf *b; int e = 0;
    if (!PyArg_ParseTuple(args, "y*", &v)) return NULL;
    if (ready() || !(b = new_buf(v.len))) { PyBuffer_Release(&v); return NULL; }
    Py_BEGIN_ALLOW_THREADS if (v.len) e = cuMemcpyHtoD(b->p, v.buf, v.len); Py_END_ALLOW_THREADS
    PyBuffer_Release(&v);
    if (check(e, "copying to the GPU")) { Py_DECREF(b); return NULL; }
    return (PyObject *)b;
}
static PyObject *py_d2h(PyObject *m, PyObject *args) {
    Py_buffer v; Buf *b; int e = 0;
    if (!PyArg_ParseTuple(args, "O!w*", &BufType, &b, &v)) return NULL;
    if ((size_t)v.len > b->nbytes) { PyBuffer_Release(&v); PyErr_SetString(PyExc_ValueError, "GPU: the destination is larger than the buffer"); return NULL; }
    if (ready()) { PyBuffer_Release(&v); return NULL; }
    Py_BEGIN_ALLOW_THREADS if (v.len) e = cuMemcpyDtoH(v.buf, b->p, v.len); Py_END_ALLOW_THREADS
    PyBuffer_Release(&v);
    if (check(e, "copying from the GPU")) return NULL;
    Py_RETURN_NONE;
}
static PyObject *py_sync(PyObject *m, PyObject *a) {
    int e; if (ready()) return NULL;
    Py_BEGIN_ALLOW_THREADS e = cuCtxSynchronize(); Py_END_ALLOW_THREADS
    if (check(e, "waiting for the GPU")) return NULL;
    Py_RETURN_NONE;
}
static PyObject *py_empty(PyObject *m, PyObject *a) { if (module) { if (ready()) return NULL; cuCtxSynchronize(); drop_cache(); } Py_RETURN_NONE; }
static PyObject *py_info(PyObject *m, PyObject *a) { return Py_BuildValue("nnn", (Py_ssize_t)used, (Py_ssize_t)held, (Py_ssize_t)peak); }
static PyObject *py_reset(PyObject *m, PyObject *a) { peak = used; Py_RETURN_NONE; }

static PyMethodDef methods[] = {
    {"device_count", py_count, METH_NOARGS, "Number of GPUs"}, {"device_name", py_name, METH_VARARGS, "device_name(i=0)"},
    {"total_memory", py_total, METH_VARARGS, "total_memory(i=0) in bytes"}, {"free_memory", py_free, METH_NOARGS, "Free bytes on the device in use"},
    {"init", py_init, METH_VARARGS, "init(ptx): opens the first device and loads the kernels"},
    {"alloc", py_alloc, METH_VARARGS, "alloc(bytes)"}, {"h2d", py_h2d, METH_VARARGS, "h2d(data): a new buffer with a copy of data"},
    {"d2h", py_d2h, METH_VARARGS, "d2h(buffer, destination)"}, {"synchronize", py_sync, METH_NOARGS, "Waits until all work is done"},
    {"empty_cache", py_empty, METH_NOARGS, "Returns unused memory to the driver"}, {"cache_info", py_info, METH_NOARGS, "(used, held, peak) in bytes"},
    {"reset_peak", py_reset, METH_NOARGS, "Starts the peak anew"},
    {"unary", py_unary, METH_VARARGS, "unary(name, shape, a, u=0, v=0)"}, {"binary", py_binary, METH_VARARGS, "binary(name, shape, a, b)"},
    {"where", py_where, METH_VARARGS, "where(shape, condition, a, b)"}, {"reduce", py_reduce, METH_VARARGS, "reduce(name, shape, a, kept)"},
    {"gemm", py_gemm, METH_VARARGS, "gemm(batch, m, k, n, a, b)"}, {"softmax", py_softmax, METH_VARARGS, "softmax(a, offset, rows, cols, log)"}, {NULL}};
static struct PyModuleDef def = {PyModuleDef_HEAD_INIT, "_vp_gpu", "NVIDIA GPUs through the CUDA driver", -1, methods};
PyMODINIT_FUNC PyInit__vp_gpu(void) {
    PyObject *m;
    if (PyType_Ready(&BufType) < 0 || !(m = PyModule_Create(&def))) return NULL;
    Py_INCREF(&BufType); PyModule_AddObject(m, "Buffer", (PyObject *)&BufType);
    return m;
}
