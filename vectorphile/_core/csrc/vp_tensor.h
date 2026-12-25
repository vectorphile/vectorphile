/*
 * vp_tensor.h - the C part of Tensor: an array with a place in the gradient graph.
 *
 * TensorBase holds the array and its gradient state and runs operators directly when no gradient is needed; everything else
 * goes to Python functions given to setup_tensor. `record` makes the result of a differentiable operation: a tensor with a
 * Node that knows where the inputs came from and how to turn the gradient of the result into theirs. `backward` walks the
 * nodes from the newest to the oldest.
 */
#ifndef VP_TENSOR_H
#define VP_TENSOR_H
#if PY_VERSION_HEX < 0x030D0000
static int PyWeakref_GetRef(PyObject *ref, PyObject **o) { *o = PyWeakref_GetObject(ref); if (!*o || *o == Py_None) { *o = NULL; return 0; } Py_INCREF(*o); return 1; }
#endif

typedef struct { PyObject_HEAD PyObject *data, *grad, *node, *base, *device, *dict, *weak; char req, keep; } vt;    /* base: the tensor whose memory this one shows a part of */
typedef struct { PyObject *edge, *shape, *dtype; } vn_in;                  /* where an input came from: a Node, a leaf Tensor or NULL; its shape and type */
typedef struct { PyObject_HEAD PyObject *vjp, *saved, *owner, *hooks, *fn, *weak; vn_in *in; signed char *src; uint64_t seq; int n; char done, watch; } vn;
static PyTypeObject vt_base_t, vn_t;
static struct { PyTypeObject *cls; PyObject *arith, *into, *func, *getitem, *setitem, *matmul, *fit, *legacy, *hooks, *refresh, *place, *cpu; } vt_py;
static int vt_grad_on = 1;
#define VT_IS(o) PyObject_TypeCheck((PyObject*)(o), &vt_base_t)
#define VN_IS(o) (Py_TYPE(o) == &vn_t)
#define VT_REQ(t) ((t)->req || ((t)->base && ((vt*)(t)->base)->node))      /* the base of a view may have come to need a gradient by an in-place operation */
#define VT_WANTS(t) (vt_grad_on && (t) && VT_REQ(t))
static int vt_alone(PyObject *g);
static int vt_current(vt *t);

/* a tensor around an array; takes over the reference to it. NULL and NotImplemented pass through */
static PyObject *va_store(const va *a) { return a->buf ? a->buf : a->base; }     /* what owns the memory */
static PyObject *vt_wrap(PyObject *data, PyObject *device) {
    vt *t;
    if (!data || data == Py_NotImplemented) return data;
    if (!vt_py.cls || !(t = (vt*)vt_py.cls->tp_alloc(vt_py.cls, 0))) { Py_DECREF(data); return NULL; }
    t->data = data; t->device = Py_NewRef(device ? device : vt_py.cpu);
    return (PyObject*)t;
}
static int vt_ready(vt *t) { if (t->data) return 1; PyErr_SetString(PyExc_ValueError, "the tensor has no data yet"); return 0; }

/* ── operators ── */
static PyObject *vt_hook(PyObject *f, int op, PyObject *l, PyObject *r) {
    PyObject *o, *res, *v[3];
    if (!f) { PyErr_SetString(PyExc_RuntimeError, "tensors are not set up"); return NULL; }
    if (!(o = PyLong_FromLong(op))) return NULL;
    v[0] = o; v[1] = l; v[2] = r; res = PyObject_Vectorcall(f, v, r ? 3 : 2, NULL); Py_DECREF(o); return res;
}
static PyObject *vt_binary(int op, PyObject *l, PyObject *r) {
    vt *a = VT_IS(l) ? (vt*)l : NULL, *b = VT_IS(r) ? (vt*)r : NULL;
    if ((a && !vt_ready(a)) || (b && !vt_ready(b))) return NULL;
    if ((op < VT_EQ && (VT_WANTS(a) || VT_WANTS(b))) || (a && !VA_IS(a->data)) || (b && !VA_IS(b->data))) return vt_hook(vt_py.arith, op, l, r);
    return vt_wrap(va_binary(op, a ? a->data : l, b ? b->data : r, NULL), (a ? a : b)->device);
}
static PyObject *vt_into(int op, PyObject *l, PyObject *r) {               /* l op= r; l is a tensor */
    vt *a = (vt*)l, *b = VT_IS(r) ? (vt*)r : NULL; PyObject *v;
    if (!vt_ready(a) || (b && !vt_ready(b))) return NULL;
    if (VT_WANTS(a) || VT_WANTS(b) || !VA_IS(a->data) || (b && !VA_IS(b->data))) return vt_hook(vt_py.into, op, l, r);
    if (!(v = va_binary(op, a->data, b ? b->data : r, (va*)a->data)) || v == Py_NotImplemented) return v;
    Py_DECREF(v); return Py_NewRef(l);
}
static PyObject *vt_unary(PyObject *s, int op) {
    vt *a = (vt*)s; if (!vt_ready(a)) return NULL;
    if (VT_WANTS(a) || !VA_IS(a->data)) return vt_hook(vt_py.func, op, s, NULL);
    return vt_wrap(va_unary((va*)a->data, op, 0, 0, NULL), a->device);
}
#define VT_OP(NAME, OP) static PyObject *vt_nb_##NAME(PyObject *l, PyObject *r) { return vt_binary(OP, l, r); } \
                        static PyObject *vt_ib_##NAME(PyObject *l, PyObject *r) { return vt_into(OP, l, r); }
VT_OP(add, VT_ADD) VT_OP(sub, VT_SUB) VT_OP(mul, VT_MUL) VT_OP(div, VT_DIV) VT_OP(fdiv, VT_FDIV) VT_OP(mod, VT_MOD) VT_OP(and, VT_AND) VT_OP(or, VT_OR) VT_OP(xor, VT_XOR) VT_OP(shl, VT_SHL) VT_OP(shr, VT_SHR)
static PyObject *vt_nb_pow(PyObject *l, PyObject *r, PyObject *m) { (void)m; return vt_binary(VT_POW, l, r); }
static PyObject *vt_ib_pow(PyObject *l, PyObject *r, PyObject *m) { (void)m; return vt_into(VT_POW, l, r); }
static PyObject *vt_nb_neg(PyObject *a) { return vt_unary(a, VTYU_neg); }
static PyObject *vt_nb_abs(PyObject *a) { return vt_unary(a, VTYU_abs); }
static PyObject *vt_nb_pos(PyObject *a) { return Py_NewRef(a); }
static PyObject *vt_nb_inv(PyObject *a) { return vt_ready((vt*)a) ? vt_wrap(PyNumber_Invert(((vt*)a)->data), ((vt*)a)->device) : NULL; }
static int vt_nb_bool(PyObject *a) { return vt_ready((vt*)a) ? PyObject_IsTrue(((vt*)a)->data) : -1; }
static PyObject *vt_nb_float(PyObject *a) { return vt_ready((vt*)a) ? PyNumber_Float(((vt*)a)->data) : NULL; }
static PyObject *vt_nb_int(PyObject *a) { return vt_ready((vt*)a) ? PyNumber_Long(((vt*)a)->data) : NULL; }
static PyObject *vt_nb_index(PyObject *a) { return vt_ready((vt*)a) ? PyNumber_Index(((vt*)a)->data) : NULL; }
static PyObject *vt_nb_matmul(PyObject *l, PyObject *r) {
    vt *a = VT_IS(l) ? (vt*)l : NULL, *b = VT_IS(r) ? (vt*)r : NULL; PyObject *v[2];
    if (a && b && a->data && b->data && !VT_WANTS(a) && !VT_WANTS(b) && VA_IS(a->data) && VA_IS(b->data)) return vt_wrap(va_matmul((va*)a->data, (va*)b->data), a->device);
    v[0] = l; v[1] = r; return PyObject_Vectorcall(vt_py.matmul, v, 2, NULL);
}
static PyObject *vt_compare(PyObject *l, PyObject *r, int op) {
    static const int code[] = {VT_LT, VT_LE, VT_EQ, VT_NE, VT_GT, VT_GE};
    return vt_binary(code[op], l, r);
}
static Py_hash_t vt_hash(PyObject *a) { const Py_hash_t h = (Py_hash_t)((uintptr_t)a >> 4); return h == -1 ? -2 : h; }
static Py_ssize_t vt_len(PyObject *a) {
    if (!vt_ready((vt*)a)) return -1;
    return PyObject_Size(((vt*)a)->data);
}

/* ── subscripts ── */
static PyObject *vt_subscript(PyObject *s, PyObject *key) {
    vt *a = (vt*)s; PyObject *v[2];
    if (!vt_ready(a)) return NULL;
    if (!VT_WANTS(a) && VA_IS(a->data)) {
        Py_ssize_t n[VA_ND], st[VA_ND], off; int nd; const int k = va_region((va*)a->data, key, &nd, n, st, &off);
        if (k < 0) return NULL;
        if (k) { vt *r = (vt*)vt_wrap(va_view((va*)a->data, nd, n, st, off), a->device); if (r && vt_grad_on) r->base = Py_NewRef(a->base ? a->base : s); return (PyObject*)r; }
    }
    v[0] = s; v[1] = key; return PyObject_Vectorcall(vt_py.getitem, v, 2, NULL);
}
static int vt_ass_subscript(PyObject *s, PyObject *key, PyObject *value) {
    vt *a = (vt*)s, *b = value && VT_IS(value) ? (vt*)value : NULL; PyObject *v[3], *r;
    if (!value) { PyErr_SetString(PyExc_TypeError, "elements of a tensor cannot be deleted"); return -1; }
    if (!vt_ready(a) || (b && !vt_ready(b))) return -1;
    if (!VT_WANTS(a) && !VT_WANTS(b) && VA_IS(a->data) && (!b || VA_IS(b->data))) return va_ass_subscript(a->data, key, b ? b->data : value);
    v[0] = s; v[1] = key; v[2] = value; if (!(r = PyObject_Vectorcall(vt_py.setitem, v, 3, NULL))) return -1;
    Py_DECREF(r); return 0;
}
static PyObject *vt_sq_item(PyObject *s, Py_ssize_t i) {
    PyObject *k, *r; const Py_ssize_t n = vt_len(s); if (n < 0) return NULL;
    if (i < 0 || i >= n) { PyErr_SetString(PyExc_IndexError, "index out of range"); return NULL; }
    if (!(k = PyLong_FromSsize_t(i))) return NULL;
    r = vt_subscript(s, k); Py_DECREF(k); return r;
}
static PyObject *vt_iter(PyObject *a) { return vt_len(a) < 0 ? NULL : PySeqIter_New(a); }

/* ── attributes ── */
enum { VS_DATA, VS_GRAD, VS_FN, VS_NODE, VS_DEVICE, VS_REQ, VS_LEAF, VS_KEEP, VS_BASE, VS_SHAPE, VS_DTYPE, VS_NDIM };
static PyObject *vt_get(vt *a, void *what) {
    PyObject *o = NULL;
    if (a->base && ((int)(intptr_t)what == VS_FN || (int)(intptr_t)what == VS_NODE || (int)(intptr_t)what == VS_LEAF) && !vt_current(a)) return NULL;
    switch ((int)(intptr_t)what) {
    case VS_DATA: o = a->data; break;
    case VS_BASE: o = a->base; break;
    case VS_GRAD: o = a->grad; break;
    case VS_NODE: o = a->node; break;
    case VS_FN: o = a->node && ((vn*)a->node)->fn ? ((vn*)a->node)->fn : a->node; break;
    case VS_DEVICE: o = a->device ? a->device : vt_py.cpu; break;
    case VS_REQ: return PyBool_FromLong(VT_REQ(a));
    case VS_LEAF: return PyBool_FromLong(!a->node);
    case VS_KEEP: return PyBool_FromLong(a->keep);
    default:
        if (!vt_ready(a)) return NULL;
        return PyObject_GetAttrString(a->data, (int)(intptr_t)what == VS_SHAPE ? "shape" : (int)(intptr_t)what == VS_DTYPE ? "dtype" : "ndim");
    }
    return Py_NewRef(o ? o : Py_None);
}
static int vt_set(vt *a, PyObject *v, void *what) {
    PyObject *q; int k;
    if (!v) v = Py_None;
    switch ((int)(intptr_t)what) {
    case VS_DATA: q = v == Py_None ? NULL : Py_NewRef(v); Py_XSETREF(a->data, q); return 0;
    case VS_GRAD: q = v == Py_None ? NULL : Py_NewRef(v); Py_XSETREF(a->grad, q); return 0;
    case VS_DEVICE: Py_XSETREF(a->device, Py_NewRef(v)); return 0;
    case VS_BASE: q = v == Py_None ? NULL : VT_IS(v) ? Py_NewRef(v) : NULL; Py_XSETREF(a->base, q); return 0;
    case VS_FN: case VS_NODE:
        if (v == Py_None) { Py_CLEAR(a->node); return 0; }
        if (VN_IS(v)) q = Py_NewRef(v); else { PyObject *args[2]; args[0] = (PyObject*)a; args[1] = v; if (!(q = PyObject_Vectorcall(vt_py.legacy, args, 2, NULL))) return -1; }
        if (!VN_IS(q)) { Py_DECREF(q); PyErr_SetString(PyExc_TypeError, "grad_fn must be a Node or an object with inputs and backward(grad)"); return -1; }
        Py_XSETREF(a->node, q); a->req = 1; return 0;
    case VS_LEAF: return 0;                                                /* follows from the node */
    default: if ((k = PyObject_IsTrue(v)) < 0) return -1;
        if ((int)(intptr_t)what == VS_REQ) a->req = (char)k; else a->keep = (char)k;
        return 0;
    }
}
#define G(N, W, D) {N, (getter)vt_get, (setter)vt_set, D, (void*)(intptr_t)W}
#define R(N, W, D) {N, (getter)vt_get, NULL, D, (void*)(intptr_t)W}
static PyGetSetDef vt_getset[] = {
    G("_data", VS_DATA, "the array"), G("grad", VS_GRAD, "the gradient, a tensor, or None"), G("grad_fn", VS_FN, "the operation that made this tensor, or None"), G("_node", VS_NODE, "the Node of that operation"),
    G("device", VS_DEVICE, "'cpu' or a device name"), G("requires_grad", VS_REQ, "whether operations with this tensor are recorded"), G("_is_leaf", VS_LEAF, "whether no recorded operation made it"), R("is_leaf", VS_LEAF, "whether no recorded operation made it"),
    G("_retain_grad", VS_KEEP, "keep the gradient of a tensor that is not a leaf"), G("_base", VS_BASE, "the tensor this one is a view of, or None"), R("shape", VS_SHAPE, "sizes"), R("dtype", VS_DTYPE, "element type"), R("ndim", VS_NDIM, "number of axes"),
    {"__dict__", PyObject_GenericGetDict, PyObject_GenericSetDict, NULL, NULL}, {NULL}};
#undef G
#undef R
static int vt_traverse(vt *a, visitproc visit, void *arg) { Py_VISIT(a->data); Py_VISIT(a->grad); Py_VISIT(a->node); Py_VISIT(a->base); Py_VISIT(a->dict); return 0; }
static int vt_clear(vt *a) { Py_CLEAR(a->grad); Py_CLEAR(a->node); Py_CLEAR(a->base); Py_CLEAR(a->dict); return 0; }
static void vt_dealloc(vt *a) {
    PyTypeObject *t = Py_TYPE(a); PyObject_GC_UnTrack(a);
    Py_TRASHCAN_BEGIN(a, vt_dealloc)
    if (a->weak) PyObject_ClearWeakRefs((PyObject*)a);
    vt_clear(a); Py_CLEAR(a->data); Py_CLEAR(a->device); t->tp_free((PyObject*)a);
    if (vt_py.cls && (t == vt_py.cls || PyType_IsSubtype(t, vt_py.cls))) Py_DECREF(t);     /* see vt_f_setup */
    Py_TRASHCAN_END
}
static PyNumberMethods vt_number = {
    .nb_add = vt_nb_add, .nb_subtract = vt_nb_sub, .nb_multiply = vt_nb_mul, .nb_true_divide = vt_nb_div, .nb_floor_divide = vt_nb_fdiv, .nb_remainder = vt_nb_mod, .nb_power = vt_nb_pow,
    .nb_and = vt_nb_and, .nb_or = vt_nb_or, .nb_xor = vt_nb_xor, .nb_lshift = vt_nb_shl, .nb_rshift = vt_nb_shr, .nb_matrix_multiply = vt_nb_matmul,
    .nb_inplace_add = vt_ib_add, .nb_inplace_subtract = vt_ib_sub, .nb_inplace_multiply = vt_ib_mul, .nb_inplace_true_divide = vt_ib_div, .nb_inplace_floor_divide = vt_ib_fdiv, .nb_inplace_remainder = vt_ib_mod,
    .nb_inplace_power = vt_ib_pow, .nb_inplace_and = vt_ib_and, .nb_inplace_or = vt_ib_or, .nb_inplace_xor = vt_ib_xor, .nb_inplace_lshift = vt_ib_shl, .nb_inplace_rshift = vt_ib_shr,
    .nb_negative = vt_nb_neg, .nb_positive = vt_nb_pos, .nb_absolute = vt_nb_abs, .nb_invert = vt_nb_inv, .nb_bool = vt_nb_bool, .nb_float = vt_nb_float, .nb_int = vt_nb_int, .nb_index = vt_nb_index };
static PyMappingMethods vt_mapping = {vt_len, vt_subscript, vt_ass_subscript};
static PySequenceMethods vt_sequence = {.sq_length = vt_len, .sq_item = vt_sq_item};
static PyTypeObject vt_base_t = {
    PyVarObject_HEAD_INIT(NULL, 0) .tp_name = "vectorphile._core._vp_core.TensorBase", .tp_basicsize = sizeof(vt), .tp_dealloc = (destructor)vt_dealloc, .tp_as_number = &vt_number, .tp_as_sequence = &vt_sequence,
    .tp_as_mapping = &vt_mapping, .tp_hash = vt_hash, .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC, .tp_doc = "Storage, gradient state and operators of Tensor", .tp_traverse = (traverseproc)vt_traverse,
    .tp_clear = (inquiry)vt_clear, .tp_richcompare = vt_compare, .tp_weaklistoffset = offsetof(vt, weak), .tp_iter = vt_iter, .tp_getset = vt_getset, .tp_dictoffset = offsetof(vt, dict), .tp_new = PyType_GenericNew };

/* ── nodes ── */
static int vn_traverse(vn *a, visitproc visit, void *arg) { int i; Py_VISIT(a->vjp); Py_VISIT(a->saved); Py_VISIT(a->hooks); Py_VISIT(a->fn); for (i = 0; i < a->n; i++) Py_VISIT(a->in[i].edge); return 0; }
static void vn_release(vn *a) { if (a->watch) { a->watch = 0; va_unwatch(); } Py_CLEAR(a->vjp); Py_CLEAR(a->saved); Py_CLEAR(a->fn); a->done = 1; }
static int vn_clear(vn *a) { int i; vn_release(a); Py_CLEAR(a->hooks); for (i = 0; i < a->n; i++) Py_CLEAR(a->in[i].edge); return 0; }
static void vn_dealloc(vn *a) {
    int i; PyObject_GC_UnTrack(a);
    Py_TRASHCAN_BEGIN(a, vn_dealloc)
    if (a->weak) PyObject_ClearWeakRefs((PyObject*)a);
    vn_clear(a); for (i = 0; i < a->n; i++) { Py_XDECREF(a->in[i].shape); Py_XDECREF(a->in[i].dtype); }
    Py_CLEAR(a->owner); PyMem_Free(a->in); PyMem_Free(a->src); PyObject_GC_Del(a);
    Py_TRASHCAN_END
}
/* A view belongs to its base as it was when the view was made. When their memory has been written to since, or the base has come to need a gradient, the view gets a
 * new node from the base as it is now. 0 with an error */
static int vt_current(vt *t) {
    PyObject *r; vn *a = (vn*)t->node;
    if (!t->base || !t->data || !VA_IS(t->data)) return 1;
    if (a ? !va_log.used || va_written((va*)t->data) <= a->seq : t->req || !((vt*)t->base)->node) return 1;
    if (!(r = PyObject_CallOneArg(vt_py.refresh, (PyObject*)t))) return 0;
    Py_DECREF(r); return 1;
}
/* the record of an operation on `inputs` with the result `out`. saved values that are the data of an input (or out) are remembered as such for second derivatives */
static vn *vn_make(PyObject *out, PyObject *inputs, PyObject *vjp, PyObject *saved, PyObject *fn, int view) {
    const Py_ssize_t n = PyTuple_GET_SIZE(inputs), m = saved ? PyTuple_GET_SIZE(saved) : 0; Py_ssize_t i, j; vn *a = PyObject_GC_New(vn, &vn_t);
    if (!a) return NULL;
    memset((char*)a + offsetof(vn, vjp), 0, sizeof(vn) - offsetof(vn, vjp));
    if (n > 1000000 || m > 1000000 || (n && !(a->in = (vn_in*)PyMem_Calloc(n, sizeof(vn_in)))) || (m && !(a->src = (signed char*)PyMem_Malloc(m)))) { Py_DECREF(a); PyErr_NoMemory(); return NULL; }
    a->n = (int)n; a->vjp = Py_NewRef(vjp); if (m) { a->saved = Py_NewRef(saved); }
    if (m || view) { va_watch++; a->watch = 1; } a->fn = fn ? Py_NewRef(fn) : NULL;
    for (i = 0; i < n; i++) {
        vt *t = (vt*)PyTuple_GET_ITEM(inputs, i); vn_in *e = a->in + i;
        if (!VT_IS(t) || !VT_REQ(t) || !t->data) continue;
        if (!vt_current(t)) { Py_DECREF(a); return NULL; }
        if (!t->req) continue;
        e->edge = Py_NewRef(t->node ? t->node : (PyObject*)t);
        if (VA_IS(t->data)) { e->shape = Py_NewRef(((va*)t->data)->shape); e->dtype = Py_NewRef(((va*)t->data)->dtype); }
        else if (!(e->shape = PyObject_GetAttrString(t->data, "shape")) || !(e->dtype = PyObject_GetAttrString(t->data, "dtype"))) { Py_DECREF(a); return NULL; }
    }
    for (j = 0; j < m; j++) { PyObject *s = PyTuple_GET_ITEM(saved, j); a->src[j] = -1;
        if (s == out) a->src[j] = -2; else for (i = 0; i < n && i < 100; i++) { vt *t = (vt*)PyTuple_GET_ITEM(inputs, i); if (VT_IS(t) && t->data == s) { a->src[j] = (signed char)i; break; } } }
    a->seq = ++va_clock; PyObject_GC_Track(a); return a;
}
static int vn_untouched(vn *a) {                                           /* 0 with an error when a saved array has been written to since */
    Py_ssize_t j; const Py_ssize_t m = a->saved ? PyTuple_GET_SIZE(a->saved) : 0;
    for (j = 0; j < m; j++) { PyObject *s = PyTuple_GET_ITEM(a->saved, j);
        if (VA_IS(s) && va_written((va*)s) > a->seq) {
            PyErr_Format(PyExc_RuntimeError, "an array of shape %R that is needed to compute a gradient has been changed by an in-place operation; use an operation that makes a new tensor instead", ((va*)s)->shape); return 0; } }
    return 1;
}
static PyObject *vn_run(vn *a, PyObject *g) {                              /* vjp(g, *saved) */
    const Py_ssize_t m = a->saved ? PyTuple_GET_SIZE(a->saved) : 0; Py_ssize_t j; PyObject *few[8], **v = few, *r;
    if (a->done) { PyErr_SetString(PyExc_RuntimeError, "this part of the graph was freed by an earlier backward pass; call backward(retain_graph=True) the first time to go through it again"); return NULL; }
    if (!vn_untouched(a)) return NULL;
    if (m > 6 && !(v = (PyObject**)PyMem_Malloc((m + 2) * sizeof *v))) return PyErr_NoMemory();
    v[1] = g; for (j = 0; j < m; j++) v[j + 2] = PyTuple_GET_ITEM(a->saved, j);
    r = PyObject_Vectorcall(a->vjp, v + 1, (m + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET, NULL); if (v != few) PyMem_Free(v);
    return r;
}
enum { VM_EDGES, VM_SHAPES, VM_DTYPES, VM_SRC, VM_VJP, VM_SAVED, VM_SEQ, VM_OWNER, VM_HOOKS, VM_DONE };
static PyObject *vn_get(vn *a, void *what) {
    const int w = (int)(intptr_t)what; int i; PyObject *o = NULL, *t;
    switch (w) {
    case VM_VJP: o = a->vjp; break;
    case VM_SAVED: o = a->saved; break;
    case VM_OWNER: o = a->owner; break;
    case VM_HOOKS: o = a->hooks; break;
    case VM_SEQ: return PyLong_FromUnsignedLongLong(a->seq);
    case VM_DONE: return PyBool_FromLong(a->done);
    case VM_SRC: if (!(t = PyTuple_New(a->saved ? PyTuple_GET_SIZE(a->saved) : 0))) return NULL; for (i = 0; i < PyTuple_GET_SIZE(t); i++) PyTuple_SET_ITEM(t, i, PyLong_FromLong(a->src[i])); return t;
    default: if (!(t = PyTuple_New(a->n))) return NULL;
        for (i = 0; i < a->n; i++) { o = w == VM_SHAPES ? a->in[i].shape : w == VM_DTYPES ? a->in[i].dtype : a->in[i].edge; PyTuple_SET_ITEM(t, i, Py_NewRef(o ? o : Py_None)); }
        return t;
    }
    return Py_NewRef(o ? o : Py_None);
}
static int vn_set(vn *a, PyObject *v, void *what) {
    PyObject **p = (int)(intptr_t)what == VM_OWNER ? &a->owner : &a->hooks, *q = !v || v == Py_None ? NULL : Py_NewRef(v);
    Py_XSETREF(*p, q); return 0;
}
#define G(N, W, D) {N, (getter)vn_get, (setter)vn_set, D, (void*)(intptr_t)W}
#define R(N, W, D) {N, (getter)vn_get, NULL, D, (void*)(intptr_t)W}
static PyGetSetDef vn_getset[] = { R("edges", VM_EDGES, "per input: the Node that made it, the tensor itself if it is a leaf, or None"), R("shapes", VM_SHAPES, "per input"), R("dtypes", VM_DTYPES, "per input"),
    R("src", VM_SRC, "per saved value: the input whose data it is, -2 for the result, -1 for anything else"), R("vjp", VM_VJP, "vjp(gradient, *saved)"), R("saved", VM_SAVED, "values vjp needs"), R("seq", VM_SEQ, "age"),
    R("done", VM_DONE, "whether a backward pass has freed it"), G("owner", VM_OWNER, "weak reference to the result, when its gradient is wanted"), G("hooks", VM_HOOKS, "functions called with the gradient of the result"), {NULL}};
#undef G
#undef R
static PyObject *vn_m_run(vn *a, PyObject *g) { return vn_run(a, g); }
static PyMethodDef vn_methods[] = {{"run", (PyCFunction)vn_m_run, METH_O, "the gradients of the inputs from that of the result"}, {NULL}};
static PyTypeObject vn_t = { PyVarObject_HEAD_INIT(NULL, 0) .tp_name = "vectorphile._core._vp_core.Node", .tp_basicsize = sizeof(vn), .tp_dealloc = (destructor)vn_dealloc, .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "The record of an operation", .tp_traverse = (traverseproc)vn_traverse, .tp_clear = (inquiry)vn_clear, .tp_weaklistoffset = offsetof(vn, weak), .tp_methods = vn_methods, .tp_getset = vn_getset };

/* record(out, inputs, vjp, saved=(), view=False): out as a tensor; with a Node when gradients are on and an input needs one. view: out may show memory of the first input (True) or of a tensor */
static PyObject *vt_f_record(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {
    PyObject *in, *dev = NULL, *r, *base = NULL; Py_ssize_t i; int want = 0, away = 0; vn *a; (void)self;
    VA_NARGS(3, 5, "record(out, inputs, vjp, saved, view)")
    in = args[1]; if (!PyTuple_Check(in) || (cnt > 3 && !PyTuple_Check(args[3]))) { PyErr_SetString(PyExc_TypeError, "record: inputs and saved are tuples"); return NULL; }
    for (i = 0; i < PyTuple_GET_SIZE(in); i++) { vt *t = (vt*)PyTuple_GET_ITEM(in, i); if (VT_IS(t)) { if (!dev) dev = t->device; want |= VT_REQ(t); away |= t->data && !VA_IS(t->data); } }
    if (away && VA_IS(args[0]) && !(cnt > 4 && (args[4] == Py_None || (VT_IS(args[4]) && ((vt*)args[4])->data && VA_IS(((vt*)args[4])->data))))) return PyObject_Vectorcall(vt_py.place, args, cnt, NULL);     /* computed on the CPU for tensors that live elsewhere */
    if (!(r = vt_wrap(Py_NewRef(args[0]), dev)) || !vt_grad_on) return r;
    if (cnt > 4 && args[4] != Py_False && args[4] != Py_None && VA_IS(args[0])) {
        base = args[4] == Py_True ? PyTuple_GET_ITEM(in, 0) : args[4];
        if (!VT_IS(base) || !((vt*)base)->data || !VA_IS(((vt*)base)->data) || va_store((va*)((vt*)base)->data) != va_store((va*)args[0])) base = NULL;     /* a copy */
        else ((vt*)r)->base = Py_NewRef(((vt*)base)->base ? ((vt*)base)->base : base);     /* a view of a view belongs to the same base */
    }
    if (!want || args[2] == Py_None || (VA_IS(args[0]) && va_kind(((va*)args[0])->code) != 2)) return r;         /* integers have no gradient */
    if (!(a = vn_make(args[0], in, args[2], cnt > 3 ? args[3] : NULL, NULL, base != NULL))) { Py_DECREF(r); return NULL; }
    ((vt*)r)->node = (PyObject*)a; ((vt*)r)->req = 1; return r;
}
static PyObject *vt_f_node(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {   /* node(inputs, vjp, fn): for objects with their own backward() */
    (void)self; VA_NARGS(3, 3, "node(inputs, vjp, fn)")
    if (!PyTuple_Check(args[0])) { PyErr_SetString(PyExc_TypeError, "node: inputs is a tuple"); return NULL; }
    return (PyObject*)vn_make(NULL, args[0], args[1], NULL, args[2], 0);
}

/* ── the backward pass ── */
static int vt_alone(PyObject *g) { return VA_IS(g) && Py_REFCNT(g) == 1 && ((va*)g)->buf && Py_REFCNT(((va*)g)->buf) == 1; }    /* nobody else can see this array */
/* the gradient g in the shape and type of what it belongs to; takes over the reference */
static PyObject *vt_fit(PyObject *g, PyObject *shape, PyObject *dtype) {
    PyObject *v[3], *r;
    if (VT_IS(g)) { r = Py_XNewRef(((vt*)g)->data); Py_DECREF(g); if (!(g = r)) { PyErr_SetString(PyExc_ValueError, "a gradient has no data"); return NULL; } }
    if (VA_IS(g) && ((va*)g)->dtype == dtype) { const int k = ((va*)g)->shape == shape ? 1 : PyObject_RichCompareBool(((va*)g)->shape, shape, Py_EQ); if (k < 0) { Py_DECREF(g); return NULL; } if (k) return g; }
    v[0] = g; v[1] = shape; v[2] = dtype; r = PyObject_Vectorcall(vt_py.fit, v, 3, NULL); Py_DECREF(g); return r;
}
/* pending[key] += g; takes over g. 1: key is new */
static int vt_collect(PyObject *pending, PyObject *key, PyObject *g) {
    PyObject *old = PyDict_GetItemWithError(pending, key), *s; int r;
    if (!old) { if (PyErr_Occurred()) { Py_DECREF(g); return -1; } r = PyDict_SetItem(pending, key, g); Py_DECREF(g); return r < 0 ? -1 : 1; }
    if (vt_alone(old) && VA_IS(g)) { s = va_binary(VT_ADD, old, g, (va*)old); Py_DECREF(g); if (!s) return -1; Py_DECREF(s); return 0; }
    s = PyNumber_Add(old, g); Py_DECREF(g); if (!s) return -1;
    r = PyDict_SetItem(pending, key, s); Py_DECREF(s); return r < 0 ? -1 : 0;
}
static PyObject *vt_hooked(PyObject *hooks, PyObject *g, PyObject *device) {   /* g after the hooks; takes over the reference */
    PyObject *v[3], *r; v[0] = hooks; v[1] = g; v[2] = device ? device : Py_None; r = PyObject_Vectorcall(vt_py.hooks, v, 3, NULL); Py_DECREF(g); return r;
}
static int vt_store(vt *leaf, PyObject *g) {                               /* leaf.grad += g; takes over g */
    PyObject *t; int ok;
    if (leaf->dict) { PyObject *h = PyDict_GetItemString(leaf->dict, "_backward_hooks"); if (h && PyObject_IsTrue(h) == 1 && !(g = vt_hooked(h, g, leaf->device))) return 0; }
    if (leaf->grad) {
        PyObject **o = VT_IS(leaf->grad) ? &((vt*)leaf->grad)->data : &leaf->grad;
        if (*o && VA_IS(*o) && VA_IS(g)) { t = va_binary(VT_ADD, *o, g, (va*)*o); Py_DECREF(g); ok = t != NULL; Py_XDECREF(t); return ok; }
        if (*o) { t = PyNumber_Add(*o, g); Py_DECREF(g); if (!t) return 0; Py_SETREF(*o, t); return 1; }
    }
    if (!vt_alone(g)) { t = VA_IS(g) ? va_cast((va*)g, ((va*)g)->code) : PyObject_CallMethod(g, "copy", NULL); Py_DECREF(g); if (!(g = t)) return 0; }
    if (!(t = vt_wrap(g, leaf->device))) return 0;
    Py_XSETREF(leaf->grad, t); return 1;
}
typedef struct { vn **v; Py_ssize_t n, room; } vt_heap;                    /* nodes to do, the newest on top; the references belong to `pending` */
static int vt_push(vt_heap *h, vn *a) {
    Py_ssize_t i, p;
    if (h->n == h->room) { vn **v = (vn**)realloc(h->v, (h->room = h->room * 2 + 64) * sizeof *v); if (!v) { PyErr_NoMemory(); return 0; } h->v = v; }
    for (i = h->n++; i > 0 && h->v[p = (i - 1) / 2]->seq < a->seq; i = p) h->v[i] = h->v[p];
    h->v[i] = a; return 1;
}
static vn *vt_pop(vt_heap *h) {
    vn *top = h->v[0], *x = h->v[--h->n]; Py_ssize_t i = 0, c;
    while ((c = 2 * i + 1) < h->n) { if (c + 1 < h->n && h->v[c+1]->seq > h->v[c]->seq) c++; if (h->v[c]->seq <= x->seq) break; h->v[i] = h->v[c]; i = c; }
    h->v[i] = x; return top;
}
/* backward(tensors, gradients, retain, wanted): adds to .grad of the leaves, or with `wanted` (a dict {node or leaf: None}) stores the gradients there and leaves .grad alone */
static PyObject *vt_f_backward(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {
    PyObject *ts, *gs, *want, *pending = NULL, *leaves = NULL, *key, *g = NULL; Py_ssize_t i, pos; int keep, k; vt_heap h = {0}; (void)self;
    VA_NARGS(4, 4, "backward(tensors, gradients, retain, wanted)")
    ts = args[0]; gs = args[1]; keep = PyObject_IsTrue(args[2]); want = args[3] == Py_None ? NULL : args[3];
    if (!PyTuple_Check(ts) || !PyTuple_Check(gs) || PyTuple_GET_SIZE(ts) != PyTuple_GET_SIZE(gs) || (want && !PyDict_Check(want))) { PyErr_SetString(PyExc_TypeError, "backward: two tuples of one length are needed"); return NULL; }
    if (!(pending = PyDict_New()) || !(leaves = PyDict_New())) goto fail;
    for (i = 0; i < PyTuple_GET_SIZE(ts); i++) {
        vt *t = (vt*)PyTuple_GET_ITEM(ts, i); if (!VT_IS(t) || !vt_ready(t) || !vt_current(t)) goto fail;
        key = t->node ? t->node : (PyObject*)t;
        if ((k = vt_collect(t->node ? pending : leaves, key, Py_NewRef(PyTuple_GET_ITEM(gs, i)))) < 0 || (k && t->node && !vt_push(&h, (vn*)key))) goto fail;
    }
    while (h.n) {
        vn *a = vt_pop(&h); PyObject *r, *owner = NULL; Py_ssize_t m;
        if (!(g = Py_XNewRef(PyDict_GetItemWithError(pending, (PyObject*)a)))) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "backward: a node without a gradient"); goto fail; }
        Py_INCREF(a); if (PyDict_DelItem(pending, (PyObject*)a) < 0) { Py_DECREF(a); goto fail; }
        if (a->hooks && !(g = vt_hooked(a->hooks, g, NULL))) { Py_DECREF(a); goto fail; }
        if (a->owner && PyWeakref_GetRef(a->owner, &owner) == 1) {         /* retain_grad */
            PyObject *c = VA_IS(g) ? va_cast((va*)g, ((va*)g)->code) : PyObject_CallMethod(g, "copy", NULL), *w = vt_wrap(c, ((vt*)owner)->device);
            if (w) Py_XSETREF(((vt*)owner)->grad, w); Py_DECREF(owner); if (!w) { Py_DECREF(a); goto fail; }
        }
        if (want && (k = PyDict_Contains(want, (PyObject*)a)) != 0 && (k < 0 || PyDict_SetItem(want, (PyObject*)a, g) < 0)) { Py_DECREF(a); goto fail; }
        r = vn_run(a, g); Py_CLEAR(g);
        if (!r) { Py_DECREF(a); goto fail; }
        if (!keep) vn_release(a);
        m = PyTuple_CheckExact(r) ? PyTuple_GET_SIZE(r) : 1;
        for (i = 0; i < m && i < a->n; i++) {
            vn_in *e = a->in + i; PyObject *x = PyTuple_CheckExact(r) ? PyTuple_GET_ITEM(r, i) : r;
            if (!e->edge || x == Py_None) continue;
            Py_INCREF(x); if (i == m - 1) Py_CLEAR(r);                     /* the last use of the tuple: arrays only it held can be reused */
            if (!(x = vt_fit(x, e->shape, e->dtype))) { Py_XDECREF(r); Py_DECREF(a); goto fail; }
            k = vt_collect(VN_IS(e->edge) ? pending : leaves, e->edge, x);
            if (k < 0 || (k && VN_IS(e->edge) && !vt_push(&h, (vn*)e->edge))) { Py_XDECREF(r); Py_DECREF(a); goto fail; }
            if (!r) break;
        }
        Py_XDECREF(r); Py_DECREF(a);
    }
    pos = 0;
    if (want) { while (PyDict_Next(leaves, &pos, &key, &g)) if ((k = PyDict_Contains(want, key)) != 0 && (k < 0 || PyDict_SetItem(want, key, g) < 0)) { g = NULL; goto fail; } g = NULL; }
    else while (PyDict_GET_SIZE(leaves)) {
        PyObject *item = PyObject_CallMethod(leaves, "popitem", NULL), *leaf; if (!item) goto fail;
        leaf = Py_NewRef(PyTuple_GET_ITEM(item, 0)); g = Py_NewRef(PyTuple_GET_ITEM(item, 1)); Py_DECREF(item);
        if (((vt*)leaf)->req) k = vt_store((vt*)leaf, g); else { Py_DECREF(g); k = 1; }
        g = NULL; Py_DECREF(leaf); if (!k) goto fail;
    }
    Py_DECREF(pending); Py_DECREF(leaves); free(h.v); Py_RETURN_NONE;
fail:
    Py_XDECREF(g); Py_XDECREF(pending); Py_XDECREF(leaves); free(h.v); return NULL;
}
static PyObject *vt_f_grad_mode(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {   /* grad_mode() -> bool; grad_mode(new) -> the old one */
    const int old = vt_grad_on; int k; (void)self; VA_NARGS(0, 1, "grad_mode(new)")
    if (cnt) { if ((k = PyObject_IsTrue(args[0])) < 0) return NULL; vt_grad_on = k; }
    return PyBool_FromLong(old);
}
static PyObject *vt_f_wrap(PyObject *self, PyObject *const *args, Py_ssize_t cnt) { (void)self; VA_NARGS(1, 2, "wrap(array, device='cpu')") return vt_wrap(Py_NewRef(args[0]), cnt > 1 ? args[1] : NULL); }
static PyObject *vt_f_setup(PyObject *self, PyObject *args) {              /* setup_tensor(Tensor, arith, into, func, getitem, setitem, matmul, fit, legacy, hooks, refresh, place) */
    PyObject *o[12]; int i; PyObject **to[] = {&vt_py.arith, &vt_py.into, &vt_py.func, &vt_py.getitem, &vt_py.setitem, &vt_py.matmul, &vt_py.fit, &vt_py.legacy, &vt_py.hooks, &vt_py.refresh, &vt_py.place}; (void)self;
    if (!PyArg_ParseTuple(args, "O!OOOOOOOOOOO", &PyType_Type, &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8], &o[9], &o[10], &o[11])) return NULL;
    if (!PyType_IsSubtype((PyTypeObject*)o[0], &vt_base_t)) { PyErr_SetString(PyExc_TypeError, "setup_tensor: a subclass of TensorBase is needed"); return NULL; }
    if (((PyTypeObject*)o[0])->tp_basicsize != vt_base_t.tp_basicsize) { PyErr_SetString(PyExc_TypeError, "setup_tensor: the class must not add slots"); return NULL; }
    Py_XSETREF(vt_py.cls, (PyTypeObject*)Py_NewRef(o[0])); vt_py.cls->tp_dealloc = (destructor)vt_dealloc;   /* spares the detour through subtype_dealloc */
    for (i = 0; i < 11; i++) Py_XSETREF(*to[i], Py_NewRef(o[i + 1]));
    Py_RETURN_NONE;
}
static PyObject *vt_f_own(PyObject *self, PyObject *t) {                   /* own(tensor): the tensor may now be written to. Its array is copied first if something else, like a node, holds it and no view shares its memory */
    va *a; PyObject *c, *s; (void)self;
    if (!VT_IS(t) || !vt_ready((vt*)t)) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "own: a tensor is needed"); return NULL; }
    a = (va*)((vt*)t)->data; if (!VA_IS(a)) Py_RETURN_NONE;
    s = a->buf ? a->buf : a->base;
    if (Py_REFCNT(a) > 1 && s && Py_REFCNT(s) == 1) { if (!(c = va_cast(a, a->code))) return NULL; Py_SETREF(((vt*)t)->data, c); }
    Py_RETURN_NONE;
}
static PyObject *vt_f_alone(PyObject *self, PyObject *t) {                 /* alone(tensor): whether nothing but the tensor refers to its array and memory */
    (void)self; return PyBool_FromLong(VT_IS(t) && ((vt*)t)->data && vt_alone(((vt*)t)->data));
}
static PyObject *vt_f_sole(PyObject *self, PyObject *a) {                  /* sole(array): whether no other array shares its memory */
    PyObject *s; (void)self; VA_ARRAY(a, "sole") s = va_store((va*)a); return PyBool_FromLong(s && Py_REFCNT(s) == 1);
}
static PyObject *vt_f_region(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {   /* region(array, key): the view array[key], also for a single element; None when the key has index arrays */
    Py_ssize_t n[VA_ND], st[VA_ND], off; int nd, k; (void)self; VA_NARGS(2, 2, "region(array, key)") VA_ARRAY(args[0], "region")
    if ((k = va_region((va*)args[0], args[1], &nd, n, st, &off)) < 0) return NULL;
    if (!k) Py_RETURN_NONE;
    return va_view((va*)args[0], nd, n, st, off);
}
static PyObject *vt_f_strided(PyObject *self, PyObject *const *args, Py_ssize_t cnt) {   /* strided(array, shape, steps, offset): a view of its storage */
    Py_ssize_t n[VA_ND], st[VA_ND], off, lo, hi; int nd, i; va *a; PyObject *s; (void)self; VA_NARGS(4, 4, "strided(array, shape, steps, offset)") VA_ARRAY(args[0], "strided") a = (va*)args[0];
    if ((nd = va_sizes(args + 1, 1, n)) < 0 || (i = va_sizes(args + 2, 1, st)) < 0) return NULL;
    off = PyLong_AsSsize_t(args[3]); if (off == -1 && PyErr_Occurred()) return NULL;
    if (i != nd) { PyErr_SetString(PyExc_ValueError, "strided: one step per axis is needed"); return NULL; }
    if (!(s = a->buf ? a->buf : a->base)) { PyErr_SetString(PyExc_ValueError, "strided: the array has no buffer"); return NULL; }
    for (lo = hi = off, i = 0; i < nd; i++) { if (n[i] < 0) { PyErr_SetString(PyExc_ValueError, "strided: negative size"); return NULL; } if (st[i] < 0) lo += (n[i]-1) * st[i]; else hi += (n[i]-1) * st[i]; }
    if (va_count(nd, n) && (lo < 0 || hi >= VA_N(s))) { PyErr_SetString(PyExc_ValueError, "strided: the view reaches beyond the storage"); return NULL; }
    return va_view(a, nd, n, st, off);
}
static PyObject *vt_f_folded(PyObject *self, PyObject *a) {                /* folded(array): whether several of its elements are one place in memory, as after expand */
    Py_ssize_t n[VA_ND], st[VA_ND], off; int nd; (void)self; VA_ARRAY(a, "folded")
    if (!((va*)a)->base) Py_RETURN_FALSE;
    if (va_region((va*)a, Py_Ellipsis, &nd, n, st, &off) < 0) return NULL;
    return PyBool_FromLong(va_folds(nd, n, st));
}
#define VT_METHODS {"folded", vt_f_folded, METH_O, "folded(array): whether several of its elements are one place in memory"}, {"own", vt_f_own, METH_O, "own(tensor): make sure that writing to the tensor changes no array something else holds"}, {"alone", vt_f_alone, METH_O, "alone(tensor)"}, {"sole", vt_f_sole, METH_O, "sole(array): whether no other array shares its memory"}, \
    VA_F("region", vt_f_region, "region(array, key): the view array[key], or None"), VA_F("strided", vt_f_strided, "strided(array, shape, steps, offset)"), VA_F("record", vt_f_record, "record(out, inputs, vjp, saved=(), view=False): a tensor that remembers how to pass its gradient on"), VA_F("node", vt_f_node, "node(inputs, vjp, fn)"), \
    VA_F("backward", vt_f_backward, "backward(tensors, gradients, retain, wanted)"), VA_F("grad_mode", vt_f_grad_mode, "whether operations are recorded; with an argument: set it and return the old value"), \
    VA_F("wrap", vt_f_wrap, "wrap(array, device='cpu'): a tensor around an array"), {"setup_tensor", vt_f_setup, METH_VARARGS, "register the Tensor class and its Python functions"},
static int vt_module(PyObject *m) {
    if (!(vt_py.cpu = PyUnicode_InternFromString("cpu")) || PyType_Ready(&vt_base_t) < 0 || PyType_Ready(&vn_t) < 0) return 0;
    return PyModule_AddObjectRef(m, "TensorBase", (PyObject*)&vt_base_t) == 0 && PyModule_AddObjectRef(m, "Node", (PyObject*)&vn_t) == 0;
}
#endif
