/* Stand-in for NumPy's npy_common.h: only the names the vendored random sources use. Part of vectorphile. */
#ifndef VP_NPY_COMMON_H_
#define VP_NPY_COMMON_H_
#include <Python.h>
#include <stdint.h>
typedef Py_ssize_t npy_intp;
typedef unsigned char npy_bool;
typedef uint8_t npy_uint8;
typedef uint16_t npy_uint16;
typedef uint32_t npy_uint32;
typedef uint64_t npy_uint64;
typedef int64_t npy_int64;
#endif
