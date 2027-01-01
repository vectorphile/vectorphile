/* Stand-in for NumPy's npy_math.h: only the names the vendored random sources use. Part of vectorphile. */
#ifndef VP_NPY_MATH_H_
#define VP_NPY_MATH_H_
#include <math.h>
#include <limits.h>
#define npy_log1p log1p
#define npy_log1pf log1pf
#define npy_expm1 expm1
#define npy_isnan isnan
#define NPY_NAN ((double)NAN)
#endif
