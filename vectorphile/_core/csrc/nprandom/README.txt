NumPy random distributions (vendored)
=====================================

The C files in this folder come unchanged from NumPy v2.6.0
(https://github.com/numpy/numpy, numpy/random/src/distributions, numpy/random/src/legacy and
numpy/_core/include/numpy/random). They are here so that vectorphile's
np.random produces the very same numbers as NumPy for the same seed:
that needs the same operations in the same order, not just the same
mathematics.

  distributions.c, legacy-distributions.c, random_hypergeometric.c,
  logfactorial.c, logfactorial.h, ziggurat_constants.h,
  numpy/random/distributions.h, numpy/random/bitgen.h,
  include/legacy-distributions.h

They are distributed under NumPy's BSD 3-Clause licence: see LICENSE.txt.

numpy/npy_common.h and numpy/npy_math.h are small stand-ins written for
vectorphile. They give the files above the few type and function names
they use, so nothing from a NumPy installation is needed to build.

The bit generators (MT19937, PCG64, PCG64DXSM, SFC64, Philox), the seed
sequence and the Python interface are vectorphile's own code: see
../vp_rng.c and vectorphile/numpy/_random.py.
