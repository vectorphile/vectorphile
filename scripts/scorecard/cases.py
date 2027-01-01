"""What the scorecard compares and times. Every case is evaluated twice, once with the original library and once with vectorphile.

In the expressions `np` is NumPy or vectorphile.numpy, `sp` is SciPy or vectorphile.scipy; X, Y, A, ... come from INPUTS.
Changing a case changes the score, so any change here needs a new RUBRIC number in scorecard.py."""

INPUTS = dict(x=[0.3, -1.2, 2.5, 0.0, 4.1, -0.7], y=[1.1, 0.4, -2.2, 3.0, 0.9, 1.7], i=[3, 1, 4, 1, 5, 9, 2, 6], A=[[4., 1., 2.], [1., 3., 0.], [2., 0., 5.]], B=[[1., 2.], [3., 4.], [5., 6.5]],
              z=[1 + 2j, -0.5j, 3 - 1j], p=[0.1, 0.25, 0.5, 0.9], t=[0.5, 1.0, 2.0, 3.5], T=[[[1., 2., 3.], [4., 5., 6.]], [[7., 8., 9.], [1., 0., 2.]]])

CORRECT = {
    'numpy': '''np.sort(x) | np.argsort(x) | np.cumsum(y) | np.diff(x, 2) | np.percentile(x, [10, 50, 90]) | np.std(x, ddof=1) | np.var(T, axis=(0, 2)) | np.mean(T, axis=1, keepdims=True) | np.unique(i, return_counts=True)
        | np.bincount(i) | np.histogram(x, 4) | np.interp([0.5, 1.5], [0, 1, 2], [3, 1, 4]) | np.convolve(x, y) | np.outer(x, y) | np.kron(A, B) | np.einsum('ij,jk->ik', A, B) | np.tensordot(T, A, 1) | np.where(x > 0, x, y)
        | np.clip(x, -1, 1) | np.round(x * 1.37, 1) | np.floor_divide(i, 4) | np.mod(-i, 4) | np.linalg.inv(A) | np.linalg.det(A) | np.linalg.solve(A, B) | np.linalg.eigvalsh(A) | np.linalg.norm(B, 2) | np.linalg.svd(B, compute_uv=False)
        | np.linalg.matrix_rank(A) | np.linalg.pinv(B) | np.linalg.cholesky(A) | np.linalg.matrix_power(A, 3) | np.fft.fft(x) | np.fft.rfft(y) | np.fft.fft2(A) | np.roll(T, 1, axis=2) | np.pad(A, 1, mode='reflect') | np.rot90(A)
        | np.median(T, axis=0) | np.cov(x, y) | np.corrcoef(x, y) | np.searchsorted(np.sort(x), 1.0) | np.sqrt(z) | np.log(z) | np.angle(z) | np.triu(A) | np.nanmean([1, np.nan, 3]) | np.gradient(y) | np.trapezoid(y, x)
        | np.cross([1, 2, 3], [4, 5, 7]) | np.polyfit(x, y, 2) | np.roots([1, -6, 11, -6]) | np.lexsort((i, i[::-1])) | np.take_along_axis(A, np.argsort(A, axis=1), axis=1) | np.array_repr(np.array(x)) | np.array2string(A, precision=2)
        | np.polynomial.chebyshev.chebfit(x, y, 3) | np.polynomial.Polynomial([1, 2, 3])(x) | np.polynomial.legendre.leggauss(5) | np.char.upper(['ab', 'c']) | np.strings.find(['abc', 'b'], 'b') | np.ma.masked_less(x, 0).mean()
        | np.datetime64('2024-02-29') + np.timedelta64(1, 'D') | np.busday_count('2024-01-01', '2024-02-01') | np.random.Generator(np.random.PCG64(1)).random(3) | np.random.RandomState(3).randn(4) | np.random.default_rng(7).integers(0, 100, 5)
        | np.array([(1, 2.5)], dtype=[('a', 'i4'), ('b', 'f8')])['b'] | np.matrix([[1, 2], [3, 4]]) * np.matrix([[1], [1]]) | np.add.reduceat(i, [0, 3, 5]) | np.float32(0.1) + np.float32(0.2)''',
    'scipy': '''sp.special.gamma(t) | sp.special.erf(x) | sp.special.jv(1.5, t) | sp.special.betainc(2, 3, p) | sp.special.ellipk(p) | sp.special.zeta(t + 1) | sp.special.digamma(t) | sp.special.hyp2f1(1, 2, 3, p) | sp.special.airy(x)
        | sp.special.struve(1, t) | sp.special.fresnel(t) | sp.special.sici(t) | sp.special.spence(t) | sp.special.pdtr(3, t) | sp.special.gdtr(1, 2, t) | sp.special.elliprf(1, 2, t) | sp.special.kelvin(t) | sp.special.wofz(z)
        | sp.special.jn_zeros(1, 3) | sp.special.eval_jacobi(3, 1, 2, p) | sp.special.roots_jacobi(4, 0.5, 1) | sp.special.mathieu_a(2, t) | sp.special.pro_cv(1, 2, t) | sp.linalg.expm(A) | sp.linalg.lu(A) | sp.linalg.schur(A)[0] | sp.linalg.sqrtm(A)
        | sp.linalg.solve_toeplitz([4, 1, 0], [1, 2, 3]) | sp.stats.norm.ppf(p) | sp.stats.t.cdf(x, 5) | sp.stats.gamma.pdf(t, 2) | sp.stats.ttest_ind(x, y) | sp.stats.pearsonr(x, y) | sp.stats.spearmanr(x, y) | sp.stats.ks_2samp(x, y)
        | sp.stats.linregress(x, y) | sp.stats.shapiro(x) | sp.stats.gaussian_kde(x)(y) | sp.optimize.brentq(lambda v: v ** 3 - 2, 0, 2) | sp.optimize.minimize(lambda v: (v[0] - 1) ** 2 + v[1] ** 2, [3., 4.], method='BFGS', tol=1e-9).fun
        | sp.optimize.linprog([1, 2], A_ub=[[-1, -1]], b_ub=[-3]).fun | sp.optimize.least_squares(lambda v: [v[0] - 2, v[1] + 1], [0., 0.]).x | sp.optimize.quadratic_assignment(A, A).fun | sp.integrate.quad(lambda v: v ** 2, 0, 3)
        | sp.integrate.solve_ivp(lambda s, v: -v, (0, 2), [1.0]).y | sp.integrate.simpson(y, x=np.sort(x)) | sp.integrate.tanhsinh(lambda v: v ** 2, 0, 1).integral | sp.interpolate.CubicSpline(np.sort(x), y)([0.1, 2.0])
        | sp.interpolate.make_interp_spline(np.sort(x), y)(1.0) | sp.interpolate.RBFInterpolator(B, [1., 2., 3.])([[2., 3.]]) | sp.signal.butter(4, 0.3) | sp.signal.lfilter([1, 0.5], [1, -0.3], x) | sp.signal.welch(x, nperseg=4)
        | sp.signal.find_peaks(y) | sp.fft.dct(x) | sp.ndimage.gaussian_filter(A, 1.0) | sp.ndimage.label(A > 0) | sp.ndimage.zoom(A, 2) | sp.spatial.distance.cdist(A, A, 'cosine') | sp.spatial.KDTree(A).query([1., 1., 1.])
        | sp.spatial.ConvexHull(B).volume | sp.sparse.csr_array(A).dot(x[:3]) | sp.sparse.linalg.spsolve(sp.sparse.csc_array(A), x[:3]) | sp.sparse.csgraph.dijkstra(sp.sparse.csr_array(A)) | sp.cluster.hierarchy.linkage(A, 'ward')
        | sp.constants.convert_temperature(x, 'C', 'F') | sp.constants.value('electron mass')'''}

# name: (set-up, statement); r is a seeded generator of the original library, its arrays are converted for vectorphile with np.array(list)
SPEED = {
    'numpy': {'matrix product 512': ('a = arr((512, 512))', 'a @ a'), 'sine of a million': ('a = arr(1000000)', 'np.sin(a)'), 'sort a million': ('a = arr(1000000)', 'np.sort(a)'), 'sum along an axis': ('a = arr((1000, 1000))', 'a.sum(axis=0)'),
              'fft 2**18': ('a = arr(262144)', 'np.fft.fft(a)'), 'solve 300': ('a = arr((300, 300)); b = arr(300)', 'np.linalg.solve(a, b)'), 'svd 200': ('a = arr((200, 200))', 'np.linalg.svd(a)'), 'mask': ('a = arr(1000000)', 'a[a > 0]'),
              'broadcast add': ('a = arr((1000, 1000)); b = arr(1000)', 'a + b'), 'small add': ('a = arr(10)', 'a + a')},
    'scipy': {'linkage 1000': ('a = arr((1000, 4))', "sp.cluster.hierarchy.linkage(a, 'ward')"), 'median filter': ('a = arr((500, 500))', 'sp.ndimage.median_filter(a, 5)'), 'gaussian filter': ('a = arr((1000, 1000))', 'sp.ndimage.gaussian_filter(a, 2.0)'),
              'iir filter': ('a = arr(1000000); b, c = sp.signal.butter(4, 0.2)', 'sp.signal.lfilter(b, c, a)'), 'cdist': ('a = arr((1000, 8))', 'sp.spatial.distance.cdist(a, a)'), 'tree query': ('a = arr((20000, 3)); k = sp.spatial.KDTree(a)', 'k.query(a, k=4)'),
              'sparse product': ('a = sp.sparse.random(20000, 20000, 0.002, format="csr", random_state=0); b = arr(20000)', 'a @ b'), 'sparse LU': ('n = 10000; a = sp.sparse.diags_array([[-1.] * (n - 100), [-1.] * (n - 1), [4.1] * n, [-1.] * (n - 1), [-1.] * (n - 100)], offsets=[-100, -1, 0, 1, 100], format="csc"); b = arr(n)', 'sp.sparse.linalg.spsolve(a, b)'),
              'eigs': ('a = sp.sparse.diags_array([[1.] * 1999, [float(q % 97) for q in range(2000)], [0.5] * 1999], offsets=[-1, 0, 1], format="csr")', 'sp.sparse.linalg.eigs(a, k=4, return_eigenvectors=False)'), 'matrix exponential': ('a = arr((200, 200)) * 0.1', 'sp.linalg.expm(a)'),
              'incomplete gamma': ('a = abs(arr(200000)) + 0.1', 'sp.special.gammainc(2.5, a)'), 'spline': ('a = np.linspace(0, 1, 20000); b = arr(20000)', 'sp.interpolate.make_interp_spline(a, b)')}}
