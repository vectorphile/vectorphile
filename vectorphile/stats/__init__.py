"""Statistical functions — pure Python, no external dependencies."""
import math
import array as _array_mod
from typing import Optional, Tuple, List
from vectorphile.core.tensor import Tensor
from vectorphile._core.ndarray import NDArray as _NDArray

try:
    import vectorphile._core._vp_core as _C
    _zscore_f32 = getattr(_C, 'zscore_f32', None)
    _moments_f32 = getattr(_C, 'moments_f32', None)
    _pearsonr_f32 = getattr(_C, 'pearsonr_f32', None)
    _rank_f32_c = getattr(_C, 'rank_f32', None)
except Exception:
    _zscore_f32 = None
    _moments_f32 = None
    _pearsonr_f32 = None
    _rank_f32_c = None


def _get_buf_bytes(nd):
    """Get buffer from NDArray — returns any buffer-protocol object (no copy)."""
    buf = nd._get_buf() if hasattr(nd, '_get_buf') else nd._buf
    return buf  # array.array/bytearray/memoryview all support buffer protocol


def _make_from_buf(ba, shape):
    """Create Tensor from bytearray of float32."""
    n = 1
    for s in shape: n *= s
    arr = _array_mod.array('f')
    arr.frombytes(ba[:n*4])
    from vectorphile._core.ndarray import NDArray as _ND
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i+1] * shape[i+1]
    nd = _ND(arr, tuple(shape), tuple(strides), 'float32', 0, True)
    return Tensor(nd)


def _flat(x: Tensor) -> List[float]:
    if hasattr(x, '_data'):
        d = x._data
        if hasattr(d, 'to_flat_list'):
            return [float(v) for v in d.to_flat_list()]
        if hasattr(d, 'flatten'):
            return [float(v) for v in d.flatten().tolist()]
        if hasattr(d, 'tolist'):
            vals = d.tolist()
            out = []
            def _r(v):
                if isinstance(v, (list, tuple)):
                    for x in v: _r(x)
                else:
                    out.append(float(v))
            _r(vals)
            return out
    if hasattr(x, 'to_flat_list'):
        return [float(v) for v in x.to_flat_list()]
    return [float(v) for v in x]


def _percentile_val(vals: List[float], q: float) -> float:
    s = sorted(vals)
    n = len(s)
    idx = q / 100.0 * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def _mean_val(vals: List[float]) -> float:
    return sum(vals) / max(len(vals), 1)


def _std_val(vals: List[float], ddof: int = 1) -> float:
    n = len(vals)
    if n <= ddof:
        return 0.0
    mu = _mean_val(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - ddof))


def _var_val(vals: List[float], ddof: int = 1) -> float:
    n = len(vals)
    if n <= ddof:
        return 0.0
    mu = _mean_val(vals)
    return sum((v - mu) ** 2 for v in vals) / (n - ddof)


def _from_list(vals) -> Tensor:
    from vectorphile._core.ndarray import array as nd_array
    return Tensor(nd_array(vals))


def _vp_mean_float(x) -> float:
    import vectorphile as vp
    m = vp.mean(x)
    return float(m) if isinstance(m, (float, int)) else float(_flat(m)[0])


def _vp_std_float(x) -> float:
    import vectorphile as vp
    s = vp.std(x)
    return float(s) if isinstance(s, (float, int)) else float(_flat(s)[0])


def mean(x: Tensor, dim=None, keepdim=False) -> Tensor:
    vals = _flat(x)
    if dim is None:
        return _from_list([_mean_val(vals)])
    # Fallback: delegate to data if possible
    if hasattr(x, '_data') and hasattr(x._data, 'mean'):
        return Tensor(x._data.mean(axis=dim, keepdims=keepdim))
    return _from_list([_mean_val(vals)])


def median(x: Tensor, dim=None) -> Tensor:
    vals = sorted(_flat(x))
    n = len(vals)
    if n == 0:
        return _from_list([0.0])
    m = vals[n // 2] if n % 2 == 1 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
    return _from_list([m])


def std(x: Tensor, dim=None, keepdim=False, ddof=1) -> Tensor:
    vals = _flat(x)
    if dim is None:
        return _from_list([_std_val(vals, ddof)])
    if hasattr(x, '_data') and hasattr(x._data, 'std'):
        return Tensor(x._data.std(axis=dim, keepdims=keepdim, ddof=ddof))
    return _from_list([_std_val(vals, ddof)])


def var(x: Tensor, dim=None, keepdim=False, ddof=1) -> Tensor:
    vals = _flat(x)
    if dim is None:
        return _from_list([_var_val(vals, ddof)])
    if hasattr(x, '_data') and hasattr(x._data, 'var'):
        return Tensor(x._data.var(axis=dim, keepdims=keepdim, ddof=ddof))
    return _from_list([_var_val(vals, ddof)])


def corr(x: Tensor, y: Tensor) -> float:
    xnd = x._data if isinstance(x, Tensor) else x
    ynd = y._data if isinstance(y, Tensor) else y
    nx = 1
    for s in xnd.shape: nx *= s
    n = nx
    if n == 0:
        return 0.0
    if _pearsonr_f32 is not None:
        try:
            xbuf = _get_buf_bytes(xnd)
            ybuf = _get_buf_bytes(ynd)
            if xbuf is not None and ybuf is not None:
                r, cov, sx, sy = _pearsonr_f32(xbuf, ybuf, n)
                return float(r)
        except Exception:
            pass
    mx = _vp_mean_float(x)
    my = _vp_mean_float(y)
    dx = xnd - mx
    dy = ynd - my
    cov_v = _vp_mean_float(Tensor(dx * dy)) * n / max(n - 1, 1)
    sx = _vp_std_float(x)
    sy = _vp_std_float(y)
    return float(cov_v / (sx * sy)) if sx * sy > 0 else 0.0


def cov(x: Tensor, rowvar=True, ddof=1) -> Tensor:
    vals = _flat(x)
    if hasattr(x, '_data') and hasattr(x._data, 'shape') and len(x._data.shape) == 2:
        n, p = x._data.shape
        rows = [[_flat(x)[i * p + j] for j in range(p)] for i in range(n)]
        if not rowvar:
            rows = [[rows[i][j] for i in range(n)] for j in range(p)]
        k = len(rows)
        means = [_mean_val(r) for r in rows]
        cm = []
        for i in range(k):
            row = []
            for j in range(k):
                n2 = min(len(rows[i]), len(rows[j]))
                c = sum((rows[i][t] - means[i]) * (rows[j][t] - means[j]) for t in range(n2)) / max(n2 - ddof, 1)
                row.append(c)
            cm.append(row)
        from vectorphile._core.ndarray import array as nd_array
        return Tensor(nd_array(cm))
    v = _var_val(vals, ddof)
    return _from_list([v])


def zscore(x: Tensor, dim=None) -> Tensor:
    nd = x._data if isinstance(x, Tensor) else x
    if _zscore_f32 is not None:
        try:
            src_buf = _get_buf_bytes(nd)
            if src_buf is not None:
                import array as _ar2
                n_elem = 1
                for s in nd.shape: n_elem *= s
                dst_buf = bytearray(n_elem * 4)
                _zscore_f32(src_buf, dst_buf, 1e-12)
                return _make_from_buf(dst_buf, nd.shape)
        except Exception:
            pass
    mu_v = _vp_mean_float(x)
    sigma_v = _vp_std_float(x) + 1e-12
    out_nd = (nd - mu_v) * (1.0 / sigma_v)
    return Tensor(out_nd)


def percentile(x: Tensor, q, dim=None) -> Tensor:
    vals = _flat(x)
    if isinstance(q, (list, tuple)):
        return _from_list([_percentile_val(vals, qi) for qi in q])
    return _from_list([_percentile_val(vals, float(q))])



def _vp_std_float(x) -> float:
    import vectorphile as vp
    s = vp.std(x)
    return float(s) if isinstance(s, float) else float(_flat(s)[0])


def kurtosis(x: Tensor) -> float:
    nd = x._data if isinstance(x, Tensor) else x
    n = 1
    for s in nd.shape: n *= s
    if n < 4:
        return 0.0
    mu_v = _vp_mean_float(x)
    if _moments_f32 is not None:
        try:
            src_buf = _get_buf_bytes(nd)
            if src_buf is not None:
                m2, m3, m4 = _moments_f32(src_buf, n, mu_v)
                s_v = math.sqrt(m2) if m2 > 0 else 0.0
                return float(m4 / (s_v ** 4) - 3.0) if s_v > 0 else 0.0
        except Exception:
            pass
    s_v = _vp_std_float(x)
    if s_v == 0:
        return 0.0
    diff = nd - mu_v
    diff2 = diff * diff
    m4_v = _vp_mean_float(Tensor(diff2 * diff2))
    return float(m4_v / (s_v ** 4) - 3.0)


def skewness(x: Tensor) -> float:
    nd = x._data if isinstance(x, Tensor) else x
    n = 1
    for s in nd.shape: n *= s
    if n < 3:
        return 0.0
    mu_v = _vp_mean_float(x)
    if _moments_f32 is not None:
        try:
            src_buf = _get_buf_bytes(nd)
            if src_buf is not None:
                m2, m3, m4 = _moments_f32(src_buf, n, mu_v)
                s_v = math.sqrt(m2) if m2 > 0 else 0.0
                return float(m3 / (s_v ** 3)) if s_v > 0 else 0.0
        except Exception:
            pass
    s_v = _vp_std_float(x)
    if s_v == 0:
        return 0.0
    diff = nd - mu_v
    diff2 = diff * diff
    m3_v = _vp_mean_float(Tensor(diff2 * diff))
    return float(m3_v / (s_v ** 3))


def pearsonr(x: Tensor, y: Tensor) -> Tuple[float, float]:
    r = corr(x, y)
    xnd = x._data if isinstance(x, Tensor) else x
    if hasattr(xnd, 'shape'):
        n = 1
        for s in xnd.shape: n *= s
    else:
        n = len(_flat(x))
    if abs(r) >= 1.0 or n < 3:
        return r, 0.0
    t = r * math.sqrt(n - 2) / math.sqrt(1 - r ** 2 + 1e-12)
    # Approximate two-tailed p-value using normal approximation
    z = abs(t) / math.sqrt(1 + t ** 2 / (n - 2))
    p = 2 * (1 - _normal_cdf(abs(t)))
    return r, p


def _normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _rank_fast(nd) -> bytearray:
    """Rank an NDArray's values, returns float32 ranks as bytearray."""
    import array as _ar
    buf = _get_buf_bytes(nd)
    if buf is not None:
        n = len(buf) // 4
    else:
        vals_list = nd.to_flat_list() if hasattr(nd, 'to_flat_list') else list(nd)
        buf = bytearray(_ar.array('f', vals_list).tobytes())
        n = len(buf) // 4
    # C fast path: qsort-based rank
    if _rank_f32_c is not None:
        try:
            return bytearray(_rank_f32_c(buf, n))
        except Exception:
            pass
    # Python fallback
    vals_arr = _ar.array('f')
    vals_arr.frombytes(bytes(buf[:n*4]))
    order = sorted(range(n), key=lambda i: vals_arr[i])
    ranks = _ar.array('f', bytes(n * 4))
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals_arr[order[j]] == vals_arr[order[i]]:
            j += 1
        avg_rank = (i + j - 1) * 0.5 + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return bytearray(ranks.tobytes())


def spearmanr(x: Tensor, y: Tensor) -> Tuple[float, float]:
    xnd = x._data if isinstance(x, Tensor) else x
    ynd = y._data if isinstance(y, Tensor) else y
    n = 1
    for s in xnd.shape: n *= s
    if n == 0:
        return 0.0, 1.0
    # Rank both arrays, get bytearray buffers
    xr_buf = _rank_fast(xnd)
    yr_buf = _rank_fast(ynd)
    # Use C pearsonr on rank buffers
    if _pearsonr_f32 is not None:
        try:
            r, cov, sx, sy = _pearsonr_f32(xr_buf, yr_buf, n)
            r = float(r)
            p = 2 * (1 - _normal_cdf(abs(r * math.sqrt(n - 2) / math.sqrt(1 - r ** 2 + 1e-12))))
            return r, p
        except Exception:
            pass
    # Fallback: build Tensors from rank buffers
    import array as _ar2
    xr_arr = _ar2.array('f'); xr_arr.frombytes(bytes(xr_buf))
    yr_arr = _ar2.array('f'); yr_arr.frombytes(bytes(yr_buf))
    xrt = _from_list(list(xr_arr)); yrt = _from_list(list(yr_arr))
    r = corr(xrt, yrt)
    p = 2 * (1 - _normal_cdf(abs(r * math.sqrt(n - 2) / math.sqrt(1 - r ** 2 + 1e-12))))
    return r, p


def t_test(x: Tensor, y: Optional[Tensor] = None, popmean: float = 0.0):
    xv = _flat(x)
    n = len(xv)
    mu = _mean_val(xv)
    s = _std_val(xv)
    if y is None:
        # one-sample
        t = (mu - popmean) / (s / math.sqrt(n) + 1e-12)
        p = 2 * (1 - _normal_cdf(abs(t)))
        return t, p
    yv = _flat(y)
    ny = len(yv)
    muy = _mean_val(yv)
    sy = _std_val(yv)
    se = math.sqrt(s**2 / n + sy**2 / ny + 1e-12)
    t = (mu - muy) / se
    p = 2 * (1 - _normal_cdf(abs(t)))
    return t, p


def chi2_test(observed: Tensor, expected: Optional[Tensor] = None):
    obs = _flat(observed)
    if expected is not None:
        exp = _flat(expected)
    else:
        mean_obs = _mean_val(obs)
        exp = [mean_obs] * len(obs)
    chi2 = sum((o - e) ** 2 / max(e, 1e-10) for o, e in zip(obs, exp))
    df = len(obs) - 1
    # Approximate p-value using chi2 CDF (simple survival function)
    # For now return statistic and df
    return chi2, df


def anova(*groups: Tensor):
    group_vals = [_flat(g) for g in groups]
    k = len(group_vals)
    all_vals = [v for g in group_vals for v in g]
    n = len(all_vals)
    grand_mean = _mean_val(all_vals)
    # Between-group sum of squares
    ss_between = sum(len(g) * (_mean_val(g) - grand_mean) ** 2 for g in group_vals)
    ss_within = sum(sum((v - _mean_val(g)) ** 2 for v in g) for g in group_vals)
    df_between = k - 1
    df_within = n - k
    ms_between = ss_between / max(df_between, 1)
    ms_within = ss_within / max(df_within, 1)
    f = ms_between / max(ms_within, 1e-10)
    # Approximate p-value
    p = 1.0 - _normal_cdf(f)
    return f, p


def histogram(x: Tensor, bins=10, range=None) -> Tuple[Tensor, Tensor]:
    vals = _flat(x)
    if range is not None:
        lo, hi = range
    else:
        lo, hi = min(vals), max(vals)
    if lo == hi:
        hi = lo + 1
    bin_width = (hi - lo) / bins
    counts = [0.0] * bins
    for v in vals:
        idx = int((v - lo) / bin_width)
        idx = min(idx, bins - 1)
        if lo <= v <= hi:
            counts[idx] += 1.0
    edges = [lo + i * bin_width for i in range(bins + 1)]
    return _from_list(counts), _from_list(edges)


def cumulative_distribution(x: Tensor) -> Tuple[Tensor, Tensor]:
    vals = sorted(_flat(x))
    n = len(vals)
    cdf = [(i + 1) / n for i in range(n)]
    return _from_list(vals), _from_list(cdf)


def mode(x: Tensor) -> Tensor:
    vals = _flat(x)
    counts: dict = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts, key=counts.get)
    return _from_list([best])


def describe(x: Tensor) -> dict:
    vals = _flat(x)
    return {
        'count': len(vals),
        'mean': _mean_val(vals),
        'std': _std_val(vals, ddof=1),
        'min': min(vals) if vals else 0.0,
        '25%': _percentile_val(vals, 25),
        '50%': _percentile_val(vals, 50),
        '75%': _percentile_val(vals, 75),
        'max': max(vals) if vals else 0.0,
    }


def mannwhitneyu(x: Tensor, y: Tensor, alternative: str = 'two-sided'):
    """Mann-Whitney U test (non-parametric, two-sample)."""
    xv = sorted(_flat(x))
    yv = sorted(_flat(y))
    n1, n2 = len(xv), len(yv)
    combined = sorted([(v, 0) for v in xv] + [(v, 1) for v in yv])
    # Rank with midpoint tie handling
    ranks = [0.0] * (n1 + n2)
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    r1 = sum(ranks[k] for k, (_, g) in enumerate(combined) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)
    # Normal approximation for large samples
    mu_u = n1 * n2 / 2.0
    sigma_u = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0) + 1e-10
    z = (u_stat - mu_u) / sigma_u
    from vectorphile.special import ndtr
    p_one = ndtr(z)
    if alternative == 'two-sided':
        p = 2.0 * min(p_one, 1 - p_one)
    elif alternative == 'less':
        p = p_one
    else:
        p = 1.0 - p_one
    return u_stat, float(p)


def ks_test(x: Tensor, y=None, cdf=None):
    """Kolmogorov-Smirnov test (one-sample vs CDF, or two-sample)."""
    xv = sorted(_flat(x))
    n = len(xv)
    if y is None and cdf is None:
        # one-sample vs standard normal
        from vectorphile.special import ndtr
        cdf_fn = lambda v: ndtr(v)
    elif cdf is not None:
        cdf_fn = cdf
    else:
        # two-sample KS
        yv = sorted(_flat(y))
        n2 = len(yv)
        combined = sorted(xv + yv)
        d = 0.0
        for v in combined:
            ecdf1 = sum(1 for xi in xv if xi <= v) / n
            ecdf2 = sum(1 for yi in yv if yi <= v) / n2
            d = max(d, abs(ecdf1 - ecdf2))
        en = math.sqrt(n * n2 / (n + n2))
        # Approximate p-value
        p = math.exp(-2 * (en * d) ** 2)
        return d, float(p)
    d = 0.0
    for i, v in enumerate(xv):
        ecdf = (i + 1) / n
        d = max(d, abs(ecdf - cdf_fn(v)))
    en = math.sqrt(n)
    p = math.exp(-2 * (en * d) ** 2)
    return d, float(p)


def f_test(x: Tensor, y: Tensor):
    """F-test for equality of variances (Levene approximation)."""
    xv, yv = _flat(x), _flat(y)
    n1, n2 = len(xv), len(yv)
    v1 = _var_val(xv, ddof=1)
    v2 = _var_val(yv, ddof=1)
    if v2 < 1e-15:
        return float('inf'), 0.0
    f = v1 / v2
    # Approximate p-value via log-normal or F-dist (normal approx for large n)
    df1, df2 = n1 - 1, n2 - 1
    # Simple two-sided approximation
    log_f = math.log(max(f, 1e-10))
    p = min(1.0, 2.0 * math.exp(-0.5 * log_f ** 2 * min(df1, df2) / 4))
    return float(f), float(p)


def wilcoxon(x: Tensor, y: Optional[Tensor] = None, alternative: str = 'two-sided'):
    """Wilcoxon signed-rank test.

    Parameters
    ----------
    x : Tensor
        First sample (or differences if y is None).
    y : Tensor, optional
        Second sample. If provided, computes x - y.
    alternative : str
        'two-sided', 'greater', or 'less'.

    Returns
    -------
    statistic, p-value
    """
    xv = _flat(x)
    if y is not None:
        yv = _flat(y)
        diffs = [a - b for a, b in zip(xv, yv)]
    else:
        diffs = xv
    # Remove zeros
    diffs = [d for d in diffs if d != 0.0]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0
    # Rank by absolute value
    abs_diffs = [abs(d) for d in diffs]
    order = sorted(range(n), key=lambda i: abs_diffs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and abs_diffs[order[j]] == abs_diffs[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    # W+ = sum of positive ranks, W- = sum of negative ranks
    w_plus = sum(ranks[i] for i in range(n) if diffs[i] > 0)
    w_minus = sum(ranks[i] for i in range(n) if diffs[i] < 0)
    w = w_plus if alternative != 'less' else w_minus
    # Normal approximation
    mu_w = n * (n + 1) / 4.0
    sigma_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sigma_w < 1e-10:
        return float(min(w_plus, w_minus)), 1.0
    z = (w - mu_w) / sigma_w
    p = 1.0 - _normal_cdf(abs(z))
    if alternative == 'two-sided':
        p = min(1.0, 2.0 * p)
    return float(min(w_plus, w_minus)), float(p)


def binomtest(k: int, n: int, p: float = 0.5, alternative: str = 'two-sided'):
    """Binomial test.

    Parameters
    ----------
    k : int
        Number of successes.
    n : int
        Number of trials.
    p : float
        Hypothesized probability of success.
    alternative : str
        'two-sided', 'greater', or 'less'.

    Returns
    -------
    p-value (float)
    """
    # Exact binomial using log-factorial for numerical stability
    def _log_binom(n_, k_):
        return math.lgamma(n_ + 1) - math.lgamma(k_ + 1) - math.lgamma(n_ - k_ + 1)
    def _binom_pmf(n_, k_, p_):
        if k_ < 0 or k_ > n_:
            return 0.0
        log_p = _log_binom(n_, k_) + k_ * math.log(max(p_, 1e-300)) + (n_ - k_) * math.log(max(1 - p_, 1e-300))
        return math.exp(log_p)
    p_obs = _binom_pmf(n, k, p)
    if alternative == 'less':
        return float(sum(_binom_pmf(n, j, p) for j in range(k + 1)))
    if alternative == 'greater':
        return float(sum(_binom_pmf(n, j, p) for j in range(k, n + 1)))
    # Two-sided: sum all pmf values <= p_obs
    return float(min(1.0, sum(_binom_pmf(n, j, p) for j in range(n + 1) if _binom_pmf(n, j, p) <= p_obs + 1e-10)))


def levene(*groups, center: str = 'median') -> Tuple[float, float]:
    """Levene's test for equality of variances."""
    k = len(groups)
    all_flat = [_flat(g) for g in groups]
    ns = [len(g) for g in all_flat]
    N = sum(ns)
    if center == 'median':
        centrals = [sorted(g)[len(g) // 2] for g in all_flat]
    elif center == 'trimmed':
        centrals = [sum(sorted(g)[len(g)//4: 3*len(g)//4]) / max(1, len(g)//2) for g in all_flat]
    else:
        centrals = [sum(g) / len(g) for g in all_flat]
    Z = [[abs(x - c) for x in g] for g, c in zip(all_flat, centrals)]
    grand_mean = sum(sum(z) for z in Z) / N
    group_means = [sum(z) / len(z) for z in Z]
    ss_between = sum(ns[i] * (group_means[i] - grand_mean) ** 2 for i in range(k))
    ss_within = sum(sum((z - group_means[i]) ** 2 for z in Z[i]) for i in range(k))
    df1, df2 = k - 1, N - k
    if ss_within == 0:
        return float('inf'), 0.0
    W = (ss_between / df1) / (ss_within / df2)
    # F-distribution p-value approximation using beta function
    try:
        x = df1 * W / (df1 * W + df2)
        from vectorphile.special import betainc
        p = 1.0 - betainc(df1 / 2, df2 / 2, x)
    except Exception:
        p = float('nan')
    return float(W), float(p)


def bartlett(*groups) -> Tuple[float, float]:
    """Bartlett's test for homogeneity of variances (assumes normality)."""
    k = len(groups)
    all_flat = [_flat(g) for g in groups]
    ns = [len(g) for g in all_flat]
    N = sum(ns)
    vars_ = []
    for g in all_flat:
        m = sum(g) / len(g)
        vars_.append(sum((x - m) ** 2 for x in g) / (len(g) - 1) if len(g) > 1 else 0.0)
    sp2 = sum((ns[i] - 1) * vars_[i] for i in range(k)) / (N - k)
    if sp2 == 0:
        return float('inf'), 0.0
    ln_sp2 = math.log(sp2)
    numerator = (N - k) * ln_sp2 - sum((ns[i] - 1) * math.log(max(vars_[i], 1e-300)) for i in range(k))
    denom = 1 + (sum(1 / (ns[i] - 1) for i in range(k)) - 1 / (N - k)) / (3 * (k - 1))
    T = numerator / denom
    # Chi-squared approximation with df = k-1
    df = k - 1
    try:
        from vectorphile.special import gammainc
        p = 1.0 - gammainc(df / 2, T / 2)
    except Exception:
        p = float('nan')
    return float(T), float(p)


def kruskal(*groups) -> Tuple[float, float]:
    """Kruskal-Wallis H-test (non-parametric one-way ANOVA)."""
    k = len(groups)
    all_flat = [_flat(g) for g in groups]
    ns = [len(g) for g in all_flat]
    N = sum(ns)
    all_vals = [(v, i) for i, g in enumerate(all_flat) for v in g]
    all_vals.sort(key=lambda x: x[0])
    # Assign ranks with midpoint tie-breaking
    ranks = [0.0] * len(all_vals)
    i = 0
    while i < len(all_vals):
        j = i
        while j < len(all_vals) - 1 and all_vals[j + 1][0] == all_vals[j][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for idx in range(i, j + 1):
            ranks[idx] = avg_rank
        i = j + 1
    group_rank_sums = [0.0] * k
    for idx, (v, gi) in enumerate(all_vals):
        group_rank_sums[gi] += ranks[idx]
    H = 12 / (N * (N + 1)) * sum(group_rank_sums[i] ** 2 / ns[i] for i in range(k)) - 3 * (N + 1)
    df = k - 1
    try:
        from vectorphile.special import gammainc
        p = 1.0 - gammainc(df / 2, H / 2)
    except Exception:
        p = float('nan')
    return float(H), float(p)


def friedmanchisquare(*groups) -> Tuple[float, float]:
    """Friedman test: non-parametric repeated measures ANOVA."""
    k = len(groups)
    all_flat = [_flat(g) for g in groups]
    n = len(all_flat[0])
    # Rank within each row (block)
    chi2 = 0.0
    rank_sums = [0.0] * k
    for i in range(n):
        row = [(all_flat[j][i], j) for j in range(k)]
        row.sort(key=lambda x: x[0])
        # Assign ranks with ties
        ri = 0
        while ri < k:
            rj = ri
            while rj < k - 1 and row[rj + 1][0] == row[rj][0]:
                rj += 1
            avg_rank = (ri + rj) / 2 + 1
            for idx in range(ri, rj + 1):
                rank_sums[row[idx][1]] += avg_rank
            ri = rj + 1
    grand_rank_mean = (k + 1) / 2
    SS = sum((rank_sums[j] / n - grand_rank_mean) ** 2 for j in range(k))
    chi2 = 12 * n / (k * (k + 1)) * SS
    df = k - 1
    try:
        from vectorphile.special import gammainc
        p = 1.0 - gammainc(df / 2, chi2 / 2)
    except Exception:
        p = float('nan')
    return float(chi2), float(p)


class gaussian_kde:
    """Gaussian kernel density estimate with scipy.stats.gaussian_kde's interface; dataset is (n,) or (d, n)."""

    def __init__(self, dataset, bw_method=None, weights=None):
        import vectorphile.numpy as np
        from vectorphile.spatial.distance import _f64
        self.dataset = np.atleast_2d(_f64(dataset))
        if self.dataset.size <= 1:
            raise ValueError('`dataset` input should have multiple elements.')
        self.d, self.n = self.dataset.shape
        w = np.ones(self.n) if weights is None else _f64(weights).reshape(-1)
        if w.size != self.n:
            raise ValueError('`weights` input should be of length n')
        self.weights = w / float(w.sum())
        self.neff = 1.0 / float((self.weights ** 2).sum())
        self.set_bandwidth(bw_method)

    def scotts_factor(self): return self.neff ** (-1.0 / (self.d + 4))
    def silverman_factor(self): return (self.neff * (self.d + 2.0) / 4.0) ** (-1.0 / (self.d + 4))

    def set_bandwidth(self, bw_method=None):
        import vectorphile.numpy as np
        if bw_method is None or bw_method == 'scott':
            f = self.scotts_factor()
        elif bw_method == 'silverman':
            f = self.silverman_factor()
        elif callable(bw_method):
            f = bw_method(self)
        elif isinstance(bw_method, str):
            raise ValueError("`bw_method` should be 'scott', 'silverman', a scalar or a callable.")
        else:
            f = bw_method
        self.factor = float(f)
        X = self.dataset - (self.dataset * self.weights).sum(axis=1, keepdims=True)
        self.covariance = (X * self.weights) @ X.T / (1.0 - 1.0 / self.neff) * self.factor ** 2
        try:
            self._L = np.linalg.cholesky(self.covariance)
        except Exception as e:
            raise ValueError('The data appears to lie in a lower-dimensional subspace, so its covariance is singular.') from e
        if not all(v > 0 for v in np.diag(self._L).tolist()):
            raise ValueError('The data appears to lie in a lower-dimensional subspace, so its covariance is singular.')
        self._white = np.linalg.inv(self._L)
        self._lognorm = float(np.log(np.diag(self._L)).sum()) + 0.5 * self.d * math.log(2 * math.pi)

    @property
    def inv_cov(self): return self._white.T @ self._white

    def _energy(self, points):
        """0.5 * squared Mahalanobis distance, (m, n)."""
        import vectorphile.numpy as np
        from vectorphile.spatial.distance import _f64, cdist
        P = np.atleast_2d(_f64(points))
        if P.shape[0] != self.d:
            if P.shape[0] == 1 and P.shape[1] == self.d:
                P = P.reshape(self.d, 1)
            else:
                raise ValueError(f'points have dimension {P.shape[0]}, dataset has dimension {self.d}')
        return cdist((self._white @ P).T, (self._white @ self.dataset).T, 'sqeuclidean') * 0.5

    def evaluate(self, points):
        import vectorphile.numpy as np
        return (np.exp(-self._energy(points)) * self.weights).sum(axis=1) * math.exp(-self._lognorm)

    __call__ = pdf = evaluate

    def logpdf(self, x):
        import vectorphile.numpy as np
        a = np.log(self.weights) - self._energy(x)
        m = a.max(axis=1, keepdims=True)
        return m.reshape(-1) + np.log(np.exp(a - m).sum(axis=1)) - self._lognorm

    def integrate_box_1d(self, low, high):
        if self.d != 1:
            raise ValueError('integrate_box_1d() only handles 1D pdfs')
        s = float(self._L[0, 0]) * math.sqrt(2)
        return sum(w * 0.5 * (math.erf((high - x) / s) - math.erf((low - x) / s))
                   for x, w in zip(self.dataset[0].tolist(), self.weights.tolist()))

    def resample(self, size=None, seed=None):
        import vectorphile.numpy as np
        size = int(self.neff if size is None else size)
        r = seed if hasattr(seed, 'choice') else np.random.default_rng(seed)
        idx = r.choice(self.n, size=size, p=self.weights)
        return self.dataset[:, idx] + self._L @ r.normal(size=(self.d, size))
