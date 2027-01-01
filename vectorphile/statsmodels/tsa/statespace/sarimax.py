"""Seasonal ARIMA with regressors, fitted by exact maximum likelihood with the Kalman filter (statsmodels.tsa.statespace.sarimax)

The state holds, in this order, the levels that differencing needs (d of them, then D blocks of one season), and the
ARMA part in Harvey's form.  The differencing states start with a very large variance (1e6, as statsmodels does) and the
observations they use up are left out of the likelihood; the ARMA states start from their stationary distribution.
"""
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy import optimize as _opt
from vectorphile.scipy import stats as _st

from ...base.model import ModelData, Summary, summary_table
from ...tools import eval_measures
from ...tools.sm_exceptions import ConvergenceWarning
from ...tools.tools import Bunch, asfloat
from ..base.prediction import PredictionResults
from .tools import _constrain, _unconstrain, diff, is_invertible, prepare_trend_data, prepare_trend_spec, solve_discrete_lyapunov

__all__ = ['SARIMAX', 'SARIMAXResults', 'SARIMAXResultsWrapper']

_LOG2PI = math.log(2 * math.pi)
_NAN = math.nan


def _lag_list(v, what):
    """The lags an order stands for: 2 -> [1, 2]; [1, 4] -> [1, 4]; a list with a zero or a repeat is read as flags, [1, 0, 1] -> [1, 3]"""
    if isinstance(v, (int, np.integer)):
        if v < 0: raise ValueError('Invalid %s order: it must not be negative' % what)
        return list(range(1, int(v) + 1))
    items = [int(x) for x in (v.tolist() if hasattr(v, 'tolist') else v)]
    if any(x == 0 for x in items) or len(set(items)) != len(items): return [i + 1 for i, x in enumerate(items) if x]
    return sorted(items)


def _polymul(a, b):
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b): out[i + j] += x * y
    return out


def _filter(y, cint, T, z, kd, rvec, sigma2, a, P, steps=0, hold_from=None, keep_gain=True):
    """The Kalman filter for one series whose observation is the sum of some states.

    y: the observations less their regression mean (NaN where missing); cint: what is added to the first ARMA state after each
    step, or None; T: the transition matrix; z: ones at the states that add up to the observation.  Once the covariance has
    stopped changing, the gain is kept and each step costs three small products (keep_gain=False never does that: second
    derivatives by differences need a likelihood without the tiny jumps the switch makes).
    Returns the forecast of each observation, its error and variance, and the last predicted state and covariance.
    """
    n = len(y); m = a.shape[0]; total = n + steps; r = np.asarray(rvec, dtype='float64'); RQR = (sigma2 * r).reshape(m, 1) @ r.reshape(1, m); Tt = T.T.copy()
    fc, err, var = [0.0] * total, [_NAN] * total, [0.0] * total; steady = False; K = None; calm = 0
    M = P @ z; F = float(z @ M)
    for t in range(total):
        za = float(z @ a); fc[t] = za; var[t] = F
        yt = y[t] if t < n else _NAN
        if yt == yt and (hold_from is None or t < hold_from):
            v = yt - za; err[t] = v
            if not steady: K = M * (1.0 / F); Pf = P - K.reshape(m, 1) @ M.reshape(1, m)
            a = T @ (a + K * v); observed = True
        else:
            steady = False; calm = 0; Pf = P; a = T @ a; observed = False
        if cint is not None: a[kd] += cint[t]
        if not steady:
            Pn = T @ Pf @ Tt + RQR; Mn = Pn @ z; Fn = float(z @ Mn)
            if keep_gain and observed and abs(Fn - F) <= 1e-13 * Fn:
                calm += 1
                if calm >= 3 and float(np.max(np.abs(Pn - P))) <= 1e-12 * max(1.0, Fn): steady = True; K = Mn * (1.0 / Fn)
            else: calm = 0
            P, M, F = Pn, Mn, Fn
    return fc, err, var, a, P


class SARIMAX:
    """y[t] = regression + u[t], where u[t] is a seasonal ARIMA process: order=(p, d, q), seasonal_order=(P, D, Q, s)

    trend ('n', 'c', 't', 'ct' or a list of flags) adds an intercept to the ARMA equation, so with differencing a constant
    becomes a drift.  fit() maximizes the exact Gaussian likelihood.
    """
    _results_title = 'SARIMAX Results'

    def __init__(self, endog, exog=None, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), trend=None, measurement_error=False, time_varying_regression=False, mle_regression=True, simple_differencing=False,
                 enforce_stationarity=True, enforce_invertibility=True, hamilton_representation=False, concentrate_scale=False, trend_offset=1, use_exact_diffuse=False, dates=None, freq=None, missing='none',
                 validate_specification=True, **kwargs):
        for flag, name in ((measurement_error, 'measurement_error'), (time_varying_regression, 'time_varying_regression'), (not mle_regression, 'mle_regression=False'), (hamilton_representation, 'hamilton_representation'),
                           (concentrate_scale, 'concentrate_scale'), (use_exact_diffuse, 'use_exact_diffuse')):
            if flag: raise NotImplementedError('%s is not available in vectorphile.statsmodels: the model is filtered in Harvey\'s form with the variance among its parameters' % name)
        self.data = ModelData(endog, exog, missing='none', hasconst=False)
        y = self.data.endog
        if y is None or y.ndim != 1: raise ValueError('SARIMAX models require univariate `endog`.')
        self.order = (order[0], int(order[1]), order[2])
        so = tuple(seasonal_order) if seasonal_order is not None else (0, 0, 0, 0)
        if len(so) != 4: raise ValueError('`seasonal_order` argument must be an iterable with four elements.')
        self.seasonal_order = (so[0], int(so[1]), so[2], int(so[3])); self.seasonal_periods = s = int(so[3])
        self._ar_lags, self._ma_lags = _lag_list(order[0], 'AR'), _lag_list(order[2], 'MA')
        self._sar_lags, self._sma_lags = [v * s for v in _lag_list(so[0], 'seasonal AR')], [v * s for v in _lag_list(so[2], 'seasonal MA')]
        self.k_ar, self.k_ma = (max(self._ar_lags) if self._ar_lags else 0), (max(self._ma_lags) if self._ma_lags else 0)
        self.k_ar_params, self.k_ma_params, self.k_seasonal_ar_params, self.k_seasonal_ma_params = len(self._ar_lags), len(self._ma_lags), len(self._sar_lags), len(self._sma_lags)
        self.k_seasonal_ar, self.k_seasonal_ma = (max(self._sar_lags) if self._sar_lags else 0), (max(self._sma_lags) if self._sma_lags else 0)
        if validate_specification:
            if s == 1: raise ValueError('Seasonal periodicity must be greater than 1.')
            if (self._sar_lags or self._sma_lags or so[1]) and s < 2: raise ValueError('Must include nonzero seasonal periodicity if including seasonal AR, MA, or differencing.')
            if set(self._ar_lags) & set(self._sar_lags): raise ValueError('Invalid model: autoregressive lag(s) %s are in both the seasonal and non-seasonal autoregressive components.' % sorted(set(self._ar_lags) & set(self._sar_lags)))
            if set(self._ma_lags) & set(self._sma_lags): raise ValueError('Invalid model: moving average lag(s) %s are in both the seasonal and non-seasonal moving average components.' % sorted(set(self._ma_lags) & set(self._sma_lags)))
        self.orig_k_diff, self.orig_k_seasonal_diff = self.order[1], self.seasonal_order[1]
        self.simple_differencing, self.enforce_stationarity, self.enforce_invertibility = bool(simple_differencing), bool(enforce_stationarity), bool(enforce_invertibility)
        self.trend, self.trend_offset = trend, trend_offset; self.polynomial_trend, self.k_trend = prepare_trend_spec(trend)
        self.orig_endog, self.orig_exog = y, self.data.exog
        if self.simple_differencing and (self.orig_k_diff or self.orig_k_seasonal_diff):
            y = diff(y, self.orig_k_diff, self.orig_k_seasonal_diff, s)
            x = diff(self.data.exog, self.orig_k_diff, self.orig_k_seasonal_diff, s) if self.data.exog is not None else None
            self.k_diff = self.k_seasonal_diff = 0
        else: x = self.data.exog; self.k_diff, self.k_seasonal_diff = self.orig_k_diff, self.orig_k_seasonal_diff
        self.endog, self.exog, self.nobs = y, x, y.shape[0]; self.k_exog = 0 if x is None else x.shape[1]
        self._trend_data = prepare_trend_data(self.polynomial_trend, self.k_trend, self.nobs, trend_offset)
        self._k_states_diff = self.k_diff + s * self.k_seasonal_diff
        self._k_order = max(self.k_ar + self.k_seasonal_ar, self.k_ma + self.k_seasonal_ma + 1)
        self.k_states = self._k_states_diff + self._k_order
        self.loglikelihood_burn = self._k_states_diff if self.enforce_stationarity else self.k_states
        self.initial_variance = 1e6; self._fixed = {}
        kd, d, D, r = self._k_states_diff, self.k_diff, self.k_seasonal_diff, self._k_order; ends = [d + (b + 1) * s - 1 for b in range(D)]
        rows = [[(j, 1.0) for j in range(i, d)] + [(e, 1.0) for e in ends] + [(kd, 1.0)] for i in range(d)]
        for b in range(D):
            rows.append([(e, 1.0) for e in ends[b:]] + [(kd, 1.0)])
            rows += [[(d + b * s + j - 1, 1.0)] for j in range(1, s)]
        self._diff_rows, self._zidx = rows, list(range(d)) + ends + [kd]; m = self.k_states
        self._z = np.asarray([1.0 if i in self._zidx else 0.0 for i in range(m)]); self._T0 = [[0.0] * m for _ in range(m)]
        for i, row in enumerate(rows):
            for j, val in row: self._T0[i][j] = val
        for i in range(r - 1): self._T0[kd + i][kd + i + 1] = 1.0
        self._ylist = y.tolist()

    # ---- names
    endog_names = property(lambda self: self.data.ynames if isinstance(self.data.ynames, str) else 'y')
    exog_names = property(lambda self: list(self.data.xnames) if self.data.xnames is not None else None)
    k_params = property(lambda self: len(self.param_names))

    def _trend_names(self):
        return [('intercept' if k == 0 else 'drift' if k == 1 else 'trend.%d' % k) for k, v in enumerate(np.asarray(self.polynomial_trend).tolist()) if v]

    @property
    def param_names(self):
        s = self.seasonal_periods
        return (self._trend_names() + (list(self.data.xnames) if self.k_exog else []) + ['ar.L%d' % l for l in self._ar_lags] + ['ma.L%d' % l for l in self._ma_lags] + ['ar.S.L%d' % l for l in self._sar_lags]
                + ['ma.S.L%d' % l for l in self._sma_lags] + ['sigma2'])

    state_names = property(lambda self: ['state.%d' % i for i in range(self.k_states)])

    def _split(self, params):
        p = list(params); out = []; i = 0
        for k in (self.k_trend, self.k_exog, self.k_ar_params, self.k_ma_params, self.k_seasonal_ar_params, self.k_seasonal_ma_params): out.append(p[i:i + k]); i += k
        return out + [p[i]]

    def _polynomials(self, ar, ma, sar, sma):
        """The four lag polynomials [1, ...] and the two products that the filter uses"""
        pa = [1.0] + [0.0] * self.k_ar; pm = [1.0] + [0.0] * self.k_ma; psa = [1.0] + [0.0] * self.k_seasonal_ar; psm = [1.0] + [0.0] * self.k_seasonal_ma
        for lag, v in zip(self._ar_lags, ar): pa[lag] = -v
        for lag, v in zip(self._ma_lags, ma): pm[lag] = v
        for lag, v in zip(self._sar_lags, sar): psa[lag] = -v
        for lag, v in zip(self._sma_lags, sma): psm[lag] = v
        return pa, pm, psa, psm, _polymul(pa, psa), _polymul(pm, psm)

    # ---- transformations that keep the search inside the stationary and invertible region
    def transform_params(self, unconstrained):
        tr, ex, ar, ma, sar, sma, s2 = self._split(asfloat(unconstrained).reshape(-1).tolist())
        if self.enforce_stationarity: ar = self._spread(_constrain(self._dense(ar, self._ar_lags)), self._ar_lags, ar, 1); sar = self._spread(_constrain(self._dense(sar, self._sar_lags, self.seasonal_periods)), self._sar_lags, sar, self.seasonal_periods)
        if self.enforce_invertibility:
            ma = self._spread([-v for v in _constrain(self._dense(ma, self._ma_lags))], self._ma_lags, ma, 1)
            sma = self._spread([-v for v in _constrain(self._dense(sma, self._sma_lags, self.seasonal_periods))], self._sma_lags, sma, self.seasonal_periods)
        return np.asarray(tr + ex + ar + ma + sar + sma + [s2 * s2], dtype='float64')

    def untransform_params(self, constrained):
        tr, ex, ar, ma, sar, sma, s2 = self._split(asfloat(constrained).reshape(-1).tolist())
        if self.enforce_stationarity: ar = self._spread(_unconstrain(self._dense(ar, self._ar_lags)), self._ar_lags, ar, 1); sar = self._spread(_unconstrain(self._dense(sar, self._sar_lags, self.seasonal_periods)), self._sar_lags, sar, self.seasonal_periods)
        if self.enforce_invertibility:
            ma = self._spread(_unconstrain([-v for v in self._dense(ma, self._ma_lags)]), self._ma_lags, ma, 1)
            sma = self._spread(_unconstrain([-v for v in self._dense(sma, self._sma_lags, self.seasonal_periods)]), self._sma_lags, sma, self.seasonal_periods)
        return np.asarray(tr + ex + ar + ma + sar + sma + [math.sqrt(max(s2, 0.0))], dtype='float64')

    @staticmethod
    def _dense(values, lags, step=1):
        """Only complete sets of lags (1..k, or s, 2s, ..) go through the transformation; a model with gaps is searched as it is"""
        return list(values) if lags == [step * (i + 1) for i in range(len(lags))] else []

    @staticmethod
    def _spread(new, lags, old, step):
        return new if lags == [step * (i + 1) for i in range(len(lags))] else list(old)

    # ---- the likelihood
    def _system(self, params):
        """Everything the filter needs at these parameters"""
        tr, ex, ar, ma, sar, sma, sigma2 = self._split(params); pa, pm, psa, psm, rar, rma = self._polynomials(ar, ma, sar, sma)
        r, kd = self._k_order, self._k_states_diff; phi = [-v for v in rar[1:]] + [0.0] * (r - len(rar) + 1); theta = rma[1:] + [0.0] * (r - len(rma))
        rows = list(self._diff_rows) + [([(kd, phi[i])] + ([(kd + i + 1, 1.0)] if i < r - 1 else [])) for i in range(r)]
        rvec = [0.0] * kd + [1.0] + theta[:r - 1]
        cint = (self._trend_data @ np.asarray(tr)).tolist() if self.k_trend else None
        return Bunch(rows=rows, rvec=rvec, sigma2=sigma2, cint=cint, phi=phi, theta=theta, beta=ex, trend=tr, r=r, kd=kd)

    def _initial(self, sy):
        """The state the filter starts from: the stationary distribution of the ARMA part, a huge variance for the rest"""
        r, kd, m = sy.r, sy.kd, self.k_states; a = [0.0] * m; kappa = self.initial_variance
        if not self.enforce_stationarity: return a, [[kappa if i == j else 0.0 for j in range(m)] for i in range(m)]
        T = np.zeros((r, r))
        for i in range(r):
            T[i, 0] = sy.phi[i]
            if i < r - 1: T[i, i + 1] = 1.0
        rv = np.asarray(sy.rvec[kd:]); Ps = solve_discrete_lyapunov(T, sy.sigma2 * np.outer(rv, rv)).tolist()
        P = [[0.0] * m for _ in range(m)]
        for i in range(kd): P[i][i] = kappa
        for i in range(r):
            for j in range(r): P[kd + i][kd + j] = Ps[i][j]
        c0 = sy.cint[0] if sy.cint else 0.0
        if c0:
            first = c0 / (1.0 - sum(sy.phi))
            for i in range(r): a[kd + i] = first if i == 0 else first * sum(sy.phi[i:])
        return a, P

    def _run(self, params, steps=0, hold_from=None, exog_future=None, keep_gain=True):
        """Filter the data at these parameters: forecasts of the observations, their errors and variances, and the final state"""
        sy = self._system(params); y = self._ylist; n = len(y)
        mean = (self.exog @ np.asarray(sy.beta)).tolist() if self.k_exog else [0.0] * n
        ya = [v - mu for v, mu in zip(y, mean)] if self.k_exog else y
        future_mean = (asfloat(exog_future) @ np.asarray(sy.beta)).tolist() if (self.k_exog and steps) else [0.0] * steps
        cint = sy.cint
        if cint is not None and steps: cint = cint + (prepare_trend_data(self.polynomial_trend, self.k_trend, steps, self.trend_offset + self.nobs) @ np.asarray(sy.trend)).tolist()
        a, P = self._initial(sy); T = [row[:] for row in self._T0]
        for i in range(sy.r): T[sy.kd + i][sy.kd] = sy.phi[i]
        fc, err, var, a, P = _filter(ya, cint, np.asarray(T, dtype='float64'), self._z, sy.kd, sy.rvec, sy.sigma2, np.asarray(a, dtype='float64'), np.asarray(P, dtype='float64'), steps, hold_from, keep_gain)
        full_mean = mean + future_mean
        return Bunch(forecasts=[f + mu for f, mu in zip(fc, full_mean)], errors=err, variances=var, state=a, state_cov=P, system=sy, nobs=n)

    def loglikeobs(self, params, transformed=True, **kwargs):
        """The log-likelihood of each observation; zero for the ones that differencing uses up and for missing ones"""
        params = asfloat(params).reshape(-1)
        if not transformed: params = self.transform_params(params)
        out = self._run(params.tolist()); burn = self.loglikelihood_burn
        return np.asarray([0.0 if (t < burn or v != v) else -0.5 * (_LOG2PI + math.log(F) + v * v / F) for t, (v, F) in enumerate(zip(out.errors, out.variances))], dtype='float64')

    def _loglike(self, plist, keep_gain=True):
        if plist[-1] <= 0: return -math.inf
        try: out = self._run(plist, keep_gain=keep_gain)
        except (ZeroDivisionError, ValueError, OverflowError): return -math.inf
        burn = self.loglikelihood_burn; total = 0.0; count = 0
        for t in range(burn, out.nobs):
            v = out.errors[t]
            if v == v:
                F = out.variances[t]
                if not F > 0: return -math.inf
                total += math.log(F) + v * v / F; count += 1
        return -0.5 * (count * _LOG2PI + total)

    def loglike(self, params, transformed=True, **kwargs):
        params = asfloat(params).reshape(-1)
        if not transformed: params = self.transform_params(params)
        return self._loglike(params.tolist())

    def _numgrad(self, f, x, rel=1e-6):
        g = []
        for i in range(len(x)):
            h = rel * max(1.0, abs(x[i])); up = list(x); dn = list(x); up[i] += h; dn[i] -= h
            g.append((f(up) - f(dn)) / (2 * h))
        return g

    def score(self, params, transformed=True, **kwargs):
        params = asfloat(params).reshape(-1)
        f = (lambda p: self._loglike(p)) if transformed else (lambda p: self._loglike(self.transform_params(p).tolist()))
        return np.asarray(self._numgrad(f, params.tolist()), dtype='float64')

    def score_obs(self, params, transformed=True, **kwargs):
        """The derivative of every observation's log-likelihood by every parameter, by central differences"""
        x = asfloat(params).reshape(-1).tolist(); cols = []
        for i in range(len(x)):
            h = 1e-6 * max(1.0, abs(x[i])); up = list(x); dn = list(x); up[i] += h; dn[i] -= h
            cols.append((self.loglikeobs(up, transformed=transformed) - self.loglikeobs(dn, transformed=transformed)) / (2 * h))
        return np.column_stack(cols)

    def _hessian_total(self, params, transformed=True):
        """The second derivatives of the log-likelihood, by central differences at two step sizes combined so that the error is of fourth order"""
        x = asfloat(params).reshape(-1).tolist(); k = len(x); f = (lambda p: self._loglike(p, False)) if transformed else (lambda p: self._loglike(self.transform_params(p).tolist(), False))
        h = [1e-3 * max(1.0, abs(v)) for v in x]; H = [[0.0] * k for _ in range(k)]; f0 = f(x)
        def at(i, si, j=None, sj=0.0):
            p = list(x); p[i] += si * h[i]
            if j is not None: p[j] += sj * h[j]
            return f(p)
        def cross(i, j, m): return (at(i, m, j, m) - at(i, m, j, -m) - at(i, -m, j, m) + at(i, -m, j, -m)) / (4 * m * m * h[i] * h[j])
        for i in range(k):
            H[i][i] = (-at(i, 2) + 16 * at(i, 1) - 30 * f0 + 16 * at(i, -1) - at(i, -2)) / (12 * h[i] * h[i])
            for j in range(i + 1, k): H[i][j] = H[j][i] = (4 * cross(i, j, 1.0) - cross(i, j, 2.0)) / 3
        return np.asarray(H, dtype='float64')

    def hessian(self, params, transformed=True, **kwargs):
        """The second derivatives of the average log-likelihood of one observation (statsmodels divides by the number of observations here)"""
        return self._hessian_total(params, transformed=transformed) / max(self.nobs - self.loglikelihood_burn, 1)

    def information(self, params, **kwargs): return -self._hessian_total(params, **kwargs)

    # ---- where the search starts
    @property
    def start_params(self):
        """Regression by least squares, then the ARMA part by Hannan and Rissanen's two regressions; zeros when that is not stationary"""
        y = diff(self.endog, self.k_diff, self.k_seasonal_diff, self.seasonal_periods) if (self.k_diff or self.k_seasonal_diff) else self.endog
        good = np.isfinite(y); beta = []
        if self.k_exog:
            x = diff(self.exog, self.k_diff, self.k_seasonal_diff, self.seasonal_periods) if (self.k_diff or self.k_seasonal_diff) else self.exog
            keep = good & np.all(np.isfinite(x), axis=1); b = np.linalg.pinv(x[keep]) @ y[keep]; beta = b.tolist(); u = y - x @ b
        else: u = y
        u = u[np.isfinite(u)]; tr = [0.0] * self.k_trend
        if self.k_trend:
            td = prepare_trend_data(self.polynomial_trend, self.k_trend, u.shape[0], self.trend_offset)
            if bool(np.all(np.isfinite(td))) and u.shape[0] > self.k_trend:
                b = np.linalg.pinv(td) @ u; u = u - td @ b; tr = b.tolist()
        n = u.shape[0]; ar_lags = self._ar_lags + self._sar_lags; ma_lags = self._ma_lags + self._sma_lags; k_ar, k_ma = len(ar_lags), len(ma_lags)
        ar, ma, var = [0.0] * k_ar, [0.0] * k_ma, float(np.var(u)) if n else 1.0
        try:
            ul = u.tolist(); resid = None
            if k_ma:
                long = min(max(max(ar_lags + ma_lags) + 3, int(round(12 * (n / 100.0) ** 0.25)) // 2), max(n // 3, 1))
                X = np.asarray([[ul[t - j] for j in range(1, long + 1)] for t in range(long, n)]); Yv = np.asarray(ul[long:])
                e = [0.0] * long + (Yv - X @ (np.linalg.pinv(X) @ Yv)).tolist(); start = long + max(ma_lags + ar_lags)
                X = np.asarray([[ul[t - l] for l in ar_lags] + [e[t - l] for l in ma_lags] for t in range(start, n)]); Yv = np.asarray(ul[start:])
                coef = np.linalg.pinv(X) @ Yv; resid = Yv - X @ coef; ar, ma = coef.tolist()[:k_ar], coef.tolist()[k_ar:]
            elif k_ar:
                start = max(ar_lags); X = np.asarray([[ul[t - l] for l in ar_lags] for t in range(start, n)]); Yv = np.asarray(ul[start:])
                coef = np.linalg.pinv(X) @ Yv; resid = Yv - X @ coef; ar = coef.tolist()
            if resid is not None and resid.shape[0]: var = float(resid @ resid) / resid.shape[0]
        except Exception: ar, ma = [0.0] * k_ar, [0.0] * k_ma      # noqa: BLE001  (a start that cannot be computed is replaced by zeros)
        ka, km = self.k_ar_params, self.k_ma_params; a1, a2, m1, m2 = ar[:ka], ar[ka:], ma[:km], ma[km:]
        if self.k_trend and (a1 or a2) and any(tr):
            pa, _, psa, _, rar, _ = self._polynomials(a1, [0.0] * km, a2, [0.0] * len(m2)); scale = sum(rar)
            if self.k_diff == 0 and self.k_seasonal_diff == 0: tr = [v * scale for v in tr]
        pa, pm, psa, psm, rar, rma = self._polynomials(a1, m1, a2, m2)
        if self.enforce_stationarity and not (is_invertible(pa) and is_invertible(psa)): a1, a2 = [0.0] * len(a1), [0.0] * len(a2)
        if self.enforce_invertibility and not (is_invertible(pm) and is_invertible(psm)): m1, m2 = [0.0] * len(m1), [0.0] * len(m2)
        return np.asarray(tr + beta + a1 + m1 + a2 + m2 + [max(var, 1e-8)], dtype='float64')

    def fix_params(self, params): raise NotImplementedError('fixing parameters is not available in vectorphile.statsmodels')

    # ---- fitting
    def fit(self, start_params=None, transformed=True, includes_fixed=False, cov_type=None, cov_kwds=None, method='lbfgs', maxiter=50, full_output=1, disp=5, callback=None, return_params=False, optim_score=None,
            optim_complex_step=None, optim_hessian=None, flags=None, low_memory=False, **kwargs):
        """Maximize the likelihood.  The search is BFGS on transformed parameters with central-difference gradients, whatever method names"""
        start = self.start_params if start_params is None else asfloat(start_params).reshape(-1)
        if start_params is not None and not transformed: start = self.transform_params(start)
        x0 = self.untransform_params(start).tolist(); burn = self.loglikelihood_burn; n_eff = max(self.nobs - burn, 1)
        def negative(x):
            v = self._loglike(self.transform_params(x).tolist())
            return 1e10 if v == -math.inf or v != v else -v / n_eff
        def gradient(x): return np.asarray(self._numgrad(negative, list(np.asarray(x).tolist()), rel=1e-6), dtype='float64')
        fun = lambda x: negative(np.asarray(x).tolist())                       # noqa: E731
        iterations = max(int(maxiter), 1)
        res = _opt.minimize(fun, np.asarray(x0, dtype='float64'), jac=gradient, method='BFGS', options={'gtol': 1e-8, 'maxiter': iterations})
        x = np.asarray(res.x).tolist(); gmax = float(np.max(np.abs(gradient(x)))); converged = gmax < 1e-5 or (bool(getattr(res, 'success', False)) and int(getattr(res, 'nit', 0)) < iterations)
        if not converged and int(getattr(res, 'nit', iterations)) < iterations: converged = gmax < 1e-3      # the line search could not improve any more: as far as the numbers go
        if not converged: warnings.warn('Maximum Likelihood optimization failed to converge. Check mle_retvals', ConvergenceWarning, stacklevel=2)
        params = self.transform_params(x)
        if return_params: return params
        retvals = dict(fopt=float(negative(x)), gopt=gradient(x), converged=converged, iterations=int(getattr(res, 'nit', 0)), fcalls=int(getattr(res, 'nfev', 0)), warnflag=0 if converged else 1)
        out = self.smooth(params, cov_type=cov_type, cov_kwds=cov_kwds)
        out.mle_retvals = retvals; out.mle_settings = dict(optimizer='bfgs', start_params=np.asarray(x0), maxiter=iterations, full_output=full_output, disp=disp)
        if disp and not isinstance(disp, bool) and disp < 0: print('Optimization terminated%s' % (' successfully.' if converged else '.'))
        return out

    def filter(self, params, transformed=True, includes_fixed=False, complex_step=False, cov_type=None, cov_kwds=None, return_ssm=False, results_class=None, results_wrapper_class=None, low_memory=False, **kwargs):
        """The results at given parameters, without any search"""
        params = asfloat(params).reshape(-1)
        if not transformed: params = self.transform_params(params)
        return (results_class or self._results_class)(self, params, cov_type=cov_type, cov_kwds=cov_kwds)

    smooth = filter

    def update(self, params, transformed=True, includes_fixed=False, complex_step=False):
        params = asfloat(params).reshape(-1)
        return params if transformed else self.transform_params(params)

    def simulate(self, params, nsimulations, measurement_shocks=None, state_shocks=None, initial_state=None, anchor=None, repetitions=None, exog=None, extend_model=None, extend_kwargs=None, transformed=True,
                 includes_fixed=False, pretransformed_measurement_shocks=True, pretransformed_state_shocks=True, pretransformed_initial_state=True, random_state=None, **kwargs):
        """A series the model could have produced.  Without state_shocks and initial_state they are drawn at random (from vectorphile's generator, so not the numbers statsmodels draws)"""
        params = asfloat(params).reshape(-1)
        if not transformed: params = self.transform_params(params)
        sy = self._system(params.tolist()); m = self.k_states; rng = None
        if state_shocks is None or initial_state is None: rng = random_state if hasattr(random_state, 'standard_normal') else np.random.default_rng(random_state)
        shocks = (rng.standard_normal(nsimulations) * math.sqrt(sy.sigma2)).tolist() if state_shocks is None else asfloat(state_shocks).reshape(-1).tolist()
        if initial_state is None:
            a0, P0 = self._initial(sy); r = sy.r; kd = sy.kd
            block = np.asarray([[P0[kd + i][kd + j] for j in range(r)] for i in range(r)]) if self.enforce_stationarity else np.zeros((r, r))
            w, V = np.linalg.eigh(block); draw = (V @ (np.sqrt(np.maximum(w, 0.0)) * rng.standard_normal(r))).tolist()
            state = list(a0); state[kd:] = [a + b for a, b in zip(a0[kd:], draw)]
        else: state = asfloat(initial_state).reshape(-1).tolist()
        if len(state) != m: raise ValueError('initial_state must have %d values' % m)
        if self.k_exog:
            xs = self.exog if exog is None else asfloat(exog).reshape(-1, self.k_exog)
            if xs.shape[0] < nsimulations: raise ValueError('exog must have %d rows' % nsimulations)
            mean = (xs[:nsimulations] @ np.asarray(sy.beta)).tolist()
        else: mean = [0.0] * nsimulations
        cint = (prepare_trend_data(self.polynomial_trend, self.k_trend, nsimulations, self.trend_offset) @ np.asarray(sy.trend)).tolist() if self.k_trend else None
        out = []
        for t in range(nsimulations):
            out.append(mean[t] + sum(state[i] for i in self._zidx))
            state = [sum(val * state[j] for j, val in row) for row in sy.rows]
            if cint is not None: state[sy.kd] += cint[t]
            if t < len(shocks): state = [v + rv * shocks[t] for v, rv in zip(state, sy.rvec)]
        return np.asarray(out, dtype='float64')

    def impulse_responses(self, params, steps=1, impulse=0, orthogonalized=False, cumulative=False, anchor=None, exog=None, extend_model=None, extend_kwargs=None, transformed=True, includes_fixed=False, **kwargs):
        """What one unit shock (one standard deviation for orthogonalized=True) does to the series over the next steps"""
        params = asfloat(params).reshape(-1)
        if not transformed: params = self.transform_params(params)
        sy = self._system(params.tolist()); size = math.sqrt(sy.sigma2) if orthogonalized else 1.0
        state = [rv * size for rv in sy.rvec]; out = []
        for _ in range(steps + 1):
            out.append(sum(state[i] for i in self._zidx)); state = [sum(val * state[j] for j, val in row) for row in sy.rows]
        out = np.asarray(out, dtype='float64')
        return np.cumsum(out) if cumulative else out

    def _init_kwargs(self):
        """What builds the same model on other data"""
        return dict(order=self.order, seasonal_order=self.seasonal_order, trend=self.trend, simple_differencing=self.simple_differencing, enforce_stationarity=self.enforce_stationarity,
                    enforce_invertibility=self.enforce_invertibility, trend_offset=self.trend_offset)

    def _user_exog(self): return self.orig_exog

    @property
    def _results_class(self): return SARIMAXResults
    @property
    def _model_label(self):
        o = self.order; s = self.seasonal_order; txt = 'SARIMAX(%s, %d, %s)' % (self._fmt_order(o[0]), o[1], self._fmt_order(o[2]))
        if s[3]: txt += 'x(%s, %d, %s, %d)' % (self._fmt_order(s[0]), s[1], self._fmt_order(s[2]), s[3])
        return txt
    @staticmethod
    def _fmt_order(v): return str(v) if isinstance(v, (int, np.integer)) else str(list(v))


class SARIMAXResults:
    """A fitted SARIMAX model: parameters with standard errors, fit measures, residuals, forecasts and diagnostics"""

    def __init__(self, model, params, cov_type=None, cov_kwds=None):
        self.model, self._params_array = model, asfloat(params).reshape(-1); self.cov_type = 'opg' if cov_type is None else cov_type; self.cov_kwds = cov_kwds or {}
        self.nobs, self.loglikelihood_burn, self.k_diffuse_states = model.nobs, model.loglikelihood_burn, model._k_states_diff if model.enforce_stationarity else model.k_states
        out = model._run(self._params_array.tolist()); self._out = out; n = model.nobs
        self._forecasts = np.asarray(out.forecasts[:n], dtype='float64'); self._errors = np.asarray(out.errors[:n], dtype='float64'); self._variances = np.asarray(out.variances[:n], dtype='float64')
        llf_obs = [0.0 if v != v else -0.5 * (_LOG2PI + math.log(F) + v * v / F) for v, F in zip(out.errors[:n], out.variances[:n])]
        self.llf_obs = np.asarray(llf_obs, dtype='float64'); self.llf = float(sum(llf_obs[self.loglikelihood_burn:]))
        self.nobs_effective = n - self.loglikelihood_burn; self.df_model = len(self._params_array); self.df_resid = self.nobs_effective - self.df_model
        self.nobs_diffuse = 0; self._cache = {}; self.mle_retvals = None; self.mle_settings = None; self.param_names = model.param_names

    # ---- parameters
    def _named(self, values, names=None):
        if not self.model.data.pandas: return values
        import vectorphile.pandas as pd
        return pd.Series(values, index=list(names if names is not None else self.param_names))

    @property
    def params(self): return self._named(self._params_array)

    def _split(self): return self.model._split(self._params_array.tolist())
    @property
    def arparams(self): return np.asarray(self._split()[2], dtype='float64')
    @property
    def maparams(self): return np.asarray(self._split()[3], dtype='float64')
    @property
    def seasonalarparams(self): return np.asarray(self._split()[4], dtype='float64')
    @property
    def seasonalmaparams(self): return np.asarray(self._split()[5], dtype='float64')
    def _polys(self): s = self._split(); return self.model._polynomials(s[2], s[3], s[4], s[5])
    @property
    def polynomial_ar(self): return np.asarray(self._polys()[0])
    @property
    def polynomial_ma(self): return np.asarray(self._polys()[1])
    @property
    def polynomial_seasonal_ar(self): return np.asarray(self._polys()[2])
    @property
    def polynomial_seasonal_ma(self): return np.asarray(self._polys()[3])
    @property
    def polynomial_reduced_ar(self): return np.asarray(self._polys()[4])
    @property
    def polynomial_reduced_ma(self): return np.asarray(self._polys()[5])
    @property
    def polynomial_trend(self):
        out = np.asarray(self.model.polynomial_trend, dtype='float64').copy(); tr = self._split()[0]; k = 0
        for i, v in enumerate(np.asarray(self.model.polynomial_trend).tolist()):
            if v: out[i] = tr[k]; k += 1
        return out
    @property
    def arroots(self): p = self.polynomial_reduced_ar; return np.roots(p) ** -1 if p.shape[0] > 1 else np.asarray([])
    @property
    def maroots(self): p = self.polynomial_reduced_ma; return np.roots(p) ** -1 if p.shape[0] > 1 else np.asarray([])
    @property
    def arfreq(self): z = self.arroots; return np.arctan2(np.imag(z), np.real(z)) / (2 * math.pi) if z.shape[0] else z
    @property
    def mafreq(self): z = self.maroots; return np.arctan2(np.imag(z), np.real(z)) / (2 * math.pi) if z.shape[0] else z

    # ---- uncertainty
    def _cov(self):
        if 'cov' not in self._cache:
            p = self._params_array; k = p.shape[0]; kind = self.cov_type
            if kind == 'none': cov = np.full((k, k), math.nan)
            elif kind == 'opg':
                s = self.model.score_obs(p); cov = np.linalg.pinv(s.T @ s)
            elif kind in ('approx', 'oim'): cov = np.linalg.pinv(-self.model._hessian_total(p))
            elif kind in ('robust', 'robust_approx', 'robust_oim'):
                s = self.model.score_obs(p); hinv = np.linalg.pinv(-self.model._hessian_total(p)); cov = hinv @ (s.T @ s) @ hinv
            else: raise NotImplementedError('Invalid covariance matrix type.')
            self._cache['cov'] = cov
        return self._cache['cov']

    def cov_params(self, r_matrix=None, column=None, scale=None, cov_p=None, other=None):
        cov = self._cov()
        if r_matrix is not None: r = np.atleast_2d(asfloat(r_matrix)); return r @ cov @ (r if other is None else np.atleast_2d(asfloat(other))).T
        if not self.model.data.pandas: return cov
        import vectorphile.pandas as pd
        return pd.DataFrame({name: cov[:, j].tolist() for j, name in enumerate(self.param_names)}, index=list(self.param_names))

    @property
    def cov_params_default(self): return self._cov()
    @property
    def cov_params_opg(self): s = self.model.score_obs(self._params_array); return np.linalg.pinv(s.T @ s)
    @property
    def cov_params_approx(self): return np.linalg.pinv(-self.model._hessian_total(self._params_array))
    @property
    def bse(self): return self._named(np.sqrt(np.diag(self._cov())))
    @property
    def zvalues(self): return self._named(self._params_array / np.sqrt(np.diag(self._cov())))
    tvalues = zvalues
    @property
    def pvalues(self): return self._named(_st.norm.sf(np.abs(self._params_array / np.sqrt(np.diag(self._cov())))) * 2)

    def conf_int(self, alpha=0.05, cols=None):
        bse = np.sqrt(np.diag(self._cov())); q = float(_st.norm.ppf(1 - alpha / 2)); out = np.column_stack([self._params_array - q * bse, self._params_array + q * bse])
        if cols is not None: out = out[np.asarray(cols).tolist()]
        if not self.model.data.pandas or cols is not None: return out
        import vectorphile.pandas as pd
        return pd.DataFrame({0: out[:, 0].tolist(), 1: out[:, 1].tolist()}, index=list(self.param_names))

    # ---- fit measures
    @property
    def aic(self): return eval_measures.aic(self.llf, self.nobs_effective, self.df_model)
    @property
    def aicc(self): return eval_measures.aicc(self.llf, self.nobs_effective, self.df_model)
    @property
    def bic(self): return eval_measures.bic(self.llf, self.nobs_effective, self.df_model)
    @property
    def hqic(self): return eval_measures.hqic(self.llf, self.nobs_effective, self.df_model)
    def info_criteria(self, criteria, method='standard'):
        if criteria not in ('aic', 'bic', 'hqic'): raise ValueError('Invalid information criteria')
        return getattr(self, criteria)
    @property
    def resid(self): return self._series(np.where(np.isnan(self._errors), math.nan, self._errors))
    @property
    def fittedvalues(self): return self._series(self._forecasts)
    @property
    def forecasts_error(self): return self._errors[None, :]
    @property
    def standardized_forecasts_error(self): return (self._errors / np.sqrt(self._variances))[None, :]
    @property
    def sse(self): return float(np.nansum(self._errors ** 2))
    @property
    def mse(self): return self.sse / self.nobs
    @property
    def mae(self): return float(np.nanmean(np.abs(self._errors)))

    def _series(self, values, start=0):
        labels = self.model.data.row_labels
        if not self.model.data.pandas or labels is None: return values
        import vectorphile.pandas as pd
        labels = list(labels)[-self.model.nobs:]; n = values.shape[0]
        idx = [labels[i] if i < len(labels) else (labels[-1] + (i - len(labels) + 1) if isinstance(labels[-1], int) else i) for i in range(start, start + n)]
        return pd.Series(values, index=idx)

    # ---- prediction
    def _future_exog(self, steps, exog):
        if not self.model.k_exog: return None
        if exog is None: raise ValueError('Out-of-sample operations in a model with a regression component require additional exogenous values via the `exog` argument.')
        x = asfloat(exog); x = x.reshape(-1, self.model.k_exog) if x.ndim != 2 else x
        if x.shape[0] < steps or x.shape[1] != self.model.k_exog: raise ValueError('Provided exogenous values are not of the appropriate shape. Required (%d, %d), got %s.' % (steps, self.model.k_exog, tuple(x.shape)))
        return x[:steps]

    def get_prediction(self, start=None, end=None, dynamic=False, information_set='predicted', signal_only=False, index=None, exog=None, extend_model=None, extend_kwargs=None, **kwargs):
        """One-step forecasts inside the data and forecasts after it, rows start..end; from row start + dynamic on, earlier forecasts stand in for the data"""
        n = self.nobs; start = 0 if start is None else int(start); end = n - 1 if end is None else int(end)
        if start < 0: start += n
        if end < 0: end += n
        if start > n: raise ValueError('Prediction must have `end` after `start`.' if end < start else 'The `start` argument could not be matched to a location related to the index of the data.')
        if end < start: raise ValueError('Prediction must have `end` after `start`.')
        steps = max(end - (n - 1), 0); hold = None
        if dynamic is not False and dynamic is not None: hold = start + (0 if dynamic is True else int(dynamic))
        if steps == 0 and hold is None: fc, var = self._forecasts, self._variances
        else:
            out = self.model._run(self._params_array.tolist(), steps=steps, hold_from=hold, exog_future=self._future_exog(steps, exog) if steps else None)
            fc, var = np.asarray(out.forecasts, dtype='float64'), np.asarray(out.variances, dtype='float64')
        mean, v = fc[start:end + 1], var[start:end + 1]
        return PredictionResults(self._series(mean, start), v, row_labels=(list(self._series(mean, start).index) if self.model.data.pandas and self.model.data.row_labels is not None else None))

    def predict(self, start=None, end=None, dynamic=False, information_set='predicted', signal_only=False, **kwargs):
        return self.get_prediction(start=start, end=end, dynamic=dynamic, **kwargs).predicted_mean

    def get_forecast(self, steps=1, signal_only=False, **kwargs):
        return self.get_prediction(start=self.nobs, end=self.nobs + int(steps) - 1, **kwargs)

    def forecast(self, steps=1, signal_only=False, **kwargs): return self.get_forecast(steps=steps, **kwargs).predicted_mean

    def simulate(self, nsimulations, measurement_shocks=None, state_shocks=None, initial_state=None, anchor=None, repetitions=None, exog=None, extend_model=None, extend_kwargs=None, random_state=None, **kwargs):
        return self.model.simulate(self._params_array, nsimulations, measurement_shocks=measurement_shocks, state_shocks=state_shocks, initial_state=initial_state, exog=exog, random_state=random_state)

    def impulse_responses(self, steps=1, impulse=0, orthogonalized=False, cumulative=False, **kwargs):
        return self.model.impulse_responses(self._params_array, steps=steps, impulse=impulse, orthogonalized=orthogonalized, cumulative=cumulative)

    # ---- the same model on other data
    def _clone(self, endog, exog=None):
        m = self.model
        return type(m)(endog, exog=exog, **m._init_kwargs())

    def apply(self, endog, exog=None, refit=False, fit_kwargs=None, copy_initialization=False, **kwargs):
        """The model on new data: with these parameters, or fitted again for refit=True"""
        new = self._clone(endog, exog)
        if refit: return new.fit(**dict(dict(start_params=self._params_array), **(fit_kwargs or {})))
        return new.smooth(self._params_array, cov_type=self.cov_type)

    def append(self, endog, exog=None, refit=False, fit_kwargs=None, copy_initialization=False, **kwargs):
        m = self.model; y = np.concatenate([m.orig_endog, asfloat(endog).reshape(-1)])
        x = None if m.orig_exog is None else np.vstack([m._user_exog(), asfloat(exog).reshape(-1, m._user_exog().shape[1])])
        return self.apply(y, x, refit=refit, fit_kwargs=fit_kwargs)

    extend = apply

    # ---- diagnostics
    def test_serial_correlation(self, method, df_adjust=False, lags=None):
        """Ljung-Box (or Box-Pierce) on the standardized residuals: statistics and p-values for lags 1..lags"""
        from ...stats.diagnostic import acorr_ljungbox
        method = method or 'ljungbox'; d = self.loglikelihood_burn; n_eff = self.nobs - d
        if lags is None: sp = self.model.seasonal_periods; lags = min(2 * sp, n_eff // 5) if sp else min(10, n_eff // 5)
        model_df = max(0, self.df_model - self.k_diffuse_states - 1) if df_adjust else 0
        res = acorr_ljungbox(self.standardized_forecasts_error[0][d:], lags=lags, boxpierce=(method == 'boxpierce'), model_df=model_df)
        cols = ['bp_stat', 'bp_pvalue'] if method == 'boxpierce' else ['lb_stat', 'lb_pvalue']
        return np.asarray([[np.asarray(res[c].to_numpy()).tolist() for c in cols]], dtype='float64')

    def test_normality(self, method):
        from ...stats.stattools import jarque_bera
        r = self.standardized_forecasts_error[0][self.loglikelihood_burn:]; r = r[~np.isnan(r)]
        return np.asarray([[float(v) for v in jarque_bera(r)]], dtype='float64')

    def test_heteroskedasticity(self, method, alternative='two-sided', use_f=True):
        from ..stattools import breakvar_heteroskedasticity_test
        d = self.loglikelihood_burn; h = int(round((self.nobs - d) / 3)); r = breakvar_heteroskedasticity_test(self.standardized_forecasts_error[0][d:], subset_length=h, alternative=alternative, use_f=use_f)
        return np.asarray([[float(r[0]), float(r[1])]], dtype='float64')

    def summary(self, alpha=0.05, start=None, title=None, model_name=None, display_params=True):
        m = self.model; bse = np.sqrt(np.diag(self._cov())); z = self._params_array / bse; p = _st.norm.sf(np.abs(z)) * 2
        left = [('Dep. Variable:', m.endog_names), ('Model:', model_name or m._model_label), ('No. Observations:', '%d' % self.nobs), ('Covariance Type:', self.cov_type)]
        right = [('Log Likelihood', '%.3f' % self.llf), ('AIC', '%.3f' % self.aic), ('BIC', '%.3f' % self.bic), ('HQIC', '%.3f' % self.hqic)]
        extra = []
        try:
            lb = self.test_serial_correlation('ljungbox', lags=1)[0]; jb = self.test_normality('jarquebera')[0]; het = self.test_heteroskedasticity('breakvar')[0]
            extra = ['Ljung-Box (L1) (Q): %8.2f   Jarque-Bera (JB): %8.2f' % (float(lb[0][0]), float(jb[0])), 'Prob(Q): %20.2f   Prob(JB): %16.2f' % (float(lb[1][0]), float(jb[1])),
                     'Heteroskedasticity (H): %5.2f   Skew: %20.2f' % (float(het[0]), float(jb[2])), 'Prob(H) (two-sided): %8.2f   Kurtosis: %16.2f' % (float(het[1]), float(jb[3]))]
        except Exception: pass      # noqa: BLE001  (a summary without the diagnostics lines is still a summary)
        return Summary(summary_table(title or m._results_title, left, right, list(self.param_names), self._params_array, bse, z, p, self.conf_int(alpha, cols=list(range(self.df_model))), stat_name='z', alpha=alpha, extra=extra))


SARIMAXResultsWrapper = SARIMAXResults

