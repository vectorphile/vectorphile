"""Autoregression fitted by least squares: AutoReg and the choice of its lags (statsmodels.tsa.ar_model)"""
import math
from collections import namedtuple

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..base.model import LikelihoodModelResults, Model, Summary, summary_table
from ..regression.linear_model import OLS
from ..tools import eval_measures
from ..tools.tools import asfloat
from .arima_process import arma2ma
from .base.prediction import PredictionResults
from .deterministic import DeterministicProcess, Seasonality, TimeTrend
from .tsatools import lagmat

__all__ = ['AR', 'AutoReg', 'ar_select_order', 'AutoRegResults', 'AROrderSelectionResults']

InformationCriteria = namedtuple('InformationCriteria', ['aic', 'bic', 'hqic'])


def AR(*args, **kwargs):
    raise NotImplementedError('AR has been removed from statsmodels and replaced with statsmodels.tsa.ar_model.AutoReg.')


class AutoReg(Model):
    """y[t] explained by its own earlier values, a trend, seasonal dummies and other series, by least squares"""

    def __init__(self, endog, lags, trend='c', seasonal=False, exog=None, hold_back=None, period=None, missing='none', *, deterministic=None, old_names=False):
        super().__init__(endog, exog, missing=missing, hasconst=False)
        if trend not in ('n', 'c', 't', 'ct', 'ctt'): raise ValueError("trend must be one of: 'n', 'c', 't', 'ct', 'ctt'")
        self._trend, self._seasonal, self._period = trend, bool(seasonal), (int(period) if period is not None else None)
        if self.endog.ndim != 1: raise ValueError('endog must be one series')
        if self._seasonal and self._period is None: raise ValueError('freq cannot be inferred from endog and model includes seasonal terms.  The number of periods must be explicitly set when the endog\'s index does not contain a frequency.')
        terms = [TimeTrend.from_string(trend)] + ([Seasonality(self._period)] if self._seasonal else [])
        if deterministic is not None:
            if not isinstance(deterministic, DeterministicProcess): raise TypeError('deterministic must be a DeterministicProcess')
            self._deterministics, self._user_deterministic = deterministic, True
        else: self._deterministics, self._user_deterministic = DeterministicProcess(range(self.endog.shape[0]), additional_terms=[t for t in terms if t._columns]), False
        self._lags, self._hold_back = self._check_lags(lags, hold_back)
        self._maxlag = max(self._lags) if self._lags else 0
        self._setup_regressors()
        self.nobs = self._y.shape[0]

    def _check_lags(self, lags, hold_back):
        if lags is None: lags = []
        elif isinstance(lags, (int, np.integer)):
            if lags < 0: raise ValueError('lags must be a non-negative scalar.')
            lags = list(range(1, int(lags) + 1))
        else:
            lags = sorted(int(v) for v in lags)
            if lags and (min(lags) < 1 or len(set(lags)) != len(lags)): raise ValueError('All values in lags must be positive and distinct.')
        maxlag = max(lags) if lags else 0
        if hold_back is None: hold_back = maxlag
        if hold_back < maxlag: raise ValueError('hold_back must be >= lags if lags is an int ormax(lags) if lags is array_like.')
        return lags, int(hold_back)

    def _setup_regressors(self):
        maxlag, hold_back = self._maxlag, self._hold_back; yname = self.data.ynames if isinstance(self.data.ynames, str) else 'y'
        x = lagmat(self.endog, maxlag, original='ex') if maxlag else np.zeros((self.endog.shape[0], 0))
        if self._lags and len(self._lags) < maxlag: x = x[:, [lag - 1 for lag in self._lags]]
        names = ['%s.L%d' % (yname, lag) for lag in self._lags]; self._k_ar = len(self._lags)
        det = self._deterministics.in_sample(); det_names = [str(c) for c in det.columns]
        if det_names: x = np.column_stack([np.asarray(det.to_numpy(), dtype='float64'), x]); names = det_names + names
        if self.exog is not None: x = np.column_stack([x, self.exog]); names += list(self.data.xnames)
        y, x = self.endog[hold_back:], x[hold_back:]
        if y.shape[0] < x.shape[1]:
            raise ValueError('The model specification cannot be estimated. The model contains %d regressors (%d trend, %d seasonal, %d lags) but after adjustment for hold_back and creation of the lags, there are only %d data points '
                             'available to estimate parameters.' % (x.shape[1], 0 if self._trend == 'n' else len(self._trend), (self._period - int('c' in self._trend)) if self._seasonal else 0, len(self._lags), y.shape[0]))
        self._y, self._x, self._n_det = y, x, len(det_names)
        if 'c' in self._trend: self.k_constant = 1
        elif x.shape[1]: self.k_constant = int(int(np.linalg.matrix_rank(np.column_stack([x, np.ones(x.shape[0])]))) == x.shape[1])
        else: self.k_constant = 0
        self._exog_names = names

    exog_names = property(lambda self: self._exog_names)
    ar_lags = property(lambda self: list(self._lags) if self._lags else None)
    hold_back = property(lambda self: self._hold_back)
    trend = property(lambda self: self._trend)
    seasonal = property(lambda self: self._seasonal)
    period = property(lambda self: self._period)
    deterministic = property(lambda self: self._deterministics if self._user_deterministic else None)
    df_model = property(lambda self: self._x.shape[1])

    def _resid(self, params): return self._y - self._x @ asfloat(params)

    def loglike(self, params):
        """The Gaussian log-likelihood at its own best variance, given the first hold_back values"""
        nobs = self.nobs; resid = self._resid(params); ssr = float(resid @ resid)
        return -(nobs / 2) * (math.log(2 * math.pi) + math.log(ssr / nobs) + 1)

    def score(self, params): return self._x.T @ self._resid(params)
    def information(self, params): return self._x.T @ self._x / self.nobs
    def hessian(self, params): return -self._x.T @ self._x

    def fit(self, cov_type='nonrobust', cov_kwds=None, use_t=False):
        if self._x.shape[1] == 0: return AutoRegResults(self, np.zeros(0), np.zeros((0, 0)))
        res = OLS(self._y, self._x, hasconst=bool(self.k_constant)).fit(cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
        cov = np.asarray(res.cov_params()); use_t = bool(res.use_t); nobs, k = self._y.shape[0], self._x.shape[1]
        if cov_type == 'nonrobust' and not use_t and nobs - k > 0: cov = cov / (nobs / (nobs - k))
        return AutoRegResults(self, np.asarray(res.params), cov, np.asarray(res.normalized_cov_params), use_t=use_t)

    # ---- prediction
    def _bounds(self, start, end):
        n = self.endog.shape[0]; start = 0 if start is None else int(start); end = n - 1 if end is None else int(end)
        if start < 0: start += n
        if end < 0: end += n
        if end < start: raise ValueError('end is before start')
        return start, min(end, n - 1), max(end - (n - 1), 0)

    def _setup_oos_forecast(self, add_forecasts, exog_oos):
        x = np.zeros((add_forecasts, self._x.shape[1]))
        if self._n_det: x[:, :self._n_det] = np.asarray(self._deterministics.out_of_sample(steps=add_forecasts).to_numpy(), dtype='float64')
        if self.exog is not None: x[:, self._n_det + len(self._lags):] = asfloat(exog_oos)[:add_forecasts]
        return x

    def _check_exog(self, exog, exog_oos, num_oos):
        if self.exog is None:
            if exog is not None or exog_oos is not None: raise ValueError('exog and exog_oos cannot be used when the model does not contains exogenous regressors.')
            return None, None
        if exog is not None:
            exog = asfloat(exog); exog = exog[:, None] if exog.ndim == 1 else exog
            if exog.shape != self.exog.shape: raise ValueError('The shape of exog %s must match the shape of the exog variable used to create the model %s.' % (exog.shape, self.exog.shape))
        if exog_oos is not None:
            exog_oos = asfloat(exog_oos); exog_oos = exog_oos[:, None] if exog_oos.ndim == 1 else exog_oos
            if exog_oos.shape[1] != self.exog.shape[1]: raise ValueError('The number of columns in exog_oos (%d) must match the number of columns in the exog variable used to create the model (%d).' % (exog_oos.shape[1], self.exog.shape[1]))
        if num_oos > 0 and exog_oos is None: raise ValueError('exog_oos must be provided when producing out-of-sample forecasts.')
        if exog_oos is not None and num_oos > exog_oos.shape[0]: raise ValueError('start and end indicate that %d out-of-sample predictions must be computed. exog_oos has %d rows but must have at least %d.' % (num_oos, exog_oos.shape[0], num_oos))
        return exog, exog_oos

    def predict(self, params, start=None, end=None, dynamic=False, exog=None, exog_oos=None):
        """Fitted values and forecasts for the rows start..end; rows before hold_back are NaN; dynamic uses forecasts in place of data from that row on"""
        params = asfloat(params); n = self.endog.shape[0]; first, end, num_oos = self._bounds(start, end)
        if first > n: raise ValueError('start must not be more than one step after the end of the data')
        exog, exog_oos = self._check_exog(exog, exog_oos, num_oos); hold_back = self._hold_back
        adj = max(0, hold_back - first); start = first + adj; k_exog = 0 if self.exog is None else self.exog.shape[1]
        parts = []
        if start <= n:
            x = self._x[start - hold_back:end + 1 - hold_back]
            if exog is not None and x.shape[0]: x = x.copy(); x[:, x.shape[1] - k_exog:] = exog[start:end + 1]
            parts.append(x)
        is_static = (isinstance(dynamic, bool) and not dynamic) or self._maxlag == 0
        det_end = self._x.shape[1] - len(self._lags) - k_exog
        if is_static:
            inside = parts[0] @ params if parts else np.zeros(0); out = inside.tolist()
            if num_oos:
                new_x = self._setup_oos_forecast(num_oos, exog_oos).tolist(); fc = []; y = self._y.tolist(); plist = params.tolist()
                for i in range(num_oos):
                    for j, lag in enumerate(self._lags): new_x[i][det_end + j] = y[i - lag] if i - lag < 0 else fc[i - lag]
                    fc.append(sum(a * b for a, b in zip(new_x[i], plist)))
                out += fc
        else:
            dyn = int(dynamic) if not isinstance(dynamic, bool) else 0
            dyn = max(dyn - adj, 0)
            if num_oos: parts.append(self._setup_oos_forecast(num_oos, exog_oos))
            reg = (np.vstack(parts) if parts else np.zeros((0, self._x.shape[1]))).tolist(); plist = params.tolist(); y = self.endog.tolist(); out = []
            for h in range(len(reg)):
                if h >= dyn:
                    for j, lag in enumerate(self._lags): reg[h][det_end + j] = out[h - lag] if h - lag >= dyn else y[h - lag + start]
                out.append(sum(a * b for a, b in zip(reg[h], plist)))
        out = np.asarray([math.nan] * adj + out, dtype='float64')
        if self.data.pandas and self.data.row_labels is not None:
            import vectorphile.pandas as pd
            labels = list(self.data.row_labels); labels = labels + list(range(len(labels), len(labels) + num_oos)) if num_oos and all(isinstance(v, int) for v in labels) else list(range(n + num_oos)) if num_oos else labels
            return pd.Series(out, index=labels[first:first + out.shape[0]])
        return out


class AutoRegResults(LikelihoodModelResults):
    """A fitted autoregression"""

    def __init__(self, model, params, cov_params, normalized_cov_params=None, scale=1.0, use_t=False, summary_text=''):
        super().__init__(model, params, normalized_cov_params, scale)
        self.cov_params_default, self.use_t, self._summary_text = cov_params, use_t, summary_text
        self._nobs, self._n_totobs, self._df_model, self._ar_lags = model.nobs, model.endog.shape[0], model.df_model, model.ar_lags
        self._max_lag = max(self._ar_lags) if self._ar_lags else 0; self._hold_back = model.hold_back

    ar_lags = property(lambda self: self._ar_lags)
    nobs = property(lambda self: self._nobs)
    df_model = property(lambda self: self._df_model)
    df_resid = property(lambda self: self._nobs - self._df_model)
    k_ar = property(lambda self: len(self._ar_lags) if self._ar_lags else 0)
    hold_back = property(lambda self: self._hold_back)

    def _wrap(self, values, names=None):
        if not self.model.data.pandas: return values
        import vectorphile.pandas as pd
        return pd.Series(values, index=list(names if names is not None else self.model.exog_names))

    @property
    def fittedvalues(self): return self.model._x @ self._params
    @property
    def resid(self): return self.model._y - self.model._x @ self._params
    @property
    def sigma2(self): r = self.resid; return float(r @ r) / self._nobs
    @property
    def llf(self): return self.model.loglike(self._params)
    @property
    def aic(self): return eval_measures.aic(self.llf, self._nobs, self._df_model + 1)
    @property
    def bic(self): return eval_measures.bic(self.llf, self._nobs, self._df_model + 1)
    @property
    def hqic(self): return eval_measures.hqic(self.llf, self._nobs, self._df_model + 1)
    @property
    def aicc(self): return eval_measures.aicc(self.llf, self._nobs, self._df_model + 1)
    @property
    def fpe(self): return self.sigma2 * ((self._nobs + self._df_model) / (self._nobs - self._df_model))

    def _lag_repr(self):
        """The lag polynomial 1 - phi1 L - ... as coefficients"""
        lags = self._ar_lags or []; k_exog = 0 if self.model.exog is None else self.model.exog.shape[1]; out = [0.0] * (self._max_lag + 1); out[0] = 1.0
        p = self._params.tolist()[self._df_model - len(lags) - k_exog:self._df_model - k_exog]
        for v, lag in zip(p, lags): out[lag] = -v
        return np.asarray(out)

    @property
    def roots(self):
        """The roots of the lag polynomial: all outside the unit circle for a stationary fit"""
        rep = self._lag_repr()
        return np.asarray([]) if rep.shape[0] == 1 else np.roots(rep) ** -1

    def predict(self, start=None, end=None, dynamic=False, exog=None, exog_oos=None):
        return self.model.predict(self._params, start=start, end=end, dynamic=dynamic, exog=exog, exog_oos=exog_oos)

    def forecast(self, steps=1, exog=None):
        start = self._n_totobs
        return self.predict(start=start, end=start + int(steps) - 1, dynamic=False, exog_oos=exog)

    def get_prediction(self, start=None, end=None, dynamic=False, exog=None, exog_oos=None):
        """Predictions with their variance: the error variance in the data, growing with the horizon after it"""
        mean = self.predict(start=start, end=end, dynamic=dynamic, exog=exog, exog_oos=exog_oos); values = np.asarray(mean.to_numpy() if hasattr(mean, 'to_numpy') else mean)
        var = np.where(np.isnan(values), math.nan, self.sigma2); oos = self.model._bounds(start, end)[2]
        if oos > 0: var[-oos:] = self.sigma2 * np.cumsum(arma2ma(self._lag_repr(), np.ones(1), lags=oos) ** 2)
        return PredictionResults(mean, var)

    def test_serial_correlation(self, lags=None, model_df=None):
        """The Ljung-Box test of the residuals, lag by lag: a table of statistic, p-value and degrees of freedom"""
        from ..stats.diagnostic import acorr_ljungbox
        lags = int(min(self._nobs // 5, 10)) if lags is None else int(lags); model_df = self._df_model if model_df is None else int(model_df)
        lb = acorr_ljungbox(self.resid, lags=lags, boxpierce=False, model_df=model_df)
        import vectorphile.pandas as pd
        stat, p = np.asarray(lb['lb_stat'].to_numpy()), np.asarray(lb['lb_pvalue'].to_numpy()); n = stat.shape[0]
        # statsmodels 0.15 builds this table with column names its data does not have, so every cell there is NaN; these are the numbers it meant
        return pd.DataFrame({'Ljung-Box': stat.tolist(), 'LB P-value': p.tolist(), 'DF': [max(i + 1 - model_df, 0) for i in range(n)]}, index=list(range(1, n + 1)))

    def test_normality(self):
        """The Jarque-Bera test of the residuals"""
        from ..stats.stattools import jarque_bera
        import vectorphile.pandas as pd
        jb, p, skew, kurt = jarque_bera(self.resid)
        return pd.Series([float(jb), float(p), float(skew), float(kurt)], index=['Jarque-Bera', 'P-value', 'Skewness', 'Kurtosis'])

    def test_heteroskedasticity(self, lags=None):
        """Engle's test for variance that depends on earlier squared residuals, lag by lag"""
        from ..stats.diagnostic import het_arch
        import vectorphile.pandas as pd
        lags = int(min(self._nobs // 5, 10)) if lags is None else int(lags); stats, pvals, dfs = [], [], []
        for lag in range(1, lags + 1):
            out = het_arch(self.resid, nlags=lag); stats.append(float(out[0])); pvals.append(float(out[1])); dfs.append(lag)
        return pd.DataFrame({'ARCH-LM': stats, 'P-value': pvals, 'DF': dfs}, index=list(range(1, lags + 1)))

    def diagnostic_summary(self):
        sc, het, norm = self.test_serial_correlation(), self.test_heteroskedasticity(), self.test_normality()
        return Summary('Test of No Serial Correlation\n%s\n\nTest of Normality\n%s\n\nTest of Conditional Homoskedasticity\n%s' % (sc, norm, het))

    def apply(self, endog, exog=None, refit=False, fit_kwargs=None):
        """The same model on other data: with the same parameters, or fitted again for refit=True"""
        m = self.model
        new = AutoReg(endog, m.ar_lags or 0, trend=m.trend, seasonal=m.seasonal, exog=exog, hold_back=m.hold_back, period=m.period)
        if refit: return new.fit(**(fit_kwargs or {}))
        return AutoRegResults(new, self._params, self.cov_params_default, self.normalized_cov_params, use_t=self.use_t)

    def append(self, endog, exog=None, refit=False, fit_kwargs=None):
        y = np.concatenate([self.model.endog, asfloat(endog).reshape(-1)])
        x = None if self.model.exog is None else np.vstack([self.model.exog, asfloat(exog).reshape(-1, self.model.exog.shape[1])])
        return self.apply(y, x, refit=refit, fit_kwargs=fit_kwargs)

    def summary(self, alpha=0.05):
        m = self.model; lags = self._ar_lags or []
        name = 'AutoReg(%d)' % self._max_lag if lags == list(range(1, self._max_lag + 1)) else 'Restr. AutoReg(%d)' % self._max_lag
        if m.seasonal: name = 'Seas. ' + name
        if m.exog is not None: name += '-X'
        left = [('Dep. Variable:', m.data.ynames if isinstance(m.data.ynames, str) else 'y'), ('Model:', name), ('Method:', 'Conditional MLE'), ('No. Observations:', '%d' % self._nobs)]
        right = [('Log Likelihood', '%.3f' % self.llf), ('S.D. of innovations', '%.3f' % math.sqrt(self.sigma2)), ('AIC', '%.3f' % self.aic), ('BIC', '%.3f' % self.bic), ('HQIC', '%.3f' % self.hqic)]
        ci = np.asarray(self.conf_int(alpha).to_numpy() if hasattr(self.conf_int(alpha), 'to_numpy') else self.conf_int(alpha)); roots = self.roots; extra = []
        if roots.shape[0]:
            extra = ['Roots', '%12s %12s %12s %12s' % ('Real', 'Imaginary', 'Modulus', 'Frequency')]
            for i, r in enumerate(np.asarray(roots).tolist()):
                r = complex(r); extra.append('AR.%-3d %10.4f %+11.4fj %12.4f %12.4f' % (i + 1, r.real, r.imag, abs(r), math.atan2(r.imag, r.real) / (2 * math.pi)))
        return Summary(summary_table('AutoReg Model Results', left, right, list(m.exog_names), self._params, np.sqrt(np.diag(self._cov())), np.asarray(self.tvalues.to_numpy() if hasattr(self.tvalues, 'to_numpy') else self.tvalues),
                                     np.asarray(self.pvalues.to_numpy() if hasattr(self.pvalues, 'to_numpy') else self.pvalues), ci, stat_name='t' if self.use_t else 'z', alpha=alpha, extra=extra))


class AROrderSelectionResults:
    """The lags chosen by ar_select_order, with every candidate's information criteria"""

    def __init__(self, model, ics, trend, seasonal, period):
        self._model, self._ics, self._trend, self._seasonal, self._period = model, ics, trend, seasonal, period
        self._aic = {k: v.aic for k, v in sorted(ics, key=lambda r: r[1].aic)}
        self._bic = {k: v.bic for k, v in sorted(ics, key=lambda r: r[1].bic)}
        self._hqic = {k: v.hqic for k, v in sorted(ics, key=lambda r: r[1].hqic)}

    model = property(lambda self: self._model)
    seasonal = property(lambda self: self._seasonal)
    trend = property(lambda self: self._trend)
    period = property(lambda self: self._period)
    aic = property(lambda self: self._aic)
    bic = property(lambda self: self._bic)
    hqic = property(lambda self: self._hqic)
    ar_lags = property(lambda self: self._model.ar_lags)


def ar_select_order(endog, maxlag, ic='bic', glob=False, trend='c', seasonal=False, exog=None, hold_back=None, period=None, missing='none'):
    """The lags of an autoregression with the smallest information criterion: 1..k for each k, or any subset for glob=True"""
    if ic not in ('aic', 'hqic', 'bic'): raise ValueError("ic must be one of: 'aic', 'hqic', 'bic'")
    full = AutoReg(endog, maxlag, trend=trend, seasonal=seasonal, exog=exog, hold_back=hold_back, period=period, missing=missing)
    nexog = full.exog.shape[1] if full.exog is not None else 0; y, x = full._y, full._x; base = x.shape[1] - nexog - maxlag; nobs = y.shape[0]; ics = []; k_const = int(full.k_constant)

    def criteria(resid, df_model):
        sigma2 = float(resid @ resid) / nobs; llf = -nobs * (math.log(2 * math.pi * sigma2) + 1) / 2
        return InformationCriteria(eval_measures.aic(llf, nobs, df_model + 1), eval_measures.bic(llf, nobs, df_model + 1), eval_measures.hqic(llf, nobs, df_model + 1))

    def one(mask, lags):
        cols = list(range(base)) + [base + j for j in range(maxlag) if mask[j]] + list(range(base + maxlag, x.shape[1]))
        if not cols: ics.append((0, criteria(y, 0))); return
        xs = x[:, cols]; beta = np.linalg.pinv(xs) @ y; ics.append((lags or 0, criteria(y - xs @ beta, len(cols) - k_const)))       # statsmodels counts the regressors without the constant here

    if not glob:
        for i in range(maxlag + 1): one([j < i for j in range(maxlag)], tuple(range(1, i + 1)))
    else:
        for bits in range(2 ** maxlag):
            mask = [bool((bits >> j) & 1) for j in range(maxlag)]; one(mask, tuple(j + 1 for j in range(maxlag) if mask[j]))
    ics = sorted(ics, key=lambda r: getattr(r[1], ic)); chosen = ics[0][0]
    model = AutoReg(endog, list(chosen) if chosen else 0, trend=trend, seasonal=seasonal, exog=exog, hold_back=hold_back, period=period, missing=missing)
    return AROrderSelectionResults(model, ics, trend, seasonal, period)
