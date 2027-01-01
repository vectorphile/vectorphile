"""ARIMA: regression with ARIMA errors, so a trend is the mean of the series and not a drift in its equation (statsmodels.tsa.arima.model)"""
import vectorphile.numpy as np

from ...base.model import _Named
from ...regression.linear_model import burg as _burg
from ...regression.linear_model import yule_walker as _yule_walker
from ...tools.tools import _is_frame, _is_series, asfloat
from ..statespace.sarimax import SARIMAX, SARIMAXResults
from ..statespace.tools import prepare_trend_data, prepare_trend_spec

__all__ = ['ARIMA', 'ARIMAResults', 'ARIMAResultsWrapper']


class ARIMA(SARIMAX):
    """y[t] = trend + exog @ beta + u[t] with u an ARIMA(p, d, q)(P, D, Q, s) process

    trend defaults to a constant, and to none when the model differences the data (a constant would be differenced away)
    """

    def __init__(self, endog, exog=None, order=(0, 0, 0), seasonal_order=(0, 0, 0, 0), trend=None, enforce_stationarity=True, enforce_invertibility=True, concentrate_scale=False, trend_offset=1, dates=None, freq=None,
                 missing='none', validate_specification=True):
        integrated = order[1] > 0 or seasonal_order[1] > 0
        if trend is None: trend = 'n' if integrated else 'c'
        poly, k_trend = prepare_trend_spec(trend); powers = [i for i, v in enumerate(np.asarray(poly).tolist()) if v]
        if powers and min(powers) < order[1] + seasonal_order[1]:
            raise ValueError('In models with integration (`d > 0`) or seasonal integration (`D > 0`), trend terms of lower order than `d + D` cannot be (as they would be eliminated due to the differencing operation). For example, a constant '
                             'cannot be included in an ARIMA(1, 1, 1) model, but including a linear trend, which would have the same effect as fitting a constant to the differenced data, is allowed.')
        n = len(endog) if not hasattr(endog, 'shape') else endog.shape[0]
        named = _is_frame(exog) or _is_series(exog); user = None if exog is None else asfloat(exog)
        if user is not None and user.ndim == 1: user = user[:, None]
        columns = ([prepare_trend_data(poly, k_trend, n, trend_offset)] if k_trend else []) + ([user] if user is not None else [])
        combined = np.column_stack(columns) if columns else None
        if combined is not None and named:
            user_names = [str(c) for c in exog.columns] if _is_frame(exog) else [str(exog.name) if exog.name is not None else 'x1']
            combined = _Named(combined, [('const' if k == 0 else 'drift' if k == 1 else 'trend.%d' % k) for k in powers] + user_names)
        super().__init__(endog, exog=combined, order=order, seasonal_order=seasonal_order, trend=None, enforce_stationarity=enforce_stationarity, enforce_invertibility=enforce_invertibility,
                         concentrate_scale=concentrate_scale, missing=missing, validate_specification=validate_specification)
        self.trend, self._arima_trend_poly, self._k_arima_trend, self.trend_offset = trend, poly, k_trend, trend_offset
        self._input_exog = user; self.k_exog_user = 0 if user is None else user.shape[1]

    def _init_kwargs(self):
        return dict(order=self.order, seasonal_order=self.seasonal_order, trend=self.trend, enforce_stationarity=self.enforce_stationarity, enforce_invertibility=self.enforce_invertibility, trend_offset=self.trend_offset)

    def _user_exog(self): return self._input_exog

    @property
    def _results_class(self): return ARIMAResults

    @property
    def _model_label(self):
        o = self.order; s = self.seasonal_order; txt = 'ARIMA(%s, %d, %s)' % (self._fmt_order(o[0]), o[1], self._fmt_order(o[2]))
        if s[3]: txt += 'x(%s, %d, %s, %d)' % (self._fmt_order(s[0]), s[1], self._fmt_order(s[2]), s[3])
        return txt

    def fit(self, start_params=None, transformed=True, includes_fixed=False, method=None, method_kwargs=None, gls=None, gls_kwargs=None, cov_type=None, cov_kwds=None, return_params=False, low_memory=False):
        """method: 'statespace' (exact maximum likelihood, the default), or for a pure autoregression without trend and regressors 'yule_walker' or 'burg'"""
        method = 'statespace' if method is None else method
        if method in ('statespace', 'innovations_mle'):
            kw = dict(method_kwargs or {}); kw.setdefault('disp', 0)
            return super().fit(start_params=start_params, transformed=transformed, cov_type=cov_type, cov_kwds=cov_kwds, return_params=return_params, **kw)
        if method not in ('yule_walker', 'burg', 'hannan_rissanen', 'innovations'): raise ValueError('Method "%s" not recognized.' % method)
        if method in ('hannan_rissanen', 'innovations'): raise NotImplementedError('the estimator "%s" is not available in vectorphile.statsmodels; use method="statespace"' % method)
        if self.k_ma_params or self.k_seasonal_ar_params or self.k_seasonal_ma_params or self.order[1] or self.seasonal_order[1] or self._ar_lags != list(range(1, self.k_ar + 1)):
            raise ValueError('%s estimator does not support the given model: it fits an autoregression with all lags up to p and nothing else' % method)
        if self.k_exog: raise NotImplementedError('with a trend or regressors statsmodels alternates this estimator with generalized least squares, which vectorphile.statsmodels does not do; use trend="n" or method="statespace"')
        kw = dict(method_kwargs or {})
        if method == 'yule_walker': rho, sigma = _yule_walker(self.endog, order=self.k_ar, method='adjusted' if kw.get('adjusted') else 'mle', demean=kw.get('demean', False)); sigma2 = float(sigma) ** 2
        else: rho, sigma2 = _burg(self.endog, order=self.k_ar, demean=kw.get('demean', False))
        params = np.concatenate([asfloat(rho).reshape(-1), np.asarray([float(sigma2)])])
        return params if return_params else self.smooth(params, cov_type=cov_type, cov_kwds=cov_kwds)


class ARIMAResults(SARIMAXResults):
    """A fitted ARIMA model"""

    def _future_exog(self, steps, exog):
        m = self.model
        if not m.k_exog: return None
        parts = [prepare_trend_data(m._arima_trend_poly, m._k_arima_trend, steps, m.trend_offset + m.nobs)] if m._k_arima_trend else []
        if m.k_exog_user:
            if exog is None: raise ValueError('Out-of-sample operations in a model with a regression component require additional exogenous values via the `exog` argument.')
            x = asfloat(exog); x = x.reshape(-1, m.k_exog_user) if x.ndim != 2 else x
            if x.shape[0] < steps or x.shape[1] != m.k_exog_user: raise ValueError('Provided exogenous values are not of the appropriate shape. Required (%d, %d), got %s.' % (steps, m.k_exog_user, tuple(x.shape)))
            parts.append(x[:steps])
        return np.column_stack(parts)


ARIMAResultsWrapper = ARIMAResults
