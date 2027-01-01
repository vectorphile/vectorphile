"""Predictions of a time-series model with their uncertainty (statsmodels.tsa.base.prediction)"""
import vectorphile.numpy as np
from vectorphile.scipy import stats as _st


def _values(v): return np.asarray(v.to_numpy() if hasattr(v, 'to_numpy') else v, dtype='float64')


class PredictionResults:
    """The predicted mean, its variance, and intervals from the normal or the t distribution"""

    def __init__(self, predicted_mean, var_pred_mean, dist=None, df=None, row_labels=None):
        self._predicted_mean, self._var_pred_mean = predicted_mean, var_pred_mean
        self._row_labels = row_labels if row_labels is not None else (list(predicted_mean.index) if hasattr(predicted_mean, 'index') else None)
        self._use_pandas = hasattr(predicted_mean, 'index') or row_labels is not None
        if dist is None or dist == 'norm': self.dist, self.dist_args = _st.norm, ()
        elif dist == 't': self.dist, self.dist_args = _st.t, (df,)
        else: self.dist, self.dist_args = dist, ()
        self.df = df

    def _wrap(self, v):
        if not self._use_pandas: return v
        import vectorphile.pandas as pd
        return pd.Series(v, index=list(self._row_labels))

    @property
    def row_labels(self): return self._row_labels
    @property
    def predicted_mean(self): return self._wrap(_values(self._predicted_mean))
    @property
    def var_pred_mean(self): return self._wrap(_values(self._var_pred_mean))
    @property
    def se_mean(self): return self._wrap(np.sqrt(_values(self._var_pred_mean)))
    @property
    def tvalues(self): return self._wrap(_values(self._predicted_mean) / np.sqrt(_values(self._var_pred_mean)))

    def t_test(self, value=0, alternative='two-sided'):
        """(statistic, p-value) for the predicted mean against value"""
        stat = (_values(self._predicted_mean) - value) / np.sqrt(_values(self._var_pred_mean))
        if alternative in ('two-sided', '2-sided', '2s'): p = self.dist.sf(np.abs(stat), *self.dist_args) * 2
        elif alternative in ('larger', 'l'): p = self.dist.sf(stat, *self.dist_args)
        elif alternative in ('smaller', 's'): p = self.dist.cdf(stat, *self.dist_args)
        else: raise ValueError('invalid alternative')
        return stat, p

    def conf_int(self, alpha=0.05):
        mean, se = _values(self._predicted_mean), np.sqrt(_values(self._var_pred_mean)); q = float(self.dist.ppf(1 - alpha / 2.0, *self.dist_args))
        out = np.column_stack([mean - q * se, mean + q * se])
        if not self._use_pandas: return out
        import vectorphile.pandas as pd
        return pd.DataFrame({'lower': out[:, 0].tolist(), 'upper': out[:, 1].tolist()}, index=list(self._row_labels))

    def summary_frame(self, alpha=0.05):
        """A table with the mean, its standard error and the two ends of the interval"""
        import vectorphile.pandas as pd
        mean, se = _values(self._predicted_mean), np.sqrt(_values(self._var_pred_mean)); q = float(self.dist.ppf(1 - alpha / 2.0, *self.dist_args))
        return pd.DataFrame({'mean': mean.tolist(), 'mean_se': se.tolist(), 'mean_ci_lower': (mean - q * se).tolist(), 'mean_ci_upper': (mean + q * se).tolist()},
                            index=list(self._row_labels) if self._row_labels is not None else list(range(mean.shape[0])))
