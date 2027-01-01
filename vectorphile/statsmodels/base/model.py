"""What every model of vectorphile.statsmodels shares: reading the data, results, and tests of restrictions"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.sm_exceptions import MissingDataError
from ..tools.tools import _is_frame, _is_series, add_constant, asfloat


class _Named:
    """An array that carries names, as a table does: how a formula hands its columns to a model"""
    def __init__(self, values, names): self.values, self.names = values, names


def _unname(x):
    return (x.values, x.names) if isinstance(x, _Named) else (x, None)


class ModelData:
    """endog and exog as float64 arrays, with their names, and where the constant is"""

    def __init__(self, endog, exog=None, missing='none', hasconst=None, keep_2d=False):
        if missing not in ('none', 'drop', 'raise'): raise ValueError("missing must be 'none', 'drop' or 'raise'")
        (endog, yname), (exog, given_names) = _unname(endog), _unname(exog)
        self.orig_endog, self.orig_exog, self.row_labels, self.pandas = endog, exog, None, yname is not None or given_names is not None
        self.ynames = yname if yname is not None else 'y'
        if _is_series(endog): self.ynames = str(endog.name) if endog.name is not None else 'y'; self.row_labels = list(endog.index); self.pandas = True
        elif _is_frame(endog): self.ynames = [str(c) for c in endog.columns]; self.row_labels = list(endog.index); self.pandas = True; self.ynames = self.ynames[0] if len(self.ynames) == 1 else self.ynames
        y = asfloat(endog) if endog is not None else None
        if y is not None and y.ndim == 2 and y.shape[1] == 1 and not keep_2d: y = y[:, 0]
        x, xnames = None, given_names
        if exog is not None:
            if _is_frame(exog): xnames = [str(c) for c in exog.columns]; self.row_labels = list(exog.index); self.pandas = True
            elif _is_series(exog): xnames = [str(exog.name) if exog.name is not None else 'x1']; self.row_labels = list(exog.index); self.pandas = True
            x = asfloat(exog)
            if x.ndim == 1: x = x[:, None]
            if y is not None and x.shape[0] != y.shape[0]: raise ValueError('endog and exog matrices are different sizes')
        if missing != 'none' and y is not None:
            good = np.isfinite(y) if y.ndim == 1 else np.all(np.isfinite(y), axis=1)
            if x is not None: good = good & np.all(np.isfinite(x), axis=1)
            if not bool(np.all(good)):
                if missing == 'raise': raise MissingDataError('NaNs were encountered in the data')
                y = y[good]; x = x[good] if x is not None else None
                if self.row_labels is not None: self.row_labels = [r for r, g in zip(self.row_labels, good.tolist()) if g]
        self.endog, self.exog, self.k_constant, self.const_idx = y, x, 0, None
        if x is not None:
            self._handle_constant(hasconst)
            if xnames is None:
                spread = np.var(x, axis=0)
                if bool(np.any(spread == 0)):
                    xnames = ['x%d' % i for i in range(1, x.shape[1])]; xnames.insert(int(np.argmin(spread)), 'const')
                else: xnames = ['x%d' % i for i in range(1, x.shape[1] + 1)]
        self.xnames = xnames

    def _handle_constant(self, hasconst):
        x = self.exog
        if hasconst is False: return
        if x.shape[0] == 0 or x.shape[1] == 0: return
        top, low = np.max(x, axis=0), np.min(x, axis=0)
        if not bool(np.all(np.isfinite(top))): raise MissingDataError('exog contains inf or nans')
        flat = np.where(top == low)[0].tolist(); implicit = False
        if len(flat) == 1:
            if float(np.mean(x[:, flat[0]])) != 0: self.k_constant, self.const_idx = 1, flat[0]
            else: implicit = True
        elif len(flat) > 1:
            means = [float(np.mean(x[:, i])) for i in flat]
            ones = [i for i, m in zip(flat, means) if m == 1]; nonzero = [i for i, m in zip(flat, means) if m != 0]
            if ones: self.k_constant, self.const_idx = 1, ones[0]
            elif nonzero: self.k_constant, self.const_idx = 1, nonzero[0]
            else: implicit = True
        else: implicit = True
        if implicit and not hasconst:
            self.k_constant = int(int(np.linalg.matrix_rank(x)) == int(np.linalg.matrix_rank(add_constant(x, has_constant='add')))); self.const_idx = None
        elif hasconst: self.k_constant = 1


class Model:
    """A statistical model of endog (what is explained) by exog (what explains it)"""
    _keep_2d = False

    def __init__(self, endog, exog=None, missing='none', hasconst=None, **kwargs):
        self.data = ModelData(endog, exog, missing=missing, hasconst=hasconst, keep_2d=self._keep_2d)
        self.endog, self.exog, self.k_constant = self.data.endog, self.data.exog, self.data.k_constant
        self._init_keys = list(kwargs); self.formula = None
        for k, v in kwargs.items(): setattr(self, k, v)

    endog_names = property(lambda self: self.data.ynames)
    exog_names = property(lambda self: self.data.xnames)

    @classmethod
    def from_formula(cls, formula, data, subset=None, drop_cols=None, *args, **kwargs):
        """The model described by a formula such as 'y ~ x1 + x2', with the columns of a table or dict"""
        from ..formula.design import design
        y, x, names, yname, info = design(formula, data, subset=subset, drop_cols=drop_cols)
        model = cls(_Named(y, yname), _Named(x, names), *args, **kwargs)
        model.formula, model._design_info = formula, info
        return model

    def _exog_for(self, exog):
        """New explaining values for predict: an array, or with a formula model a table or dict"""
        if exog is None: return self.exog
        info = getattr(self, '_design_info', None)
        if info is not None and (isinstance(exog, dict) or _is_frame(exog)):
            from ..formula.design import design_exog
            return design_exog(info, exog)
        x = asfloat(exog)
        if x.ndim == 1: x = x[:, None] if self.exog is not None and self.exog.shape[1] == 1 else x[None, :]
        return x


class Results:
    """What a fit returned: the parameters and everything computed from them"""

    def __init__(self, model, params, **kwargs):
        self.model, self.params = model, params; self.__dict__.update(kwargs)

    def _wrap(self, values, names=None):
        """A column with the parameters' names when the model was given a table"""
        if not self.model.data.pandas or not getattr(self.model, '_wrap_results', True): return values
        import vectorphile.pandas as pd
        return pd.Series(values, index=list(names if names is not None else self.model.exog_names))


class ContrastResults:
    """The outcome of a t test, an F test or a Wald test of restrictions on the parameters"""

    def __init__(self, t=None, F=None, sd=None, effect=None, df_denom=None, df_num=None, alpha=0.05, distribution=None, statistic=None, pvalue=None, **kwds):
        self.effect, self.sd, self.df_denom, self.df_num, self.distribution = effect, sd, df_denom, df_num, distribution
        if F is not None:
            self.distribution = 'F'; self.fvalue = self.statistic = F; self.pvalue = _st.f.sf(F, df_num, df_denom)
        elif t is not None:
            self.distribution = 't'; self.tvalue = self.statistic = t; self.pvalue = _st.t.sf(np.abs(t), df_denom) * 2
        else:
            self.statistic, self.pvalue = statistic, pvalue
            if distribution == 'norm': self.tvalue = statistic
            if distribution == 'chi2': self.df_denom = df_num

    def conf_int(self, alpha=0.05):
        """The confidence interval of the tested combinations, one row each"""
        if self.effect is None: raise NotImplementedError('Confidence Interval not available')
        q = float(_st.t.ppf(1 - alpha / 2.0, self.df_denom)) if self.distribution == 't' else float(_st.norm.ppf(1 - alpha / 2.0))
        effect, sd = np.atleast_1d(np.asarray(self.effect)).reshape(-1), np.atleast_1d(np.asarray(self.sd)).reshape(-1)
        return np.column_stack([effect - q * sd, effect + q * sd])

    def summary(self, xname=None, alpha=0.05, title=None):
        if self.effect is None: return '<%s test: statistic=%s, p=%s, df_denom=%s, df_num=%s>' % (self.distribution, self.statistic, self.pvalue, self.df_denom, self.df_num)
        flat = lambda v: np.atleast_1d(np.asarray(v)).reshape(-1).tolist()       # noqa: E731
        ci = self.conf_int(alpha).tolist(); eff, sd, st, pv = flat(self.effect), flat(self.sd), flat(self.statistic), flat(self.pvalue)
        head = '%-12s %10s %10s %10s %10s %10s %10s' % ('', 'coef', 'std err', 't' if self.distribution == 't' else 'z', 'P>|%s|' % ('t' if self.distribution == 't' else 'z'), '[%g' % (alpha / 2), '%g]' % (1 - alpha / 2))
        rows = ['%-12s %10.4f %10.3f %10.3f %10.3f %10.3f %10.3f' % ((xname[i] if xname else 'c%d' % i), eff[i], sd[i], st[i], pv[i], ci[i][0], ci[i][1]) for i in range(len(eff))]
        return '\n'.join([title or 'Test for Constraints', '=' * len(head), head, '-' * len(head)] + rows + ['=' * len(head)])

    def __str__(self): return self.summary() if self.effect is not None else self.summary()
    __repr__ = __str__


class _Linear:
    """a1*b1 + a2*b2 + ... + c, for reading restrictions written as text"""
    def __init__(self, coefs, const=0.0): self.coefs, self.const = coefs, const
    def _lift(self, o): return o if isinstance(o, _Linear) else _Linear({}, float(o))
    def __add__(self, o): o = self._lift(o); return _Linear({k: self.coefs.get(k, 0.0) + o.coefs.get(k, 0.0) for k in set(self.coefs) | set(o.coefs)}, self.const + o.const)
    __radd__ = __add__
    def __neg__(self): return _Linear({k: -v for k, v in self.coefs.items()}, -self.const)
    def __pos__(self): return self
    def __sub__(self, o): return self + (-self._lift(o))
    def __rsub__(self, o): return self._lift(o) + (-self)
    def __mul__(self, o):
        o = self._lift(o)
        if o.coefs and self.coefs: raise ValueError('a restriction must be linear in the parameters')
        a, b = (self, o.const) if self.coefs or not o.coefs else (o, self.const)
        return _Linear({k: v * b for k, v in a.coefs.items()}, a.const * b)
    __rmul__ = __mul__
    def __truediv__(self, o):
        o = self._lift(o)
        if o.coefs: raise ValueError('a restriction must be linear in the parameters')
        return self * (1.0 / o.const)


def parse_constraints(text, names):
    """(R, q) with R @ params = q, from 'x1 = 0, x2 = x3' or a list of such texts"""
    import ast
    parts = []
    for piece in ([text] if isinstance(text, str) else list(text)):
        depth, start = 0, 0
        for i, ch in enumerate(piece):
            depth += ch in '([' ; depth -= ch in ')]'
            if ch == ',' and depth == 0: parts.append(piece[start:i]); start = i + 1
        parts.append(piece[start:])
    rows, q = [], []
    order = sorted(range(len(names)), key=lambda i: -len(names[i]))
    for part in parts:
        part = part.strip()
        while part.startswith('(') and part.endswith(')') and '=' in part: part = part[1:-1].strip()
        if not part: continue
        sides = part.split('=')
        for i in order: sides = [s.replace(names[i], ' _p%d_ ' % i) for s in sides]
        scope = {'_p%d_' % i: _Linear({i: 1.0}) for i in range(len(names))}
        forms = []
        for s in sides:
            value = eval(compile(ast.parse(s.strip(), mode='eval'), '<restriction>', 'eval'), {'__builtins__': {}}, scope)       # noqa: S307  (names and numbers only)
            forms.append(value if isinstance(value, _Linear) else _Linear({}, float(value)))
        if len(forms) == 1: forms.append(_Linear({}, 0.0))
        for left, right in zip(forms[:-1], forms[1:]):
            d = left - right; rows.append([d.coefs.get(i, 0.0) for i in range(len(names))]); q.append(-d.const)
    return np.asarray(rows, dtype='float64'), np.asarray(q, dtype='float64')


class LikelihoodModelResults(Results):
    """Results with a covariance of the parameters: standard errors, tests and intervals"""
    use_t = False

    def __init__(self, model, params, normalized_cov_params=None, scale=1.0, **kwargs):
        super().__init__(model, params, **kwargs)
        self.normalized_cov_params, self.scale = normalized_cov_params, scale
        self._cache = {}

    def _cov(self):
        """The covariance matrix of the parameters as an array"""
        if getattr(self, 'cov_params_default', None) is not None: return self.cov_params_default
        if self.normalized_cov_params is None: raise ValueError('need covariance of parameters for computing (unnormalized) covariances')
        return self.normalized_cov_params * self.scale

    def cov_params(self, r_matrix=None, column=None, scale=None, cov_p=None, other=None):
        """The covariance of the parameters; of R @ params for r_matrix; of chosen parameters for column"""
        if cov_p is None: cov_p = self._cov() if scale is None or getattr(self, 'cov_params_default', None) is not None else self.normalized_cov_params * scale
        if column is not None:
            idx = np.atleast_1d(np.asarray(column)).tolist()
            return cov_p[idx[0], idx[0]] if np.asarray(column).ndim == 0 else cov_p[idx][:, idx]
        if r_matrix is not None:
            r = np.atleast_2d(asfloat(r_matrix)); other = r if other is None else np.atleast_2d(asfloat(other))
            return r @ cov_p @ other.T
        return cov_p

    @property
    def bse(self): return self._wrap(np.sqrt(np.diag(self._cov())))
    @property
    def _params(self): return np.asarray(self.params.to_numpy() if hasattr(self.params, 'to_numpy') else self.params)
    @property
    def tvalues(self): return self._wrap(self._params / np.sqrt(np.diag(self._cov())))
    @property
    def _df_test(self): return getattr(self, 'df_resid_inference', None) or self.df_resid

    @property
    def pvalues(self):
        t = np.abs(self._params / np.sqrt(np.diag(self._cov())))
        return self._wrap(_st.t.sf(t, self._df_test) * 2 if self.use_t else _st.norm.sf(t) * 2)

    def conf_int(self, alpha=0.05, cols=None):
        """The confidence interval of every parameter: one row each, lower and upper"""
        bse, params = np.sqrt(np.diag(self._cov())), self._params
        q = float(_st.t.ppf(1 - alpha / 2, self._df_test)) if self.use_t else float(_st.norm.ppf(1 - alpha / 2))
        out = np.column_stack([params - q * bse, params + q * bse])
        if cols is not None: return out[np.asarray(cols).tolist()]
        if self.model.data.pandas and getattr(self.model, '_wrap_results', True):
            import vectorphile.pandas as pd
            return pd.DataFrame({0: out[:, 0], 1: out[:, 1]}, index=list(self.model.exog_names))
        return out

    def _restriction(self, r_matrix, q_matrix=None):
        if isinstance(r_matrix, str) or (isinstance(r_matrix, (list, tuple)) and r_matrix and isinstance(r_matrix[0], str)): return parse_constraints(r_matrix, list(self.model.exog_names))
        if isinstance(r_matrix, tuple) and len(r_matrix) == 2 and q_matrix is None: r_matrix, q_matrix = r_matrix
        r = np.atleast_2d(asfloat(r_matrix)); k = self._params.shape[0]
        if r.shape[1] != k: raise ValueError('r_matrix and params are not aligned')
        return r, (np.zeros(r.shape[0]) if q_matrix is None else np.atleast_1d(asfloat(q_matrix)).reshape(-1))

    def t_test(self, r_matrix, cov_p=None, use_t=None):
        """Tests that each row of r_matrix times the parameters is zero (or the value given after '=' in a text)"""
        r, q = self._restriction(r_matrix)
        effect = r @ self._params; cov = r @ (self._cov() if cov_p is None else cov_p) @ r.T; sd = np.sqrt(np.diag(cov)); t = (effect - q) / sd
        use_t = self.use_t if use_t is None else use_t
        if r.shape[0] == 1: sd, t = sd.reshape(1, 1), t.reshape(1, 1)          # one restriction: statsmodels' shapes
        pvalue = _st.t.sf(np.abs(t), self._df_test) * 2 if use_t else _st.norm.sf(np.abs(t)) * 2
        if r.shape[0] == 1: pvalue = float(pvalue.reshape(-1)[0])
        out = ContrastResults(effect=effect, statistic=t, sd=sd, df_denom=self._df_test, distribution='t' if use_t else 'norm', pvalue=pvalue)
        out.tvalue = t
        return out

    def f_test(self, r_matrix, cov_p=None, invcov=None): return self.wald_test(r_matrix, cov_p=cov_p, invcov=invcov, use_f=True, scalar=True)

    def wald_test(self, r_matrix, cov_p=None, invcov=None, use_f=None, df_constraints=None, scalar=None):
        """Tests all the restrictions at once: an F test when use_f (or the model uses t), else a chi-square test"""
        use_f = self.use_t if use_f is None else use_f
        r, q = self._restriction(r_matrix); J = float(r.shape[0]) if df_constraints is None else float(df_constraints)
        rb = r @ self._params - q
        if invcov is None: invcov = np.linalg.pinv(r @ (self._cov() if cov_p is None else cov_p) @ r.T)
        F = float(rb @ invcov @ rb)
        if use_f: return ContrastResults(F=F / J, df_denom=self._df_test, df_num=J)
        return ContrastResults(statistic=F, df_num=J, distribution='chi2', pvalue=float(_st.chi2.sf(F, J)))

    def normal_quantile(self, alpha): return float(_st.norm.ppf(1 - alpha / 2))


def robust_covariance(res, cov_type, use_t=None, **kwds):
    """Sets on res the sandwich covariance of a likelihood model: inverse Hessian, scores, inverse Hessian.

    'HC0'..'HC3' (all the same for these models, as in statsmodels), 'HAC' with maxlags, 'cluster' with groups."""
    model, params = res.model, res._params
    res.cov_type = cov_type; use_t = res.use_t if use_t is None else use_t
    res.cov_kwds = {'use_t': use_t}; res.use_t = use_t; res.df_resid_inference = None
    kind = cov_type.upper() if cov_type.upper() in ('HC0', 'HC1', 'HC2', 'HC3', 'HAC') else cov_type
    if kind == 'nonrobust': res.cov_params_default = None; return res
    scores = np.asarray(model.score_obs(params)); bread = np.linalg.inv(np.asarray(model.hessian(params))); nobs, k = scores.shape
    freq = getattr(model, 'freq_weights', None)
    if freq is not None and kind != 'cluster': scores = scores / np.sqrt(np.asarray(freq, dtype='float64'))[:, None]
    if kind in ('HC0', 'HC1', 'HC2', 'HC3'):
        if kwds: raise ValueError('heteroscedasticity robust covariance does not use keywords')
        cov = bread @ (scores.T @ scores) @ bread
    elif kind == 'HAC':
        if 'maxlags' not in kwds: raise KeyError('maxlags')
        maxlags = int(kwds['maxlags']); kernel = kwds.get('kernel', kwds.get('weights_func', 'bartlett')); use_correction = kwds.get('use_correction', False)
        if callable(kernel): weights = asfloat(kernel(maxlags)).tolist()
        elif kernel == 'bartlett': weights = [1 - i / (maxlags + 1.0) for i in range(maxlags + 1)]
        elif kernel == 'uniform': weights = [1.0] * (maxlags + 1)
        else: raise ValueError("kernel must be 'bartlett', 'uniform' or a function of the number of lags")
        S = weights[0] * (scores.T @ scores)
        for lag in range(1, maxlags + 1):
            part = scores[lag:].T @ scores[:-lag]; S = S + weights[lag] * (part + part.T)
        cov = bread @ S @ bread
        if use_correction: cov = cov * (nobs / float(nobs - k))
        res.cov_kwds.update(maxlags=maxlags, use_correction=use_correction)
    elif kind == 'cluster':
        if 'groups' not in kwds: raise ValueError('cluster covariance needs groups')
        groups = np.asarray(kwds['groups'].to_numpy() if hasattr(kwds['groups'], 'to_numpy') else kwds['groups']).reshape(-1)
        labels, inverse = np.unique(groups, return_inverse=True); sums = np.zeros((labels.shape[0], k)); np.add.at(sums, inverse, scores); n_groups = labels.shape[0]
        use_correction = kwds.get('use_correction', True); cov = bread @ (sums.T @ sums) @ bread
        if use_correction: cov = cov * (n_groups / (n_groups - 1.0) * ((nobs - 1.0) / float(nobs - k)))
        res.cov_kwds.update(groups=groups, use_correction=use_correction); res.n_groups = n_groups
        if kwds.get('df_correction', None) is not False: res.df_resid_inference = n_groups - 1
    else: raise ValueError('cov_type not recognized. See docstring for available options and spelling')
    res.cov_params_default = cov
    return res


def _fmt(v, width=10, digits=4):
    if v is None: return ' ' * width
    if isinstance(v, str): return v.rjust(width)
    if math.isnan(v): return 'nan'.rjust(width)
    a = abs(v)
    if a != 0 and (a >= 10 ** (width - digits - 2) or a < 10 ** (-digits)): return ('%.*e' % (max(digits - 2, 1), v)).rjust(width)
    return ('%.*f' % (digits, v)).rjust(width)


def summary_table(title, left, right, names, params, bse, stat, pvalues, ci, stat_name='t', alpha=0.05, notes=(), extra=()):
    """A text summary in the layout of statsmodels: a two-column header, the coefficient table, then diagnostics and notes"""
    width = 78; lines = [title.center(width), '=' * width]
    for i in range(max(len(left), len(right))):
        l = left[i] if i < len(left) else ('', ''); r = right[i] if i < len(right) else ('', '')
        lines.append(('%-20s %17s' % (l[0], l[1])).ljust(39) + ('   %-20s %14s' % (r[0], r[1])))
    lines.append('=' * width)
    name_w = max([10] + [len(n) for n in names]); name_w = min(name_w, 25)
    lines.append('%s %10s %10s %10s %10s %10s %10s' % (' ' * name_w, 'coef', 'std err', stat_name, 'P>|%s|' % stat_name, '[%.3g' % (alpha / 2), '%.3g]' % (1 - alpha / 2)))
    lines.append('-' * width)
    for i, n in enumerate(names):
        lines.append('%s %s %s %s %s %s %s' % (n[:name_w].ljust(name_w), _fmt(params[i]), _fmt(bse[i], 10, 3), _fmt(stat[i], 10, 3), _fmt(pvalues[i], 10, 3), _fmt(ci[i][0], 10, 3), _fmt(ci[i][1], 10, 3)))
    lines.append('=' * width)
    for i in range(0, len(extra), 2):
        l = extra[i]; r = extra[i + 1] if i + 1 < len(extra) else ('', '')
        lines.append(('%-20s %17s' % (l[0], l[1])).ljust(39) + ('   %-20s %14s' % (r[0], r[1])))
    if extra: lines.append('=' * width)
    if notes: lines.append(''); lines.append('Notes:'); lines.extend('[%d] %s' % (i + 1, n) for i, n in enumerate(notes))
    return '\n'.join(lines)


class Summary:
    """A summary as text: print it, or use as_text()"""
    def __init__(self, text): self._text = text
    def as_text(self): return self._text
    def __str__(self): return self._text
    __repr__ = __str__
    def as_html(self): return '<pre>%s</pre>' % self._text.replace('&', '&amp;').replace('<', '&lt;')
    _repr_html_ = as_html
