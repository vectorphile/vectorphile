"""Analysis-of-variance tables for linear models (statsmodels.stats.anova)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

__all__ = ['anova_lm', 'anova_single']


def _table(columns, index):
    import vectorphile.pandas as pd
    return pd.DataFrame({k: list(v) for k, v in columns.items()}, index=list(index))


def anova_single(model, **kwargs):
    """The table for one model fitted from a formula: typ 1 (each term after the ones before it), 2 (each term after all others but its interactions) or 3"""
    test, typ, robust = kwargs.get('test', 'F'), kwargs.get('typ', 1), kwargs.get('robust', None)
    info = getattr(model.model, '_design_info', None)
    if info is None: raise ValueError('anova_lm of one model needs a model made from a formula, which knows its terms')
    if robust not in (None, 'nonrobust'): raise NotImplementedError('robust covariances are not available in anova_lm of vectorphile.statsmodels')
    if test != 'F': raise NotImplementedError('only the F test is available')
    typ = {'I': 1, 'II': 2, 'III': 3}.get(typ, typ); endog, exog = model.model.endog, model.model.exog; k = exog.shape[1]; ssr, df_resid = float(model.ssr), float(model.df_resid)
    terms = list(zip(info.terms, info.term_names, info.term_slices))
    if typ == 1:
        q, _ = np.linalg.qr(exog); effects = (q.T @ endog) ** 2; rows = [(name, float(sl.stop - sl.start), float(np.sum(effects[sl]))) for t, name, sl in terms if t != ()]
        names = [r[0] for r in rows] + ['Residual']; df = [r[1] for r in rows] + [df_resid]; ss = [r[2] for r in rows] + [ssr]
        F = [(s / d) / (ssr / df_resid) for s, d in zip(ss[:-1], df[:-1])] + [math.nan]; p = [float(_st.f.sf(f, d, df_resid)) for f, d in zip(F[:-1], df[:-1])] + [math.nan]
        return _table({'df': df, 'sum_sq': ss, 'mean_sq': [s / d for s, d in zip(ss, df)], 'F': F, 'PR(>F)': p}, names)
    if typ not in (2, 3): raise ValueError('Type %s not understood' % str(typ))
    cov = np.asarray(model.cov_params().to_numpy() if hasattr(model.cov_params(), 'to_numpy') else model.cov_params()); eye = np.eye(k); rows = []
    for t, name, sl in terms:
        if t == () and typ == 2: continue
        L1 = list(range(sl.start, sl.stop)); L2 = []
        if typ == 2:
            for other, _, osl in terms:
                if set(t) < set(other): L1 += list(range(osl.start, osl.stop)); L2 += list(range(osl.start, osl.stop))
        A1 = eye[L1]
        if L2:
            A2 = eye[L2]; q, _ = np.linalg.qr(A1 @ cov @ A2.T, mode='complete'); r = len(L1) - len(L2); L12 = q[:, q.shape[1] - r:].T @ A1
        else: L12, r = A1, len(L1)
        f = model.f_test(L12); fval = float(np.asarray(f.fvalue).reshape(-1)[0]); rows.append((name, fval * r * ssr / df_resid, float(r), fval, float(np.asarray(f.pvalue).reshape(-1)[0]), sl.start))
    rows.sort(key=lambda r: r[5])
    return _table({'sum_sq': [r[1] for r in rows] + [ssr], 'df': [r[2] for r in rows] + [df_resid], 'F': [r[3] for r in rows] + [math.nan], 'PR(>F)': [r[4] for r in rows] + [math.nan]}, [r[0] for r in rows] + ['Residual'])


def anova_lm(*args, **kwargs):
    """One model: its table of terms.  Several nested models, smallest first: each against the one before"""
    typ, test, scale = kwargs.get('typ', 1), kwargs.get('test', 'F'), kwargs.get('scale', None)
    if len(args) == 1: return anova_single(args[0], **kwargs)
    if typ not in (1, 'I'): raise ValueError('Multiple models only supported for type I. Got type %s' % str(typ))
    if test not in ('F', 'Chisq', 'Cp', None): raise ValueError('test not recognized')
    scale = float(args[-1].scale) if scale is None else scale; n = len(args)
    ssr = [float(m.ssr) for m in args]; dfr = [float(m.df_resid) for m in args]
    df_diff = [0.0] + [dfr[i - 1] - dfr[i] for i in range(1, n)]; ss_diff = [math.nan] + [ssr[i - 1] - ssr[i] for i in range(1, n)]; cols = {'df_resid': dfr, 'ssr': ssr, 'df_diff': df_diff, 'ss_diff': ss_diff}
    if test == 'F':
        F = [math.nan] + [ss_diff[i] / df_diff[i] / scale for i in range(1, n)]; cols['F'] = F; cols['Pr(>F)'] = [math.nan] + [float(_st.f.sf(F[i], df_diff[i], dfr[i])) for i in range(1, n)]
    elif test == 'Chisq': cols['Pr(>Chi)'] = [math.nan] + [float(_st.chi2.sf(ss_diff[i] / scale, df_diff[i])) for i in range(1, n)]
    elif test == 'Cp': sigma = math.sqrt(scale); cols['Cp'] = [s + 2 * sigma ** 2 * (float(m.df_model) + 1) for s, m in zip(ssr, args)]
    return _table(cols, list(range(n)))
