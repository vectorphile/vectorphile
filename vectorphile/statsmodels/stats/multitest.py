"""Corrections of p-values for many tests (statsmodels.stats.multitest)"""
import vectorphile.numpy as np

from ..tools.tools import asfloat

multitest_methods_names = {'b': 'Bonferroni', 's': 'Sidak', 'h': 'Holm', 'hs': 'Holm-Sidak', 'sh': 'Simes-Hochberg', 'ho': 'Hommel', 'fdr_bh': 'FDR Benjamini-Hochberg', 'fdr_by': 'FDR Benjamini-Yekutieli',
                            'fdr_tsbh': 'FDR 2-stage Benjamini-Hochberg', 'fdr_tsbky': 'FDR 2-stage Benjamini-Krieger-Yekutieli', 'fdr_gbs': 'FDR adaptive Gavrilov-Benjamini-Sarkar'}


def _ecdf(x): n = len(x); return np.arange(1, n + 1) / float(n)


def _unsort(values, order):
    out = np.empty(values.shape, dtype=str(values.dtype)); out[order] = values
    return out


def multipletests(pvals, alpha=0.05, method='hs', maxiter=1, is_sorted=False, returnsorted=False):
    """(which tests are rejected, the corrected p-values, Sidak's corrected alpha, Bonferroni's corrected alpha).

    method: 'bonferroni', 'sidak', 'holm-sidak', 'holm', 'simes-hochberg', 'hommel', 'fdr_bh', 'fdr_by', 'fdr_tsbh', 'fdr_tsbky', 'fdr_gbs'."""
    pvals = asfloat(pvals).reshape(-1); alphaf = alpha; order = None
    if not is_sorted: order = np.argsort(pvals, kind='stable'); pvals = pvals[order]
    n = pvals.shape[0]; alphacSidak = 1 - (1.0 - alphaf) ** (1.0 / n); alphacBonf = alphaf / float(n); m = method.lower(); down = np.arange(n, 0, -1)
    if m in ('b', 'bonf', 'bonferroni'): reject = pvals <= alphacBonf; corrected = pvals * float(n)
    elif m in ('s', 'sidak'): reject = pvals <= alphacSidak; corrected = -np.expm1(n * np.log1p(-pvals))
    elif m in ('hs', 'holm-sidak', 'h', 'holm'):
        notreject = pvals > (1 - (1.0 - alphaf) ** (1.0 / down) if m in ('hs', 'holm-sidak') else alphaf / down)
        first = np.where(notreject)[0]; start = int(first[0]) if first.size else n
        notreject[start:] = True; reject = ~notreject
        corrected = np.maximum.accumulate(-np.expm1(down * np.log1p(-pvals)) if m in ('hs', 'holm-sidak') else pvals * down)
    elif m in ('sh', 'simes-hochberg'):
        reject = pvals <= alphaf / down
        if bool(np.any(reject)): reject[:int(np.max(np.where(reject)[0]))] = True
        corrected = np.minimum.accumulate((down * pvals)[::-1])[::-1]
    elif m in ('ho', 'hommel'):
        a = pvals.copy()
        for k in range(n, 1, -1):
            cim = float(np.min(k * pvals[-k:] / np.arange(1, k + 1.0)))
            a[-k:] = np.maximum(a[-k:], cim); a[:-k] = np.maximum(a[:-k], np.minimum(k * pvals[:-k], cim))
        corrected = a; reject = a <= alphaf
    elif m in ('fdr_bh', 'fdr_i', 'fdr_p', 'fdri', 'fdrp'): reject, corrected = fdrcorrection(pvals, alpha=alpha, method='indep', is_sorted=True)
    elif m in ('fdr_by', 'fdr_n', 'fdr_c', 'fdrn', 'fdrcorr'): reject, corrected = fdrcorrection(pvals, alpha=alpha, method='n', is_sorted=True)
    elif m in ('fdr_tsbky', 'fdr_2sbky', 'fdr_twostage'): reject, corrected = fdrcorrection_twostage(pvals, alpha=alpha, method='bky', maxiter=maxiter, is_sorted=True)[:2]
    elif m in ('fdr_tsbh', 'fdr_2sbh'): reject, corrected = fdrcorrection_twostage(pvals, alpha=alpha, method='bh', maxiter=maxiter, is_sorted=True)[:2]
    elif m == 'fdr_gbs':
        ii = np.arange(1, n + 1); q = (n + 1.0 - ii) / ii * pvals / (1 - pvals); corrected = np.maximum.accumulate(q)
        reject = corrected <= alpha
    else: raise ValueError('method not recognized')
    corrected = np.where(corrected > 1, 1.0, corrected)
    if is_sorted or returnsorted: return reject, corrected, alphacSidak, alphacBonf
    return _unsort(reject, order), _unsort(corrected, order), alphacSidak, alphacBonf


def fdrcorrection(pvals, alpha=0.05, method='indep', is_sorted=False):
    """(which are rejected, the corrected p-values) controlling the false discovery rate: 'indep' (Benjamini-Hochberg) or 'negcorr' (Benjamini-Yekutieli)"""
    pvals = asfloat(pvals).reshape(-1); order = None
    if not is_sorted: order = np.argsort(pvals, kind='stable'); pvals = pvals[order]
    if method in ('i', 'indep', 'p', 'poscorr'): factor = _ecdf(pvals)
    elif method in ('n', 'negcorr'): factor = _ecdf(pvals) / float(np.sum(1.0 / np.arange(1, pvals.shape[0] + 1)))
    else: raise ValueError('only indep and negcorr implemented')
    reject = pvals <= factor * alpha
    if bool(np.any(reject)): reject[:int(np.max(np.where(reject)[0]))] = True
    corrected = np.minimum.accumulate((pvals / factor)[::-1])[::-1]; corrected = np.where(corrected > 1, 1.0, corrected)
    if not is_sorted: return _unsort(reject, order), _unsort(corrected, order)
    return reject, corrected


def fdrcorrection_twostage(pvals, alpha=0.05, method='bky', maxiter=1, iter=None, is_sorted=False):       # noqa: A002
    """(rejected, corrected p-values, the estimated number of true nulls, the alphas of the stages)"""
    pvals = asfloat(pvals).reshape(-1); order = None
    if iter is not None: maxiter = -1 if iter else 1
    maxiter = -1 if maxiter is True else (1 if maxiter is False else int(maxiter))
    if not is_sorted: order = np.argsort(pvals, kind='stable'); pvals = pvals[order]
    n = pvals.shape[0]
    if method == 'bky': fact = 1.0 + alpha; alpha_prime = alpha / fact
    elif method == 'bh': fact = 1.0; alpha_prime = alpha
    else: raise ValueError("only 'bky' and 'bh' are available as method")
    stages = [alpha_prime]; rej, corr = fdrcorrection(pvals, alpha=alpha_prime, method='indep', is_sorted=True); r1 = int(np.sum(rej))
    if r1 == 0 or r1 == n:
        corr = corr * fact; n0 = n - r1
    else:
        ri_old, it = r1, 0
        while True:
            n0 = 1.0 * n - ri_old; alpha_star = alpha_prime * n / n0; stages.append(alpha_star)
            rej, corr = fdrcorrection(pvals, alpha=alpha_star, method='indep', is_sorted=True); ri = int(np.sum(rej))
            if (maxiter >= 0 and it >= maxiter - 1) or ri == ri_old: break
            if ri < ri_old: raise RuntimeError(' oops - should not be here')
            ri_old = ri; it += 1
        corr = corr * (n0 * 1.0 / n)
        if method == 'bky': corr = corr * (1.0 + alpha)
    corr = np.where(corr > 1, 1.0, corr)
    if not is_sorted: return _unsort(rej, order), _unsort(corr, order), n0, stages
    return rej, corr, n0, stages
