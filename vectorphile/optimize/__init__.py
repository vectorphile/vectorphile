"""Optimisation: minimise functions with or without bounds and constraints, solve equations, fit curves, linear and integer programs, global searches.
Names, arguments and results are those of scipy.optimize. Starting from a tensor, the function gets tensors and its gradient comes from autograd."""
import math as _math

import vectorphile.numpy as _np
from vectorphile.optimize import _constrained, _local
from vectorphile.optimize._common import (Bounds, Fun as _Fun, LinearConstraint, NonlinearConstraint, OptimizeResult, OptimizeWarning, approx_fprime, bounds_of as _bounds_of,
                                          check_grad, is_tensor as _is_tensor, line_search, rosen, rosen_der, rosen_hess, rosen_hess_prod, vec as _vec)
from vectorphile.optimize._global import basinhopping, brute, differential_evolution, direct, dual_annealing, shgo
from vectorphile.optimize._least import NoConvergence, curve_fit, fsolve, isotonic_regression, least_squares, leastsq, lsq_linear, newton_krylov, nnls, root
from vectorphile.optimize._linear import linear_sum_assignment, linprog, milp
from vectorphile.optimize._local import LbfgsInvHessProduct
from vectorphile.optimize._scalar import (RootResults, bisect, bracket, brent, brenth, brentq, fixed_point, fminbound, golden, minimize_scalar, newton, ridder, root_scalar, toms748)

_TRUST = ('dogleg', 'trust-ncg', 'trust-krylov', 'trust-exact')
_CONS = {'slsqp': _constrained.slsqp, 'trust-constr': _constrained.slsqp, 'cobyla': _constrained.cobyla, 'cobyqa': _constrained.cobyla}
_BOX = {'l-bfgs-b': _local.lbfgsb, 'tnc': _local.newton_cg, 'nelder-mead': _local.nelder_mead, 'powell': _local.powell}
_FREE = {'bfgs': _local.bfgs, 'cg': _local.cg, 'newton-cg': _local.newton_cg}
_TOL = {'nelder-mead': ('xatol', 'fatol'), 'powell': ('xtol', 'ftol'), 'l-bfgs-b': ('ftol', 'gtol'), 'tnc': ('gtol',), 'newton-cg': ('xtol',), 'slsqp': ('ftol',), 'trust-constr': ('ftol',), 'cobyla': ('tol',), 'cobyqa': ('tol',)}


def minimize(fun, x0, args=(), method=None, jac=None, hess=None, hessp=None, bounds=None, constraints=(), tol=None, callback=None, options=None):
    """Minimise a function of several variables.

    method: 'BFGS' (default), 'L-BFGS-B' (default with bounds), 'SLSQP' (default with constraints), 'CG', 'Newton-CG', 'TNC', 'Nelder-Mead', 'Powell',
    'dogleg', 'trust-ncg', 'trust-krylov', 'trust-exact', 'trust-constr', 'COBYLA', 'COBYQA', or a function.
    'trust-constr' runs the SLSQP solver with a tighter tolerance, and 'COBYLA'/'COBYQA' an augmented Lagrangian without derivatives; results agree with SciPy's, iteration counts need not."""
    cons = constraints if isinstance(constraints, (dict, LinearConstraint, NonlinearConstraint)) else tuple(constraints or ())
    if method is None: method = 'SLSQP' if cons else 'L-BFGS-B' if bounds is not None else 'BFGS'
    if callable(method): return method(fun, x0, args=args, jac=jac, hess=hess, hessp=hessp, bounds=bounds, constraints=constraints, callback=callback, **(options or {}))
    m = method.lower(); m = {'neldermead': 'nelder-mead', 'simplex': 'nelder-mead'}.get(m, m); x = _vec(x0); o = dict(options or {}); o.pop('disp', None); eps = o.pop('eps', None)
    if m not in _TRUST and m not in _CONS and m not in _BOX and m not in _FREE: raise ValueError(f'Unknown solver {method}')
    if m in _FREE or m in _TRUST: bounds = None if bounds is None else _warn(f'Method {method} cannot handle bounds.')
    if cons and m not in _CONS: _warn(f'Method {method} cannot handle constraints.')
    b = _bounds_of(bounds, x.size)
    if b is not None and not bool((_np.isfinite(b[0]) | _np.isfinite(b[1])).any()): b = None
    if tol is not None:
        for k in _TOL.get(m, ('gtol',)): o.setdefault(k, tol)
    elif m == 'trust-constr': o.setdefault('ftol', 1e-9)
    if m == 'trust-constr': o['maxiter'] = o.get('maxiter', 1000)
    F = _Fun(fun, x0, args, jac, hess, hessp, b, eps)
    if x.size == 0: raise ValueError('x0 must not be empty')
    if m in _CONS: return _CONS[m](F, x, b, cons, callback, **o)
    if m in _BOX: return _BOX[m](F, x, b, callback=callback, **o)
    if m in _TRUST: return _local.trust(F, x, m, callback=callback, **o)
    if m == 'newton-cg': return _local.newton_cg(F, x, None, callback=callback, **o)
    if 'norm' in o: o['norm_'] = o.pop('norm')
    return _FREE[m](F, x, callback=callback, **o)


def _warn(s): import warnings; warnings.warn(s, RuntimeWarning, stacklevel=3)
def _old(r, full, *extra): return (r.x, r.fun, *extra) if full else r.x
def fmin(func, x0, args=(), xtol=1e-4, ftol=1e-4, maxiter=None, maxfun=None, full_output=0, disp=1, retall=0, callback=None, initial_simplex=None): r = minimize(func, x0, args, 'Nelder-Mead', callback=callback, options=dict(xatol=xtol, fatol=ftol, maxiter=maxiter, maxfev=maxfun, initial_simplex=initial_simplex)); return _old(r, full_output, r.nit, r.nfev, r.status)
def fmin_powell(func, x0, args=(), xtol=1e-4, ftol=1e-4, maxiter=None, maxfun=None, full_output=0, disp=1, retall=0, callback=None, direc=None): r = minimize(func, x0, args, 'Powell', callback=callback, options=dict(xtol=xtol, ftol=ftol, maxiter=maxiter, maxfev=maxfun, direc=direc)); return _old(r, full_output, r.direc, r.nit, r.nfev, r.status)
def fmin_bfgs(f, x0, fprime=None, args=(), gtol=1e-5, norm=_math.inf, epsilon=None, maxiter=None, full_output=0, disp=1, retall=0, callback=None, xrtol=0, **_): r = minimize(f, x0, args, 'BFGS', fprime, callback=callback, options=dict(gtol=gtol, norm=norm, eps=epsilon, maxiter=maxiter, xrtol=xrtol)); return _old(r, full_output, r.jac, r.hess_inv, r.nfev, r.njev, r.status)
def fmin_cg(f, x0, fprime=None, args=(), gtol=1e-5, norm=_math.inf, epsilon=None, maxiter=None, full_output=0, disp=1, retall=0, callback=None, **_): r = minimize(f, x0, args, 'CG', fprime, callback=callback, options=dict(gtol=gtol, eps=epsilon, maxiter=maxiter)); return _old(r, full_output, r.nfev, r.njev, r.status)
def fmin_ncg(f, x0, fprime, fhess_p=None, fhess=None, args=(), avextol=1e-5, epsilon=None, maxiter=None, full_output=0, disp=1, retall=0, callback=None, **_): r = minimize(f, x0, args, 'Newton-CG', fprime, fhess, fhess_p, callback=callback, options=dict(xtol=avextol, eps=epsilon, maxiter=maxiter)); return _old(r, full_output, r.nfev, r.njev, r.nhev, r.status)
def fmin_l_bfgs_b(func, x0, fprime=None, args=(), approx_grad=0, bounds=None, m=10, factr=1e7, pgtol=1e-5, epsilon=1e-8, maxfun=15000, maxiter=15000, callback=None, maxls=20): r = minimize(func, x0, args, 'L-BFGS-B', None if approx_grad else fprime or True, bounds=bounds, callback=callback, options=dict(maxcor=m, ftol=factr * 2.220446049250313e-16, gtol=pgtol, maxfun=maxfun, maxiter=maxiter, eps=epsilon if approx_grad else None)); return r.x, r.fun, {'grad': r.jac, 'task': r.message, 'funcalls': r.nfev, 'nit': r.nit, 'warnflag': min(r.status, 2)}
def fmin_tnc(func, x0, fprime=None, args=(), approx_grad=0, bounds=None, epsilon=1e-8, maxfun=None, **_): r = minimize(func, x0, args, 'TNC', None if approx_grad else fprime or True, bounds=bounds, options=dict(maxfun=maxfun)); return r.x, r.nfev, 1 if r.success else 3
def fmin_slsqp(func, x0, eqcons=(), f_eqcons=None, ieqcons=(), f_ieqcons=None, bounds=(), fprime=None, fprime_eqcons=None, fprime_ieqcons=None, args=(), iter=100, acc=1e-6, iprint=1, disp=None, full_output=0, epsilon=None, callback=None):
    c = [{'type': t, 'fun': f, 'args': args} for t, g in (('eq', eqcons), ('ineq', ieqcons)) for f in g] + [{'type': t, 'fun': f, 'jac': j, 'args': args} for t, f, j in (('eq', f_eqcons, fprime_eqcons), ('ineq', f_ieqcons, fprime_ieqcons)) if f]
    r = minimize(func, x0, args, 'SLSQP', fprime, bounds=bounds or None, constraints=c, callback=callback, options=dict(ftol=acc, maxiter=iter, eps=epsilon)); return _old(r, full_output, r.nit, r.status, r.message)
def fmin_cobyla(func, x0, cons, args=(), consargs=None, rhobeg=1.0, rhoend=1e-4, maxfun=None, disp=None, catol=2e-4, *, callback=None): return minimize(func, x0, args, 'COBYLA', constraints=[{'type': 'ineq', 'fun': f, 'args': args if consargs is None else consargs} for f in (cons if isinstance(cons, (list, tuple)) else [cons])], callback=callback, options=dict(tol=rhoend, maxiter=maxfun, catol=catol)).x


__all__ = [n for n in globals() if n[0] != '_']
