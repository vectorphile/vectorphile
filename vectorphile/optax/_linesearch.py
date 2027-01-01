"""Line searches: pick how far to move along an update by trying the loss there.

Both take the loss function itself as ``value_fn`` at update time:

    updates, state = opt.update(grad, state, params, value=value, grad=grad, value_fn=loss)

The zoom search needs the gradient of the loss at its trial points.  It gets it
from vectorphile's own autograd, so the loss must be written with operations a
vectorphile ``Tensor`` supports.  A loss that cannot be may carry its own
``value_and_grad`` attribute: a function ``params -> (value, grads)``.
"""
from __future__ import annotations

import inspect
import math
from typing import Any, NamedTuple

from vectorphile import numpy as np
from vectorphile.core.tensor import Tensor

from . import _base as base
from . import _transform as tr
from . import _tree as T
from ._wrappers import chain

_INF = float('inf')


def _num(v):
    """A loss value as a Python number"""
    if isinstance(v, Tensor): v = v._data
    if isinstance(v, (int, float)): return float(v)
    return float(np.asarray(v).reshape(()).item())


def value_and_grad(value_fn):
    """A function returning the loss and its gradient with respect to the first argument"""
    own = getattr(value_fn, 'value_and_grad', None)
    if own is not None:
        def given(params, *args, **kwargs):
            v, g = own(params, *args, **kwargs)
            return _num(v), g
        return given

    def vg(params, *args, **kwargs):
        leaves, treedef = T.tree_flatten(params)
        tensors = [Tensor(np.asarray(x), requires_grad=True) for x in leaves]
        out = value_fn(treedef.unflatten(tensors), *args, **kwargs)
        if not isinstance(out, Tensor):
            raise TypeError('The gradient of `value_fn` is needed, but it returned %s and not a vectorphile Tensor. Write it with Tensor '
                            'operations, or give it a `value_and_grad` attribute that returns (value, grads).' % (type(out).__name__,))
        out.backward()
        grads = [t.grad._data if t.grad is not None else np.zeros_like(t._data) for t in tensors]
        return _num(out), treedef.unflatten(grads)
    return vg


def _extract_fns_kwargs(fns, kwargs):
    names = [list(inspect.signature(fn).parameters.keys()) for fn in fns]
    fns_kwargs = [{k: v for k, v in kwargs.items() if k in n} for n in names]
    every = [k for n in names for k in n]
    return fns_kwargs, {k: v for k, v in kwargs.items() if k not in every}


def _max(a, b):
    return float('nan') if (a != a or b != b) else max(a, b)


def _min(a, b):
    return float('nan') if (a != a or b != b) else min(a, b)


def _slope(a, b):
    return float(np.real(T.tree_vdot(a, T.tree_conj(b))))


# ---------------------------------------------------------------------------
# Backtracking (Armijo)
# ---------------------------------------------------------------------------

class BacktrackingLinesearchInfo(NamedTuple):
    num_linesearch_steps: Any
    decrease_error: Any


class ScaleByBacktrackingLinesearchState(NamedTuple):
    learning_rate: Any
    value: Any
    grad: Any
    info: Any


def scale_by_backtracking_linesearch(max_backtracking_steps, slope_rtol=0.0001, decrease_factor=0.8, increase_factor=1.5,
                                     max_learning_rate=1.0, atol=0.0, rtol=0.0, store_grad=False, verbose=False):
    """Shrink the step until the loss has gone down enough (the Armijo condition)"""
    def init_fn(params):
        grad = T.tree_zeros_like(params) if store_grad else None
        return ScaleByBacktrackingLinesearchState(learning_rate=1.0, value=_INF, grad=grad,
                                                  info=BacktrackingLinesearchInfo(num_linesearch_steps=0, decrease_error=_INF))

    def decrease_error_of(stepsize, slope, value, new_value):
        err = new_value - (1.0 + rtol) * value - stepsize * slope_rtol * slope
        return _INF if err != err else max(err, 0.0)

    def update_fn(updates, state, params, *, value, grad, value_fn, **extra_args):
        (fn_kwargs,), remaining = _extract_fns_kwargs((value_fn,), extra_args)
        if remaining:
            raise TypeError('Unexpected keyword arguments passed to `scale_by_backtracking_linesearch.update`. These arguments were not '
                            'consumed by `value_fn`: %s. Ensure that all extra keyword arguments are accepted by `value_fn`.'
                            % (sorted(remaining.keys()),))
        value = _num(value)
        slope = _slope(updates, grad)
        vg = value_and_grad(value_fn) if store_grad else None
        learning_rate = min(increase_factor * state.learning_rate, max_learning_rate) if max_learning_rate is not None \
            else increase_factor * state.learning_rate
        new_value, new_grad, err, it = value, T.tree_zeros_like(params), _INF, 0
        while not (err <= atol) and it <= max_backtracking_steps:
            if it > 0: learning_rate = decrease_factor * learning_rate
            new_params = T.tree_add_scale(params, learning_rate, updates)
            new_value = _num(value_fn(new_params, **fn_kwargs))
            err = decrease_error_of(learning_rate, slope, value, new_value)
            if store_grad and (err <= atol or it == max_backtracking_steps):
                new_grad = vg(new_params, **fn_kwargs)[1]
            it += 1
        if verbose and err > atol:
            print('INFO: optax.scale_by_backtracking_linesearch:\nBacktracking linesearch failed to find a stepsize ensuring sufficent '
                  'decrease.\nValue at current params: %s,\nSlope along update direction: %s\nStepsize: %s\nDecrease Error: %s'
                  % (value, slope, learning_rate, err))
        new_learning_rate = 0.0 if math.isinf(err) else learning_rate
        info = BacktrackingLinesearchInfo(num_linesearch_steps=it, decrease_error=err)
        return T.tree_scale(new_learning_rate, updates), ScaleByBacktrackingLinesearchState(
            learning_rate=new_learning_rate, value=new_value, grad=new_grad if store_grad else None, info=info)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Zoom (strong Wolfe)
# ---------------------------------------------------------------------------

class ZoomLinesearchInfo(NamedTuple):
    num_linesearch_steps: Any
    decrease_error: Any
    curvature_error: Any


class ScaleByZoomLinesearchState(NamedTuple):
    learning_rate: Any
    value: Any
    grad: Any
    info: Any


def _div(a, b):
    try: return a / b
    except ZeroDivisionError:
        if a != a or a == 0: return float('nan')
        return math.copysign(_INF, a) * (math.copysign(1.0, b))


def _cubicmin(a, fa, fpa, b, fb, c, fc):
    """The minimizer of the cubic through (a, fa), (b, fb), (c, fc) with slope fpa at a"""
    try:
        C = fpa; db = b - a; dc = c - a
        denom = (db * dc) ** 2 * (db - dc)
        r0 = fb - fa - C * db; r1 = fc - fa - C * dc
        A = _div(dc ** 2 * r0 - db ** 2 * r1, denom)
        B = _div(-dc ** 3 * r0 + db ** 3 * r1, denom)
        radical = B * B - 3.0 * A * C
        if radical != radical or radical < 0: return float('nan')
        return a + _div(-B + math.sqrt(radical), 3.0 * A)
    except (OverflowError, ValueError):
        return float('nan')


def _quadmin(a, fa, fpa, b, fb):
    """The minimizer of the parabola through (a, fa), (b, fb) with slope fpa at a"""
    try:
        db = b - a
        B = _div(fb - fa - fpa * db, db ** 2)
        return a - _div(fpa, 2.0 * B)
    except (OverflowError, ValueError):
        return float('nan')


def _zoom_search(vg, fn_kwargs, updates, params, value, grad, stepsize_guess, *, max_linesearch_steps, max_stepsize, tol, increase_factor,
                 slope_rtol, curv_rtol, approx_dec_rtol, interval_threshold, verbose):
    def on_line(stepsize):
        v, g = vg(T.tree_add_scale(params, stepsize, updates), **fn_kwargs)
        return v, g, float(np.real(T.tree_vdot(T.tree_conj(g), updates)))

    def decrease_error_of(stepsize, value_step, slope_step):
        err = value_step - value_init - slope_rtol * stepsize * slope_init
        if approx_dec_rtol is not None:
            approx = slope_step - (2 * slope_rtol - 1.0) * slope_init
            delta = value_step - value_init - approx_dec_rtol * abs(value_init)
            err = _min(_max(approx, delta), err)
        err = _max(err, 0.0)
        return _INF if err != err else err

    def curvature_error_of(slope_step):
        err = _max(abs(slope_step) - curv_rtol * abs(slope_init), 0.0)
        return _INF if err != err else err

    value_init = value
    slope_init = float(np.real(T.tree_vdot(updates, grad)))
    count = 0
    stepsize, val, grd, slope = 0.0, value, grad, slope_init
    dec_err = curv_err = _INF
    interval_found = done = failed = False
    low, value_low, slope_low = 0.0, value, slope_init
    high, value_high, slope_high = 0.0, value, slope_init
    cubic_ref, value_cubic_ref = 0.0, value
    safe_stepsize, safe_value, safe_grad = 0.0, value, grad

    while not (done or failed):
        if not interval_found:
            prev_stepsize, prev_value, prev_slope = stepsize, val, slope
            new_stepsize = stepsize_guess if count == 0 else increase_factor * prev_stepsize
            max_reached = False
            if max_stepsize is not None:
                max_reached = new_stepsize >= max_stepsize
                new_stepsize = min(new_stepsize, max_stepsize)
            new_value, new_grad, new_slope = on_line(new_stepsize)
            dec_err = decrease_error_of(new_stepsize, new_value, new_slope)
            curv_err = curvature_error_of(new_slope)
            new_error = _max(dec_err, curv_err)
            if dec_err <= tol: safe_stepsize, safe_value, safe_grad = new_stepsize, new_value, new_grad
            set_high_to_new = (dec_err > 0.0) or ((new_value >= prev_value) and count > 0)
            set_low_to_new = (new_slope >= 0.0) and not set_high_to_new
            if set_low_to_new:
                low, value_low, slope_low, high, value_high, slope_high = new_stepsize, new_value, new_slope, prev_stepsize, prev_value, prev_slope
            else:
                low, value_low, slope_low, high, value_high, slope_high = prev_stepsize, prev_value, prev_slope, new_stepsize, new_value, new_slope
            interval_found = set_high_to_new or set_low_to_new or (new_error <= tol)
            done = (new_error <= tol) or (max_reached and not interval_found)
            if verbose and max_reached and not interval_found:
                print('INFO: optax.scale_by_zoom_linesearch: no interval satisfying curvature condition. Consider increasing maximal '
                      'possible stepsize of the linesearch. Stepsize reached: %s' % (new_stepsize,))
            failed = (count + 1 >= max_linesearch_steps) and not done
            count += 1
            stepsize, val, grd, slope = new_stepsize, new_value, new_grad, new_slope
            cubic_ref, value_cubic_ref = low, value_low
        else:
            delta = abs(high - low)
            left, right = min(high, low), max(high, low)
            cubic_chk, quad_chk = 0.2 * delta, 0.1 * delta
            too_small = delta <= interval_threshold
            middle_cubic = _cubicmin(low, value_low, slope_low, high, value_high, cubic_ref, value_cubic_ref)
            use_cubic = (middle_cubic > left + cubic_chk) and (middle_cubic < right - cubic_chk)
            middle_quad = _quadmin(low, value_low, slope_low, high, value_high)
            use_quad = (not use_cubic) and (middle_quad > left + quad_chk) and (middle_quad < right - quad_chk)
            middle = middle_cubic if use_cubic else middle_quad if use_quad else (low + high) / 2.0
            value_mid, grad_mid, slope_mid = on_line(middle)
            dec_err = decrease_error_of(middle, value_mid, slope_mid)
            curv_err = curvature_error_of(slope_mid)
            new_error = _max(dec_err, curv_err)
            if dec_err <= tol and value_mid < safe_value: safe_stepsize, safe_value, safe_grad = middle, value_mid, grad_mid
            done = new_error <= tol
            set_high_to_middle = (dec_err > 0.0) or (value_mid >= value_low)
            set_high_to_low = (slope_mid * (high - low) >= 0.0) and not set_high_to_middle
            old_low, old_value_low, old_slope_low = low, value_low, slope_low
            if set_high_to_middle or set_high_to_low: cubic_ref, value_cubic_ref = high, value_high
            else: cubic_ref, value_cubic_ref = low, value_low
            if set_high_to_middle: high, value_high, slope_high = middle, value_mid, slope_mid
            if set_high_to_low: high, value_high, slope_high = old_low, old_value_low, old_slope_low
            if not set_high_to_middle: low, value_low, slope_low = middle, value_mid, slope_mid
            failed = ((count + 1 >= max_linesearch_steps) or (too_small and safe_stepsize > 0.0)) and not done
            count += 1
            stepsize, val, grd, slope = middle, value_mid, grad_mid, slope_mid
        if failed:
            if safe_stepsize > 0.0 or math.isinf(dec_err):
                stepsize, val, grd = safe_stepsize, safe_value, safe_grad
            if verbose:
                print('INFO: optax.scale_by_zoom_linesearch: the line search did not meet its conditions within %d steps; using stepsize %s'
                      % (max_linesearch_steps, stepsize))
    return stepsize, val, grd, count, dec_err, curv_err


def scale_by_zoom_linesearch(max_linesearch_steps, max_learning_rate=None, tol=0.0, increase_factor=2.0, slope_rtol=0.0001, curv_rtol=0.9,
                             approx_dec_rtol=1e-06, stepsize_precision=1e-05, initial_guess_strategy='keep', verbose=False):
    """Find a step that lowers the loss enough and flattens its slope enough (the strong Wolfe conditions)"""
    if initial_guess_strategy not in ('one', 'keep'):
        raise ValueError('Unknown initial guess strategy: %s' % (initial_guess_strategy,))

    def init_fn(params):
        return ScaleByZoomLinesearchState(learning_rate=1.0, value=_INF, grad=T.tree_zeros_like(params),
                                          info=ZoomLinesearchInfo(num_linesearch_steps=0, decrease_error=_INF, curvature_error=_INF))

    def update_fn(updates, state, params, *, value, grad, value_fn, **extra_args):
        (fn_kwargs,), remaining = _extract_fns_kwargs((value_fn,), extra_args)
        if remaining:
            raise TypeError('Unexpected keyword arguments passed to `scale_by_zoom_linesearch.update`. These arguments were not consumed by '
                            '`value_fn`: %s. Ensure that all extra keyword arguments are accepted by `value_fn`.' % (sorted(remaining.keys()),))
        guess = 1.0 if initial_guess_strategy == 'one' else float(T.scalar(state.learning_rate))
        stepsize, val, grd, count, dec_err, curv_err = _zoom_search(
            value_and_grad(value_fn), fn_kwargs, updates, params, _num(value), grad, guess, max_linesearch_steps=max_linesearch_steps,
            max_stepsize=max_learning_rate, tol=tol, increase_factor=increase_factor, slope_rtol=slope_rtol, curv_rtol=curv_rtol,
            approx_dec_rtol=approx_dec_rtol, interval_threshold=stepsize_precision, verbose=verbose)
        info = ZoomLinesearchInfo(num_linesearch_steps=count, decrease_error=dec_err, curvature_error=curv_err)
        return T.tree_scale(stepsize, updates), ScaleByZoomLinesearchState(learning_rate=stepsize, value=val, grad=grd, info=info)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


def value_and_grad_from_state(value_fn):
    """A value-and-gradient function that reuses what the line search already computed and left in the state"""
    vg = value_and_grad(value_fn)

    def _value_and_grad(params, *fn_args, state, **fn_kwargs):
        value = T.tree_get(state, 'value')
        grad = T.tree_get(state, 'grad')
        if value is None or grad is None:
            raise ValueError('Value or gradient not found in the state. Make sure that these values are stored in the state by the optimizer.')
        value = _num(value)
        if math.isinf(value) or value != value:
            return vg(params, *fn_args, **fn_kwargs)
        return value, grad
    return _value_and_grad


_DEFAULT = object()


def lbfgs(learning_rate=None, memory_size=10, scale_init_precond=True, linesearch=_DEFAULT):
    """L-BFGS: a quasi-Newton direction from the last few gradients, with a line search choosing the step"""
    if linesearch is _DEFAULT:
        linesearch = scale_by_zoom_linesearch(max_linesearch_steps=20, initial_guess_strategy='one')
    base_scaling = tr.scale(-1.0) if learning_rate is None else tr.scale_by_learning_rate(learning_rate)
    if linesearch is None: linesearch = base.identity()
    return chain(tr.scale_by_lbfgs(memory_size=memory_size, scale_init_precond=scale_init_precond), base_scaling, linesearch)
