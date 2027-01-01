"""Integration: integrals of functions and of samples, and differential equations. Names, arguments and results are those of scipy.integrate."""
from vectorphile.integrate._ode import BDF, DOP853, LSODA, RK23, RK45, DenseOutput, ODEintWarning, OdeSolution, OdeSolver, Radau, ode, odeint, solve_bvp, solve_ivp
from vectorphile.integrate._quad import (IntegrationWarning, cumtrapz, cumulative_simpson, cumulative_trapezoid, dblquad, fixed_quad, newton_cotes, nquad, quad, quad_vec, quadrature, romb, romberg, simps, simpson,
                                         tplquad, trapezoid, trapz)

__all__ = [n for n in globals() if n[0] != '_']
