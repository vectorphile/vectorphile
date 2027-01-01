"""vectorphile.optimize against SciPy and known answers"""
import math
import warnings

import numpy as N
import pytest

S = pytest.importorskip('scipy.optimize')
import vectorphile.numpy as np
import vectorphile.optimize as O

CASES = []


def T(name, f, ref, tol=1e-5):
    """the same numbers as the reference; computed at once, because the cases share loop variables"""
    try: g = N.asarray(f(), float).ravel()
    except Exception as e: g = e
    CASES.append(pytest.param(g, N.asarray(ref() if callable(ref) else ref, float).ravel(), tol, id=name.strip()))


def _collect():
    warnings.simplefilter('ignore')
    x0=[1.3,.7,.8,1.9,1.2]; one=N.ones(5)
    for m in ('BFGS','L-BFGS-B','CG','TNC','Powell','SLSQP','trust-constr','Newton-CG'):
        T(m,lambda:O.minimize(O.rosen,x0,method=m).x,one,2e-3)
        T(m+' jac',lambda:O.minimize(O.rosen,x0,method=m,jac=O.rosen_der).x,one,1e-4)
    T('NM',lambda:O.minimize(O.rosen,x0,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-9,maxiter=5000,maxfev=5000)).x,one,1e-4)
    for m in ('dogleg','trust-ncg','trust-exact','trust-krylov','Newton-CG'): T(m,lambda:O.minimize(O.rosen,x0,method=m,jac=O.rosen_der,hess=O.rosen_hess,options=dict(gtol=1e-8) if m!='Newton-CG' else {}).x,one,1e-5)
    B=[(None,.5),(-1,None),(0,2),(-3,.2),(None,None)]
    rB=lambda:S.minimize(S.rosen,[.4,.3,.7,.1,-.5],method='L-BFGS-B',jac=S.rosen_der,bounds=B,options=dict(gtol=1e-10,ftol=1e-15)).x
    for m in ('L-BFGS-B','TNC','SLSQP','Powell','Nelder-Mead','trust-constr','COBYLA'): T('bounds '+m,lambda:O.minimize(O.rosen,[.4,.3,.7,.1,-.5],method=m,bounds=B,options=dict(maxiter=5000) if m[0]=='N' else {}).x,rB,3e-3)
    f=lambda x:(x[0]-1)**2+(x[1]-2.5)**2
    C=({'type':'ineq','fun':lambda x:x[0]-2*x[1]+2},{'type':'ineq','fun':lambda x:-x[0]-2*x[1]+6},{'type':'ineq','fun':lambda x:-x[0]+2*x[1]+2})
    for m in ('SLSQP','trust-constr','COBYLA','COBYQA'): T('cons '+m,lambda:O.minimize(f,[2,0],method=m,bounds=((0,None),(0,None)),constraints=C).x,[1.4,1.7],1e-4)
    hs71=lambda x:x[0]*x[3]*(x[0]+x[1]+x[2])+x[2]
    H=[{'type':'ineq','fun':lambda x:x[0]*x[1]*x[2]*x[3]-25},{'type':'eq','fun':lambda x:x[0]**2+x[1]**2+x[2]**2+x[3]**2-40}]
    for m in ('SLSQP','COBYLA'): T('hs71 '+m,lambda:O.minimize(hs71,[1,5,5,1],method=m,bounds=[(1,5)]*4,constraints=H).x,[1,4.742999,3.82115,1.379408],1e-4)
    T('infeasible start',lambda:O.minimize(lambda x:x[0]+x[1],[5,-9],constraints=O.NonlinearConstraint(lambda x:x[0]**2+x[1]**2,1,2)).x,[-1,-1],1e-5)
    T('incompatible',lambda:O.minimize(f,[0,0],constraints=[{'type':'ineq','fun':lambda x:x[0]-3},{'type':'ineq','fun':lambda x:1-x[0]}]).success,0)
    R=N.random.default_rng(0)
    A=R.normal(size=(30,6));bb=R.normal(size=30)
    T('nnls',lambda:O.nnls(A,bb)[0],lambda:S.nnls(A,bb)[0]); A2=R.normal(size=(200,60));b2=R.normal(size=200)
    T('nnls60',lambda:O.nnls(A2,b2)[0],lambda:S.nnls(A2,b2)[0])
    T('lsq_linear',lambda:O.lsq_linear(A2,b2,(-.03,.05)).x,lambda:S.lsq_linear(A2,b2,(-.03,.05),tol=1e-12).x)
    X=N.linspace(0,4,50);Y=2.5*N.exp(-1.3*X)+.5+.1*R.normal(size=50); g=lambda x,a,b,c:a*np.exp(-b*x)+c; gs=lambda x,a,b,c:a*N.exp(-b*x)+c
    T('curve_fit',lambda:N.concatenate([N.ravel(N.asarray(v)) for v in O.curve_fit(g,X,Y)]),lambda:N.concatenate([N.ravel(v) for v in S.curve_fit(gs,X,Y)]),1e-4)
    T('curve_fit sigma bounds',lambda:N.concatenate([N.ravel(N.asarray(v)) for v in O.curve_fit(g,X,Y,sigma=.1+X/9,absolute_sigma=True,bounds=(0,[3,1.2,1]))][:1]),lambda:S.curve_fit(gs,X,Y,sigma=.1+X/9,absolute_sigma=True,bounds=(0,[3,1.2,1]))[0],1e-4)
    Yo=Y.copy();Yo[::7]+=4
    for l in ('linear','huber','soft_l1','cauchy','arctan'): T('least_squares '+l,lambda:O.least_squares(lambda p:g(np.asarray(X),*p)-np.asarray(Yo),[2,1,.4],loss=l,f_scale=.1).cost,lambda:S.least_squares(lambda p:gs(X,*p)-Yo,[2,1,.4],loss=l,f_scale=.1,xtol=1e-12,ftol=1e-12).cost,1e-4)
    q=lambda x:[x[0]*math.cos(x[1])-4,x[1]*x[0]-x[1]-5]
    for m in ('hybr','lm','broyden1','krylov'): T('root '+m,lambda:O.root(q,[1,1] if m!='krylov' else [6,1],method=m).x,[6.50409711,.90841421],1e-6)
    T('fsolve',lambda:O.fsolve(q,[1,1]),lambda:S.fsolve(q,[1,1]),1e-7)
    h=lambda x:x**3-2*x-5
    for m in ('brentq','brenth','ridder','bisect','toms748'): T(m,lambda:getattr(O,m)(h,2,3),2.0945514815423265,1e-11)
    T('newton',lambda:[O.newton(h,2),O.newton(h,2,lambda x:3*x*x-2),O.newton(h,2,lambda x:3*x*x-2,fprime2=lambda x:6*x)],[2.0945514815423265]*3,1e-9)
    T('fixed_point',lambda:O.fixed_point(math.cos,1.),.7390851332151607,1e-8)
    k=lambda x:(x-2)*x*(x+2)**2
    T('min_scalar',lambda:[O.minimize_scalar(k).x,O.minimize_scalar(k,bounds=(-3,-1)).x,O.golden(k)],[1.28077640,-2,1.28077640],1e-5)
    def lp(n,m,s):
        r=N.random.default_rng(s);A=r.normal(size=(m,n));x=r.random(n);return r.normal(size=n),A,A@x+r.random(m),r.normal(size=(3,n)),x
    for n,m in ((5,8),(30,40),(100,120)):
        c,A3,b3,E,x=lp(n,m,n);k_=dict(A_ub=A3,b_ub=b3,A_eq=E,b_eq=E@x,bounds=(-1,4))
        T(f'linprog {n}x{m}',lambda:O.linprog(c,**k_).fun,lambda:S.linprog(c,**k_).fun,1e-7)
        T(f'  duals',lambda:O.linprog(c,**k_).ineqlin.marginals,lambda:S.linprog(c,**k_).ineqlin.marginals,1e-6)
    T('lp status',lambda:[O.linprog([-1,0],bounds=(0,None)).status,O.linprog([1,1],[[1,1]],[-1]).status,O.linprog([1.],bounds=(None,None)).status],[3,2,3])
    r=N.random.default_rng(5);w=r.integers(5,60,25);v=r.integers(5,60,25)
    T('knapsack',lambda:O.milp(-v,integrality=1,bounds=O.Bounds(0,1),constraints=O.LinearConstraint([w.tolist()],-math.inf,250)).fun,lambda:S.milp(-v,integrality=N.ones(25),bounds=S.Bounds(0,1),constraints=S.LinearConstraint([w],-N.inf,250)).fun)
    A4=r.integers(1,20,(6,10));T('milp',lambda:O.milp(-r.integers(1,2,10)*1.5-N.arange(10)/7,integrality=1,constraints=(A4,-math.inf,100)).fun,lambda:S.milp(-1.5*N.ones(10)-N.arange(10)/7,integrality=N.ones(10),constraints=(A4,-N.inf,100)).fun,1e-6)
    for sh in ((5,5),(60,90),(200,200)):
        M=r.normal(size=sh);T(f'assignment {sh}',lambda:M[tuple(N.asarray(i.tolist()) for i in O.linear_sum_assignment(M))].sum(),lambda:M[S.linear_sum_assignment(M)].sum(),1e-9)
    ras=lambda x:10*len(x)+sum(float(a)**2-10*math.cos(2*math.pi*float(a)) for a in x)
    T('DE',lambda:O.differential_evolution(ras,[(-5,5)]*3,seed=1).x,[0]*3,1e-5)
    T('dual_annealing',lambda:O.dual_annealing(ras,[(-5,5)]*4,seed=1,maxiter=300).x,[0]*4,1e-5)
    T('basinhopping',lambda:O.basinhopping(lambda x:math.cos(14.5*float(x[0])-.3)+(float(x[0])+.2)*float(x[0]),[1.],niter=100,seed=1).x,[-.195],1e-3)
    T('direct',lambda:O.direct(ras,[(-5,4)]*2).x,[0,0],1e-2); T('shgo',lambda:O.shgo(ras,[(-5,4)]*2).x,[0,0],1e-4); T('brute',lambda:O.brute(ras,[(-5,4)]*2),lambda:S.brute(ras,[(-5,4)]*2),1e-3)
    T('isotonic',lambda:O.isotonic_regression([1,3,2,4,3.5,3.4,6]).x,lambda:S.isotonic_regression([1,3,2,4,3.5,3.4,6]).x)

with warnings.catch_warnings(): _collect()


@pytest.mark.parametrize('got, want, tol', CASES)
def test_as_scipy(got, want, tol):
    if isinstance(got, Exception): raise got
    assert got.shape == want.shape and N.allclose(got, want, atol=tol, rtol=tol), (got[:6], want[:6])


def test_a_tensor_start_uses_autograd():
    from vectorphile.core.tensor import Tensor
    r = O.minimize(lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2, Tensor([-1.2, 1.0]))
    assert r.success and r.nfev < 80 and N.allclose(r.x.tolist(), [1, 1], atol=1e-4)
