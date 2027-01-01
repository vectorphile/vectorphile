"""vectorphile.integrate against SciPy and known answers"""
import math
import warnings

import numpy as N
import pytest

S = pytest.importorskip('scipy.integrate')
import vectorphile.numpy as np
import vectorphile.integrate as I

CASES = []


def T(name, f, ref, tol=1e-8):
    """the same numbers as the reference; computed at once, because the cases share loop variables"""
    try: g = N.asarray(f(), float).ravel()
    except Exception as e: g = e
    CASES.append(pytest.param(g, N.asarray(ref() if callable(ref) else ref, float).ravel(), tol, id=name.strip()))


def _collect():
    warnings.simplefilter('ignore')
    inf=math.inf
    Q=[('gauss',lambda x:math.exp(-x*x),-inf,inf),('sing',lambda x:1/math.sqrt(x),0,1),('log',math.log,0,1),('osc',lambda x:math.sin(30*x)*x,0,5),('half',lambda x:1/(1+x*x),0,inf),('neg',lambda x:math.exp(x),-inf,1),('rev',math.cos,2,0),('peak',lambda x:1/(1e-4+x*x),-1,1),('abs',lambda x:abs(x-.3),0,1),('algebraic',lambda x:x**-.9,0,1)]
    for n,f,a,b in Q:
        T('quad '+n,lambda:I.quad(f,a,b)[0],lambda:S.quad(f,a,b)[0],1e-7)
        T('quad evaluations '+n,lambda:I.quad(f,a,b,full_output=1)[2]['neval'],lambda:S.quad(f,a,b,full_output=1)[2]['neval'],0)
    T('points',lambda:I.quad(lambda x:abs(x-.3)**.5,0,1,points=[.3])[0],lambda:S.quad(lambda x:abs(x-.3)**.5,0,1,points=[.3])[0])
    for w,v,a,b in (('cos',7,0,3),('sin',2,0,inf),('cos',3,1,inf),('cauchy',.4,0,1),('alg',(-.5,.3),0,1),('alg-loga',(-.5,.3),0,1),('alg-log',(.5,-.3),0,2)): T('weight '+w,lambda:I.quad(lambda x:1/(1+x),a,b,weight=w,wvar=v)[0],lambda:S.quad(lambda x:1/(1+x),a,b,weight=w,wvar=v)[0],1e-7)
    T('dbl',lambda:I.dblquad(lambda y,x:x*y*y,0,2,lambda x:0,lambda x:x)[0],lambda:S.dblquad(lambda y,x:x*y*y,0,2,lambda x:0,lambda x:x)[0])
    T('tpl',lambda:I.tplquad(lambda z,y,x:x+y*z,0,1,0,lambda x:x,0,lambda x,y:x*y+1)[0],lambda:S.tplquad(lambda z,y,x:x+y*z,0,1,0,lambda x:x,0,lambda x,y:x*y+1)[0])
    T('nquad',lambda:I.nquad(lambda a,b,c:a*b+c,[(0,1),lambda c:(0,c),(0,2)])[0],lambda:S.nquad(lambda a,b,c:a*b+c,[(0,1),lambda c:(0,c),(0,2)])[0])
    T('quad_vec',lambda:I.quad_vec(lambda x:np.exp(-x*np.arange(1,5)),0,inf)[0],[1,.5,1/3,.25]); T('fixed',lambda:I.fixed_quad(lambda x:x**8,0,1,n=5)[0],1/9)
    r=N.random.default_rng(0);Y=r.normal(size=(3,8));x=N.cumsum(r.random(8)+.1);V=np.asarray(Y.tolist());X=np.asarray(x.tolist())
    for n in (8,7):
      for k in ('simpson','trapezoid','cumulative_trapezoid','cumulative_simpson'):
        T(k+str(n),lambda:getattr(I,k)(V[:,:n],x=X[:n]),lambda:getattr(S,k)(Y[:,:n],x=x[:n]),1e-11); T(k+' dx',lambda:getattr(I,k)(V[:,:n],dx=.2),lambda:getattr(S,k)(Y[:,:n],dx=.2),1e-11)
    T('axis0',lambda:I.simpson(V,axis=0),lambda:S.simpson(Y,axis=0)); z=r.normal(size=17);T('romb',lambda:I.romb(np.asarray(z.tolist()),.1),lambda:S.romb(z,.1)); T('cotes',lambda:I.newton_cotes(4)[0],lambda:S.newton_cotes(4,1)[0]); T('cotes e',lambda:I.newton_cotes(5)[1],lambda:S.newton_cotes(5,1)[1])
    lv=lambda t,y:[1.5*y[0]-y[0]*y[1],y[0]*y[1]-3*y[1]]
    for m in I._ode.METHODS:
        a=I.solve_ivp(lv,(0,10),[10,5],m,rtol=1e-6,atol=1e-9,t_eval=[1,5,10]); 
        ref=S.solve_ivp(lv,(0,10),[10,5],'DOP853',rtol=1e-12,atol=1e-12,t_eval=[1,5,10]).y
        b=S.solve_ivp(lv,(0,10),[10,5],m,rtol=1e-6,atol=1e-9,t_eval=[1,5,10])
        T('ivp '+m,lambda:I.solve_ivp(lv,(0,10),[10,5],m,rtol=1e-6,atol=1e-9,t_eval=[1,5,10]).y,lambda:(S.solve_ivp(lv,(0,10),[10,5],m,rtol=1e-6,atol=1e-9,t_eval=[1,5,10]),ref)[1],3e-3 if m in('BDF','Radau','LSODA') else 2e-4)
    mu=1000;vdp=lambda t,y:[y[1],mu*(1-y[0]**2)*y[1]-y[0]]
    for m in ('Radau','BDF','LSODA'):
        a=I.solve_ivp(vdp,(0,3000),[2,0],m,rtol=1e-6,atol=1e-8);b=S.solve_ivp(vdp,(0,3000),[2,0],m,rtol=1e-6,atol=1e-8);T('stiff '+m,lambda:I.solve_ivp(vdp,(0,3000),[2,0],m,rtol=1e-6,atol=1e-8).y[0,-1],lambda:S.solve_ivp(vdp,(0,3000),[2,0],m,rtol=1e-6,atol=1e-8).y[0,-1],1e-3)
    g=lambda t,y:y[0];g.terminal=True;g.direction=-1
    T('events',lambda:I.solve_ivp(lambda t,y:[y[1],-9.81],(0,100),[0,20],events=g).t_events[0],lambda:S.solve_ivp(lambda t,y:[y[1],-9.81],(0,100),[0,20],events=g).t_events[0],1e-9)
    h=lambda t,y:y[0]-.5
    T('events many',lambda:I.solve_ivp(lambda t,y:[y[1],-y[0]],(0,20),[1,0],events=h,rtol=1e-9,atol=1e-9).t_events[0],lambda:S.solve_ivp(lambda t,y:[y[1],-y[0]],(0,20),[1,0],events=h,rtol=1e-9,atol=1e-9).t_events[0],1e-7)
    for m in I._ode.METHODS: T('dense '+m,lambda:I.solve_ivp(lambda t,y:[y[1],-y[0]],(0,6),[1,0],m,dense_output=True,rtol=1e-8,atol=1e-8).sol(np.linspace(0,6,40))[0],N.cos(N.linspace(0,6,40)),2e-5)
    T('backward',lambda:I.solve_ivp(lambda t,y:y,(1,0),[math.e],rtol=1e-9,atol=1e-9).y[0,-1],1.,1e-7)
    T('odeint',lambda:I.odeint(lambda y,t,b,c:[y[1],-b*y[1]-c*math.sin(y[0])],[3,0],np.linspace(0,10,20),(.25,5.)),lambda:S.odeint(lambda y,t,b,c:[y[1],-b*y[1]-c*math.sin(y[0])],[3,0],N.linspace(0,10,20),(.25,5.)),2e-6)
    T('bvp',lambda:I.solve_bvp(lambda x,y:np.stack([y[1],-np.exp(y[0])]),lambda a,b:np.asarray([float(a[0]),float(b[0])]),np.linspace(0,1,5),np.zeros((2,5)),tol=1e-6).sol(.5),lambda:S.solve_bvp(lambda x,y:N.vstack([y[1],-N.exp(y[0])]),lambda a,b:N.array([a[0],b[0]]),N.linspace(0,1,5),N.zeros((2,5)),tol=1e-6).sol(.5),1e-6)
    y0=np.zeros((2,5));y0[0,1]=1;y0[0,3]=-1
    T('bvp eigen',lambda:I.solve_bvp(lambda x,y,p:np.stack([y[1],-float(p[0])**2*y[0]]),lambda a,b,p:np.asarray([float(a[0]),float(b[0]),float(a[1])-float(p[0])]),np.linspace(0,1,5),y0,p=[6]).p,[2*math.pi],1e-3)

with warnings.catch_warnings(): _collect()


@pytest.mark.parametrize('got, want, tol', CASES)
def test_as_scipy(got, want, tol):
    if isinstance(got, Exception): raise got
    assert got.shape == want.shape and N.allclose(got, want, atol=tol, rtol=tol), (got[:6], want[:6])


def test_complex_numbers_and_real_arrays():
    a = np.asarray([1.0, 2.0])
    for g, w in ((a * 1j, [1j, 2j]), (1j / a, [1j, 0.5j]), (1 - 1j * a, [1 - 1j, 1 - 2j])): assert N.allclose(N.asarray(g.tolist()), w)
