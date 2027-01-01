"""numpy.polynomial against NumPy: functions, series classes and their text."""
import importlib
import warnings

import pytest

N = pytest.importorskip('numpy')
import vectorphile.numpy as V  # noqa: E402

warnings.simplefilter('ignore')
bad=0;ok=0
def same(a,b,t=1e-9):
    if isinstance(b,(tuple,list)): return len(a)==len(b) and all(same(x,y,t) for x,y in zip(a,b))
    a=N.array(V.asarray(a).tolist()) if not isinstance(a,(int,float,complex)) else N.asarray(a); b=N.asarray(b)
    return a.shape==b.shape and N.allclose(a,b,rtol=t,atol=t,equal_nan=True)
def chk(tag,f,t=1e-9):
    global bad,ok
    try: b=f(N)
    except Exception as e: b=e
    try: a=f(V)
    except Exception as e: a=e
    if isinstance(b,Exception): good=isinstance(a,Exception)
    elif isinstance(a,Exception): good=False
    elif isinstance(b,(str,bool)): good=a==b
    else:
        try: good=same(a,b,t)
        except Exception as e: good=False; a=(a,e)
    ok+=good
    if not good: bad+=1; print('BAD',tag,'\n ours',repr(a)[:400],'\n ref ',repr(b)[:400])
R=N.random.default_rng(0)
A,B,C=[R.normal(size=k).round(3).tolist() for k in (6,4,3)]; X=N.linspace(-1,1,7).tolist(); Y=N.linspace(0,2,7).tolist()
c2=R.normal(size=(4,3)).tolist(); c3=R.normal(size=(3,2,4)).tolist()
M={'poly':'polynomial','cheb':'chebyshev','leg':'legendre','herm':'hermite','herme':'hermite_e','lag':'laguerre'}
for p,m in M.items():
    def mod(L): return importlib.import_module(('numpy' if L is N else 'vectorphile.numpy')+'.polynomial.'+m)
    miss=[n for n in mod(N).__all__ if not hasattr(mod(V),n)]
    assert not miss
    F=lambda n: (lambda L: getattr(mod(L),n if n[0]=='!' else p+n))
    for n,args in [('add',(A,B)),('sub',(A,B)),('mul',(A,B)),('mul',(B,A)),('mul',([1+2j,3],B)),('div',(A,B)),('div',(B,A)),('div',(A,[2])),('div',(A,[0])),('mulx',(A,)),('mulx',([0],)),('pow',(B,3)),('pow',(B,0)),('pow',(B,-1)),
        ('val',(X,A)),('val',(.3,A)),('val',(X,c2)),('val',(.5,[1,2,3])),('val',([1j,2],A)),('val2d',(X,Y,c2)),('val3d',(X,Y,X,c3)),('grid2d',(X,Y,c2)),('grid3d',(X,Y,X,c3)),('valnd',((X,Y),c2)),('val2d',(X,Y[:2],c2)),
        ('vander',(X,4)),('vander',(.5,0)),('vander',([X,Y],3)),('vander',(X,-1)),('vander2d',(X,Y,[2,3])),('vander3d',(X,Y,X,[1,2,1])),
        ('der',(A,)),('der',(A,2,3)),('der',(A,9)),('der',(c2,1)),('der',(A,0)),('der',(A,-1)),('der',(A,.5)),('int',(A,)),('int',(A,2,[1,2],.5,3)),('int',(c2,1)),('int',([0],1,[4])),('int',(A,1,[1,2])),
        ('fromroots',([1,-.5,.3,2],)),('fromroots',([],)),('fromroots',([1j,-1j],)),('roots',(A,)),('roots',([1.,2],)),('roots',([3.],)),('roots',([1,0,1],)),('companion',(A,)),('companion',([1.,2],)),('companion',([1],)),
        ('fit',(X,Y,3)),('fit',(X,[a*a for a in X],[0,2])),('fit',(X,N.array([Y,X]).T.tolist(),2)),('fit',(X,Y,3,None,False,Y)),('fit',(X,Y,-1)),('fit',(X,Y,9)),('trim',([1,2,1e-9,0],1e-6)),('trim',([0,0],)),('line',(2,3)),('line',(2,0))]+([('2poly',(A,)),('gauss',(1,)),('gauss',(6,)),('gauss',(41,)),('weight',(N.array([.1,.4]) ,))] if p!='poly' else [('valfromroots',(X,B)),('valfromroots',(X,c2))]):
        chk(p+n+repr(args)[:70],lambda L:F(n)(L)(*(L.array(a.tolist()) if isinstance(a,N.ndarray) else a for a in args)),1e-8 if n in('roots','gauss') else 1e-9)
    for s,sn in ((1,0),(1,2)): chk(p+'der ax1',lambda L:F('der')(L)(c2,axis=1)); chk(p+'int ax1',lambda L:F('int')(L)(c2,axis=1))
    if p!='poly': chk('poly2'+p,lambda L:getattr(mod(L),'poly2'+p)(A))
    for w in ('x','zero','one','domain'): chk(p+w,lambda L:F(w)(L))
    cl=[n for n in mod(N).__all__ if n[0].isupper()][0]; K=lambda L:getattr(L.polynomial,cl)
    P=lambda L:K(L)(A,domain=[0,3]); Q=lambda L:K(L)(B,domain=[0,3]); vals=lambda L,q:(q.coef,q.domain,q.window)
    for t,f in dict(add=lambda L:P(L)+Q(L),mul=lambda L:P(L)*Q(L),rs=lambda L:2-P(L),rm=lambda L:[1,2]*P(L),pw=lambda L:Q(L)**2,fd=lambda L:P(L)//Q(L),md=lambda L:P(L)%Q(L),td=lambda L:P(L)/2,neg=lambda L:-P(L),
        integ=lambda L:P(L).integ(2,[1,2],lbnd=1),deriv=lambda L:P(L).deriv(2),conv=lambda L:P(L).convert(),conv2=lambda L:P(L).convert(kind=L.polynomial.Chebyshev),cast=lambda L:K(L).cast(L.polynomial.Polynomial([1,2,3])),
        fit=lambda L:K(L).fit(Y,X,3),fr=lambda L:K(L).fromroots([1,2,3]),fr2=lambda L:K(L).fromroots([1,2,3],domain=None),ident=lambda L:K(L).identity([0,2]),basis=lambda L:K(L).basis(3),trunc=lambda L:P(L).truncate(2),cut=lambda L:P(L).cutdeg(2),bad=lambda L:P(L)+K(L)(B),bad2=lambda L:P(L)/Q(L)).items(): chk(cl+t,lambda L:vals(L,f(L)),1e-8)
    chk(cl+'call',lambda L:P(L)(L.array(Y))); chk(cl+'call1',lambda L:P(L)(1.5)); chk(cl+'roots',lambda L:P(L).roots(),1e-8); chk(cl+'linsp',lambda L:P(L).linspace(5)); chk(cl+'eq',lambda L:P(L)==P(L)); chk(cl+'full',lambda L:K(L).fit(Y,X,3,full=True)[1][1:3])
    for q in (P,lambda L:K(L)(B),lambda L:K(L)([1,-2,0,3e10,1e-9,5]),lambda L:K(L)([1.5],symbol='t'),lambda L:K(L)([1,2+3j,1]),lambda L:K(L)(A*4,domain=[-1,3],window=[0,4]),lambda L:K(L)([1,2,3],domain=[-2,2])):
        for t,f in dict(str=str,ascii=lambda v:format(v,'ascii'),uni=lambda v:format(v,'unicode'),repr=repr,latex=lambda v:v._repr_latex_()).items(): chk(cl+t,lambda L:f(q(L)))
import numpy.polynomial.chebyshev as c1, vectorphile.numpy.polynomial.chebyshev as c22
D={N:c1,V:c22}
chk('pts1',lambda L:D[L].chebpts1(5)); chk('pts2',lambda L:D[L].chebpts2(5)); chk('interp',lambda L:D[L].chebinterpolate(L.tanh,8)); chk('interpc',lambda L:L.polynomial.Chebyshev.interpolate(L.tanh,8,[0,3]).coef)
import numpy.polynomial.polyutils as u1, vectorphile.numpy.polynomial.polyutils as u2; U={N:u1,V:u2}
chk('mp',lambda L:U[L].mapparms([0,1],[2,5])); chk('gd',lambda L:U[L].getdomain([1j,2,-1])); chk('md',lambda L:U[L].mapdomain([1.,2],[0,1],[3,9])); chk('as',lambda L:U[L].as_series([[1,2,0],[1j]]))


def test_polynomials(): assert ok > 800 and bad == 0
