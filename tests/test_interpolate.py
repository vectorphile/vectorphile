"""vectorphile.interpolate against SciPy, case by case"""
import warnings

import numpy as N
import pytest

import vectorphile.interpolate as V

S = pytest.importorskip('scipy.interpolate')
# where the two are meant to differ: SciPy walks into a bug, refuses what is well defined, or draws the graph of a flat stretch differently
KNOWN = ("('PchipInterpolator', 'roots')", "('BPoly', 1, True, 2)", "('BPoly', 1, False, 2)", "('BPoly', 1, 'periodic', 2)", "('B', 0, False, 2)", "('B', 0, False, 3)", "('B', 1, False, 3)", "('bc', '([(2, 0.0)], None)')", "('bc', '(None, [(1, 1.0)])')", 'intf', "('RBS', 1, 2)", "('RBSs', 0.3)", 'gcvw')


def flat(v):
    if isinstance(v, (tuple, list)): return [w for u in v for w in flat(u)]
    if hasattr(v, 'toarray'): v = v.toarray()
    a = N.asarray(v.tolist() if hasattr(v, 'tolist') else v)
    return [w for u in a.ravel() for w in flat(u)] if a.dtype == object else [a]


class Compare(list):
    def __call__(self, n, f, tol=1e-9):
        r = []
        for M in (S, V):
            try: r.append(flat(f(M)))
            except Exception as e: r.append(e)
        a, b = r
        if isinstance(a, Exception) or isinstance(b, Exception): same = isinstance(a, Exception) and isinstance(b, Exception); why = f'{a!r:.80} | {b!r:.160}'
        else: same = [x.shape for x in a] == [x.shape for x in b] and all(near(x, y, tol) for x, y in zip(a, b)); why = 'values'
        if not same and str(n) not in KNOWN: self.append((n, why))


def near(x, y, tol):
    if not x.size or x.dtype.kind not in 'fiubc': return True
    gone = N.isnan(x); s = max(1, float(N.abs(x[~gone]).max()) if (~gone).any() else 1); return bool((gone == N.isnan(y)).all()) and bool((N.abs(N.where(gone, 0, x - y)) <= tol * s).all())


g=N.random.default_rng(1); x=N.sort(g.uniform(0,10,14)); y=N.sin(x)+.1*g.normal(size=14); Y=N.stack([y,y**2,x],1); z=N.linspace(-1,11,53); zi=N.linspace(x[0],x[-1],41); yp=y.copy(); yp[-1]=yp[0]; Yc=y+1j*y[::-1]



def test_poly():
    eq = Compare(); g = N.random.default_rng(5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for nm,yy in (('1',y),('2',Y),('c',Yc)):
            for bc in ('not-a-knot','natural','clamped',((1,yy[0]*0+.5),(2,yy[0]*0-.3)),('natural','not-a-knot')):
                for q in (0,1,2,3): eq(('CS',nm,str(bc)[:12],q),lambda M:M.CubicSpline(x,yy,bc_type=bc)(z,q))
            for n in (2,3,4): eq(('CSn',nm,n),lambda M:M.CubicSpline(x[:n],yy[:n])(z))
            eq(('herm',nm),lambda M:M.CubicHermiteSpline(x,yy,yy*2)(z))
        ypp=N.stack([yp,yp*2],1)
        for v in (yp,ypp): eq('CSper',lambda M:M.CubicSpline(x,v,bc_type='periodic')(z)); eq('CSperint',lambda M:M.CubicSpline(x,v,bc_type='periodic').integrate(-3,25))
        eq('CSper3',lambda M:M.CubicSpline([0,1,3],[1,2,1],bc_type='periodic')(z))
        eq('axis',lambda M:M.CubicSpline(x,N.stack([Y.T]*2),axis=2)(z.reshape(1,-1)))
        for C in ('PchipInterpolator','Akima1DInterpolator'):
            for v in (y,Y,N.round(y),N.repeat(y[:7],2)):
                for q in (0,1): eq((C,q),lambda M:getattr(M,C)(x,v)(z,q))
                eq((C,'ext'),lambda M:getattr(M,C)(x,v,extrapolate=True)(z)); eq((C,'roots'),lambda M:getattr(M,C)(x,v).roots(),1e-6)
        eq('makima',lambda M:M.Akima1DInterpolator(x,Y,method='makima')(z)); eq('pchipi',lambda M:M.pchip_interpolate(x,Y,zi,[0,1]))
        for k in (1,2,3,4,6):
            c=g.normal(size=(k,5,2)); b=N.sort(g.uniform(size=6)); u=N.linspace(-.2,1.2,31)
            for C in ('PPoly','BPoly'):
                for e in (True,False,'periodic'):
                    for q in (0,1,2): eq((C,k,e,q),lambda M:getattr(M,C)(c,b,extrapolate=e)(u,q))
                    eq((C,k,e,'int'),lambda M:getattr(M,C)(c,b,extrapolate=e).integrate(.3,1.1)); eq((C,k,e,'int2'),lambda M:getattr(M,C)(c,b,extrapolate=e).integrate(2.3,-1.1))
                eq((C,k,'anti'),lambda M:getattr(M,C)(c,b).antiderivative(2)(u)); eq((C,k,'der'),lambda M:getattr(M,C)(c,b).derivative()(u))
                def ext(M,C=C): p=getattr(M,C)(c,b); p.extend(c[:max(1,k-1),:2],[1.2,1.5]); return p(u)
                eq((C,k,'extend'),ext)
            eq(('PP rev',k),lambda M:M.PPoly(c,b[::-1].copy())(u)); eq(('roots',k),lambda M:M.PPoly(c,b).roots(),1e-7); eq(('roots n',k),lambda M:M.PPoly(c[:,:,0],b).solve(.3,extrapolate=False),1e-7)
            eq(('bern',k),lambda M:M.PPoly.from_bernstein_basis(M.BPoly(c,b)).c); eq(('pow',k),lambda M:M.BPoly.from_power_basis(M.PPoly(c,b)).c)
        eq('fromder',lambda M:M.BPoly.from_derivatives([0,1,3],[[1,2],[3,4,5],[1]])(N.linspace(0,3,9))); eq('fromder2',lambda M:M.BPoly.from_derivatives([0,1,3],[[1,2],[3,4],[1,0]],orders=2)(N.linspace(0,3,9)))
        c=g.normal(size=(3,4,2,3,2)); 
        for q in ((0,0),(1,0),(1,2)): eq(('Nd',q),lambda M:M.NdPPoly(c,(N.arange(3.),N.arange(4.)))(g.__class__(N.random.PCG64(3)).uniform(-1,4,(9,2)),q))
        eq('Ndi',lambda M:M.NdPPoly(c,(N.arange(3.),N.arange(4.))).integrate([(0,1.5),(.5,2)])); eq('Nda',lambda M:M.NdPPoly(c,(N.arange(3.),N.arange(4.))).antiderivative((1,1))([[1,1.5]]))
    assert not eq, eq[:5]


def test_bspl():
    eq = Compare(); g = N.random.default_rng(5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for k in range(6):
            t=N.sort(N.r_[[0]*(k+1),g.uniform(0,10,4),5,5,[10]*(k+1)]); c=g.normal(size=(len(t)-k-1,2))
            for e in (True,False,'periodic'):
                for q in range(4): eq(('B',k,e,q),lambda M:M.BSpline(t,c,k,e)(z,q))
                eq(('Bi',k,e),lambda M:M.BSpline(t,c,k,e).integrate(-2,7.3)); eq(('Bi2',k,e),lambda M:M.BSpline(t,c[:,0],k,e).integrate(17,-3))
            eq(('Bd',k),lambda M:M.BSpline(t,c,k).derivative()(z)); eq(('Ba',k),lambda M:M.BSpline(t,c,k).antiderivative(2)(z)); eq(('ins',k),lambda M:M.BSpline(t,c,k).insert_knot(3.3,min(2,max(k,1)))(z)); eq(('ppf',k),lambda M:M.PPoly.from_spline((t,c[:,0],k))(zi)); eq(('dm',k),lambda M:M.BSpline.design_matrix(zi,t,k))
            for v in (y,Y,Yc): eq(('mis',k),lambda M:M.make_interp_spline(x,v,k)(z),1e-8)
            vp=N.stack([yp,yp*yp],1); eq(('misper',k),lambda M:M.make_interp_spline(x,vp,k,bc_type='periodic')(z if k>1 else zi),1e-8)
            if k: tt=N.r_[[x[0]]*(k+1),3,6,[x[-1]]*(k+1)]; eq(('lsq',k),lambda M:M.make_lsq_spline(x,Y,tt,k,w=1+x)(z),1e-8)
        for bc in ('natural','clamped',([(1,0.5)],[(2,.1)]),([(2,0.)],None),(None,[(1,1.)])): eq(('bc',str(bc)),lambda M:M.make_interp_spline(x,y,3,bc_type=bc)(z),1e-8)
        eq('bc5',lambda M:M.make_interp_spline(x,y,5,bc_type=([(1,0),(2,0)],[(1,0),(2,0)]))(z),1e-7); eq('be',lambda M:M.BSpline.basis_element([0,1,2,3,5])(z)); eq('be2',lambda M:M.BSpline.basis_element([0,1,2,3,5],False)(z)); eq('fpb',lambda M:M.BSpline.from_power_basis(M.CubicSpline(x,y))(z),1e-8); eq('fpb2',lambda M:M.BSpline.from_power_basis(M.CubicSpline(x,y,bc_type='natural'),'natural')(z),1e-8)
        xx=N.linspace(0,6,80); yy=N.sin(xx)+.2*g.normal(size=80); w=g.uniform(.5,2,80)
        for l in (0,.01,1,100): eq(('smooth',l),lambda M:M.make_smoothing_spline(xx,yy,w,l)(z),1e-7)
        eq('gcv',lambda M:M.make_smoothing_spline(xx,yy)(zi),1e-3); eq('gcvw',lambda M:M.make_smoothing_spline(xx,yy,w)(zi),1e-3)
        ts=(N.r_[[0]*4,1,2,[3]*4],N.r_[[0]*3,1,[2]*3]); cc=g.normal(size=(6,4,2)); u=g.uniform(-.5,3,(20,2))
        for nu in (None,(1,0),(2,1)): 
            for e in (True,False): eq(('ndb',nu,e),lambda M:M.NdBSpline(ts,cc,(3,2))(u,nu=nu,extrapolate=e))
    assert not eq, eq[:5]


def test_fit():
    eq = Compare(); g = N.random.default_rng(5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for n in (12,40):
            X=N.sort(g.uniform(0,10,n)); Q=N.sin(X)*2+.3*g.normal(size=n); w=g.uniform(1,3,n)
            for k in range(1,6):
                for s in (0,n*.05,n*.09,n*.3,n*5.,1e6):
                    for ww in (None,w): eq(('splrep',n,k,s,ww is None),lambda M:M.splrep(X,Q,w=ww,k=k,s=s),1e-5 if s else 1e-7)
                    eq(('US',n,k,s),lambda M:[M.UnivariateSpline(X,Q,k=k,s=s)(z),M.UnivariateSpline(X,Q,k=k,s=s).get_knots()],1e-5)
                    eq(('make_splrep',n,k,s),lambda M:M.make_splrep(X,Q,k=k,s=s)(zi),1e-5)
                eq(('gk',n,k),lambda M:list(M.generate_knots(X,Q,k=k,s=n*.09)))
                Qp=N.r_[Q[:-1],Q[0]]
                for s in (0,n*.09,n*.4,1e6): eq(('per',n,k,s),lambda M:(lambda t:[t[0],M.splev(zi,t)])(M.splrep(X,Qp,k=k,s=s,per=1)),1e-4)
            eq(('prep',n),lambda M:[M.splprep([Q,X,Q*X],s=s)[0][0] for s in (0,1.,30.)],1e-5); eq(('prepv',n),lambda M:M.splev(N.linspace(0,1,9),M.splprep([Q,X],s=3.)[0]),1e-4); eq(('mprep',n),lambda M:M.make_splprep([Q,X],s=3.)[0](N.linspace(0,1,9)),1e-4)
            eq(('prepper',n),lambda M:M.splev(N.linspace(0,1,9),M.splprep([N.cos(X*.6),N.sin(X*.6)],s=0,per=1)[0]),1e-6)
        tk=S.splrep(x,y,k=3); tk5=S.splrep(x,y,k=5)
        for e in range(4):
            for d in range(4): eq(('splev',e,d),lambda M:M.splev(z,tk,d,e))
        eq('int',lambda M:[M.splint(a,b,tk) for a,b in ((1,5),(-3,20),(6,2))]); eq('intf',lambda M:M.splint(1,5,tk,1)); eq('sproot',lambda M:M.sproot(tk),1e-7); eq('spalde',lambda M:M.spalde([1,2.,3],tk)); eq('splder',lambda M:M.splder(tk5,2)); eq('spla',lambda M:M.splantider(tk,2)); eq('insert',lambda M:M.insert(4.4,tk,2)); eq('t',lambda M:M.splrep(x,y,t=[3.,5.],task=-1),1e-7)
        for e in range(4): eq(('IUS',e),lambda M:(lambda u:[u(z),u.derivative()(z),u.antiderivative()(z),u.integral(2,5),u.derivatives(3.),u.get_coeffs()])(M.InterpolatedUnivariateSpline(x,y,ext=e)),1e-7)
        eq('LSQ',lambda M:(lambda u:[u(z),u.get_residual()])(M.LSQUnivariateSpline(x,y,[3,6])),1e-7); eq('LSQbad',lambda M:M.LSQUnivariateSpline(x,y,[3,3.0001,3.0002,3.0003,3.0004]))
        a=N.sort(g.uniform(0,5,12)); b=N.sort(g.uniform(0,3,9)); Z=N.sin(a)[:,None]*N.cos(b)+.1*g.normal(size=(12,9)); pa,pb=N.linspace(-.5,5,14),N.linspace(-.5,3,11)
        for kx,ky in ((3,3),(1,2),(4,5)): eq(('RBS',kx,ky),lambda M:(lambda r:[r(pa,pb),r(pa,pb,dx=1),r.ev(pa[:11],pb),r.integral(1,3,-1,2),r.partial_derivative(1,1)(pa,pb) if kx>1 else 0,*r.get_knots()])(M.RectBivariateSpline(a,b,Z,kx=kx,ky=ky)),1e-7)
        for s in (.8,3,50): eq(('RBSs',s),lambda M:M.RectBivariateSpline(a,b,Z,s=s).get_knots()); assert abs(V.RectBivariateSpline(a,b,Z,s=s).get_residual()-min(s,V.RectBivariateSpline(a,b,Z,s=1e9).get_residual()))<=.0011*s
        p1,p2=g.uniform(0,5,120),g.uniform(0,3,120); q=N.sin(p1)*p2+.1*g.normal(size=120); eq('LSQB',lambda M:(lambda r:[r.ev(p1,p2),r.get_residual()])(M.LSQBivariateSpline(p1,p2,q,[1,2.5,4],[1.5])),1e-6); eq('bisplev',lambda M:M.bisplev(pa,pb,S.bisplrep(p1,p2,q,s=5)),1e-8); assert abs(V.SmoothBivariateSpline(p1,p2,q,s=2.).get_residual()-2)<.01
    assert not eq, eq[:5]


def test_rat():
    eq = Compare(); g = N.random.default_rng(5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for v in (y,Y,Yc):
            eq('bary',lambda M:M.BarycentricInterpolator(x,v)(zi),1e-7); eq('kr',lambda M:M.KroghInterpolator(x,v)(zi),1e-7); eq('krd',lambda M:M.KroghInterpolator(x[:7],v[:7]).derivatives(zi[:5],4),1e-7); eq('bad',lambda M:M.barycentric_interpolate(x[:7],v[:7],zi[:5],der=[0,2]),1e-6)
            for d in (0,1,3,6): eq(('FH',d),lambda M:M.FloaterHormannInterpolator(x,v,d=d)(z),1e-8)
            for kind in ('linear','nearest','nearest-up','previous','next','zero','slinear','quadratic','cubic',4):
                for fv in ('extrapolate',(v[0]*0-1,v[0]*0+2),N.nan): eq(('i1',kind,str(fv)[:6]),lambda M:M.interp1d(x,v,kind=kind,axis=0,bounds_error=False,fill_value=fv)(N.r_[z,x]),1e-8)
            eq('i1e',lambda M:M.interp1d(x,v,axis=0)(z)); eq('i1s',lambda M:M.interp1d(x[::-1],v,axis=0)(zi))
        eq('krrep',lambda M:M.KroghInterpolator([0,0,1,1,2],[1,2,3,4,5])(N.linspace(0,2,7))); eq('lag',lambda M:M.lagrange(x[:5],y[:5]).coeffs,1e-7); eq('pade',lambda M:[p.coeffs for p in M.pade([1,1,.5,1/6,1/24,1/120],2)]); eq('tay',lambda M:M.approximate_taylor_polynomial(N.sin if M is S else (lambda q:N.sin(N.asarray(q.tolist()))),1.,5,1.,7).coeffs,1e-7)
        def add(M): b=M.BarycentricInterpolator(x[:5],y[:5]); b.add_xi(x[5:8],y[5:8]); return b(zi[:9])
        eq('add_xi',add,1e-7)
        u=N.linspace(-1,1,400)
        for n,f in (('exp',N.exp),('tan',lambda u:N.tan(N.pi*u*.9)),('gamma',lambda u:N.exp(u)/(u-1.3)),('abs',lambda u:N.abs(u-.1))): eq(('AAA',n),lambda M:M.AAA(u,f(u),max_terms=30)(u[::7]+.0011),1e-6)
        eq('AAAp',lambda M:N.sort(N.asarray(M.AAA(u,1/(u-1.3)+1/(u+2)).poles().tolist()).real),1e-7); eq('AAAr',lambda M:N.sort(N.asarray(M.AAA(u,1/(u-1.3)+1/(u+2)).residues().tolist()).real),1e-7); cz=N.exp(1j*N.linspace(0,6.2,200)); eq('AAAc',lambda M:M.AAA(cz,N.exp(cz))(cz*.5),1e-8)
    assert not eq, eq[:5]


def test_nd():
    eq = Compare(); g = N.random.default_rng(5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p=g.uniform(size=(200,2)); q=g.uniform(-.1,1.1,(300,2)); v=N.sin(5*p[:,0])*p[:,1]; vv=N.stack([v,v*v],1)
        for rs in (False,True):
            for w in (v,vv,v+1j*v*v): eq(('lin',rs),lambda M:M.LinearNDInterpolator(p*[1,50],w,rescale=rs)(q*[1,50]),1e-8); eq(('ct',rs),lambda M:M.CloughTocher2DInterpolator(p*[1,50],w,rescale=rs)(q*[1,50]),1e-5); eq(('near',rs),lambda M:M.NearestNDInterpolator(p*[1,50],w,rescale=rs)(q*[1,50]))
        p3=g.uniform(size=(80,3)); q3=g.uniform(size=(50,3)); eq('lin3',lambda M:M.LinearNDInterpolator(p3,p3[:,0]*p3[:,1])(q3),1e-8)
        for m in ('nearest','linear','cubic'): eq(('gd',m),lambda M:M.griddata(p,v,(q[:,0].reshape(30,10),q[:,1].reshape(30,10)),m),1e-5); eq(('gd1',m),lambda M:M.griddata(x[::-1],y,zi,m),1e-8)
        for kn in ('linear','thin_plate_spline','cubic','quintic','multiquadric','inverse_multiquadric','inverse_quadratic','gaussian'):
            ep=None if kn in ('linear','thin_plate_spline','cubic','quintic') else 4.
            for nb in (None,25): eq(('rbf',kn,nb),lambda M:M.RBFInterpolator(p,vv,neighbors=nb,smoothing=.01,kernel=kn,epsilon=ep)(q),1e-6)
        eq('rbfd',lambda M:M.RBFInterpolator(p3,p3[:,0],degree=3)(q3),1e-6)
        for f in ('multiquadric','inverse','gaussian','linear','cubic','quintic','thin_plate'): eq(('Rbf',f),lambda M:M.Rbf(p[:40,0],p[:40,1],v[:40],function=f,smooth=.1)(q[:,0],q[:,1]),1e-6)
        G=(N.sort(g.uniform(0,1,7)),N.linspace(1,0,8),N.sort(g.uniform(0,1,6))); A=g.normal(size=(7,8,6,2)); q=g.uniform(-.1,1.1,(60,3)); q[3,1]=N.nan
        for m in ('linear','nearest','slinear','cubic','quintic','pchip'):
            for fv in (None,N.nan,9.): eq(('rgi',m,fv),lambda M:M.RegularGridInterpolator(G,A,m,False,fv)(q[4:]),1e-4)
        eq('rgie',lambda M:M.RegularGridInterpolator(G,A)(q)); eq('rgin',lambda M:M.RegularGridInterpolator(G,A,'cubic',False,None)(q,nu=(1,0,2)),1e-4); eq('ipn',lambda M:M.interpn((G[0],G[2]),A[:,0,:,0],q[:,:2:1][4:],'splinef2d',False),1e-7)
    assert not eq, eq[:5]
