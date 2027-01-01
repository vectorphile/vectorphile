"""Every operation on every format against SciPy"""
import collections
import traceback
import warnings
warnings.simplefilter('ignore')
import numpy as N, scipy.sparse as A, vectorphile.sparse as B, vectorphile.numpy as V
rng=N.random.default_rng(0); bad=collections.OrderedDict(); n=0
def den(x):
    if hasattr(x,'toarray'): return N.asarray(x.toarray())
    return N.asarray(x)
def both(name,f,fmt=False):
    global n; n+=1; r=[]
    for m in (A,B):
        try: r.append(f(m))
        except Exception as e: r.append(e); tb=traceback.format_exc()
    a,b=r
    if isinstance(a,Exception): ok=isinstance(b,Exception) or isinstance(a,(AttributeError,NotImplementedError,KeyError))
    elif isinstance(b,Exception): ok=False
    else:
        try:
            x,y=den(a),den(b); ok=x.shape==y.shape and N.allclose(x,y,equal_nan=True) and (x.dtype.kind==y.dtype.kind)
            if ok and hasattr(a,'format'): ok=hasattr(b,'format') and (not fmt or a.format==b.format) and hasattr(a,'nnz') and a.shape==b.shape
        except Exception as e: ok=False
    if not ok: bad.setdefault(name.split('|')[0],[]).append((name,repr(a)[:110],repr(b)[:110]+(' '+'<'.join(x.strip()[:70] for x in tb.splitlines()[-5:-1]) if isinstance(b,Exception) else '')))
def dense(m,k,d,t='float64'):
    x=rng.normal(size=(m,k))*3*(rng.random((m,k))<d)
    if t=='complex128': x=x+1j*rng.normal(size=(m,k))*(x!=0)
    return N.round(x).astype(t) if t in('int64','int32') else (x!=0) if t=='bool' else x.astype(t)
F=['csr','csc','coo','bsr','dia','lil','dok']
for t in ('float64','float32','int64','complex128','bool'):
    D=dense(6,8,.35,t); E=dense(6,8,.3,t); Q=dense(8,5,.4,t); S=dense(6,6,.4,t); v=dense(8,1,.9,t)[:,0]
    if t=='complex128': pass
    for f in F:
        for kind in ('array','matrix'):
            mk=lambda m,x,g=f: getattr(m,f'{g}_{kind}')(x)
            T=f'|{f}_{kind}|{t}'
            both('make'+T,lambda m:mk(m,D)); both('nnz'+T,lambda m:mk(m,D).nnz)
            for g in F: both('to '+g+T,lambda m:getattr(mk(m,D),'to'+g)(),True)
            both('T'+T,lambda m:mk(m,D).T,True); both('neg'+T,lambda m:-mk(m,D) if t!='bool' else 0); both('abs'+T,lambda m:abs(mk(m,D)))
            for g in F: both('add'+T+g,lambda m:mk(m,D)+mk(m,E,g),True); both('sub'+T+g,lambda m:mk(m,D)-mk(m,E,g) if t!='bool' else 0,True); both('mult'+T+g,lambda m:mk(m,D).multiply(mk(m,E,g)),False); both('matmul'+T+g,lambda m:mk(m,D)@mk(m,Q,g),False)
            both('dense add'+T,lambda m:mk(m,D)+(D if m is A else V.asarray(D))); both('dense rsub'+T,lambda m:(D if m is A else V.asarray(D))-mk(m,D) if t!='bool' else 0)
            both('matvec'+T,lambda m:mk(m,D)@(v if m is A else V.asarray(v))); both('matdense'+T,lambda m:mk(m,D)@(Q if m is A else V.asarray(Q))); both('rmat'+T,lambda m:(Q.T if m is A else V.asarray(Q.T))@mk(m,D).T); both('rvec'+T,lambda m:(D[:,0] if m is A else V.asarray(D[:,0]))@mk(m,D))
            both('scale'+T,lambda m:mk(m,D)*2.5); both('rscale'+T,lambda m:2*mk(m,D)); both('div'+T,lambda m:mk(m,D)/2 if t!='bool' else 0); both('star'+T,lambda m:mk(m,D)*mk(m,Q)); both('star2'+T,lambda m:mk(m,D)*mk(m,E))
            both('mult dense'+T,lambda m:mk(m,D).multiply(E if m is A else V.asarray(E))); both('mult row'+T,lambda m:mk(m,D).multiply(E[:1] if m is A else V.asarray(E[:1]))); both('mult col sparse'+T,lambda m:mk(m,D).multiply(mk(m,E[:,:1]+0)))
            both('pow'+T,lambda m:mk(m,S)**2); both('power'+T,lambda m:mk(m,D).power(2) if t!='bool' else 0)
            for ax in (None,0,1,-1):
                both(f'sum{T}|{ax}',lambda m:mk(m,D).sum(axis=ax)); both(f'mean{T}|{ax}',lambda m:mk(m,D).mean(axis=ax)); both(f'getnnz{T}|{ax}',lambda m:mk(m,D).getnnz(axis=ax)); both(f'count{T}|{ax}',lambda m:mk(m,D).count_nonzero(axis=ax))
                if t!='complex128' and f in('csr','csc','coo','bsr') and t!='bool':
                    for q in ('max','min','argmax','argmin','nanmax','nanmin'): both(f'{q}{T}|{ax}',lambda m:getattr(mk(m,D),q)(axis=ax))
            for k in (0,1,-2,7,-5): both(f'diagonal{T}|{k}',lambda m:mk(m,D).diagonal(k)); both(f'trace{T}|{k}',lambda m:mk(m,D).trace(k))
            both('nonzero'+T,lambda m:N.stack([N.asarray(q) for q in sorted_pairs(mk(m,D).nonzero())]))if 0 else None
            both('reshape'+T,lambda m:mk(m,D).reshape((4,12))); both('reshapeF'+T,lambda m:mk(m,D).reshape((12,-1),order='F'))
            both('maximum'+T,lambda m:mk(m,D).maximum(mk(m,E)) if t!='complex128' else 0); both('minimum'+T,lambda m:mk(m,D).minimum(mk(m,E)) if t!='complex128' else 0); both('maximum0'+T,lambda m:mk(m,D).maximum(-1) if t in('float64','int64') else 0)
            if t!='complex128':
                for o in ('__lt__','__gt__','__le__','__ge__'):
                    if t!='bool': both(o+T,lambda m:getattr(mk(m,D),o)(mk(m,E))); both(o+'s'+T,lambda m:getattr(mk(m,D),o)(1)); both(o+'0'+T,lambda m:getattr(mk(m,D),o)(0))
            for o in ('__eq__','__ne__'): both(o+T,lambda m:getattr(mk(m,D),o)(mk(m,E))); both(o+'s'+T,lambda m:getattr(mk(m,D),o)(0))
            for u in ('sqrt','sin','expm1','sign','floor','tanh') if t!='bool' else (): both(u+T,lambda m:getattr(mk(m,abs(D) if u=='sqrt' and t!='complex128' else D),u)() if not(t=='complex128' and u in('floor','sign')) else 0)
            both('conj'+T,lambda m:mk(m,D).conj()); both('astype'+T,lambda m:mk(m,D).astype('complex128')); both('resize'+T,lambda m:(lambda q:(q.resize(4,9),q)[1])(mk(m,D)))
            if f not in ('coo','bsr','dia'):
                keys={'ij':(2,3),'neg':(-1,-2),'row':3,'rowslice':slice(1,4),'step':slice(None,None,2),'back':slice(None,None,-1),'col':(slice(None),2),'cols':(slice(None),slice(2,6)),'colstep':(slice(None),slice(6,0,-2)),'block':(slice(1,5),slice(2,7)),'fancy rows':[3,0,3],'fancy cols':(slice(None),[5,1,1]),'pairs':([0,1,5],[2,2,7]),'row fancy':(1,[0,3]),'fancy col':([0,2],3),'grid':([[0],[2]],[1,3,4]),'empty':slice(2,2),'mask':N.array([1,0,1,1,0,0],bool),'ell':(Ellipsis,1),'out':9,'rowcol':(1,slice(1,5))}
                for kn,k in keys.items():
                    both(f'get {kn}{T}',lambda m:mk(m,D)[k])
                    def st(m,val):
                        q=mk(m,D); q[k]=val; return q
                    if kn!='out':
                        both(f'set {kn}{T}',lambda m:st(m,2)); both(f'set0 {kn}{T}',lambda m:st(m,0))
                        sh=D[k].shape
                        if sh: w=N.arange(1,1+int(N.prod(sh))).reshape(sh).astype(t); both(f'setarr {kn}{T}',lambda m:st(m,w)) if kn not in('fancy rows','fancy cols','grid') else None
                both('get boolmask'+T,lambda m:mk(m,D)[D!=0]); both('setdiag'+T,lambda m:(lambda q:(q.setdiag([1,1,1],1),q)[1])(mk(m,D)))
print(n,'checks',sum(map(len,bad.values())),'differ')
for k,v in bad.items(): print(f'{k}: {len(v)}  {sorted({x[0] for x in v})[:14]} {v[0]}')
# SciPy cuts integer lists and dictionaries divided by 2 to whole numbers, and makes integers of a bool matrix whose diagonal is set; vectorphile gives true quotients and keeps the type
wanted = {f'div|{f}_{k}|int64' for f in ('lil', 'dok') for k in ('array', 'matrix')} | {f'setdiag|{f}_{k}|bool' for f in ('csr', 'csc') for k in ('array', 'matrix')}
FAILED = [x for v in bad.values() for x in v if x[0] not in wanted]
