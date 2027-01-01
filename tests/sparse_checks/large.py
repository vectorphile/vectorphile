"""Sizes that reach the block, merge-sort and threaded paths: long rows, duplicates, dense blocks inside sparse factors"""
import numpy as N, scipy.sparse as A, scipy.sparse.linalg as AL, vectorphile.sparse as B, vectorphile.sparse.linalg as BL, vectorphile.numpy as V, warnings
warnings.simplefilter('ignore'); g=N.random.default_rng(7); bad=n=0
def eq(nm,x,y,tol=1e-9):
    global bad,n; n+=1
    y=N.asarray(y.toarray() if B.issparse(y) else y) ; x=x.toarray() if A.issparse(x) else N.asarray(x)
    if x.shape!=y.shape or not N.allclose(x,y,rtol=tol,atol=tol*max(1,abs(x).max() if x.size else 1)): bad+=1; print('BAD',nm,x.shape,y.shape)
for m,k,z in [(60,400,6000),(400,60,9000),(200,200,200),(1,500,900),(300,300,30000),(5,7,0)]:
  for dt in ['float64','int64','float32']:
    def mk():
        i,j,v=g.integers(0,m,z),g.integers(0,k,z),(g.normal(size=z)*5).astype(dt); return i,j,v
    (i,j,v),(p,q,w)=mk(),mk()
    for f in ['csr','csc']:
        a,c=(A.coo_array((v,(i,j)),shape=(m,k)).asformat(f),A.coo_array((w,(p,q)),shape=(m,k)).tocsr()); b,d=(B.coo_array((V.asarray(v),(V.asarray(i),V.asarray(j))),shape=(m,k)).asformat(f),B.coo_array((V.asarray(w),(V.asarray(p),V.asarray(q))),shape=(m,k)).tocsr()); t=1e-9 if dt!='float32' else 1e-4
        assert b.has_canonical_format
        R,C=g.integers(0,m,m+9),g.integers(0,k,2*k)
        for nm,h in dict(b=lambda a,c,X:a,o=lambda a,c,X:a.tocsr() if f=='csc' else a.tocsc(),add=lambda a,c,X:a+c,sub=lambda a,c,X:a-c,mul=lambda a,c,X:a.multiply(c),mx=lambda a,c,X:a.maximum(c),mn=lambda a,c,X:a.minimum(c),rows=lambda a,c,X:a[X.asarray(R)],cols=lambda a,c,X:a[:,X.asarray(C)],sl=lambda a,c,X:a[m//4:,k//5:k-1],step=lambda a,c,X:a[::-2,::3],col=lambda a,c,X:a[:,[k//2]],one=lambda a,c,X:a[m//2],onec=lambda a,c,X:a[:,k//2],s0=lambda a,c,X:a.sum(axis=0),s1=lambda a,c,X:a.sum(axis=1),mv=lambda a,c,X:a@X.arange(k),mm=lambda a,c,X:a@X.arange(3*k).reshape(k,3),mc=lambda a,c,X:a@c.T,both=lambda a,c,X:a[X.asarray(R)][:,X.asarray(C)]).items(): eq((nm,f,dt,m,k),h(a,c,N),h(b,d,V),t)
for s,z,dens in [(500,2500,0),(300,300,0),(400,2000,120),(900,3600,200),(150,22000,0),(700,1900,0),(40,40,0)]:
  for rep in range(4):
    M=N.zeros((s,s)); M[g.integers(0,s,z),g.integers(0,s,z)]=g.normal(size=z); M[N.arange(s),g.permutation(s)]+=g.normal(size=s)+(3 if rep%2 else 0)
    if dens: h=g.permutation(s)[:dens]; M[N.ix_(h,h)]=g.normal(size=(dens,dens))
    S=A.csc_array(M); Q=B.csc_array((V.asarray(S.data),V.asarray(S.indices.astype('int64')),V.asarray(S.indptr.astype('int64'))),shape=S.shape); b=g.normal(size=(s,2)); y=N.linalg.solve(M,b)
    for spec in ['COLAMD','NATURAL','MMD_AT_PLUS_A']:
        lu=BL.splu(Q,permc_spec=spec,diag_pivot_thresh=[1.,.1][rep%2]); L,U=(N.asarray(x.toarray()) for x in (lu.L,lu.U)); r,c=(N.asarray(x.tolist()) for x in (lu.perm_r,lu.perm_c)); PM=N.zeros((s,s)); PM[r]=M; PC=N.zeros((s,s)); PC[:,c]=PM; n+=1
        e=abs(L@U-PC).max()/abs(M).max(); lo=abs(L).max(); ok=e<1e-10 and N.allclose(L,N.tril(L)) and N.allclose(U,N.triu(U)) and (rep%2 or lo<=1+1e-12); 
        if not ok: bad+=1; print('LU',s,z,dens,spec,e,lo)
        x=N.asarray(lu.solve(V.asarray(b)).tolist()); n+=1
        if abs(x-y).max()>1e-6*max(1,abs(y).max()): bad+=1; print('solve',s,spec,abs(x-y).max())
M[:,3]=0; S=A.csc_array(M)
try: BL.splu(B.csc_array((V.asarray(S.data),V.asarray(S.indices.astype('int64')),V.asarray(S.indptr.astype('int64'))),shape=S.shape)); bad+=1; print('singular accepted')
except RuntimeError as e: print(e)
print(n,'checks',bad,'bad')
FAILED = bad
