"""Solvers, eigenvalues, matrix functions and graph algorithms against SciPy and dense NumPy"""
import warnings, traceback, time, sys
warnings.simplefilter('ignore')
import numpy as N, scipy.sparse as A, scipy.sparse.linalg as AL, scipy.sparse.csgraph as AG, vectorphile.sparse as B, vectorphile.sparse.linalg as BL, vectorphile.sparse.csgraph as BG, vectorphile.numpy as V
rng=N.random.default_rng(1); ok=bad=0
def t(name,f):
    global ok,bad
    try:
        r=f(); assert r is not False,'value'; ok+=1
    except Exception as e: bad+=1; print('FAIL',name,type(e).__name__,str(e)[:160],'|',' < '.join(x.strip()[:110] for x in traceback.format_exc().splitlines()[-6:-1] if '^' not in x))
a=lambda x:N.asarray(x.toarray() if hasattr(x,'toarray') else x)
cl=lambda x,y,r=1e-8,at=1e-9:N.allclose(a(x),a(y),rtol=r,atol=at)
def pair(D,f='csr'): return getattr(A,f+'_array')(D),getattr(B,f+'_array')(D)
for cx in (0,1):
    n=60; D=rng.normal(size=(n,n))*(rng.random((n,n))<.1)+N.diag(rng.normal(size=n)+4)
    if cx: D=D+1j*rng.normal(size=(n,n))*(D!=0)
    b=rng.normal(size=n)+(1j*rng.normal(size=n) if cx else 0); Bm=rng.normal(size=(n,3)); S=D+D.conj().T+N.eye(n)*(12); X=N.linalg.solve
    sa,sb=pair(D,'csc'); ha,hb=pair(S)
    for sp in ('NATURAL','COLAMD','MMD_ATA','MMD_AT_PLUS_A'):
        t(f'spsolve {sp}{cx}',lambda:cl(BL.spsolve(sb,b,permc_spec=sp),X(D,b)))
        def lu():
            L=BL.splu(sb,permc_spec=sp); Pr=N.zeros((n,n)); Pr[a(L.perm_r),N.arange(n)]=1; Pc=N.zeros((n,n)); Pc[N.arange(n),a(L.perm_c)]=1
            return cl(Pr@D@Pc,a(L.L)@a(L.U)) and cl(L.solve(b,'T'),X(D.T,b)) and cl(L.solve(b,'H'),X(D.conj().T,b)) and cl(L.solve(Bm),X(D,Bm)) and N.abs(a(L.L)).max()<1+1e-12
        t(f'splu {sp}{cx}',lu)
    t(f'spsolve sparse{cx}',lambda:cl(BL.spsolve(sb,B.csc_array(Bm)),X(D,Bm))); t(f'inv{cx}',lambda:cl(BL.inv(sb),N.linalg.inv(D)))
    t(f'spilu{cx}',lambda:N.linalg.norm(a(BL.spilu(sb,1e-6).solve(b))-X(D,b))<1e-3)
    for lo in (True,False):
        for un in (True,False):
            T=N.tril(D) if lo else N.triu(D); t(f'tri{lo}{un}{cx}',lambda:cl(BL.spsolve_triangular(B.csr_array(T),b,lower=lo,unit_diagonal=un),X(T-N.diag(N.diag(T))+N.eye(n) if un else T,b)))
    for nm in ('cg','minres'): t(f'{nm}{cx}',lambda:(lambda r:r[1]==0 and N.linalg.norm(S@a(r[0])-b)<1e-7*N.linalg.norm(b))(getattr(BL,nm)(hb,b,rtol=1e-10)))
    for nm in ('cgs','bicg','bicgstab','gmres','lgmres','gcrotmk','qmr','tfqmr'):
        t(f'{nm}{cx}',lambda:(lambda r:r[1]==0 and N.linalg.norm(D@a(r[0])-b)<1e-7*N.linalg.norm(b))(getattr(BL,nm)(sb,b,rtol=1e-10)))
        if nm!='qmr': P=B.csr_array(N.diag(1/N.diag(D))); t(f'{nm} M{cx}',lambda:(lambda r:r[1]==0 and N.linalg.norm(D@a(r[0])-b)<1e-6*N.linalg.norm(b))(getattr(BL,nm)(sb,b,rtol=1e-10,M=P,x0=b)))
    for nm in ('cg','bicg','bicgstab','cgs','minres','gmres','tfqmr'):
        def its():
            c=[[],[]]
            for i,(L,m) in enumerate(((AL,ha),(BL,hb))):
                kw={'callback_type':'pr_norm'} if nm=='gmres' else {}; getattr(L,nm)(m,b,callback=lambda x,i=i:c[i].append(1),**kw)
            if len(c[0])!=len(c[1]): print('   iterations',nm,cx,len(c[0]),len(c[1]))
        t('iter '+nm,its)
    t(f'gcrot smallest{cx}',lambda:(lambda r:r[1]==0 and N.linalg.norm(D@a(r[0])-b)<1e-7*N.linalg.norm(b))(BL.gcrotmk(sb,b,rtol=1e-10,m=6,k=4,truncate='smallest')))
    R=rng.normal(size=(80,30))*(rng.random((80,30))<.3)+(1j*rng.normal(size=(80,30))*(rng.random((80,30))<.3) if cx else 0); y=rng.normal(size=80)
    for dm in (0,.7):
        for nm in ('lsqr','lsmr') if not cx else ('lsqr',):
            def ls():
                p,q=(getattr(L,nm)(M_(R),y,damp=dm,atol=1e-12,btol=1e-12) for L,M_ in ((AL,A.csr_array),(BL,B.csr_array))); assert cl(p[0],q[0],1e-6,1e-7); assert p[1]==q[1] and abs(p[2]-q[2])<=1,(p[1:3],q[1:3]); assert N.allclose([float(v) for v in p[3:5]],[float(v) for v in q[3:5]],rtol=1e-4,atol=1e-6) and (p[2]!=q[2] or N.isclose(p[5],q[5],rtol=1e-3)),(p[3:8],q[3:8])
            t(f'{nm}{dm}{cx}',ls)
    n=250; D=rng.normal(size=(n,n))*(rng.random((n,n))<.03)+N.diag(N.linspace(1,30,n)); D=D+(1j*rng.normal(size=(n,n))*(D!=0)*.5 if cx else 0); S=D+D.conj().T; M=N.diag(rng.random(n)+1); w=N.linalg.eigvalsh(S); ev=N.linalg.eigvals(D)
    hb=B.csr_array(S); sb=B.csr_array(D)
    def es(which,exp,**k): 
        r,v=BL.eigsh(hb,k=5,which=which,**k); r,v=a(r),a(v); MM=M if 'M' in k else N.eye(n); assert N.linalg.norm(S@v-MM@v*r)<1e-6*abs(w).max(),N.linalg.norm(S@v-MM@v*r); assert cl(v.conj().T@MM@v,N.eye(5)); assert cl(N.sort(r),N.sort(exp),1e-7),(r,exp)
    import scipy.linalg as SL
    wm=SL.eigvalsh(S,M)
    for which,f in (('LM',lambda w:w[N.argsort(-abs(w))[:5]]),('LA',lambda w:w[-5:]),('SA',lambda w:w[:5])): t(f'eigsh {which}{cx}',lambda:es(which,f(w))); t(f'eigsh M {which}{cx}',lambda:es(which,f(wm),M=B.csr_array(M)))
    if not cx: t('eigsh BE',lambda:es('BE',N.r_[w[:2],w[-3:]]))
    t(f'eigsh sigma{cx}',lambda:es('LM',w[N.argsort(abs(w-9.1))[:5]],sigma=9.1)); t(f'eigsh sigma M{cx}',lambda:es('LM',wm[N.argsort(abs(wm-9.1))[:5]],sigma=9.1,M=B.csr_array(M))); t(f'eigsh cayley{cx}',lambda:es('LM',w[N.argsort(-abs((w+9.1)/(w-9.1)))[:5]],sigma=9.1,mode='cayley'))
    def eg(which,key,**k):
        r,v=BL.eigs(sb,k=4,which=which,**k); r,v=a(r),a(v); assert N.linalg.norm(D@v-v*r)<1e-6*abs(ev).max(),N.linalg.norm(D@v-v*r); e=ev[N.argsort(key(ev),kind='stable')[:4]]; assert cl(N.sort(key(r)),N.sort(key(e)),1e-6,1e-6),(r,e)
    for which,key in (('LM',lambda v:-abs(v)),('LR',lambda v:-v.real),('SR',lambda v:v.real),('LI',lambda v:-abs(v.imag))): t(f'eigs {which}{cx}',lambda:eg(which,key))
    t(f'eigs sigma{cx}',lambda:eg('LM',lambda v:abs(v-5.2),sigma=5.2))
    R=rng.normal(size=(200,90))*(rng.random((200,90))<.1)
    for Q in (R,R.T): sv=N.linalg.svd(Q,compute_uv=0); t(f'svds{cx}',lambda:(lambda r:cl(r[1],sv[:4][::-1]) and cl((a(r[0])*a(r[1]))@a(r[2]),Q@a(r[2]).T@a(r[2]),1e-6,1e-7))(BL.svds(B.csr_array(Q),k=4))); t(f'svds SM{cx}',lambda:cl(BL.svds(B.csr_array(Q),k=3,which='SM',return_singular_vectors=False),sv[-3:][::-1],1e-6))
    P=A.diags_array([-1,2.,-1],offsets=[-1,0,1],shape=(200,200)).toarray(); wp=N.linalg.eigvalsh(P); Xs=rng.normal(size=(200,3)); t('lobpcg',lambda:cl(BL.lobpcg(B.csr_array(P),Xs,largest=True,maxiter=300,tol=1e-6)[0],wp[-3:][::-1],1e-7)); t('lobpcg small M',lambda:cl(BL.lobpcg(B.csr_array(P),Xs,largest=False,M=B.csc_array(N.linalg.inv(P)),maxiter=100,tol=1e-8)[0],wp[:3],1e-7))
    for s in (.001,.2,3,40): G=D[:40,:40]*s/30; t(f'expm {s}{cx}',lambda:cl(BL.expm(B.csc_array(G)),SL.expm(G),1e-9)); t(f'expm_multiply {s}{cx}',lambda:cl(BL.expm_multiply(B.csr_array(G),b[:40]),SL.expm(G)@b[:40],1e-7)); t(f'funm {s}',lambda:cl(BL.funm_multiply_krylov(lambda H:V.asarray(SL.expm(N.asarray(H))),B.csr_array(G),b[:40],rtol=1e-12),SL.expm(G)@b[:40],1e-6))
    G=D[:40,:40]/30; t('expm_multiply range',lambda:cl(BL.expm_multiply(B.csr_array(G),b[:40],start=.5,stop=2,num=5),N.stack([SL.expm(G*q)@b[:40] for q in N.linspace(.5,2,5)]),1e-8))
    for o in (None,'fro',1,-1,N.inf,-N.inf,2): t(f'norm {o}',lambda:cl(BL.norm(sb,o),N.linalg.norm(D,'fro' if o is None else o),1e-7))
    for o in (None,1,2,N.inf,-N.inf,0,3): t(f'norm axis {o}',lambda:cl(BL.norm(sb,o,axis=0),AL.norm(A.csr_array(D),o,axis=0)))
    t('onenormest',lambda:abs(BL.onenormest(sb)-N.abs(D).sum(0).max())<.2*N.abs(D).sum(0).max()); t('mpower',lambda:cl(BL.matrix_power(sb,5),N.linalg.matrix_power(D,5),1e-7))
def op():
    O=BL.aslinearoperator(V.asarray(R)); Q=(2*O+O).H@O; x=rng.normal(size=90); assert cl(Q@V.asarray(x),3*R.T@(R@x)); assert cl(V.asarray(x)@Q,x@(3*R.T@R)); assert cl((O*O.T).matmat(V.eye(200)),R@R.T)
t('operator',op); t('triangular',lambda:tuple(BL.is_sptriangular(B.csr_array(N.tril(D))))==(True,False)); t('band',lambda:tuple(BL.spbandwidth(B.csr_array(D)))==tuple(AL.spbandwidth(A.csr_array(D)))); 
for bc in ('dirichlet','neumann','periodic'):
    p,q=(L.LaplacianNd((4,5),boundary_conditions=bc) for L in (AL,BL)); t('lap '+bc,lambda:cl(p.toarray(),q.toarray()) and cl(p.eigenvalues(),q.eigenvalues()) and cl(q@V.asarray(N.arange(20.)),p@N.arange(20.)) and cl(p.toarray()@a(q.eigenvectors()),a(q.eigenvectors())*a(q.eigenvalues()),1e-8))
t('singular',lambda:bool(N.isnan(a(BL.spsolve(B.csc_array(N.ones((3,3))),N.ones(3)))).all()))
# graphs
def tree_ok(d,q,W,src):
    d,q=a(d),a(q)
    for r,s in enumerate(src):
        for v in range(len(W)):
            if q[r,v]>=0: assert abs(d[r,q[r,v]]+W[q[r,v],v]-d[r,v])<1e-9
for tr in range(6):
    n=40; W=N.round(rng.random((n,n))*9+1)*(rng.random((n,n))<[.03,.06,.1,.2,.5,.9][tr]); N.fill_diagonal(W,0); ga,gb=pair(W); Wi=N.where(W==0,N.inf,W)
    for di in (True,False):
        Wd=Wi if di else N.minimum(Wi,Wi.T)
        for m in ('FW','D','BF','J','auto'):
            def sp():
                x=AG.shortest_path(ga,m,directed=di); y,q=BG.shortest_path(gb,m,directed=di,return_predecessors=True); assert cl(x,y); tree_ok(y,q,Wd,range(n)); assert ((a(q)<0)==(N.isinf(x)|N.eye(n,dtype=bool))).all()
            t(f'path {m}{di}{tr}',sp)
        t('dense in',lambda:cl(AG.shortest_path(W,directed=di,unweighted=True),BG.shortest_path(W,directed=di,unweighted=True)))
        t('ind',lambda:cl(AG.dijkstra(ga,di,[3,-1],limit=12),BG.dijkstra(gb,di,[3,-1],limit=12)) and cl(AG.dijkstra(ga,di,5),BG.dijkstra(gb,di,5)) and cl(AG.dijkstra(ga,di,[1,2,9],min_only=True),BG.dijkstra(gb,di,[1,2,9],min_only=True)))
        t('bfs',lambda:sorted(a(BG.breadth_first_order(gb,2,di)[0]))==sorted(AG.breadth_first_order(ga,2,di)[0])); t('bfs exact',lambda:di==False or cl(BG.breadth_first_order(gb,2,di)[0],AG.breadth_first_order(ga,2,di)[0])); t('dfs exact',lambda:di==False or cl(BG.depth_first_order(gb,2,di)[0],AG.depth_first_order(ga,2,di)[0]))
        t('bft',lambda:di==False or cl(BG.breadth_first_tree(gb,2,di),AG.breadth_first_tree(ga,2,di)))
        for con in ('weak','strong'):
            def cc():
                p,q=AG.connected_components(ga,di,con),BG.connected_components(gb,di,con); assert p[0]==q[0]; assert len(set(zip(p[1].tolist(),a(q[1]).tolist())))==p[0]
            t('cc',cc)
        t('yen',lambda:cl(AG.yen(ga,0,7,6,directed=di),BG.yen(gb,0,7,6,directed=di)))
    t('mst',lambda:abs(a(BG.minimum_spanning_tree(gb)).sum()-AG.minimum_spanning_tree(ga).toarray().sum())<1e-9)
    t('match',lambda:(a(BG.maximum_bipartite_matching(gb))>=0).sum()==(AG.maximum_bipartite_matching(ga)>=0).sum() and all(W[r,c]!=0 for c,r in enumerate(a(BG.maximum_bipartite_matching(gb))) if r>=0)); t('rank',lambda:BG.structural_rank(gb)==AG.structural_rank(ga))
    ca,cb=A.csr_array(W.astype(int)),B.csr_array(W.astype('int64'))
    def mf():
        p,q=AG.maximum_flow(A.csr_array(W.astype('int32')),0,5),BG.maximum_flow(cb,0,5); F=a(q.flow); assert p.flow_value==q.flow_value; assert (F<=W).all() and (F==-F.T).all(); z=F.sum(1); z[[0,5]]=0; assert (z==0).all()
    t('flow',mf)
    def rc():
        p,q=AG.reverse_cuthill_mckee(A.csr_array(ga)),a(BG.reverse_cuthill_mckee(gb)); assert sorted(q)==list(range(n)); f=lambda o:max(AL.spbandwidth(ga[o][:,o])); assert f(q)<=f(p)+3,(f(p),f(q))
    t('rcm',rc)
    for mx in (False,True):
        def mw():
            Q=W[:30]; 
            try: p=AG.min_weight_full_bipartite_matching(A.csr_array(Q),mx)
            except ValueError:
                try: BG.min_weight_full_bipartite_matching(B.csr_array(Q),mx); return False
                except ValueError: return
            for G,sw in ((Q,0),(Q.T,1)): q=BG.min_weight_full_bipartite_matching(B.csr_array(G),mx); assert G[a(q[0]),a(q[1])].sum()==Q[p].sum() and len(set(a(q[1]).tolist()))==30,(G[a(q[0]),a(q[1])].sum(),Q[p].sum())
        t('assign',mw)
    for k in range(16):
        kw=dict(normed=bool(k&1),use_out_degree=bool(k&2),symmetrized=bool(k&4),return_diag=True); X_=(ga,gb) if k&8 else (W,V.asarray(W)); t(f'laplacian{k}',lambda:all(cl(p,q) for p,q in zip(AG.laplacian(X_[0],**kw),BG.laplacian(X_[1],**kw))))
    x=rng.normal(size=n); t('laplacian lo',lambda:cl(BG.laplacian(gb,normed=True,form='lo')@V.asarray(x),AG.laplacian(ga,normed=True)@x))
    p=AG.shortest_path(ga,return_predecessors=True); t('cdm',lambda:cl(BG.construct_dist_matrix(gb,V.asarray(p[1])),p[0]))
    t('dense<->',lambda:cl(BG.csgraph_from_dense(Wi,null_value=N.inf),AG.csgraph_from_dense(Wi,null_value=N.inf)) and cl(BG.csgraph_to_dense(gb,N.inf),AG.csgraph_to_dense(ga,N.inf)))
Z=N.array([[0,-3.,0],[0,0,1],[0,1,0]]); t('neg',lambda:cl(BG.johnson(B.csr_array(Z)),AG.johnson(A.csr_array(Z))) and cl(BG.bellman_ford(B.csr_array(Z)),AG.bellman_ford(A.csr_array(Z))))
Z=N.array([[0,-3.,0],[0,0,1],[1,0,0]])
for m in ('BF','J','FW'):
    def ng():
        try: BG.shortest_path(B.csr_array(Z),m); return False
        except BG.NegativeCycleError: return
    t('negcycle',ng)
print(ok,'ok',bad,'bad')
FAILED = bad
