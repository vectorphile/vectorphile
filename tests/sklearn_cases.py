"""The cases tests/test_sklearn_api.py compares with scikit-learn: each runs in the library it is given.

run(lib, np) returns {name: numbers}. scripts/make_sklearn_reference.py runs it with scikit-learn and NumPy and stores the
numbers; the test runs it with vectorphile and vectorphile.numpy, whose random streams are NumPy's.
"""
import io
import os
import shutil
import tempfile
import warnings


def flat(v):
    if isinstance(v, (str, bytes)): return [float(c if isinstance(c, int) else ord(c)) for c in v]
    if hasattr(v, 'toarray'): v = v.toarray()
    if hasattr(v, 'tolist'): v = v.tolist()
    if isinstance(v, (list, tuple)): return [z for q in v for z in flat(q)]
    return [float(v)]


class Out(dict):
    def put(self, k, f):
        assert k not in self, k
        try: self[k] = flat(f())
        except Exception as e: self[k] = f'{type(e).__name__}: {e}'[:300]


def pairwise_covariance_isotonic(lib, np):
    out = Out(); put = out.put; pw, cv, iso = lib.pairwise, lib.covariance, lib.isotonic
    r=np.random.RandomState(0); X=r.randn(30,4); Y=r.randn(12,4); P=np.abs(X); N=X.copy(); N[r.rand(30,4)<.2]=np.nan
    for nm in 'euclidean_distances manhattan_distances cosine_similarity cosine_distances linear_kernel polynomial_kernel sigmoid_kernel rbf_kernel laplacian_kernel'.split():
        put(nm,lambda:getattr(pw,nm)(X,Y)); put(nm+'_self',lambda:getattr(pw,nm)(X))
    put('hav',lambda:pw.haversine_distances(X[:,:2],Y[:,:2])); put('nan',lambda:pw.nan_euclidean_distances(N)); put('nan2',lambda:pw.nan_euclidean_distances(N,Y))
    for n in ('additive_chi2_kernel','chi2_kernel'): put(n,lambda:getattr(pw,n)(P,P[:7]))
    for m in ('euclidean','cosine','manhattan'): put('paired_'+m,lambda:pw.paired_distances(X[:12],Y,metric=m))
    for m in ('chebyshev','correlation','braycurtis','canberra','euclidean'): put('pd_'+m,lambda:pw.pairwise_distances(X,Y,metric=m))
    put('argmin',lambda:pw.pairwise_distances_argmin(X,Y)); put('argminmin',lambda:pw.pairwise_distances_argmin_min(X,Y)[1])
    put('chunk',lambda:np.concatenate([np.asarray(c.tolist()) for c in pw.pairwise_distances_chunked(X,working_memory=0.001)]))
    put('pk',lambda:pw.pairwise_kernels(X,Y,metric='rbf',gamma=.3))
    for n,k in (('EmpiricalCovariance',{}),('ShrunkCovariance',{'shrinkage':.2}),('LedoitWolf',{}),('OAS',{}),('GraphicalLasso',{'alpha':.1,'tol':1e-10,'enet_tol':1e-10})):
        def g(a):
            m=getattr(cv,n)(**k).fit(X); return {'c':lambda:m.covariance_,'p':lambda:m.precision_,'s':lambda:m.score(Y),'m':lambda:m.mahalanobis(Y),'e':lambda:m.error_norm(np.eye(4)),'e2':lambda:m.error_norm(np.eye(4),norm='spectral',squared=False)}[a]()
        for a in ('c','p','s','m','e','e2'): put(n+a,lambda:g(a))
    x=np.round(r.rand(60)*10,1); y=x+r.randn(60)*3; w=r.rand(60)
    for inc in (True,False,'auto'):
        put('iso%s'%inc,lambda:iso.IsotonicRegression(increasing=inc,out_of_bounds='clip').fit(x,y,sample_weight=w).predict(np.linspace(-1,11,40)))
        put('isot%s'%inc,lambda:iso.IsotonicRegression(increasing=inc).fit(x,y).X_thresholds_)
    put('isof',lambda:iso.isotonic_regression(y,sample_weight=w,y_min=2,y_max=7)); put('score',lambda:iso.IsotonicRegression().fit(x,y).score(x,y)); put('nanp',lambda:np.nan_to_num(np.asarray(iso.IsotonicRegression().fit(x,y).predict([-5.,3.,50.]).tolist()),nan=-9))
    return out


def meta(lib, np):
    out = Out(); put = out.put; M = M0 = lib.metrics; E = E0 = lib.model_selection; dummy, mc, mo, cal = lib.dummy, lib.multiclass, lib.multioutput, lib.calibration
    L, R, G, T, FrozenEstimator = lib.LogisticRegression, lib.Ridge, lib.GaussianNB, lib.KNeighborsClassifier, lib.FrozenEstimator
    r=np.random.RandomState(1); n=90
    X=r.randn(n,4); y3=np.argmax(X[:,:3]+r.randn(n,3)*.5,1); y2=(X[:,0]+r.randn(n)*.7>0).astype(int); w=r.rand(n)+.1
    S=np.round(X[:,0]+r.randn(n)*.5,1); P2=1/(1+np.exp(-S)); YM=(X[:,:3]+r.randn(n,3)*.5>0).astype(int); SM=np.round(r.randn(n,3),1)
    P3=np.exp(X[:,:3]); P3/=P3.sum(1,keepdims=True); YR=np.c_[X[:,0]*2+r.randn(n),X[:,1]-X[:,0]+r.randn(n)*.3,X.sum(1)+r.randn(n)*.1]; g=r.randint(0,12,n); pos=np.abs(YR)+.1
    X_, y3_, y2_ = X.tolist(), y3.tolist(), y2.tolist()
    put('lr',lambda:M.class_likelihood_ratios(y2,(S>0).astype(int))); put('lrw',lambda:M.class_likelihood_ratios(y2,(S>0).astype(int),sample_weight=w))
    put('cmt',lambda:M.confusion_matrix_at_thresholds(y2,S,sample_weight=w)); put('mt',lambda:M.metric_at_thresholds(y2,S,M0.f1_score)); put('mtw',lambda:M.metric_at_thresholds(y2,S,M0.accuracy_score,sample_weight=w))
    put('det',lambda:M.det_curve(y2,S)); put('detd',lambda:M.det_curve(y2,S,drop_intermediate=True,sample_weight=w)); put('detsep',lambda:M.det_curve([0,0,1,1],[1,2,3,4.]))
    for f in ('coverage_error','label_ranking_average_precision_score','label_ranking_loss'): put(f,lambda:getattr(M,f)(YM,SM)); put(f+'w',lambda:getattr(M,f)(YM,SM,sample_weight=w))
    put('dcg',lambda:M.dcg_score(pos,SM)); put('dcgk',lambda:M.dcg_score(pos,SM,k=2,log_base=3,sample_weight=w)); put('dcgi',lambda:M.dcg_score(pos,YR,ignore_ties=True))
    for a in (.2,.5,.9): put(f'pin{a}',lambda:M.mean_pinball_loss(YR,YR+SM,alpha=a,sample_weight=w,multioutput='raw_values')); put(f'd2p{a}',lambda:M.d2_pinball_score(YR,YR+SM,alpha=a)); put(f'd2pw{a}',lambda:M.d2_pinball_score(YR,YR+SM,alpha=a,sample_weight=w))
    for p in (0,1,1.5,2,3): put(f'tw{p}',lambda:M.d2_tweedie_score(pos[:,0],pos[:,0]*1.2+.1,power=p,sample_weight=w))
    put('d2l',lambda:M.d2_log_loss_score(y3,P3)); put('d2lw',lambda:M.d2_log_loss_score(y3,P3,sample_weight=w)); put('d2l2',lambda:M.d2_log_loss_score(y2,P2)); put('d2b',lambda:M.d2_brier_score(y3,P3,sample_weight=w)); put('d2b2',lambda:M.d2_brier_score(y2,P2)); put('d2b0',lambda:M.d2_brier_score(y2,P2,pos_label=0))
    bc=lambda q:(YM[:,:q].T.astype(bool).tolist(),YR[:5,:q].T.__gt__(0).tolist())
    BA,BB=[(np.asarray(a),np.asarray(a)[:,::-1]) for a in (YM[:,:3].T.astype(bool),(SM[:,:3]>0).T)]; put('cons',lambda:M.consensus_score(BA,BB))
    for nme,cv,kw in (('logo',lambda:E.LeaveOneGroupOut(),{}),('lpgo',lambda:E.LeavePGroupsOut(2),{}),('gss',lambda:E.GroupShuffleSplit(4,random_state=3),{}),('gss2',lambda:E.GroupShuffleSplit(4,test_size=.3,random_state=3),{}),('sgk',lambda:E.StratifiedGroupKFold(4),{}),('sgks',lambda:E.StratifiedGroupKFold(3,shuffle=True,random_state=5),{})):
        put(nme,lambda:[[list(map(int,a)),[-1],list(map(int,b)),[-2]] for a,b in cv().split(X_,y3_,g.tolist())]); put(nme+'n',lambda:cv().get_n_splits(X_,y3_,g.tolist()))
    put('lpo',lambda:[[list(map(int,a)),list(map(int,b))] for a,b in E.LeavePOut(2).split(X_[:7])]); put('lpon',lambda:E.LeavePOut(3).get_n_splits(X_))
    put('perm',lambda:E.permutation_test_score(G(),X_,y3_,n_permutations=12,random_state=0)); put('permg',lambda:E.permutation_test_score(G(),X_,y3_,groups=np.asarray(g.tolist()),n_permutations=6,random_state=0,cv=E0.KFold(3)))
    for s in ('prior','most_frequent','stratified','uniform','constant'):
        for sw in (None,w):
            d=lambda:dummy.DummyClassifier(strategy=s,random_state=3,constant=1).fit(X,y3,sample_weight=sw)
            put(f'dc{s}{sw is None}',lambda:[d().predict(X),d().predict_proba(X),d().score(X,y3),d().class_prior_])
        put('dcm'+s,lambda:dummy.DummyClassifier(strategy=s,random_state=3,constant=[1,0,1]).fit(X,YM).predict(X))
    for s,kw in (('mean',{}),('median',{}),('quantile',{'quantile':.3}),('constant',{'constant':[1.,2.,3.]})):
        for sw in (None,w): put(f'dr{s}{sw is None}',lambda:[dummy.DummyRegressor(strategy=s,**kw).fit(X,YR,sample_weight=sw).predict(X[:3]),dummy.DummyRegressor(strategy=s,**kw).fit(X,YR).score(X,YR)])
    for nm,e in (('L',lambda:L(tol=1e-10,max_iter=2000)),('G',G),('T',lambda:T(7))):
        for cn in ('OneVsRestClassifier','OneVsOneClassifier','OutputCodeClassifier'):
            c=lambda y:getattr(mc,cn)(e(),**({'random_state':4,'code_size':3} if 'Code' in cn else {})).fit(X_,y)
            put(f'{cn}{nm}3',lambda:c(y3_).predict(X_)); put(f'{cn}{nm}2',lambda:c(y2_).predict(X_)); 
            if 'Rest' in cn: put(cn+nm+'p',lambda:[c(y3_).predict_proba(X_),c(y2_).predict_proba(X_),c(YM).predict_proba(X_),c(YM).predict(X_)])
            if nm=='L' and 'Code' not in cn: put(cn+nm+'d',lambda:[c(y3_).decision_function(X_),c(y2_).decision_function(X_)])
        for cvv in (None,3):
            for cm in ('predict','predict_proba'): put(f'chain{nm}{cvv}{cm}',lambda:(lambda m:[m.predict(X_),m.predict_proba(X_),m.score(X_,YM),m.order_])(mo.ClassifierChain(e(),cv=cvv,chain_method=cm,order='random',random_state=2).fit(X_,YM)))
        put('moc'+nm,lambda:(lambda m:[m.predict(X_),m.predict_proba(X_),m.score(X_,YM)])(mo.MultiOutputClassifier(e()).fit(X_,YM)))
        for meth in ('sigmoid','isotonic','temperature'):
            for ens in (True,False):
                for ny,yy in (('3',y3_),('2',y2_)):
                    put(f'cal{nm}{meth}{ens}{ny}',lambda:cal.CalibratedClassifierCV(e(),method=meth,ensemble=ens,cv=3).fit(X_,yy).predict_proba(X_))
        put('fz'+nm,lambda:cal.CalibratedClassifierCV(FrozenEstimator(e().fit(X_,y3_))).fit(X_,y3_).predict_proba(X_))
        for sc in ('balanced_accuracy','f1','accuracy'):
            put('tt'+nm+sc,lambda:(lambda m:[m.predict(X_),m.best_threshold_,m.best_score_])(E.TunedThresholdClassifierCV(e(),scoring=sc,cv=3).fit(X_,y2_)))
        put('tts'+nm,lambda:E.TunedThresholdClassifierCV(e(),cv=.3,random_state=1,refit=False).fit(X_,y2_).predict(X_))
        put('ft'+nm,lambda:[E.FixedThresholdClassifier(e(),threshold=.3).fit(X_,y2_).predict(X_),E.FixedThresholdClassifier(e(),threshold=.3,pos_label=0).fit(X_,y2_).predict(X_)])
    put('calw',lambda:cal.CalibratedClassifierCV(G(),cv=3).fit(X_,y3_,sample_weight=np.asarray(w.tolist())).predict_proba(X_))
    for cvv in (None,3): put(f'rc{cvv}',lambda:mo.RegressorChain(R(),order=[2,0,1],cv=cvv).fit(X_,YR).predict(X_))
    put('mor',lambda:(lambda m:[m.predict(X_),m.score(X_,YR)])(mo.MultiOutputRegressor(R()).fit(X_,YR)))
    for st in ('uniform','quantile'): put('cc'+st,lambda:cal.calibration_curve(y2,P2,n_bins=7,strategy=st))
    return out


def splits(lib, np):
    out = Out(); put = out.put; M = M0 = lib.metrics; E = E0 = lib.model_selection; dummy, mc, mo, cal = lib.dummy, lib.multiclass, lib.multioutput, lib.calibration
    L, R, G, T, FrozenEstimator = lib.LogisticRegression, lib.Ridge, lib.GaussianNB, lib.KNeighborsClassifier, lib.FrozenEstimator
    r=np.random.RandomState(1); n=90
    X=r.randn(n,4); y3=np.argmax(X[:,:3]+r.randn(n,3)*.5,1); y2=(X[:,0]+r.randn(n)*.7>0).astype(int); w=r.rand(n)+.1
    S=np.round(X[:,0]+r.randn(n)*.5,1); P2=1/(1+np.exp(-S)); YM=(X[:,:3]+r.randn(n,3)*.5>0).astype(int); SM=np.round(r.randn(n,3),1)
    P3=np.exp(X[:,:3]); P3/=P3.sum(1,keepdims=True); YR=np.c_[X[:,0]*2+r.randn(n),X[:,1]-X[:,0]+r.randn(n)*.3,X.sum(1)+r.randn(n)*.1]; g=r.randint(0,12,n); pos=np.abs(YR)+.1
    X_, y3_, y2_ = X.tolist(), y3.tolist(), y2.tolist()
    for sd in (0,7):
        for nme,cv in (('kf',lambda:E0.KFold(4,shuffle=True,random_state=sd)),('skf',lambda:E0.StratifiedKFold(4,shuffle=True,random_state=sd)),('gkf',lambda:E0.GroupKFold(4)),('gkfs',lambda:E0.GroupKFold(4,shuffle=True,random_state=sd)),('ss',lambda:E0.ShuffleSplit(3,random_state=sd)),
                     ('sss',lambda:E0.StratifiedShuffleSplit(3,test_size=.3,random_state=sd)),('rkf',lambda:E0.RepeatedKFold(n_splits=3,n_repeats=2,random_state=sd)),('rskf',lambda:E0.RepeatedStratifiedKFold(n_splits=3,n_repeats=2,random_state=sd))):
            put(f'{nme}{sd}',lambda:[[list(map(int,a)),[-1],list(map(int,b)),[-2]] for a,b in cv().split(X_,y3_,g.tolist())])
        put(f'tts{sd}',lambda:E0.train_test_split(list(range(n)),random_state=sd)); put(f'ttss{sd}',lambda:E0.train_test_split(list(range(n)),random_state=sd,stratify=y3_,test_size=.33))
        D={'a':[1,2,3,4,5],'b':[1,7,9]}
        put(f'ps{sd}',lambda:[[d['a'],d['b']] for d in E0.ParameterSampler(D,6,random_state=sd)]); put(f'ps2{sd}',lambda:[sum(d.values()) for d in E0.ParameterSampler([D,{'c':[11,12]}],6,random_state=sd)])
        put(f'lc{sd}',lambda:E0.learning_curve(G(),X_,y3_,shuffle=True,random_state=sd,cv=3))
    return out


def linear_and_projections(lib, np):
    out = Out(); put = out.put; P, cd, ka, rp = lib.linear_model, lib.cross_decomposition, lib.kernel_approximation, lib.random_projection
    r=np.random.RandomState(1); n=60; X=r.randn(n,6); X[:,5]=X[:,0]*.7+X[:,5]*.5; B=np.array([1.5,0,-2,0,.3,0]); y=X@B+1+r.randn(n)*.5; Y=np.c_[y,X[:,1]*2+r.randn(n)*.4,X[:,3]-X[:,0]+r.randn(n)*.2]; w=r.rand(n)+.1
    c=r.poisson(np.exp(.4*X[:,0]-.3*X[:,2]+.5)); g=np.exp(.3*X[:,1]+.2)*r.gamma(3,1/3,n); y3=np.digitize(y,[0,2]); W=r.randn(50,30); PX=np.abs(X)
    def fit(m,X,y,at=('coef_','intercept_'),**k):
        m=m.fit(X,y,**k); return [getattr(m,a) for a in at]+[m.predict(X[:5]),m.score(X,y)]
    T=dict(tol=1e-10,max_iter=20000)
    for sw in (None,w):
        k={} if sw is None else {'sample_weight':sw}; s='' if sw is None else 'w'
        put('rcv'+s,lambda:fit(P.RidgeCV((.01,.1,1,10,30),store_cv_results=True),X,y,('coef_','intercept_','alpha_','best_score_','cv_results_'),**k)); put('rcvm'+s,lambda:fit(P.RidgeCV((.01,.1,1,10,30),alpha_per_target=True),X,Y,('coef_','intercept_','alpha_','best_score_'),**k))
        put('rcvs'+s,lambda:fit(P.RidgeCV((.01,1,10,30),scoring='neg_mean_absolute_error'),X,y,('coef_','alpha_','best_score_'),**k)); put('rccv'+s,lambda:fit(P.RidgeClassifierCV((.1,1,10),class_weight='balanced'),X,y3,('coef_','intercept_','alpha_','best_score_'),**k))
        if sw is None: put('rccv2'+s,lambda:fit(P.RidgeClassifierCV((.1,1,10),scoring='accuracy'),X,(y>1).astype(int),('coef_','intercept_','alpha_'),**k))
        put('lcv'+s,lambda:fit(P.LassoCV(alphas=20,**T),X,y,('coef_','intercept_','alpha_','alphas_','mse_path_'),**k)); put('ecv'+s,lambda:fit(P.ElasticNetCV(alphas=15,l1_ratio=[.3,.9],cv=3,**T),X,y,('coef_','alpha_','alphas_','mse_path_'),**k))
        for a in (0,.1,1): put(f'poi{a}{s}',lambda:fit(P.PoissonRegressor(alpha=a,tol=1e-9,max_iter=2000),X,c,**k)); put(f'gam{a}{s}',lambda:fit(P.GammaRegressor(alpha=a,tol=1e-9,max_iter=2000),X,g,**k))
        for p in (0,1.5,2.5,3): put(f'twe{p}{s}',lambda:fit(P.TweedieRegressor(power=p,alpha=.1,tol=1e-9,max_iter=2000),X,g,**k))
        for q in (.2,.5,.9): put(f'qr{q}{s}',lambda:fit(P.QuantileRegressor(quantile=q,alpha=.01),X,y,**k)[:3])
    put('rcvcv',lambda:fit(P.RidgeCV((.01,1,10),cv=3),X,y,('coef_','alpha_','best_score_'))); put('nofi',lambda:fit(P.RidgeCV((.01,1,10),fit_intercept=False),X,y,('coef_','alpha_','best_score_')))
    put('lcvp',lambda:fit(P.LassoCV(alphas=10,positive=True,**T),X,y,('coef_','alpha_','alphas_'))); put('lcva',lambda:fit(P.LassoCV(alphas=[.5,.01,.1],**T),X,y,('coef_','alpha_','alphas_','mse_path_')))
    put('mtl',lambda:fit(P.MultiTaskLasso(.2,**T),X,Y)); put('mte',lambda:fit(P.MultiTaskElasticNet(.2,l1_ratio=.4,**T),X,Y,('coef_','intercept_'))); put('mtlcv',lambda:fit(P.MultiTaskLassoCV(alphas=6,cv=3,**T),X,Y,('coef_','alpha_','alphas_','mse_path_'))); put('mtecv',lambda:fit(P.MultiTaskElasticNetCV(alphas=6,cv=3,l1_ratio=[.5,.8],**T),X,Y,('coef_','alpha_','mse_path_')))
    put('lp',lambda:P.lasso_path(X,y,alphas=12,**T)[:2]); put('ep',lambda:P.enet_path(X,y,alphas=[.5,.1],l1_ratio=.3,**T)[:2]); put('epm',lambda:P.enet_path(X,Y,alphas=[.5,.1],l1_ratio=.3,**T)[:2])
    put('poil1',lambda:fit(P.PoissonRegressor(alpha=.1,l1_ratio=.6,tol=1e-10,max_iter=5000),X,c)); put('rr',lambda:P.ridge_regression(X,Y,[.1,1,2]))
    for m in ('lar','lasso'): put('lars'+m,lambda:P.lars_path(X,y,method=m)); put('larsg'+m,lambda:P.lars_path_gram(X.T@y,X.T@X,n_samples=n,method=m,alpha_min=.05)); put('larsw'+m,lambda:P.lars_path(W[:,:25],W[:,29],method=m)[0][:15])
    put('Lars',lambda:fit(P.Lars(n_nonzero_coefs=3),X,y,('coef_','intercept_','alphas_','coef_path_','active_'))); put('LarsM',lambda:fit(P.Lars(),X,Y)); put('LL',lambda:fit(P.LassoLars(.1),X,y,('coef_','intercept_','alphas_','n_iter_')))
    put('LarsCV',lambda:fit(P.LarsCV(),X,y,('coef_','alpha_','cv_alphas_','mse_path_'))); put('LLCV',lambda:fit(P.LassoLarsCV(cv=4),X,y,('coef_','alpha_','cv_alphas_','mse_path_')))
    for m in ('aic','bic'): put('IC'+m,lambda:fit(P.LassoLarsIC(m),X,y,('coef_','intercept_','alpha_','criterion_','noise_variance_')))
    put('omp',lambda:fit(P.OrthogonalMatchingPursuit(n_nonzero_coefs=3),X,y)); put('ompt',lambda:fit(P.OrthogonalMatchingPursuit(tol=20.),X,y,('coef_','n_iter_'))); put('ompm',lambda:fit(P.OrthogonalMatchingPursuit(n_nonzero_coefs=2),X,Y)); put('ompcv',lambda:fit(P.OrthogonalMatchingPursuitCV(),X,y,('coef_','n_nonzero_coefs_'))); put('ompp',lambda:P.orthogonal_mp(X,y,n_nonzero_coefs=4,return_path=True)); put('ompw',lambda:P.orthogonal_mp(W[:,:25],W[:,25:28],n_nonzero_coefs=8))
    for nm,kw in (('PLSRegression',{}),('PLSRegression',{'scale':False}),('PLSCanonical',{}),('PLSCanonical',{'algorithm':'svd'}),('CCA',{}),('CCA',{'n_components':1}),('PLSSVD',{})):
        def q(Y):
            if nm!='PLSSVD' and 'algorithm' not in kw: kw.update(tol=1e-14,max_iter=5000)
            m=getattr(cd,nm)(**kw).fit(X,Y); o=[m.x_weights_,m.y_weights_,*m.transform(X,Y)]
            return o if nm=='PLSSVD' else o+[m.coef_,m.intercept_,m.x_rotations_,m.y_rotations_,m.x_loadings_,m.y_loadings_,m.predict(X[:4]),m.score(X,Y),m.inverse_transform(m.transform(X))]
        put(nm+str({a:b for a,b in kw.items() if a!='tol'}),lambda:q(Y))
    put('pls1',lambda:(lambda m:[m.predict(X),m.x_scores_,m.y_scores_])(cd.PLSRegression(3).fit(X,y)))
    for nm,f,A in (('rbf',lambda:ka.RBFSampler(gamma=.5,n_components=7,random_state=2),X),('rbfs',lambda:ka.RBFSampler(gamma='scale',n_components=7,random_state=2),X),('skew',lambda:ka.SkewedChi2Sampler(n_components=7,random_state=2),PX),('add',lambda:ka.AdditiveChi2Sampler(sample_steps=3),PX),('pcs',lambda:ka.PolynomialCountSketch(n_components=16,degree=3,coef0=1,gamma=.5,random_state=2),X),
       ('nys',lambda:ka.Nystroem(gamma=.2,n_components=9,random_state=2),X),('nysp',lambda:ka.Nystroem('poly',degree=2,coef0=1,n_components=9,random_state=2),X),('grp',lambda:rp.GaussianRandomProjection(5,random_state=3),W),('srp',lambda:rp.SparseRandomProjection(5,random_state=3),W),('srp1',lambda:rp.SparseRandomProjection(5,density=1,random_state=3),W)):
        put(nm,lambda:f().fit(A).transform(A))
    put('grpi',lambda:(lambda m:m.inverse_transform(m.transform(W)))(rp.GaussianRandomProjection(5,random_state=3).fit(W))); put('jl',lambda:[rp.johnson_lindenstrauss_min_dim(1000,eps=.3),rp.johnson_lindenstrauss_min_dim([100,1000],eps=[.2,.5])])
    return out


def neighbours_utils_and_forms(lib, np):
    out = Out(); put = out.put; nb, ut, ex = lib.neighbors, lib.utils, lib.extras; r = np.random.RandomState(4); n = 40
    X = r.randn(n, 3); Q = r.randn(9, 3); w = r.rand(n) + .1; y = (X[:, 0] - X[:, 1] + r.randn(n) * .4 > 0).astype('int64').tolist(); t = X[:, 0] * 2 + X[:, 2] + r.randn(n) * .1; s3 = r.randint(0, 3, n).tolist(); names = ['abc'[i] for i in s3]
    for k in ('gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'):
        for d in (1, 2, 3): put(f'kde {k} {d}', lambda: np.exp(nb.KernelDensity(bandwidth=1.3, kernel=k).fit(X[:, :d]).score_samples(Q[:, :d])))
        put(f'kde {k} weights', lambda: np.exp(nb.KernelDensity(bandwidth=1.1, kernel=k).fit(X, sample_weight=w).score_samples(Q)))
    for b in ('scott', 'silverman'): put('kde ' + b, lambda: nb.KernelDensity(bandwidth=b).fit(X).score(Q))
    for k in ('gaussian', 'tophat'): put('kde sample ' + k, lambda: nb.KernelDensity(kernel=k).fit(X).sample(5, random_state=1)); put('kde sample weights ' + k, lambda: nb.KernelDensity(kernel=k).fit(X, sample_weight=w).sample(5, random_state=1))
    for m in ('connectivity', 'distance'):
        for s in (True, False, 'auto'): put(f'kgraph {m} {s}', lambda: nb.kneighbors_graph(X, 4, mode=m, include_self=s)); put(f'rgraph {m} {s}', lambda: nb.radius_neighbors_graph(X, 1.2, mode=m, include_self=s))
        put('ktrans ' + m, lambda: nb.KNeighborsTransformer(mode=m, n_neighbors=3).fit(X).transform(Q)); put('rtrans ' + m, lambda: nb.RadiusNeighborsTransformer(mode=m, radius=1.5).fit(X).transform(Q))
    put('kgraph manhattan', lambda: nb.kneighbors_graph(X, 4, mode='distance', metric='manhattan'))
    for c in ('KDTree', 'BallTree'):
        T = getattr(nb, c)(X); put(c, lambda: list(T.query(Q, k=3)) + [T.query_radius(Q, 1.2, count_only=True)] + [np.sort(v) for v in T.query_radius(Q, 1.2)]); put(c + ' pairs', lambda: T.two_point_correlation(Q, [.5, 1., 2.])); put(c + ' density', lambda: T.kernel_density(Q, 1.1, rtol=1e-12))
    # preprocessing and selection
    K = X @ X.T; put('kernel centerer', lambda: ex.KernelCenterer().fit(K).transform(Q @ X.T))
    for e in ('constant', 'linear', 'continue', 'periodic'):
        for d in (0, 1, 2, 3)[e == 'constant':]: C = X[:, :1 if e == 'linear' and d < 2 else 3]; put(f'spline {e} {d}', lambda: ex.SplineTransformer(n_knots=6, degree=d, extrapolation=e, include_bias=d != 2).fit(C).transform(Q[:, :C.shape[1]] * 2))
    put('spline quantile', lambda: ex.SplineTransformer(knots='quantile').fit(X).transform(Q)); put('spline quantile weights', lambda: ex.SplineTransformer(knots='quantile').fit(X, sample_weight=w).transform(Q)); put('spline knots', lambda: ex.SplineTransformer(knots=np.asarray([[-3., -3, -4], [0, 1, 0], [3, 3, 3]])).fit(X).transform(Q))
    for c in (True, False): put(f'r_regression {c}', lambda: ex.r_regression(X, t, center=c))
    Z = np.concatenate([X, r.randn(n, 3)], axis=1)
    for kw in ({}, {'direction': 'backward', 'n_features_to_select': 2}, {'tol': .01}, {'tol': -.01, 'direction': 'backward'}, {'n_features_to_select': .34, 'scoring': 'neg_mean_squared_error'}): put(f'sequential {kw}', lambda: ex.SequentialFeatureSelector(lib.Ridge(), cv=3, **kw).fit(Z, t).get_support())
    # clustering as functions
    put('dbscan', lambda: ex.dbscan(X, .9, min_samples=3)); put('dbscan weights', lambda: ex.dbscan(X, .7, min_samples=2, sample_weight=w)); put('k_means', lambda: ex.k_means(X, 3, init=X[:3], n_init=1)); put('mean_shift', lambda: ex.mean_shift(X, bandwidth=2.)); put('ward_tree', lambda: ex.ward_tree(X, return_distance=True)[0]); put('ward_tree heights', lambda: ex.ward_tree(X, return_distance=True)[4])
    put('affinity', lambda: ex.affinity_propagation(-((X[:, None] - X[None]) ** 2).sum(axis=-1), random_state=0)[1]); put('trustworthiness', lambda: [ex.trustworthiness(X, X[:, :2]), ex.trustworthiness(X, X[:, :1], n_neighbors=3, metric='manhattan')])
    # utilities
    code = {v: i for i, v in enumerate(('binary', 'multiclass', 'continuous', 'multilabel-indicator', 'multiclass-multioutput', 'continuous-multioutput', 'unknown'))}
    put('type_of_target', lambda: [code[ut.type_of_target(v)] for v in ([0, 1], [1, 2, 3], [.1, .2], [1., 0.], ['a', 'b'], ['a', 'b', 'c'], [[0, 1], [1, 1]], [[1, 2], [3, 1]], [[.5, 1], [2, 3.]], [[1], [0]], [[1, 2]], [1], [[0, 1], [0, 1], [1, 0]], [-1, 1])])
    put('unique_labels', lambda: [ut.unique_labels([3, 5, 5], [7, 3]), ut.unique_labels(np.asarray([[0, 1], [1, 1]]))])
    put('class_weight', lambda: [ut.compute_class_weight('balanced', classes=np.asarray([0, 1, 2]), y=np.asarray(s3)), ut.compute_class_weight({0: 2, 1: 3}, classes=np.asarray([0, 1]), y=np.asarray(y)), ut.compute_class_weight('balanced', classes=np.asarray([0, 1, 2]), y=np.asarray(s3), sample_weight=w)])
    put('sample_weight', lambda: [ut.compute_sample_weight('balanced', s3), ut.compute_sample_weight('balanced', names), ut.compute_sample_weight({0: 1, 1: 5, 2: 2}, s3), ut.compute_sample_weight('balanced', [[a, b] for a, b in zip(y, s3)]), ut.compute_sample_weight('balanced', s3, indices=[0, 1, 2, 3, 4, 5, 6, 7])])
    sl = lambda g: [[q.start, q.stop] for q in g]; put('batches', lambda: [sl(ut.gen_batches(10, 3)), sl(ut.gen_batches(10, 3, min_batch_size=2)), sl(ut.gen_even_slices(10, 4)), sl(ut.gen_even_slices(3, 5)), sl(ut.gen_even_slices(10, 4, n_samples=9))])
    L = list(range(20)); g = [i % 3 for i in L]
    for sd in (0, 3): put(f'resample {sd}', lambda: [ut.resample(L, random_state=sd), ut.resample(L, replace=False, n_samples=7, random_state=sd), ut.resample(L, stratify=g, n_samples=8, random_state=sd), ut.resample(L, stratify=g, n_samples=8, replace=False, random_state=sd), ut.resample(L, sample_weight=w[:20], random_state=sd), *ut.shuffle(L, g, random_state=sd)])
    put('murmurhash', lambda: [ut.murmurhash3_32(b, s, positive=p) for b in (b'', b'a', b'abcd', b'hello world', 'h\u00e9llo', 42, -7) for s in (0, 9) for p in (True, False)])
    put('weighted_mode', lambda: [*ut.weighted_mode([4, 1, 4, 2, 4, 2], [1, 3, .5, 1.5, .5, 2]), *ut.weighted_mode(np.asarray([[1, 2], [1, 3], [2, 3]]), np.asarray([[1, 1], [1, 1], [3, .5]])), *ut.weighted_mode(np.asarray([[1, 2], [1, 3]]), 1., axis=1)])
    put('numbers', lambda: [ut.fast_logdet(X.T @ X), ut.density(np.asarray([[0, 1.], [0, 0]])), ut.min_pos(np.asarray([-1., .5, 3, .2])), ut.safe_sqr(np.asarray([1., -2])), ut.check_symmetric(np.asarray([[1., 2], [4, 1]]), raise_warning=False), ut.column_or_1d([[1], [2]]), ut.check_X_y([[1, 2], [3, 4.]], [1, 0])[0]])
    G = np.asarray([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]); put('steps', lambda: [[a, b] for a, b in sorted(ut.single_source_shortest_path_length(lib.csr_matrix(G), 0).items())] + [[a, b] for a, b in sorted(ut.single_source_shortest_path_length(lib.csr_matrix(G), 0, cutoff=1).items())])
    def error(f):
        try: f(); return [0]
        except ValueError: return [1]
        except TypeError: return [2]
    bad = np.asarray([[1., float('nan')]]); put('errors', lambda: [error(f) for f in (lambda: ut.check_array(bad), lambda: ut.check_array([1, 2]), lambda: ut.check_array([[]]), lambda: ut.check_array(bad, ensure_all_finite='allow-nan'), lambda: ut.check_array([[1]], ensure_min_samples=2), lambda: ut.check_consistent_length([1], [1, 2]), lambda: ut.column_or_1d([[1, 2]]),
        lambda: ut.check_scalar(3, 'a', int, max_val=2), lambda: ut.check_scalar('3', 'a', int), lambda: ut.check_scalar(2, 'a', int, max_val=2, include_boundaries='left'), lambda: ut.check_symmetric(np.asarray([[1., 2], [4, 1]]), raise_exception=True), lambda: ut.unique_labels([1, 2], ['a']), lambda: ut.check_is_fitted(lib.GaussianNB()), lambda: ut.resample(L, n_samples=30, replace=False))])
    return out


def selection(lib, np):
    out = Out(); put = out.put; fs = lib.feature_selection; LR, LC, R = lib.LinearRegression, lib.Lasso, lib.RidgeClassifier
    r=np.random.RandomState(3); n=120; X=r.randn(n,8); y=X[:,0]*2-X[:,3]+.5*X[:,5]+r.randn(n); c=(y>0).astype(int)+(y>1.5).astype(int); P=np.round(np.abs(X)*3); K=X.copy(); K[:,2]=1.; G=X.copy(); G[r.rand(n,8)<.1]=np.nan
    for t in (0.,.9,1.): put(f'vt{t}',lambda:fs.VarianceThreshold(t).fit(K if t==0 else G).variances_); put(f'vts{t}',lambda:fs.VarianceThreshold(t).fit(K if t==0 else G).get_support())
    put('chi2',lambda:fs.chi2(P,c)); put('fc',lambda:fs.f_classif(X,c)); put('fr',lambda:fs.f_regression(X,y)); put('frn',lambda:fs.f_regression(X,y,center=False)); put('frk',lambda:fs.f_regression(K,y)); put('f1',lambda:fs.f_oneway(X[:30],X[30:70],X[70:]))
    put('mic',lambda:fs.mutual_info_classif(X,c,random_state=0)); put('mir',lambda:fs.mutual_info_regression(X,y,random_state=0)); put('mid',lambda:fs.mutual_info_classif(P,c,discrete_features=True)); put('mim',lambda:fs.mutual_info_classif(P,c,discrete_features=[0,2],random_state=1,n_neighbors=5)); put('mirm',lambda:fs.mutual_info_regression(P,y,discrete_features=[2],random_state=1))
    W=X.copy(); W[:,1]=W[:,0]
    for nm,s in {'kb3':fs.SelectKBest(k=3),'kall':fs.SelectKBest(k='all'),'p30':fs.SelectPercentile(percentile=30),'p50t':fs.SelectPercentile(percentile=50),'fpr':fs.SelectFpr(alpha=.2),'fdr':fs.SelectFdr(alpha=.3),'fwe':fs.SelectFwe(alpha=.4),'g1':fs.GenericUnivariateSelect(mode='fdr',param=.3),'g2':fs.GenericUnivariateSelect(mode='k_best',param=4),'g3':fs.GenericUnivariateSelect(mode='percentile',param=40)}.items():
        put(nm,lambda:s.fit(W,c).get_support()); put(nm+'t',lambda:s.transform(W)); put(nm+'i',lambda:s.inverse_transform(s.transform(W))); put(nm+'x',lambda:s.get_support(indices=True))
    for nm,s,t in (('m1',fs.SelectFromModel(LR()),y),('m2',fs.SelectFromModel(LC(alpha=.1)),y),('m3',fs.SelectFromModel(R(),threshold='1.2*median'),c),('m4',fs.SelectFromModel(R(),max_features=2,norm_order=2),c),('m5',fs.SelectFromModel(LR(),max_features=lambda X:3,threshold=-np.inf),y)):
        put(nm,lambda:s.fit(X,t).get_support()); put(nm+'th',lambda:s.threshold_); put(nm+'t',lambda:s.inverse_transform(s.transform(X)))
    for nm,s,t in (('r1',fs.RFE(LR()),y),('r2',fs.RFE(LR(),n_features_to_select=2,step=3),y),('r3',fs.RFE(R(),n_features_to_select=.25,step=.3),c)):
        put(nm,lambda:s.fit(X,t).ranking_); put(nm+'p',lambda:s.predict(X)); put(nm+'s',lambda:s.score(X,t)); put(nm+'i',lambda:s.inverse_transform(s.transform(X))); put(nm+'g',lambda:s.get_support(indices=True))
    put('r3d',lambda:fs.RFE(R(),n_features_to_select=3).fit(X,c).decision_function(X))
    for nm,s,t in (('c1',fs.RFECV(LR()),y),('c2',fs.RFECV(R(),step=2,min_features_to_select=2,cv=4),c),('c3',fs.RFECV(LR(),scoring='neg_mean_squared_error',cv=3),y)):
        put(nm,lambda:s.fit(X,t).ranking_); put(nm+'p',lambda:s.predict(X)); put(nm+'s',lambda:s.score(X,t)); put(nm+'n',lambda:s.n_features_)
        for k in ('mean_test_score','std_test_score','split1_test_score','split1_ranking','split0_support','n_features'): put(nm+k,lambda:s.cv_results_[k])
    return out


def trees(lib, np):
    out = Out(); put = out.put; tr = lib.tree
    r=np.random.RandomState(9); n=150; X=np.round(r.randn(n,4)*16)/16+np.arange(4)*0; X=X+np.round(r.rand(n,4)*1024)/4096
    y=X[:,0]*2-X[:,2]+r.randn(n); c=(y>0).astype(int)+(y>1.5).astype(int); w=np.round(r.rand(n)*8)/4; T=r.randn(40,4)
    D={'g':tr.DecisionTreeClassifier(max_depth=5,min_samples_leaf=8,random_state=0),'e':tr.DecisionTreeClassifier(criterion='entropy',max_depth=4,min_samples_leaf=15,random_state=0),'r':tr.DecisionTreeRegressor(max_depth=4,min_samples_leaf=4,random_state=0),'a':tr.DecisionTreeRegressor(criterion='absolute_error',max_depth=3,min_samples_leaf=6,random_state=0),'p':tr.DecisionTreeRegressor(criterion='poisson',max_depth=3,min_samples_leaf=5,random_state=0),'cp':tr.DecisionTreeClassifier(ccp_alpha=.01,min_samples_leaf=8,random_state=0),'rp':tr.DecisionTreeRegressor(ccp_alpha=.1,min_samples_leaf=5,random_state=0)}
    for k,m in D.items():
        t=c if k in('g','e','cp') else np.abs(y) if k=='p' else y
        for ww in ((None,w) if k!='a' else (None,)):
            q=k+('w' if ww is not None else ''); put(q+'fit',lambda:[m.fit(X,t,sample_weight=ww),0][1:])
            for a in ('node_count','feature','threshold','children_left','children_right','value','impurity','n_node_samples','weighted_n_node_samples','n_leaves','max_depth'): put(q+a,lambda:getattr(m.tree_,a))
            put(q+'apply',lambda:m.apply(T)); put(q+'path',lambda:m.decision_path(T)); put(q+'imp',lambda:m.feature_importances_); put(q+'pred',lambda:m.predict(T))
            if k in('g','e','r','p'):
                put(q+'ccp',lambda:m.cost_complexity_pruning_path(X,t,sample_weight=ww).ccp_alphas); put(q+'ccpi',lambda:m.cost_complexity_pruning_path(X,t,sample_weight=ww).impurities)
            if k in('g','e','cp'): put(q+'lp',lambda:np.exp(m.predict_log_proba(T)))
            if k not in ('a','rp'):
                put(q+'txt',lambda:tr.export_text(m)); put(q+'txt2',lambda:tr.export_text(m,feature_names=['a','b','c','d'],max_depth=1,spacing=2,decimals=3,show_weights=True))
                put(q+'dot',lambda:tr.export_graphviz(m)); put(q+'dot2',lambda:tr.export_graphviz(m,filled=True,rounded=True,proportion=True,node_ids=True,special_characters=True,feature_names=['a"x','b','c','d'],class_names=['A','B','C'] if k in('g','e','cp') else None,leaves_parallel=True,rotate=True))
                put(q+'dot3',lambda:tr.export_graphviz(m,filled=True,max_depth=1,label='root',impurity=False,class_names=True,precision=2))
    return out


def data_images_text(lib, np):
    out = Out(); put = out.put; ds, im, tx = lib.datasets, lib.image, lib.text
    put('hastie',lambda:ds.make_hastie_10_2(50,random_state=1))
    for k,a in (('ml1',{}),('ml2',dict(n_classes=3,n_labels=1,allow_unlabeled=False,length=10)),('ml3',dict(return_distributions=True,sparse=True,return_indicator='sparse'))): put(k,lambda:ds.make_multilabel_classification(30,7,random_state=2,**a))
    put('coded',lambda:tuple(ds.make_sparse_coded_signal(6,n_components=8,n_features=5,n_nonzero_coefs=3,random_state=3))); put('unc',lambda:ds.make_sparse_uncorrelated(20,6,random_state=4))
    put('bic',lambda:ds.make_biclusters((20,15),3,noise=.5,random_state=6)); put('bicn',lambda:ds.make_biclusters((20,15),3,shuffle=False,random_state=6)); put('chk',lambda:ds.make_checkerboard((20,15),(3,2),noise=.5,random_state=7)); put('chk2',lambda:ds.make_checkerboard((12,15),2,shuffle=False,random_state=7))
    L=ds.load_linnerud(); put('linx',lambda:L.data); put('liny',lambda:L.target); put('linn',lambda:''.join(L.feature_names+L.target_names))
    r=np.random.RandomState(0); I=r.rand(9,11); C=r.rand(8,7,3)
    put('p1',lambda:im.extract_patches_2d(I,(3,4))); put('p2',lambda:im.extract_patches_2d(C,(2,3),max_patches=5,random_state=1)); put('p3',lambda:im.extract_patches_2d(I,(3,4),max_patches=.3,random_state=1))
    put('r1',lambda:im.reconstruct_from_patches_2d(im.extract_patches_2d(I,(3,4)),(9,11))); put('r2',lambda:im.reconstruct_from_patches_2d(im.extract_patches_2d(C,(7,2)),(8,7,3))); put('r3',lambda:im.reconstruct_from_patches_2d(r.rand(7*8,3,4),(9,11)))
    S=np.stack([I,I*2]); put('pe',lambda:im.PatchExtractor(patch_size=(2,2),max_patches=4,random_state=0).fit(S).transform(S)); put('pe2',lambda:im.PatchExtractor(patch_size=(2,2)).fit_transform(np.stack([C,C+1])))
    M=I>.3; put('g1',lambda:im.grid_to_graph(3,4)); put('g2',lambda:im.grid_to_graph(2,3,2)); put('g3',lambda:im.grid_to_graph(9,11,mask=M)); put('g4',lambda:im.img_to_graph(I)); put('g5',lambda:im.img_to_graph(I,mask=M)); put('g6',lambda:im.img_to_graph(C,return_as=np.ndarray))
    D=[{'a':1,'b':2.5,'c':'x'},{'a':-3,'zz':0,'long name':4},{}]
    put('fh',lambda:tx.FeatureHasher(16).transform(D)); put('fh2',lambda:tx.FeatureHasher(8,input_type='string',alternate_sign=False).fit_transform([['a','b','a'],['c']])); put('fh3',lambda:tx.FeatureHasher(8,input_type='pair').transform([[('a',2),('b',-1)],[('a','q')]]))
    def dv(ix,s): v=tx.DictVectorizer(sparse=False).fit(D); v.restrict(s,indices=ix); return [v.transform(D),''.join(v.get_feature_names_out())]
    put('dv',lambda:dv(True,[0,2])); put('dv2',lambda:dv(False,[True,False,False,True,True]))
    X=np.round(r.rand(5,4)*(r.rand(5,4)>.4),3)
    def dump(**k): b=io.BytesIO(); ds.dump_svmlight_file(X,k.pop('y',[1,2,0,1,3]),b,**k); return b
    put('d1',lambda:dump().getvalue()); put('d2',lambda:dump(zero_based=False,query_id=[1,1,2,2,3]).getvalue()); put('d3',lambda:dump(y=[.5,1.25,-3.,1/3,1e-9]).getvalue()); put('d4',lambda:dump(y=np.array([[1,0,1],[0,0,0],[0,1,0],[1,1,1],[0,0,1]]),multilabel=True).getvalue())
    def back(load={},**k): b=dump(**k); b.seek(0); return ds.load_svmlight_file(b,**load)
    put('l1',lambda:back()); put('l2',lambda:back(zero_based=False,query_id=[1,1,2,2,3],load=dict(query_id=True))); put('l3',lambda:back(y=[.5,1.25,-3.,1/3,1e-9],load=dict(n_features=9,zero_based=True)))
    def multi(): b=io.BytesIO(b'1,2 1:3 # note\n\n3 2:1 4:.5\n'); return [list(v) if isinstance(v,list) else v for v in ds.load_svmlight_file(b,multilabel=True)]
    put('l4',multi)
    t=tempfile.mkdtemp()
    for d in 'ba':
        os.mkdir(f'{t}/{d}')
        for i in range(4): open(f'{t}/{d}/{i}.'+('txt' if i else 'md'),'w').write(f'{d}{i}')
    def lf(**k): q=ds.load_files(t,encoding='utf-8',**k); return [''.join(q.data),q.target,''.join(q.target_names)]
    put('f1',lambda:lf()); put('f2',lambda:lf(shuffle=False,allowed_extensions=['.txt'])); put('f3',lambda:lf(categories=['a'],random_state=3))
    shutil.rmtree(t)
    return out


def outliers(lib, np):
    out = Out(); put = out.put; cv = lib.covariance; EE, LOF = lib.EllipticEnvelope, lib.LocalOutlierFactor
    r=np.random.RandomState(2); X=r.randn(120,3)@np.array([[2,.5,0],[0,1,.3],[0,0,.5]]); X[:12]=X[:12]+8; T=r.randn(30,3)*2; B=r.randn(700,2); B[:60]=B[:60]*.2+6
    for k,a,D in (('m',{},X),('mf',dict(support_fraction=.8),X),('mc',dict(assume_centered=True),X),('m1',{},X[:,:1]),('m7',{},B)):
        q=cv.MinCovDet(random_state=0,**a); put(k,lambda:q.fit(D).covariance_); put(k+'l',lambda:q.location_); put(k+'s',lambda:q.support_); put(k+'r',lambda:q.raw_covariance_); put(k+'d',lambda:q.dist_)
        if k!='m1' and D.shape[1]==3: put(k+'p',lambda:[q.mahalanobis(T),q.get_precision(),[q.score(T)],[q.error_norm(np.eye(3))]])
    for k,a in (('e',{}),('e2',dict(contamination=.05,support_fraction=.7))):
        q=EE(random_state=0,**a); put(k,lambda:q.fit(X).predict(T)); put(k+'d',lambda:q.decision_function(T)); put(k+'s',lambda:q.score_samples(T)); put(k+'f',lambda:q.fit_predict(X)); put(k+'a',lambda:q.score(X,[-1]*12+[1]*108))
    for k,a in (('l',{}),('l2',dict(n_neighbors=5,contamination=.1,metric='manhattan')),('l3',dict(n_neighbors=7,p=3)),('l4',dict(n_neighbors=500,metric='cosine'))):
        put(k,lambda:LOF(**a).fit_predict(X)); put(k+'n',lambda:LOF(**a).fit(X).negative_outlier_factor_); q=LOF(novelty=True,**a); put(k+'p',lambda:q.fit(X).predict(T)); put(k+'d',lambda:q.decision_function(T)); put(k+'s',lambda:q.score_samples(T))
    put('has',lambda:[hasattr(LOF(),'predict'),hasattr(LOF(novelty=True),'predict'),hasattr(LOF(),'fit_predict'),hasattr(LOF(novelty=True),'fit_predict')])
    N=r.randn(90,4); N[:,1]+=N[:,0]*.8
    for k,a in (('g',{}),('given',dict(alphas=[.3,.1,.03,.01],cv=3))):
        q=cv.GraphicalLassoCV(tol=1e-9,enet_tol=1e-10,max_iter=2000,**a); put(k,lambda:q.fit(N).covariance_); put(k+'a',lambda:q.alpha_)
        for z in ('alphas','mean_test_score','std_test_score','split1_test_score'): put(k+z,lambda:q.cv_results_[z])
    return out


def halving_and_methods(lib, np):
    out = Out(); put = out.put
    Ridge, GaussianNB, KNeighborsClassifier, MinMaxScaler, MaxAbsScaler, CategoricalNB, FactorAnalysis, NearestCentroid, NearestNeighbors, RadiusNeighborsClassifier, VotingClassifier, VotingRegressor, StackingRegressor, LinearRegression, GridSearchCV, KernelDensity = (getattr(lib, k) for k in 'Ridge GaussianNB KNeighborsClassifier MinMaxScaler MaxAbsScaler CategoricalNB FactorAnalysis NearestCentroid NearestNeighbors RadiusNeighborsClassifier VotingClassifier VotingRegressor StackingRegressor LinearRegression GridSearchCV KernelDensity'.split())
    r=np.random.RandomState(4); n=180; X=r.randn(n,4); y=X[:,0]-X[:,1]*.5+r.randn(n)*.4; c=(X[:,0]+r.randn(n)*.8>0).astype(int)+(X[:,1]>1).astype(int); T=r.randn(25,4); A={'alpha':[.01,.1,1.,10.,30.,100.,300.,1000.,3000.]}
    for k,q,t in (('hg',lib.HalvingGridSearchCV(Ridge(),A,random_state=0),y),('hg2',lib.HalvingGridSearchCV(Ridge(),A,random_state=1,factor=2,min_resources=20,cv=3),y),('hg3',lib.HalvingGridSearchCV(Ridge(),A,random_state=1,min_resources='smallest',max_resources=60,aggressive_elimination=True,cv=3),y),('hc',lib.HalvingGridSearchCV(GaussianNB(),{'var_smoothing':[1e-9,.01,.1,.5,2.,9.]},random_state=2,scoring='neg_log_loss'),c),('hr',lib.HalvingRandomSearchCV(Ridge(),A,random_state=3,n_candidates=7),y),('hr2',lib.HalvingRandomSearchCV(KNeighborsClassifier(weights='distance'),{'p':[1,2,3]},random_state=3,resource='n_neighbors',max_resources=18,n_candidates=3,factor=2),c)):
        put(k,lambda:q.fit(X,t).cv_results_['mean_test_score']); put(k+'n',lambda:[q.n_resources_,q.n_candidates_,q.n_iterations_,q.n_required_iterations_,q.n_possible_iterations_,q.n_remaining_candidates_,q.min_resources_,q.max_resources_]); put(k+'b',lambda:[q.best_index_,q.best_score_]); put(k+'p',lambda:q.predict(T)); put(k+'v',lambda:[float(v) for p in q.cv_results_['params'] for v in p.values() if not isinstance(v,str)]); put(k+'t',lambda:q.cv_results_['mean_train_score']); put(k+'s',lambda:q.cv_results_['split1_test_score']); put(k+'bp',lambda:[v for v in q.best_params_.values() if not isinstance(v,str)])
        if k!='hr2' : put(k+'a',lambda:[q.all_cv_results_['mean_test_score'],q.all_cv_results_['iter'],q.all_cv_results_['n_resources']])
    for S in (MinMaxScaler,MaxAbsScaler):
        q=S()
        for a in (0,60,120): q.partial_fit(X[a:a+60])
        put(S.__name__,lambda:q.transform(T)); put(S.__name__+'n',lambda:q.n_samples_seen_)
    K=np.abs(np.round(X*2)).astype(int); q=CategoricalNB(min_categories=9); [q.partial_fit(K[a:a+60],c[a:a+60],classes=[0,1,2]) for a in (0,60,120)]; put('cat',lambda:q.predict_proba(K)); put('cat2',lambda:CategoricalNB(alpha=.5).fit(K,c).predict_log_proba(K))
    W=r.randn(n,2)@r.randn(2,5)+r.randn(n,5)*.3; q=FactorAnalysis(2,tol=1e-9,max_iter=5000,svd_method='lapack').fit(W); put('fa',lambda:q.get_precision()); put('fas',lambda:q.score_samples(W)); put('fam',lambda:q.score(W)); put('fac',lambda:q.get_covariance())
    for k,a in (('nc',{}),('nc2',dict(priors='empirical',shrink_threshold=.3)),('nc3',dict(priors=[.2,.5,.3]))):
        q=NearestCentroid(**a).fit(X,c); put(k,lambda:q.predict(T)); put(k+'d',lambda:q.decision_function(T)); put(k+'p',lambda:q.predict_proba(T)); put(k+'l',lambda:q.predict_log_proba(T)); put(k+'s',lambda:q.within_class_std_dev_)
    put('ncb',lambda:NearestCentroid().fit(X,c>0).decision_function(T)); put('nch',lambda:[hasattr(NearestCentroid('manhattan'),'predict_proba')])
    q=NearestNeighbors(radius=1.5).fit(X); put('rg',lambda:q.radius_neighbors_graph(T)); put('rg2',lambda:q.radius_neighbors_graph(T,radius=1.,mode='distance')); put('rg3',lambda:q.radius_neighbors_graph()); put('rg4',lambda:RadiusNeighborsClassifier(radius=2.).fit(X,c).radius_neighbors_graph(T))
    put('l1',lambda:[lib.l1_min_c(X,c),lib.l1_min_c(X,c>0,loss='log'),lib.l1_min_c(X,c,fit_intercept=False),lib.l1_min_c(X,c>0,intercept_scaling=3.)])
    put('vc',lambda:VotingClassifier([('a',GaussianNB()),('b',KNeighborsClassifier())],voting='soft',flatten_transform=True).fit_transform(X,c)); put('vr',lambda:VotingRegressor([('a',Ridge()),('b',LinearRegression())]).fit_transform(X,y)); put('sr',lambda:StackingRegressor([('a',Ridge()),('b',LinearRegression())]).fit_transform(X,y))
    put('gs',lambda:GridSearchCV(KernelDensity(),{'bandwidth':[.3,.6,1.]}).fit(X).score_samples(T))
    return out


PARTS = (pairwise_covariance_isotonic, meta, splits, linear_and_projections, neighbours_utils_and_forms, selection, trees, data_images_text, outliers, halving_and_methods)


def run(part, lib, np):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return part(lib, np)
