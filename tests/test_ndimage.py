"""vectorphile.ndimage against SciPy"""
import warnings

import numpy as N
import pytest

S = pytest.importorskip('scipy.ndimage')
import vectorphile.numpy as np
import vectorphile.ndimage as V

R = N.random.default_rng(0)
A = R.normal(size=(17, 23)); B = R.integers(0, 200, (17, 23)); C = R.normal(size=(5, 6, 7)); D = R.random((17, 23)) > .45; U = B.astype('uint8'); L = R.integers(0, 5, (17, 23))
CASES = []


def v(a): return np.asarray(a.tolist(), dtype=str(a.dtype)) if isinstance(a, N.ndarray) else a


def flat(r):
    if r is None: return []
    if isinstance(r, (list, tuple)): return [y for x in r for y in flat(x)]
    if isinstance(r, slice): return [N.asarray([r.start, r.stop])]
    if isinstance(r, dict): return [y for k in sorted(r) for y in flat(r[k])]
    return [N.asarray(r.tolist() if hasattr(r, 'tolist') else r)]


def T(name, *a, tol=1e-9, **k): CASES.append((name, a, k, tol))


W=R.normal(size=(4,3));F=N.array([[0,1,1],[1,1,0]],bool);M='reflect mirror nearest wrap constant'.split()
for m in M:
    T('correlate1d',A,[1,2.,-1,.5],axis=0,mode=m,cval=2.);T('convolve1d',A,[1,2.,-1,.5],mode=m,origin=-1);T('correlate',A,W,mode=m,cval=1.);T('convolve',A,W,mode=m,origin=(1,0));T('convolve',B,N.ones((3,3),int),mode=m)
    T('gaussian_filter',A,1.3,mode=m);T('gaussian_filter',A,(2,1),order=(1,2),mode=m);T('gaussian_filter',B,1.5,mode=m);T('uniform_filter',A,4,mode=m);T('uniform_filter',B,3,mode=m);T('median_filter',A,(3,4),mode=m);T('maximum_filter',A,footprint=F,mode=m);T('minimum_filter',B,5,mode=m,origin=1);T('sobel',A,0,mode=m);T('laplace',A,mode=m)
    for o in range(6):T('shift',A,(1.3,-2.6),order=o,mode=m,cval=.5);T('rotate',A,30,order=o,mode=m)
    T('map_coordinates',A,R.uniform(-30,50,(2,40)),mode=m,tol=2e-7);T('zoom',A,(1.7,.6),mode=m);T('zoom',A,2,mode=m,order=1,grid_mode=True)
for m in('grid-wrap','grid-constant','grid-mirror'):T('map_coordinates',A,R.uniform(-15,30,(2,40)),mode=m,tol=2e-7);T('zoom',A,1.5,mode=m,grid_mode=True)
T('gaussian_filter1d',A,1.,order=3);T('gaussian_filter',C,1.,axes=(0,2));T('gaussian_filter',A,1.,radius=2);T('prewitt',C);T('gaussian_laplace',A,1.2);T('gaussian_gradient_magnitude',A,1.2)
T('rank_filter',A,-2,size=3);T('percentile_filter',A,20,size=(2,5));T('percentile_filter',B,80,footprint=F);T('maximum_filter1d',A,4,axis=0);T('minimum_filter',C,2,axes=(1,));T('uniform_filter1d',A,6)
for f in('grey_erosion','grey_dilation','grey_opening','grey_closing','white_tophat','black_tophat','morphological_gradient','morphological_laplace'):T(f,A,size=(3,4));T(f,A,footprint=F);T(f,A,structure=W);T(f,B,size=3)
T('white_tophat',D,size=3)
s2=N.ones((3,3),bool)
for f in('binary_erosion','binary_dilation','binary_opening','binary_closing','binary_fill_holes','binary_propagation','binary_hit_or_miss'):
    T(f,D);T(f,D,F) if f!='binary_fill_holes' else 0
T('binary_erosion',D,s2,2,border_value=1);T('binary_dilation',D,None,-1,mask=A>-.8);T('binary_dilation',D,F,2,origin=(0,1));T('binary_propagation',A>1.5,mask=A>-.3);T('binary_erosion',C>-1,iterations=2);T('binary_hit_or_miss',D,F[:,:2],~F[:,:2])
T('generate_binary_structure',3,2);T('iterate_structure',S.generate_binary_structure(2,1),3);T('iterate_structure',F,2,0)
T('label',D);T('label',D,s2);T('label',C>0);T('find_objects',L);T('value_indices',L,ignore_value=0);I=[1,3,9]
for f in('sum','sum_labels','mean','variance','standard_deviation','median','minimum','maximum','minimum_position','maximum_position','extrema','center_of_mass'):T(f,A);T(f,A,L);T(f,A,L,2);T(f,A,L,[1,3,4]);T(f,B,L,N.array([1,2]))
T('mean',A,L,I);T('histogram',A,-1,1,5);T('labeled_comprehension',A,L,[1,2,9],len,int,-1)
T('distance_transform_edt',D);T('distance_transform_edt',D,(2,.5));T('distance_transform_edt',C>-.8);T('distance_transform_cdt',D);T('distance_transform_cdt',D,'taxicab');T('distance_transform_bf',D,'taxicab');T('distance_transform_bf',D)
T('affine_transform',A,N.array([[.9,.21],[-.1,1.13]]),(1,2));T('affine_transform',A,[.5,2.],output_shape=(10,9));T('affine_transform',A,N.array([[.9,.21,3],[-.1,1.13,1],[0,0,1]]),order=1)
T('rotate',C,45,axes=(0,2),reshape=False);T('rotate',B,90);T('rotate',U,33);T('zoom',B,1.6);T('shift',U,.4);T('spline_filter',A,4);T('spline_filter1d',A,5,0);T('spline_filter1d',A,3,mode='grid-wrap');T('zoom',C,(1,2,.5))
Fz=N.fft.fft2(A);Fr=N.fft.rfft2(A)
for f in('fourier_gaussian','fourier_uniform','fourier_ellipsoid','fourier_shift'):T(f,Fz,2.5);T(f,Fr,(1.5,3.),n=23);T(f,C,1.4)
T('watershed_ift',N.array([[1,1,9,2,2],[1,1,9,2,2],[1,1,9,2,2]],'uint8'),N.array([[1,0,0,0,0],[0]*5,[0,0,0,0,2]]))
f=lambda x:float(x.sum()*2);T('generic_filter',A,f,size=3);T('generic_filter',A,f,footprint=F,mode='wrap')
def g1(i,o): o[:]=i[:-2]+2*i[1:-1]+i[2:]
T('generic_filter1d',A,g1,3);T('gaussian_filter',Fz,1.);T('zoom',Fz,1.3)
T('vectorized_filter',A,lambda x,axis:x.max(axis=axis),size=(3,4))


@pytest.mark.parametrize('name', sorted({c[0] for c in CASES}))
@pytest.mark.filterwarnings('ignore')
def test_as_scipy(name):
    for f, a, k, tol in CASES:
        if f != name: continue
        r = getattr(S, name)(*a, **k); g = getattr(V, name)(*map(v, a), **{q: v(w) for q, w in k.items()}); p, q = flat(g), flat(r)
        assert len(p) == len(q) and all(x.shape == y.shape and N.allclose(x, y, atol=tol, rtol=tol, equal_nan=True) for x, y in zip(p, q)), (a[1:], k)
        if hasattr(r, 'dtype') and hasattr(g, 'dtype'): assert str(g.dtype) == str(r.dtype), (a[1:], k)


def test_everything_is_there(): assert [n for n in S.__all__ if not hasattr(V, n)] == []


def test_nearest_feature():
    d, i = V.distance_transform_edt(v(D), return_indices=True); i = N.array(i.tolist()); g = N.indices(D.shape)
    assert N.allclose(N.sqrt(((i - g) ** 2).sum(0)), N.array(d.tolist())) and not D[i[0], i[1]].any()


def test_tensors_and_output():
    from vectorphile.core.tensor import Tensor
    assert isinstance(V.gaussian_filter(Tensor(A.tolist()), 1.0), Tensor)
    o = np.zeros(A.shape); r = V.uniform_filter(v(A), 3, output=o); assert r is o and N.allclose(o.tolist(), S.uniform_filter(A, 3))
