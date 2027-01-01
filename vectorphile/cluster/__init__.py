"""vectorphile.cluster: clustering on vectorphile's native kernels (scikit-learn compatible API).

The implementations live in vectorphile.ml.cluster; GaussianMixture is re-exported from vectorphile.ml.mixture.
"""
from vectorphile.ml.cluster import (
    KMeans, MiniBatchKMeans, BisectingKMeans, DBSCAN, HDBSCAN, OPTICS, AgglomerativeClustering, Birch,
    AffinityPropagation, MeanShift, SpectralClustering, estimate_bandwidth, get_bin_seeds, cluster_optics_dbscan,
)
from vectorphile.ml.mixture import GaussianMixture

AgglomerativeCluster = AgglomerativeClustering          # the old name

__all__ = [
    'KMeans', 'MiniBatchKMeans', 'BisectingKMeans', 'DBSCAN', 'HDBSCAN', 'OPTICS', 'AgglomerativeClustering',
    'AgglomerativeCluster', 'Birch', 'AffinityPropagation', 'MeanShift', 'SpectralClustering', 'estimate_bandwidth',
    'get_bin_seeds', 'cluster_optics_dbscan', 'GaussianMixture',
]


def __getattr__(name):              # the two modules of scipy.cluster
    if name in ('hierarchy', 'vq'):
        import importlib
        return importlib.import_module(f'{__name__}.{name}')
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
