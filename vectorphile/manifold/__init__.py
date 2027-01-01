"""Maps of high-dimensional data; the one implementation lives in vectorphile.ml.manifold."""
from vectorphile.ml.manifold import MDS, TSNE, UMAP, Isomap, LocallyLinearEmbedding, SpectralEmbedding

__all__ = ['TSNE', 'MDS', 'Isomap', 'LocallyLinearEmbedding', 'SpectralEmbedding', 'UMAP']
