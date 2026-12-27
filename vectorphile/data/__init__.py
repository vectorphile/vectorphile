from vectorphile.data.series import Series
from vectorphile.data.frame import DataFrame, read_csv, read_json
from vectorphile.data.index import Index, RangeIndex
from vectorphile.data.groupby import GroupBy


def read_parquet(path) -> DataFrame:
    from vectorphile.io import read_parquet as read
    return DataFrame(read(path))


def concat(dfs, axis=0, ignore_index=False) -> DataFrame:
    return DataFrame.concat(dfs, axis=axis, ignore_index=ignore_index)


from vectorphile.data import sql
from vectorphile.data.sql import query as sql_query, register as sql_register

from vectorphile.data import datasets
from vectorphile.data.datasets import (
    Dataset, TensorDataset, IterableDataset, ChainIterableDataset, Subset, ConcatDataset,
    Sampler, SequentialSampler, RandomSampler,
    WeightedRandomSampler, DistributedSampler,
    DataLoader,
    MNIST, CIFAR10, TinyShakespeare, IMDb,
    RandomClassificationDataset, RandomImageDataset,
    random_split,
)

__all__ = [
    'Series', 'DataFrame', 'Index', 'RangeIndex', 'GroupBy',
    'read_csv', 'read_json', 'read_parquet', 'concat',
    'datasets',
    'Dataset', 'TensorDataset', 'IterableDataset', 'ChainIterableDataset', 'Subset', 'ConcatDataset',
    'Sampler', 'SequentialSampler', 'RandomSampler',
    'WeightedRandomSampler', 'DistributedSampler',
    'DataLoader',
    'MNIST', 'CIFAR10', 'TinyShakespeare', 'IMDb',
    'RandomClassificationDataset', 'RandomImageDataset',
    'random_split',
]
