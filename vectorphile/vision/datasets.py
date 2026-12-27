"""Image datasets with torchvision.datasets' names, arguments, attributes and on-disk layout (a folder torchvision downloaded
into is read as it is, and the other way round), loaded into vectorphile arrays:

    from vectorphile.vision import datasets
    tr = datasets.MNIST(root, train=True, download=True)
    tr.data        # NDArray uint8 (60000, 28, 28)
    tr.targets     # NDArray int64 (60000,)
    tr.classes     # ['0 - zero', ...]
    img, label = tr[0]

MNIST, FashionMNIST, KMNIST, CIFAR10, CIFAR100 and SVHN. CIFAR's python pickles hold NumPy arrays; they are read without
NumPy. SVHN's .mat files are read with vectorphile.io.loadmat."""
import array as _array
import gzip
import os
import pickle
import tarfile
import urllib.request

from vectorphile._core.ndarray import NDArray, _c_strides

__all__ = ['MNIST', 'FashionMNIST', 'KMNIST', 'CIFAR10', 'CIFAR100', 'SVHN', 'VisionDataset', 'download_url']


def _nd(buf, shape, dtype='uint8'):
    return NDArray(buf, tuple(shape), _c_strides(tuple(shape)), dtype)


def download_url(url, root, filename=None):
    """Downloads url into root/filename unless the file is there; returns its path."""
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, filename or os.path.basename(url))
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    tmp = path + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'vectorphile'})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    return path


class VisionDataset:
    def __init__(self, root, transform=None, target_transform=None):
        self.root = os.path.expanduser(str(root))
        self.transform, self.target_transform = transform, target_transform

    def __len__(self):
        return self.data.shape[0]

    def _item(self, img, target):
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def __getitem__(self, i):
        img = self.data[i]
        from vectorphile.PIL import Image
        return self._item(Image.fromarray(img), int(self.targets[i]))


# ---------------------------------------------------------------- MNIST family (IDX files)

def _read_idx(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rb') as f:
        raw = f.read()
    magic = int.from_bytes(raw[:4], 'big')
    if magic >> 8 != 8:   # 0x08: unsigned bytes
        raise ValueError(f'{path}: not an unsigned-byte IDX file')
    nd = magic & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], 'big') for i in range(nd)]
    buf = _array.array('B')
    buf.frombytes(raw[4 + 4 * nd:])
    n = 1
    for d in dims:
        n *= d
    if len(buf) != n:
        raise ValueError(f'{path}: {len(buf)} values for shape {dims}')
    return _nd(buf, dims)


class MNIST(VisionDataset):
    mirrors = ['https://ossci-datasets.s3.amazonaws.com/mnist/', 'http://yann.lecun.com/exdb/mnist/']
    resources = ['train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz', 't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz']
    classes = ['0 - zero', '1 - one', '2 - two', '3 - three', '4 - four', '5 - five', '6 - six', '7 - seven', '8 - eight', '9 - nine']

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super().__init__(root, transform, target_transform)
        self.train = train
        if download:
            self.download()
        stem = 'train' if train else 't10k'
        self.data = _read_idx(self._find(f'{stem}-images-idx3-ubyte'))
        self.targets = _read_idx(self._find(f'{stem}-labels-idx1-ubyte')).astype('int64')

    @property
    def raw_folder(self):
        return os.path.join(self.root, type(self).__name__, 'raw')

    @property
    def class_to_idx(self):
        return {c: i for i, c in enumerate(self.classes)}

    def _find(self, stem):
        for name in (stem, stem + '.gz'):
            p = os.path.join(self.raw_folder, name)
            if os.path.exists(p):
                return p
        raise RuntimeError(f'{type(self).__name__} not found in {self.raw_folder}. Use download=True.')

    def download(self):
        for name in self.resources:
            stem = name[:-3]
            if any(os.path.exists(os.path.join(self.raw_folder, n)) for n in (stem, name)):
                continue
            err = None
            for m in self.mirrors:
                try:
                    download_url(m + name, self.raw_folder, name)
                    err = None
                    break
                except Exception as e:   # next mirror
                    err = e
            if err is not None:
                raise RuntimeError(f'Could not download {name}: {err}')
            raw = os.path.join(self.raw_folder, stem)   # torchvision keeps the files extracted as well; so does this
            with gzip.open(os.path.join(self.raw_folder, name), 'rb') as f, open(raw + '.part', 'wb') as g:
                g.write(f.read())
            os.replace(raw + '.part', raw)


class FashionMNIST(MNIST):
    mirrors = ['http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/']
    classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


class KMNIST(MNIST):
    mirrors = ['http://codh.rois.ac.jp/kmnist/dataset/kmnist/']
    classes = ['o', 'ki', 'su', 'tsu', 'na', 'ha', 'ma', 'ya', 're', 'wo']


# ---------------------------------------------------------------- CIFAR (python pickles of NumPy arrays)

class _NpArray:
    """Stands in for numpy.ndarray while unpickling; holds what its __setstate__ receives."""
    def __init__(self, *a):
        self.state = None

    def __setstate__(self, state):
        self.state = state


class _NpDtype:
    def __init__(self, spec='f8', *a):
        self.spec = spec.decode() if isinstance(spec, bytes) else str(spec)

    def __setstate__(self, state):
        self.order = state[1] if len(state) > 1 else '|'


_DT = {'u1': ('uint8', 'B'), 'i1': ('int8', 'b'), 'i2': ('int16', 'h'), 'u2': ('uint16', 'H'), 'i4': ('int32', 'i'), 'u4': ('uint32', 'I'),
       'i8': ('int64', 'q'), 'u8': ('uint64', 'Q'), 'f4': ('float32', 'f'), 'f8': ('float64', 'd'), 'b1': ('bool', 'B')}


class _NumpyFreeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith('numpy'):
            if name == '_reconstruct':
                return lambda cls, shape, dtype: _NpArray()
            if name == 'ndarray':
                return _NpArray
            if name == 'dtype':
                return _NpDtype
            if name == 'scalar':
                return lambda dt, raw: _scalar(dt, raw)
        return super().find_class(module, name)


def _scalar(dt, raw):
    code = _DT[dt.spec.lstrip('<>|=')][1]
    a = _array.array(code)
    a.frombytes(raw if isinstance(raw, bytes) else raw.encode('latin-1'))
    return a[0]


def _convert(obj):
    """Replaces the stand-ins in an unpickled structure by NDArrays."""
    if isinstance(obj, _NpArray):
        _, shape, dt, fortran, raw = obj.state
        dtype, code = _DT[dt.spec.lstrip('<>|=')]
        buf = _array.array(code)
        if isinstance(raw, list):   # object arrays and the like are pickled as lists
            return raw
        buf.frombytes(raw if isinstance(raw, bytes) else raw.encode('latin-1'))
        if getattr(dt, 'order', '|') == '>':
            buf.byteswap()
        if fortran and len(shape) > 1:
            return _nd(buf, tuple(reversed(shape)), dtype).transpose(tuple(range(len(shape) - 1, -1, -1))).copy()
        return _nd(buf, shape, dtype)
    if isinstance(obj, dict):
        return {(k.decode('latin-1') if isinstance(k, bytes) else k): _convert(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert(v) for v in obj]
    return obj


def _load_pickle(path):
    with open(path, 'rb') as f:
        return _convert(_NumpyFreeUnpickler(f, encoding='latin1').load())


class CIFAR10(VisionDataset):
    base_folder = 'cifar-10-batches-py'
    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    filename = 'cifar-10-python.tar.gz'
    train_list = [f'data_batch_{i}' for i in range(1, 6)]
    test_list = ['test_batch']
    meta = {'filename': 'batches.meta', 'key': 'label_names'}
    label_key = 'labels'

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super().__init__(root, transform, target_transform)
        self.train = train
        if download:
            self.download()
        base = os.path.join(self.root, self.base_folder)
        if not os.path.isdir(base):
            raise RuntimeError(f'{type(self).__name__} not found in {self.root}. Use download=True.')
        parts, self.targets = [], []
        for name in (self.train_list if train else self.test_list):
            d = _load_pickle(os.path.join(base, name))
            parts.append(d['data'])
            self.targets.extend(int(v) for v in (d.get(self.label_key) or d.get('fine_labels')))
        from vectorphile._core.ops import concatenate
        flat = concatenate(parts, 0) if len(parts) > 1 else parts[0]
        self.data = flat.reshape((flat.shape[0], 3, 32, 32)).transpose((0, 2, 3, 1)).copy()   # HWC, as torchvision keeps it
        self.classes = [str(c) for c in _load_pickle(os.path.join(base, self.meta['filename']))[self.meta['key']]]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __getitem__(self, i):
        img = self.data[i]
        return self._item(img, self.targets[i])

    def download(self):
        if os.path.isdir(os.path.join(self.root, self.base_folder)):
            return
        path = download_url(self.url, self.root, self.filename)
        with tarfile.open(path, 'r:gz') as tar:
            tar.extractall(self.root, filter='data')


class CIFAR100(CIFAR10):
    base_folder = 'cifar-100-python'
    url = 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'
    filename = 'cifar-100-python.tar.gz'
    train_list = ['train']
    test_list = ['test']
    meta = {'filename': 'meta', 'key': 'fine_label_names'}
    label_key = 'fine_labels'


# ---------------------------------------------------------------- SVHN (.mat files)

class SVHN(VisionDataset):
    split_list = {'train': 'http://ufldl.stanford.edu/housenumbers/train_32x32.mat',
                  'test': 'http://ufldl.stanford.edu/housenumbers/test_32x32.mat',
                  'extra': 'http://ufldl.stanford.edu/housenumbers/extra_32x32.mat'}
    classes = [str(i) for i in range(10)]

    def __init__(self, root, split='train', transform=None, target_transform=None, download=False):
        super().__init__(root, transform, target_transform)
        if split not in self.split_list:
            raise ValueError(f'split is one of {list(self.split_list)}')
        self.split = split
        url = self.split_list[split]
        path = os.path.join(self.root, os.path.basename(url))
        if download:
            download_url(url, self.root)
        if not os.path.exists(path):
            raise RuntimeError(f'SVHN {split} not found in {self.root}. Use download=True.')
        from vectorphile.io.matlab import loadmat
        m = loadmat(path, variable_names=('X', 'y'))
        self.data = m['X'].transpose((3, 2, 0, 1)).copy()            # (N, 3, 32, 32), as torchvision
        y = m['y'].reshape((-1,)).astype('int64')
        self.labels = (y % 10).astype('int64')                       # the digit 0 is stored as 10
        self.targets = self.labels

    def __getitem__(self, i):
        return self._item(self.data[i], int(self.labels[i]))
