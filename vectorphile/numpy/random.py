"""np.random with NumPy's own streams: the same seed gives the same numbers as NumPy.

SeedSequence, the bit generators (MT19937, PCG64, PCG64DXSM, SFC64, Philox), Generator and the legacy
RandomState with the module-level functions (seed, rand, randn, randint, ...). The bits and the distributions
are drawn by the native _vp_rng module. Two methods depend on a matrix factorisation and so agree with NumPy
in distribution, not draw for draw: multivariate_normal and (for the same reason) nothing else.
"""
import sys as _sys
import math as _math
import ctypes as _ctypes
import threading as _threading

from vectorphile._core import _vp_rng as _C

_np = _sys.modules[__package__]
_M32, _M64, _M128 = 0xFFFFFFFF, (1 << 64) - 1, (1 << 128) - 1
_LONG_BITS = 8 * _ctypes.sizeof(_ctypes.c_long)
_WIDTH = {'int64': 64, 'uint64': 64, 'int32': 32, 'uint32': 32, 'int16': 16, 'uint16': 16, 'int8': 8, 'uint8': 8, 'bool': 1}
_BOUNDS = {'int64': (-2 ** 63, 2 ** 63 - 1), 'uint64': (0, 2 ** 64 - 1), 'int32': (-2 ** 31, 2 ** 31 - 1), 'uint32': (0, 2 ** 32 - 1),
           'int16': (-2 ** 15, 2 ** 15 - 1), 'uint16': (0, 2 ** 16 - 1), 'int8': (-128, 127), 'uint8': (0, 255), 'bool': (0, 1)}


def _is_num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) or isinstance(v, bool)


def _shape(size):
    if size is None:
        return ()
    if isinstance(size, (int,)):
        return (int(size),)
    if hasattr(size, 'tolist') and not isinstance(size, (list, tuple)):
        size = size.tolist()
        return (int(size),) if isinstance(size, int) else tuple(int(v) for v in size)
    return tuple(int(v) for v in size)


def _dt(dtype, default='float64'):
    if dtype is None:
        return default
    if dtype is float:
        return 'float64'
    if dtype is int:
        return 'int64'
    if dtype is bool:
        return 'bool'
    return _np.dtype(dtype).name if not isinstance(dtype, str) or dtype not in _WIDTH else dtype


def _ints(x):
    """A flat list of Python ints from an int, a sequence or an array."""
    if isinstance(x, int):
        return [x]
    if hasattr(x, 'tolist'):
        x = x.tolist()
        return [x] if isinstance(x, int) else _ints(x)
    out = []
    for v in x:
        out.extend(_ints(v))
    return out


# ----------------------------------------------------------------------------- seeding

def _int_words(n):
    n = int(n)
    if n < 0:
        raise ValueError('expected non-negative integer')
    if n == 0:
        return [0]
    out = []
    while n > 0:
        out.append(n & _M32)
        n >>= 32
    return out


def _coerce_words(x):
    if isinstance(x, str):
        x = int(x, 16) if x.startswith('0x') else int(x)
    if isinstance(x, bool):
        x = int(x)
    if isinstance(x, int):
        return _int_words(x)
    if isinstance(x, float):
        raise TypeError('seed must be integer')
    if hasattr(x, 'tolist') and not isinstance(x, (list, tuple)):
        x = x.tolist()
        if not isinstance(x, list):
            return _coerce_words(x)
    out = []
    for v in x:
        out.extend(_coerce_words(v))
    return out


class SeedSequence:
    """np.random.SeedSequence: mixes entropy into seeds for bit generators, with independent children through spawn()."""

    def __init__(self, entropy=None, *, spawn_key=(), pool_size=4, n_children_spawned=0):
        if pool_size < 4:
            raise ValueError('The size of the entropy pool should be at least 4')
        if entropy is None:
            import secrets
            entropy = secrets.randbits(pool_size * 32)
        elif not isinstance(entropy, (int, list, tuple, str)) and not hasattr(entropy, 'tolist'):
            raise TypeError('SeedSequence expects int or sequence of ints for entropy not {}'.format(entropy))
        self.entropy = entropy.tolist() if hasattr(entropy, 'tolist') else entropy
        self.spawn_key = tuple(spawn_key)
        self.pool_size = int(pool_size)
        self.n_children_spawned = int(n_children_spawned)
        self.pool = self._mix()

    def __repr__(self):
        parts = [f'    entropy={self.entropy!r},']
        if self.spawn_key:
            parts.append(f'    spawn_key={self.spawn_key!r},')
        if self.pool_size != 4:
            parts.append(f'    pool_size={self.pool_size!r},')
        if self.n_children_spawned:
            parts.append(f'    n_children_spawned={self.n_children_spawned!r},')
        return 'SeedSequence(\n' + '\n'.join(parts) + '\n)'

    @property
    def state(self):
        return {k: getattr(self, k) for k in ('entropy', 'spawn_key', 'pool_size', 'n_children_spawned')}

    def _mix(self):
        run, spawn = _coerce_words(self.entropy), _coerce_words(self.spawn_key)
        if spawn and len(run) < self.pool_size:
            run = run + [0] * (self.pool_size - len(run))
        ent = run + spawn
        n, hc = self.pool_size, [0x43b0d7e5]

        def hashmix(v):
            v ^= hc[0]
            hc[0] = (hc[0] * 0x931e8875) & _M32
            v = (v * hc[0]) & _M32
            return v ^ (v >> 16)

        def mix(x, y):
            r = (0xca01f9dd * x - 0x4973f715 * y) & _M32
            return r ^ (r >> 16)

        pool = [hashmix(ent[i] if i < len(ent) else 0) for i in range(n)]
        for i_src in range(n):
            for i_dst in range(n):
                if i_src != i_dst:
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]))
        for i_src in range(n, len(ent)):
            for i_dst in range(n):
                pool[i_dst] = mix(pool[i_dst], hashmix(ent[i_src]))
        return pool

    def _words(self, n_words):
        hc, out, n = 0x8b51f9dd, [], self.pool_size
        for i in range(n_words):
            v = self.pool[i % n] ^ hc
            hc = (hc * 0x58f38ded) & _M32
            v = (v * hc) & _M32
            out.append(v ^ (v >> 16))
        return out

    def _words64(self, n):
        w = self._words(2 * n)
        return [w[2 * i] | (w[2 * i + 1] << 32) for i in range(n)]

    def generate_state(self, n_words, dtype='uint32'):
        name = _dt(dtype, 'uint32')
        if name == 'uint32':
            return _np.array(self._words(int(n_words)), dtype='uint32')
        if name == 'uint64':
            return _np.array(self._words64(int(n_words)), dtype='uint64')
        raise ValueError('only support uint32 or uint64')

    def spawn(self, n_children):
        kids = [SeedSequence(self.entropy, spawn_key=self.spawn_key + (i,), pool_size=self.pool_size)
                for i in range(self.n_children_spawned, self.n_children_spawned + int(n_children))]
        self.n_children_spawned += int(n_children)
        return kids


class BitGenerator:
    """Base of the bit generators: holds the seed sequence and the native state."""
    _kind, _name = 1, 'BitGenerator'

    def __init__(self, seed=None):
        self.lock = _threading.Lock()
        self._g = _C.Gen(self._kind)
        self._seed_seq = seed if isinstance(seed, SeedSequence) else SeedSequence(seed)
        self._seed()

    @property
    def seed_seq(self): return self._seed_seq

    def _seed(self): raise NotImplementedError

    def random_raw(self, size=None, output=True):
        shp = _shape(size)
        out = _np.empty(shp if size is not None else (1,), 'int64')
        self._g.draw('raw', out)
        if not output:
            return None
        return (out[0] & _M64) if size is None else out.astype('uint64')

    def spawn(self, n_children):
        return [type(self)(seed=s) for s in self._seed_seq.spawn(n_children)]

    def _copy(self):
        new = type(self).__new__(type(self))
        new.lock, new._g, new._seed_seq = _threading.Lock(), _C.Gen(self._kind), self._seed_seq
        new._g.set_words(self._g.words())
        return new

    def __getstate__(self): return {'state': self.state, 'seed_seq': self._seed_seq.state}

    def __setstate__(self, d):
        self.lock, self._g = _threading.Lock(), _C.Gen(self._kind)
        self._seed_seq = SeedSequence(**d['seed_seq'])
        self.state = d['state']

    def _check(self, value):
        if not isinstance(value, dict):
            raise TypeError('state must be a dict')
        if value.get('bit_generator', '') != self._name:
            raise ValueError('state must be for a {} PRNG'.format(self._name))


class MT19937(BitGenerator):
    """The Mersenne Twister, as np.random.MT19937."""
    _kind, _name = 0, 'MT19937'

    def _seed(self):
        w = self._seed_seq._words(624)
        self._g.set_words([0x80000000] + w[1:] + [623, 0, 0])

    def _legacy_seeding(self, seed):
        if seed is None:
            self._seed_seq = SeedSequence()
            self._seed()
            self._g.set_gauss(0, 0.0)
            return
        if isinstance(seed, SeedSequence):
            self._seed_seq = seed
            self._seed()
            self._g.set_gauss(0, 0.0)
            return
        if hasattr(seed, 'tolist') and not isinstance(seed, (list, tuple)):
            seed = seed.tolist()
        if isinstance(seed, float):
            raise TypeError('Cannot cast scalar from float to int for a seed')
        if isinstance(seed, int):
            if seed > _M32 or seed < 0:
                raise ValueError('Seed must be between 0 and 2**32 - 1')
            self._g.mt_seed(seed)
        else:
            vals = _ints(seed)
            if not vals:
                raise ValueError('Seed must be non-empty')
            if any(v > _M32 or v < 0 for v in vals):
                raise ValueError('Seed must be between 0 and 2**32 - 1')
            self._g.mt_array(vals)
        self._seed_seq = None

    @property
    def state(self):
        w = self._g.words()
        return {'bit_generator': 'MT19937', 'state': {'key': _np.array(w[:624], dtype='uint32'), 'pos': w[624]}}

    @state.setter
    def state(self, value):
        if isinstance(value, tuple):
            if value[0] != 'MT19937' or len(value) not in (3, 5):
                raise ValueError('state is not a legacy MT19937 state')
            value = {'bit_generator': 'MT19937', 'state': {'key': value[1], 'pos': value[2]}}
        self._check(value)
        key = _ints(value['state']['key'])
        if len(key) != 624:
            raise ValueError('state must be 624 longs')
        self._g.set_words([k & _M32 for k in key] + [int(value['state']['pos']), 0, 0])


class _PCG(BitGenerator):
    _mult = 0x2360ED051FC65DA44385DF649FCCF645

    def _seed(self):
        # Both PCG64 and PCG64DXSM are seeded with PCG64's own multiplier, as in NumPy.
        v, mult = self._seed_seq._words64(4), 0x2360ED051FC65DA44385DF649FCCF645
        inc = ((((v[2] << 64) | v[3]) << 1) | 1) & _M128
        st = (inc + ((v[0] << 64) | v[1])) & _M128
        st = (st * mult + inc) & _M128
        self._put(st, inc, 0, 0)

    def _put(self, st, inc, has32, u32):
        self._g.set_words([st >> 64, st & _M64, inc >> 64, inc & _M64, has32, u32])

    @property
    def state(self):
        w = self._g.words()
        return {'bit_generator': self._name, 'state': {'state': (w[0] << 64) | w[1], 'inc': (w[2] << 64) | w[3]},
                'has_uint32': w[4], 'uinteger': w[5]}

    @state.setter
    def state(self, value):
        self._check(value)
        self._put(int(value['state']['state']) & _M128, int(value['state']['inc']) & _M128,
                  int(value.get('has_uint32', 0)), int(value.get('uinteger', 0)))

    def advance(self, delta):
        delta = int(delta) % (1 << 128)
        w = self._g.words()
        st, inc = (w[0] << 64) | w[1], (w[2] << 64) | w[3]
        acc_mult, acc_plus, cur_mult, cur_plus = 1, 0, self._mult, inc
        while delta > 0:
            if delta & 1:
                acc_mult = (acc_mult * cur_mult) & _M128
                acc_plus = (acc_plus * cur_mult + cur_plus) & _M128
            cur_plus = ((cur_mult + 1) * cur_plus) & _M128
            cur_mult = (cur_mult * cur_mult) & _M128
            delta >>= 1
        self._put((acc_mult * st + acc_plus) & _M128, inc, 0, 0)
        return self

    def jumped(self, jumps=1):
        new = self._copy()
        new.advance(int(jumps) * 0x9e3779b97f4a7c15f39cc0605cedc835)
        return new


class PCG64(_PCG):
    """PCG XSL-RR 128/64, NumPy's default bit generator."""
    _kind, _name = 1, 'PCG64'


class PCG64DXSM(_PCG):
    """PCG64 with the DXSM output function and the cheap multiplier."""
    _kind, _name, _mult = 2, 'PCG64DXSM', 0xda942042e4dd58b5


class SFC64(BitGenerator):
    """Chris Doty-Humphrey's Small Fast Chaotic generator."""
    _kind, _name = 3, 'SFC64'

    def _seed(self):
        self._g.set_words(self._seed_seq._words64(3) + [1, 0, 0])
        for _ in range(12):
            self._g.next64()

    @property
    def state(self):
        w = self._g.words()
        return {'bit_generator': 'SFC64', 'state': {'state': _np.array(w[:4], dtype='uint64')}, 'has_uint32': w[4], 'uinteger': w[5]}

    @state.setter
    def state(self, value):
        self._check(value)
        self._g.set_words([v & _M64 for v in _ints(value['state']['state'])] + [int(value.get('has_uint32', 0)), int(value.get('uinteger', 0))])


class Philox(BitGenerator):
    """Philox 4x64 with ten rounds, a counter-based generator."""
    _kind, _name = 4, 'Philox'

    def __init__(self, seed=None, counter=None, key=None):
        if seed is not None and key is not None:
            raise ValueError('seed and key cannot be both used')
        self._counter, self._key = counter, key
        BitGenerator.__init__(self, seed)

    def _seed(self):
        key = self._seed_seq._words64(2) if self._key is None else self._wide(self._key, 2)
        ctr = [0, 0, 0, 0] if self._counter is None else self._wide(self._counter, 4)
        self._g.set_words(ctr + key + [0, 0, 0, 0, 4, 0, 0])

    @staticmethod
    def _wide(v, n):
        if isinstance(v, int):
            return [(v >> (64 * i)) & _M64 for i in range(n)]
        vals = [x & _M64 for x in _ints(v)]
        return (vals + [0] * n)[:n]

    @property
    def state(self):
        w = self._g.words()
        return {'bit_generator': 'Philox', 'state': {'counter': _np.array(w[:4], dtype='uint64'), 'key': _np.array(w[4:6], dtype='uint64')},
                'buffer': _np.array(w[6:10], dtype='uint64'), 'buffer_pos': w[10], 'has_uint32': w[11], 'uinteger': w[12]}

    @state.setter
    def state(self, value):
        self._check(value)
        s = value['state']
        self._g.set_words([v & _M64 for v in _ints(s['counter'])] + [v & _M64 for v in _ints(s['key'])] + [v & _M64 for v in _ints(value['buffer'])]
                          + [int(value['buffer_pos']), int(value.get('has_uint32', 0)), int(value.get('uinteger', 0))])

    def jumped(self, jumps=1):
        new = self._copy()
        w = new._g.words()
        c = (sum(v << (64 * i) for i, v in enumerate(w[:4])) + (int(jumps) << 128)) % (1 << 256)
        new._g.set_words([(c >> (64 * i)) & _M64 for i in range(4)] + w[4:6] + [0, 0, 0, 0, 4, 0, 0])
        return new

    def advance(self, delta):
        w = self._g.words()
        c = (sum(v << (64 * i) for i, v in enumerate(w[:4])) + int(delta)) % (1 << 256)
        self._g.set_words([(c >> (64 * i)) & _M64 for i in range(4)] + w[4:6] + [0, 0, 0, 0, 4, 0, 0])
        return self


# ----------------------------------------------------------------------------- shared drawing code

_CHECKS = {  # name -> per-parameter rule: '>0', '>=0', '01' (0 <= p <= 1), '(01]', '>1', None
    'exponential': ('>=0',), 'normal': (None, '>=0'), 'standard_gamma': ('>=0',), 'gamma': ('>=0', '>=0'), 'beta': ('>0', '>0'),
    'chisquare': ('>0',), 'f': ('>0', '>0'), 'noncentral_chisquare': ('>0', '>=0'), 'noncentral_f': ('>0', '>0', '>=0'),
    'standard_t': ('>0',), 'vonmises': (None, '>=0'), 'pareto': ('>0',), 'weibull': ('>=0',), 'power': ('>0',),
    'laplace': (None, '>=0'), 'gumbel': (None, '>=0'), 'logistic': (None, '>=0'), 'lognormal': (None, '>=0'), 'rayleigh': ('>=0',),
    'wald': ('>0', '>0'), 'binomial': ('>=0', '01'), 'negative_binomial': ('>0', '(01]'), 'poisson': ('>=0',), 'zipf': ('>1',),
    'geometric': ('(01]',), 'logseries': ('(01)',), 'hypergeometric': ('>=0', '>=0', '>=0')}
_PNAMES = {'exponential': ('scale',), 'normal': ('loc', 'scale'), 'standard_gamma': ('shape',), 'gamma': ('shape', 'scale'), 'beta': ('a', 'b'),
           'chisquare': ('df',), 'f': ('dfnum', 'dfden'), 'noncentral_chisquare': ('df', 'nonc'), 'noncentral_f': ('dfnum', 'dfden', 'nonc'),
           'standard_t': ('df',), 'vonmises': ('mu', 'kappa'), 'pareto': ('a',), 'weibull': ('a',), 'power': ('a',), 'laplace': ('loc', 'scale'),
           'gumbel': ('loc', 'scale'), 'logistic': ('loc', 'scale'), 'lognormal': ('mean', 'sigma'), 'rayleigh': ('scale',), 'wald': ('mean', 'scale'),
           'binomial': ('n', 'p'), 'negative_binomial': ('n', 'p'), 'poisson': ('lam',), 'zipf': ('a',), 'geometric': ('p',), 'logseries': ('p',),
           'hypergeometric': ('ngood', 'nbad', 'nsample')}


def _bad(rule, v):
    if v != v:
        return rule in ('01', '(01]', '(01)')
    if rule == '>0': return not v > 0
    if rule == '>=0': return v < 0
    if rule == '>1': return not v > 1
    if rule == '01': return v < 0 or v > 1
    if rule == '(01]': return v <= 0 or v > 1
    if rule == '(01)': return v <= 0 or v >= 1
    return False


def _msg(rule, nm):
    return {'>0': f'{nm} <= 0', '>=0': f'{nm} < 0', '>1': f'{nm} must be > 1', '01': f'{nm} < 0, {nm} > 1 or {nm} is NaN',
            '(01]': f'{nm} <= 0, {nm} > 1 or {nm} contains NaNs', '(01)': f'{nm} <= 0, {nm} >= 1 or {nm} contains NaNs'}[rule]


class _Draws:
    """What Generator and RandomState share: turning a distribution name and parameters into an array."""
    _legacy = False

    def _one(self, name, size, params, kind='float64', base=None):
        g, key = self._g, base or name
        rules = _CHECKS.get(key)
        if all(_is_num(p) for p in params):
            if rules:
                for r, p, nm in zip(rules, params, _PNAMES[key]):
                    if r and _bad(r, p):
                        raise ValueError(_msg(r, nm))
            out = _np.empty(_shape(size) if size is not None else (1,), kind)
            g.draw(name, out, *[float(p) for p in params])
            return out[0] if size is None else out
        arrs = _np.broadcast_arrays(*[_np.asarray(p, dtype='float64') for p in params])
        shp = tuple(arrs[0].shape)
        if size is not None:
            shp = _shape(size)
            arrs = [_np.broadcast_to(a, shp) for a in arrs]
        arrs = [_np.ascontiguousarray(a).astype('float64') for a in arrs]
        if rules:
            for r, a, nm in zip(rules, arrs, _PNAMES[key]):
                if r and a.size and any(_bad(r, v) for v in (float(a.min()), float(a.max()))) or r and a.size and bool(_np.isnan(a).any()) and r in ('01', '(01]', '(01)'):
                    raise ValueError(_msg(r, nm))
        out = _np.empty(shp, kind)
        g.draw(name, out, *arrs)
        return out[()] if shp == () and hasattr(out, 'item') and False else (out.item() if shp == () else out)

    def _n(self, name): return ('l_' + name) if self._legacy else name

    # continuous
    def exponential(self, scale=1.0, size=None): return self._one(self._n('exponential'), size, (scale,), base='exponential')
    def beta(self, a, b, size=None): return self._one(self._n('beta'), size, (a, b), base='beta')
    def gamma(self, shape, scale=1.0, size=None): return self._one(self._n('gamma'), size, (shape, scale), base='gamma')
    def f(self, dfnum, dfden, size=None): return self._one(self._n('f'), size, (dfnum, dfden), base='f')
    def noncentral_f(self, dfnum, dfden, nonc, size=None): return self._one(self._n('noncentral_f'), size, (dfnum, dfden, nonc), base='noncentral_f')
    def chisquare(self, df, size=None): return self._one(self._n('chisquare'), size, (df,), base='chisquare')
    def noncentral_chisquare(self, df, nonc, size=None): return self._one(self._n('noncentral_chisquare'), size, (df, nonc), base='noncentral_chisquare')
    def standard_cauchy(self, size=None): return self._one(self._n('standard_cauchy'), size, ())
    def standard_t(self, df, size=None): return self._one(self._n('standard_t'), size, (df,), base='standard_t')
    def vonmises(self, mu, kappa, size=None): return self._one(self._n('vonmises'), size, (mu, kappa), base='vonmises')
    def pareto(self, a, size=None): return self._one(self._n('pareto'), size, (a,), base='pareto')
    def weibull(self, a, size=None): return self._one(self._n('weibull'), size, (a,), base='weibull')
    def power(self, a, size=None): return self._one(self._n('power'), size, (a,), base='power')
    def laplace(self, loc=0.0, scale=1.0, size=None): return self._one('laplace', size, (loc, scale))
    def gumbel(self, loc=0.0, scale=1.0, size=None): return self._one('gumbel', size, (loc, scale))
    def logistic(self, loc=0.0, scale=1.0, size=None): return self._one('logistic', size, (loc, scale))
    def lognormal(self, mean=0.0, sigma=1.0, size=None): return self._one(self._n('lognormal'), size, (mean, sigma), base='lognormal')
    def rayleigh(self, scale=1.0, size=None): return self._one(self._n('rayleigh'), size, (scale,), base='rayleigh')
    def wald(self, mean, scale, size=None): return self._one(self._n('wald'), size, (mean, scale), base='wald')

    def normal(self, loc=0.0, scale=1.0, size=None): return self._one(self._n('normal'), size, (loc, scale), base='normal')

    def uniform(self, low=0.0, high=1.0, size=None):
        if _is_num(low) and _is_num(high):
            rng = high - low
            if not _math.isfinite(rng):
                raise OverflowError('high - low range exceeds valid bounds')
            if not self._legacy and rng < 0:
                raise ValueError('low > high')
            return self._one('uniform', size, (low, rng))
        lo = _np.asarray(low, dtype='float64')
        return self._one('uniform', size, (lo, _np.asarray(high, dtype='float64') - lo))

    def triangular(self, left, mode, right, size=None):
        if _is_num(left) and _is_num(mode) and _is_num(right):
            if left > mode: raise ValueError('left > mode')
            if mode > right: raise ValueError('mode > right')
            if left == right: raise ValueError('left == right')
        return self._one('triangular', size, (left, mode, right))

    # discrete
    def binomial(self, n, p, size=None): return self._one(self._n('binomial'), size, (n, p), 'int64', 'binomial')
    def negative_binomial(self, n, p, size=None): return self._one(self._n('negative_binomial'), size, (n, p), 'int64', 'negative_binomial')
    def zipf(self, a, size=None): return self._one(self._n('zipf'), size, (a,), 'int64', 'zipf')
    def geometric(self, p, size=None): return self._one(self._n('geometric'), size, (p,), 'int64', 'geometric')
    def logseries(self, p, size=None): return self._one(self._n('logseries'), size, (p,), 'int64', 'logseries')

    def poisson(self, lam=1.0, size=None):
        if _is_num(lam) and lam > 9.223372006484771e+18:
            raise ValueError('lam value too large')
        return self._one(self._n('poisson'), size, (lam,), 'int64', 'poisson')

    def hypergeometric(self, ngood, nbad, nsample, size=None):
        if _is_num(ngood) and _is_num(nbad) and _is_num(nsample):
            if nsample < (1 if self._legacy else 0):
                raise ValueError('nsample < 1' if self._legacy else 'nsample < 0')
            if ngood + nbad < nsample:
                raise ValueError('ngood + nbad < nsample')
        return self._one(self._n('hypergeometric'), size, (ngood, nbad, nsample), 'int64', 'hypergeometric')

    def multinomial(self, n, pvals, size=None):
        p = _np.ascontiguousarray(_np.asarray(pvals, dtype='float64'))
        d = int(p.shape[-1]) if p.ndim else 0
        if d == 0:
            raise ValueError('pvals must have at least 1 dimension and the last dimension of pvals must be greater than 0.')
        flat = p.reshape(-1).tolist()
        if any(v < 0 or v > 1 or v != v for v in flat):
            raise ValueError('pvals < 0, pvals > 1 or pvals contains NaNs')
        if p.ndim == 1 and _math.fsum(flat[:-1]) > 1.0 + 1e-12:
            raise ValueError('sum(pvals[:-1]) > 1.0')
        if p.ndim > 1 or not isinstance(n, int):
            if self._legacy:
                raise ValueError('object too deep for desired array')
            na = _np.asarray(n, dtype='int64')
            lead = tuple(_np.broadcast_arrays(na, p[..., 0])[0].shape)
            shp = _shape(size) if size is not None else lead
            na = _np.ascontiguousarray(_np.broadcast_to(na, shp)).astype('int64')
            pb = _np.ascontiguousarray(_np.broadcast_to(p, shp + (d,))).astype('float64')
            out = _np.empty(shp + (d,), 'int64')
            self._g.multinomial(out, na, pb, d)
            return out
        if n < 0:
            raise ValueError('n < 0')
        shp = _shape(size)
        out = _np.empty(shp + (d,), 'int64')
        self._g.multinomial(out, int(n), p, d)
        return out

    def bytes(self, length): return self._g.bytes(int(length))

    def _bounded(self, low, high, size, dtype, endpoint, masked):
        name = _dt(dtype, 'int64')
        if name not in _WIDTH:
            raise TypeError('Unsupported dtype {!r} for {}'.format(dtype, 'randint' if self._legacy else 'integers'))
        lb, ub = _BOUNDS[name]
        if high is None:
            low, high = 0, low
        scalar = not hasattr(low, 'shape') and not hasattr(high, 'shape') and not isinstance(low, (list, tuple)) and not isinstance(high, (list, tuple))
        if scalar:
            lo, hi = int(low), int(high) - (0 if endpoint else 1)
            if lo < lb:
                raise ValueError('low is out of bounds for {}'.format(name))
            if hi > ub:
                raise ValueError('high is out of bounds for {}'.format(name))
            if lo > hi:
                raise ValueError('low > high' if endpoint else 'low >= high')
            out = _np.empty(_shape(size) if size is not None else (1,), 'int64')
            self._g.bounded(out, lo & _M64, hi - lo, 1 if masked else 0, _WIDTH[name])
            if size is None:
                v = out[0]
                return bool(v) if name == 'bool' else (v & _M64 if name == 'uint64' else v)
            return out if name == 'int64' else out.astype(name)
        la, ha = _np.broadcast_arrays(_np.asarray(low, dtype='int64'), _np.asarray(high, dtype='int64'))
        shp = tuple(la.shape) if size is None else _shape(size)
        la = _np.ascontiguousarray(_np.broadcast_to(la, shp)).astype('int64')
        ra = _np.ascontiguousarray(_np.broadcast_to(ha, shp)).astype('int64') - la - (0 if endpoint else 1)
        if la.size and (int(la.min()) < lb or int((la + ra).max()) > ub):
            raise ValueError('low or high is out of bounds for {}'.format(name))
        if ra.size and int(ra.min()) < 0:
            raise ValueError('low > high' if endpoint else 'low >= high')
        out = _np.empty(shp, 'int64')
        self._g.bounded_each(out, la, _np.ascontiguousarray(ra), 1 if masked else 0)
        return out if name == 'int64' else out.astype(name)

    def _perm_index(self, n, mode=0, first=1):
        idx = _np.arange(int(n), dtype='int64')
        self._g.shuffle(idx, first, mode)
        return idx

    def _shuffle0(self, x):
        """Shuffle along the first axis in place, with NumPy's sequence of swaps."""
        if isinstance(x, list):
            idx = self._perm_index(len(x)).tolist()
            x[:] = [x[i] for i in idx]
            return
        n = len(x)
        if n < 2:
            return
        idx = self._perm_index(n)
        if isinstance(x, _np.ObjectArray) and x.ndim == 1:
            vals = x.tolist()
            order = idx.tolist()
            for i, j in enumerate(order):
                x[i] = vals[j]
            return
        x[...] = x[idx]

    def _choice_p(self, p, pop_size):
        p = _np.asarray(p, dtype='float64')
        if p.ndim != 1:
            raise ValueError('p must be 1-dimensional')
        if p.size != pop_size:
            raise ValueError('a and p must have same size')
        vals = p.tolist()
        if any(v != v for v in vals):
            raise ValueError('Probabilities contain NaN')
        if any(v < 0 for v in vals):
            raise ValueError('Probabilities are not non-negative')
        if abs(_math.fsum(vals) - 1.0) > 1.4901161193847656e-08:
            raise ValueError('Probabilities do not sum to 1')
        return p

    def _choice_noreplace_p(self, p, size, shape, uniform):
        if int((p > 0).sum()) < size:
            raise ValueError('Fewer non-zero entries in p than size')
        n_uniq, p, found = 0, p.copy(), []
        while n_uniq < size:
            x = uniform(size - n_uniq)
            if n_uniq > 0:
                for i in found:
                    p[i] = 0.0
            cdf = _np.cumsum(p)
            cdf = cdf / cdf[-1]
            new = _np.searchsorted(cdf, x, side='right').tolist()
            seen, fresh = set(), []
            for v in new:
                if v not in seen:
                    seen.add(v)
                    fresh.append(v)
            found.extend(fresh)
            n_uniq += len(fresh)
        return _np.array(found, dtype='int64').reshape(shape)

    def _mvn(self, mean, cov, size, check_valid, tol, method, legacy):
        mean, cov = _np.asarray(mean, dtype='float64'), _np.asarray(cov, dtype='float64')
        if mean.ndim != 1:
            raise ValueError('mean must be 1 dimensional')
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError('cov must be 2 dimensional and square')
        if mean.shape[0] != cov.shape[0]:
            raise ValueError('mean and cov must have same length')
        d = int(mean.shape[0])
        shp = _shape(size)
        x = self.standard_normal(shp + (d,)).reshape(-1, d)
        if method == 'cholesky':
            factor = _np.linalg.cholesky(cov)
        elif method == 'eigh':
            s, u = _np.linalg.eigh(cov)
            if check_valid != 'ignore' and bool((s < -tol).any()):
                self._psd(check_valid)
            factor = u * _np.sqrt(_np.abs(s))
        else:
            u, s, vh = _np.linalg.svd(cov)
            if check_valid != 'ignore':
                if not bool(_np.allclose(_np.dot(vh.T * s, vh), cov, rtol=tol, atol=tol)):
                    self._psd(check_valid)
            factor = (_np.sqrt(s)[:, None] * vh).T if legacy else u * _np.sqrt(s)
        out = mean + x @ factor.T
        return out.reshape(shp + (d,))

    @staticmethod
    def _psd(check_valid):
        if check_valid == 'raise':
            raise ValueError('covariance is not symmetric positive-semidefinite.')
        import warnings
        warnings.warn('covariance is not symmetric positive-semidefinite.', RuntimeWarning, stacklevel=3)


# ----------------------------------------------------------------------------- Generator

class Generator(_Draws):
    """np.random.Generator: the modern interface, over any bit generator (PCG64 by default through default_rng)."""

    def __init__(self, bit_generator=None):
        if bit_generator is None:
            bit_generator = PCG64()
        if not isinstance(bit_generator, BitGenerator):
            if isinstance(bit_generator, (int, list, tuple, SeedSequence)):
                bit_generator = PCG64(bit_generator)
            else:
                raise ValueError('Invalid bit generator. The bit generator must be instantiated.')
        self._bit_generator = bit_generator
        self._g = bit_generator._g
        self.lock = bit_generator.lock

    def __repr__(self): return 'Generator({})'.format(self._bit_generator._name)
    def __getstate__(self): return {'bg': self._bit_generator}
    def __setstate__(self, d): self.__init__(d['bg'])

    @property
    def bit_generator(self): return self._bit_generator

    def spawn(self, n_children): return [type(self)(g) for g in self._bit_generator.spawn(n_children)]

    def _fill(self, name, size, dtype, out, params=()):
        kind = _dt(dtype)
        if kind not in ('float64', 'float32'):
            raise TypeError('Unsupported dtype {!r} for {}'.format(dtype, name))
        nm = name + ('_f' if kind == 'float32' else '')
        if out is not None:
            if size is not None and _shape(size) != tuple(out.shape):
                raise ValueError('size must match out.shape when used together')
            if out.dtype.name != kind:
                raise TypeError('Supplied output array has the wrong type. Expected {}, got {}'.format(kind, out.dtype.name))
            self._g.draw(nm, out, *params)
            return out
        res = _np.empty(_shape(size) if size is not None else (1,), kind)
        self._g.draw(nm, res, *params)
        return res[0] if size is None else res

    def random(self, size=None, dtype='float64', out=None): return self._fill('random', size, dtype, out)
    def standard_normal(self, size=None, dtype='float64', out=None): return self._fill('standard_normal', size, dtype, out)

    def standard_exponential(self, size=None, dtype='float64', method='zig', out=None):
        return self._fill('standard_exponential' if method == 'zig' else 'exponential_inv', size, dtype, out)

    def standard_gamma(self, shape, size=None, dtype='float64', out=None):
        if _dt(dtype) == 'float64' and out is None:
            return self._one('standard_gamma', size, (shape,))
        if not _is_num(shape):
            raise ValueError('an array of shapes is supported for float64 output without out only')
        if shape < 0:
            raise ValueError('shape < 0')
        return self._fill('standard_gamma', size, dtype, out, (float(shape),))

    def integers(self, low, high=None, size=None, dtype='int64', endpoint=False):
        return self._bounded(low, high, size, dtype, endpoint, False)

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        arr = None
        if isinstance(a, int) and not isinstance(a, bool):
            pop = a
            if pop <= 0 and (size is None or _math.prod(_shape(size)) != 0):
                raise ValueError('a must be a positive integer unless no samples are taken')
        else:
            arr = _np.asarray(a)
            if arr.ndim == 0:
                raise ValueError('a must be a sequence or an integer, not {}'.format(type(a)))
            pop = int(arr.shape[axis])
            if pop == 0 and (size is None or _math.prod(_shape(size)) != 0):
                raise ValueError('a cannot be empty unless no samples are taken')
        if p is not None:
            p = self._choice_p(p, pop)
        scalar = size is None
        shape = _shape(size)
        n = 1 if scalar else _math.prod(shape)
        if replace:
            if p is not None:
                cdf = _np.cumsum(p)
                cdf = cdf / cdf[-1]
                idx = _np.asarray(_np.searchsorted(cdf, self.random(shape if not scalar else None), side='right'), dtype='int64')
            else:
                idx = self.integers(0, pop, size=None if scalar else shape, dtype='int64')
        else:
            if n > pop:
                raise ValueError('Cannot take a larger sample than population when replace is False')
            if p is not None:
                idx = self._choice_noreplace_p(p, n, shape, lambda k: self.random((k,)))
            else:
                cutoff = 50 if shuffle else 20
                if pop > 10000 and n > pop // cutoff:
                    idx = _np.arange(pop, dtype='int64')
                    self._g.shuffle(idx, max(pop - n, 1), 1)
                    idx = idx[pop - n:].copy()
                else:
                    idx = _np.empty((n,), 'int64')
                    self._g.floyd(idx, pop, 1 if shuffle else 0)
                idx = idx.reshape(shape)
        if scalar and hasattr(idx, 'shape'):
            idx = int(idx.reshape(-1)[0])
        if arr is None:
            return idx
        if scalar:
            return arr[idx] if arr.ndim == 1 else _np.take(arr, idx, axis=axis)
        return _np.take(arr, _np.asarray(idx, dtype='int64'), axis=axis)

    def multivariate_normal(self, mean, cov, size=None, check_valid='warn', tol=1e-8, *, method='svd'):
        return self._mvn(mean, cov, size, check_valid, tol, method, False)

    def dirichlet(self, alpha, size=None):
        al = _np.asarray(alpha, dtype='float64').reshape(-1)
        k = int(al.shape[0])
        av = al.tolist()
        if any(v < 0 for v in av):
            raise ValueError('alpha < 0')
        shp = _shape(size)
        rows = _math.prod(shp) if shp else 1
        if k > 0 and max(av) < 0.1:
            csum, cs = 0.0, [0.0] * k
            for j in range(k - 1, -1, -1):
                csum += av[j]
                cs[j] = csum
            out = [[0.0] * k for _ in range(rows)]
            if csum > 0:
                one = _np.empty((1,), 'float64')
                for r in range(rows):
                    acc = 1.0
                    for j in range(k - 1):
                        self._g.draw('beta', one, av[j], cs[j + 1])
                        v = one[0]
                        out[r][j] = acc * v
                        acc *= (1.0 - v)
                        if cs[j + 1] == 0:
                            break
                    out[r][k - 1] = acc
            return _np.array(out, dtype='float64').reshape(shp + (k,))
        return self._dirichlet_gamma(al, k, shp, rows, 'standard_gamma')

    def _dirichlet_gamma(self, al, k, shp, rows, name):
        g = _np.empty((rows, k), 'float64')
        self._g.draw(name, g, _np.ascontiguousarray(_np.broadcast_to(al, (rows, k))).astype('float64'))
        acc = _np.zeros((rows,), 'float64')
        for j in range(k):
            acc = acc + g[:, j]
        return (g * (1.0 / acc)[:, None]).reshape(shp + (k,))

    def permuted(self, x, *, axis=None, out=None):
        a = _np.asarray(x)
        res = a.copy() if out is None else out
        if out is not None and out is not x:
            out[...] = a
        if axis is None:
            flat = res.reshape(-1).copy()
            self._shuffle0(flat)
            res[...] = flat.reshape(res.shape)
            return res
        moved = _np.moveaxis(res, axis, -1)
        rows = moved.reshape(-1, moved.shape[-1]).copy()
        for i in range(rows.shape[0]):
            r = rows[i].copy()
            self._shuffle0(r)
            rows[i] = r
        res[...] = _np.moveaxis(rows.reshape(moved.shape), -1, axis)
        return res

    def shuffle(self, x, axis=0):
        if isinstance(x, list) or axis == 0 or (hasattr(x, 'ndim') and axis == -x.ndim):
            self._shuffle0(x)
            return
        y = _np.moveaxis(x, axis, 0).copy()
        self._shuffle0(y)
        x[...] = _np.moveaxis(y, 0, axis)

    def permutation(self, x, axis=0):
        if isinstance(x, int) and not isinstance(x, bool):
            return self._perm_index(x)
        arr = _np.asarray(x)
        if arr.ndim == 0:
            raise ValueError('x must be an integer or at least 1-dimensional')
        return _np.take(arr, self._perm_index(arr.shape[axis]), axis=axis)


def default_rng(seed=None):
    """A Generator over PCG64 seeded by seed (an int, a sequence, a SeedSequence, a BitGenerator or a Generator)."""
    if isinstance(seed, BitGenerator):
        return Generator(seed)
    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, RandomState):
        return Generator(seed._bit_generator)
    return Generator(PCG64(seed))


# ----------------------------------------------------------------------------- RandomState

class RandomState(_Draws):
    """np.random.RandomState: the legacy interface over MT19937, with NumPy's frozen legacy streams."""
    _legacy = True

    def __init__(self, seed=None):
        if isinstance(seed, BitGenerator):
            bg = seed
        else:
            bg = MT19937.__new__(MT19937)
            bg.lock, bg._g, bg._seed_seq = _threading.Lock(), _C.Gen(0), None
            bg._legacy_seeding(seed)
        self._bit_generator, self._g, self.lock = bg, bg._g, bg.lock

    def __repr__(self): return 'RandomState({})'.format(self._bit_generator._name)
    def __getstate__(self): return self.get_state(legacy=False)
    def __setstate__(self, state): self.__init__(0); self.set_state(state)

    def seed(self, seed=None):
        if not isinstance(self._bit_generator, MT19937):
            raise TypeError('can only re-seed a MT19937 BitGenerator')
        self._bit_generator._legacy_seeding(seed)
        self._g.set_gauss(0, 0.0)

    def get_state(self, legacy=True):
        st = self._bit_generator.state
        has, val = self._g.gauss()
        if legacy and st['bit_generator'] == 'MT19937':
            return ('MT19937', st['state']['key'], st['state']['pos'], has, val)
        st['has_gauss'], st['gauss'] = has, val
        return st

    def set_state(self, state):
        if isinstance(state, dict):
            has, val = state.get('has_gauss', 0), state.get('gauss', 0.0)
            self._bit_generator.state = {k: v for k, v in state.items() if k not in ('has_gauss', 'gauss')}
        else:
            if not isinstance(state, (tuple, list)) or state[0] != 'MT19937':
                raise ValueError('set_state can only be used with legacy MT19937 state instances.')
            has, val = (state[3], state[4]) if len(state) > 3 else (0, 0.0)
            self._bit_generator.state = {'bit_generator': 'MT19937', 'state': {'key': state[1], 'pos': state[2]}}
        self._g.set_gauss(int(has), float(val))

    def random_sample(self, size=None):
        out = _np.empty(_shape(size) if size is not None else (1,), 'float64')
        self._g.draw('random', out)
        return out[0] if size is None else out

    def random(self, size=None): return self.random_sample(size)
    ranf = sample = random

    def rand(self, *args): return self.random_sample(args if args else None)
    def randn(self, *args): return self.standard_normal(args if args else None)

    def standard_normal(self, size=None): return self._one('l_standard_normal', size, ())
    def standard_exponential(self, size=None): return self._one('l_standard_exponential', size, ())
    def standard_gamma(self, shape, size=None): return self._one('l_standard_gamma', size, (shape,), base='standard_gamma')

    def tomaxint(self, size=None):
        out = _np.empty(_shape(size) if size is not None else (1,), 'int64')
        self._g.draw('tomaxint', out)
        return out[0] if size is None else out

    def randint(self, low, high=None, size=None, dtype=int):
        if dtype is int:
            # NumPy's legacy default is the C long: 32 bits on Windows. Wider bounds get 64 bits here, where NumPy raises.
            dtype = 'int64'
            if _LONG_BITS == 32 and _is_num(low) and (high is None or _is_num(high)):
                top = low if high is None else high
                if -2 ** 31 <= min(low, 0 if high is None else low) and top - 1 <= 2 ** 31 - 1:
                    dtype = 'int32'
        return self._bounded(low, high, size, dtype, False, True)

    def random_integers(self, low, high=None, size=None):
        if high is None:
            low, high = 1, low
        return self.randint(low, int(high) + 1, size)

    def choice(self, a, size=None, replace=True, p=None):
        arr = None
        if isinstance(a, int) and not isinstance(a, bool):
            pop = a
            if pop <= 0 and (size is None or _math.prod(_shape(size)) != 0):
                raise ValueError('a must be greater than 0 unless no samples are taken')
        else:
            arr = _np.asarray(a)
            if arr.ndim != 1:
                raise ValueError('a must be 1-dimensional' if arr.ndim else 'a must be 1-dimensional or an integer')
            pop = int(arr.shape[0])
            if pop == 0 and (size is None or _math.prod(_shape(size)) != 0):
                raise ValueError("'a' cannot be empty unless no samples are taken")
        if p is not None:
            p = self._choice_p(p, pop)
        scalar = size is None
        shape = _shape(size)
        n = 1 if scalar else _math.prod(shape)
        if replace:
            if p is not None:
                cdf = _np.cumsum(p)
                cdf = cdf / cdf[-1]
                idx = _np.asarray(_np.searchsorted(cdf, self.random_sample(None if scalar else shape), side='right'), dtype='int64')
            else:
                idx = self.randint(0, pop, size=None if scalar else shape)
        else:
            if n > pop:
                raise ValueError("Cannot take a larger sample than population when 'replace=False'")
            if p is not None:
                idx = self._choice_noreplace_p(p, n, shape, lambda k: self.random_sample((k,)))
            else:
                idx = self.permutation(pop)[:n].reshape(shape)
        if scalar and hasattr(idx, 'shape'):
            idx = int(idx.reshape(-1)[0])
        if arr is None:
            return idx
        return arr[idx] if scalar else _np.take(arr, _np.asarray(idx, dtype='int64'), axis=0)

    def multivariate_normal(self, mean, cov, size=None, check_valid='warn', tol=1e-8):
        return self._mvn(mean, cov, size, check_valid, tol, 'svd', True)

    def dirichlet(self, alpha, size=None):
        al = _np.asarray(alpha, dtype='float64').reshape(-1)
        if any(v <= 0 for v in al.tolist()):
            raise ValueError('alpha <= 0')
        shp = _shape(size)
        return Generator._dirichlet_gamma(self, al, int(al.shape[0]), shp, _math.prod(shp) if shp else 1, 'l_standard_gamma')

    def shuffle(self, x): self._shuffle0(x)

    def permutation(self, x):
        if isinstance(x, int) and not isinstance(x, bool):
            return self._perm_index(x)
        arr = _np.asarray(x)
        if arr.ndim == 0:
            raise IndexError('x must be an integer or at least 1-dimensional')
        return _np.take(arr, self._perm_index(arr.shape[0]), axis=0)


# ----------------------------------------------------------------------------- module-level legacy functions

_rand = RandomState()
mtrand = _sys.modules[__name__]

_NAMES = ('beta binomial bytes chisquare choice dirichlet exponential f gamma geometric get_state gumbel hypergeometric laplace '
          'logistic lognormal logseries multinomial multivariate_normal negative_binomial noncentral_chisquare noncentral_f normal '
          'pareto permutation poisson power rand randint randn random random_integers random_sample rayleigh seed set_state shuffle '
          'standard_cauchy standard_exponential standard_gamma standard_normal standard_t triangular uniform vonmises wald weibull zipf').split()
for _nm in _NAMES:
    globals()[_nm] = getattr(_rand, _nm)
ranf = sample = random_sample


def get_bit_generator(): return _rand._bit_generator


def set_bit_generator(bitgen):
    _rand._bit_generator, _rand._g, _rand.lock = bitgen, bitgen._g, bitgen.lock


__all__ = ['BitGenerator', 'Generator', 'MT19937', 'PCG64', 'PCG64DXSM', 'Philox', 'RandomState', 'SFC64', 'SeedSequence', 'default_rng',
           'get_bit_generator', 'set_bit_generator', 'ranf', 'sample'] + _NAMES
