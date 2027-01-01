"""Text feature extraction with scikit-learn's semantics: CountVectorizer, TfidfTransformer, TfidfVectorizer,
HashingVectorizer and DictVectorizer.

Tokenisation, accent stripping, stop words, word / char / char_wb n-grams, min_df / max_df / max_features, binary
counts, smooth / sublinear idf and l1 / l2 row norms follow scikit-learn, so vocabularies and matrices match. Output is
a vectorphile CSR (sorted column indices per row); rows are normalised by the native _vp_prep kernel.
"""
import array as _array
import math
import re
import unicodedata

from vectorphile.ml._base import BaseEstimator
from vectorphile.ml._sparse import CSR

ENGLISH_STOP_WORDS = frozenset("""
a about above across after afterwards again against all almost alone along already also although always am among
amongst amoungst amount an and another any anyhow anyone anything anyway anywhere are around as at back be became
because become becomes becoming been before beforehand behind being below beside besides between beyond bill both
bottom but by call can cannot cant co con could couldnt cry de describe detail do done down due during each eg eight
either eleven else elsewhere empty enough etc even ever every everyone everything everywhere except few fifteen
fifty fill find fire first five for former formerly forty found four from front full further get give go had has
hasnt have he hence her here hereafter hereby herein hereupon hers herself him himself his how however hundred i ie
if in inc indeed interest into is it its itself keep last latter latterly least less ltd made many may me meanwhile
might mill mine more moreover most mostly move much must my myself name namely neither never nevertheless next nine
no nobody none noone nor not nothing now nowhere of off often on once one only onto or other others otherwise our
ours ourselves out over own part per perhaps please put rather re same see seem seemed seeming seems serious several
she should show side since sincere six sixty so some somehow someone something sometime sometimes somewhere still
such system take ten than that the their them themselves then thence there thereafter thereby therefore therein
thereupon these they thick thin third this those though three through throughout thru thus to together too top
toward towards twelve twenty two un under until up upon us very via was we well were what whatever when whence
whenever where whereafter whereas whereby wherein whereupon wherever whether which while whither who whoever whole
whom whose why will with within without would yet you your yours yourself yourselves
""".split())


def strip_accents_unicode(s):
    try:
        s.encode('ASCII', errors='strict')
        return s
    except UnicodeEncodeError:
        normalized = unicodedata.normalize('NFKD', s)
        return ''.join(c for c in normalized if not unicodedata.combining(c))


def strip_accents_ascii(s):
    return unicodedata.normalize('NFKD', s).encode('ASCII', 'ignore').decode('ASCII')


def strip_tags(s):
    return re.compile(r'<([^>]+)>', flags=re.UNICODE).sub(' ', s)


_WHITE = re.compile(r'\s\s+')


def _docs(raw):
    if isinstance(raw, str):
        raise ValueError('Iterable over raw text documents expected, string object received.')
    if hasattr(raw, 'tolist'):
        raw = raw.tolist()
    return raw


class _VectorizerMixin:
    def _decode(self, doc):
        if self.input == 'filename':
            with open(doc, 'rb') as f:
                doc = f.read()
        elif self.input == 'file':
            doc = doc.read()
        if isinstance(doc, bytes):
            doc = doc.decode(self.encoding, self.decode_error)
        if doc is None or (isinstance(doc, float) and doc != doc):
            raise ValueError('np.nan is an invalid document, expected byte or unicode string.')
        return doc

    def decode(self, doc):
        """The text of a document: read from its file, decoded from its bytes"""
        return self._decode(doc)

    def build_preprocessor(self):
        if self.preprocessor is not None:
            return self.preprocessor
        if not self.strip_accents:
            strip = None
        elif callable(self.strip_accents):
            strip = self.strip_accents
        elif self.strip_accents == 'ascii':
            strip = strip_accents_ascii
        elif self.strip_accents == 'unicode':
            strip = strip_accents_unicode
        else:
            raise ValueError(f'Invalid value for "strip_accents": {self.strip_accents}')
        lower = self.lowercase

        def pre(doc):
            if lower:
                doc = doc.lower()
            if strip is not None:
                doc = strip(doc)
            return doc
        return pre

    def build_tokenizer(self):
        if self.tokenizer is not None:
            return self.tokenizer
        pat = re.compile(self.token_pattern)
        if pat.groups > 1:
            raise ValueError('More than 1 capturing group in token pattern. Only a single group should be captured.')
        return pat.findall

    def get_stop_words(self):
        sw = self.stop_words
        if sw == 'english':
            return ENGLISH_STOP_WORDS
        if isinstance(sw, str):
            raise ValueError(f'not a built-in stop list: {sw}')
        return None if sw is None else frozenset(sw)

    def _word_ngrams(self, tokens, stop):
        if stop is not None:
            tokens = [w for w in tokens if w not in stop]
        lo, hi = self.ngram_range
        if hi == 1:
            return tokens
        out = list(tokens) if lo == 1 else []
        n_tok = len(tokens)
        for n in range(max(lo, 2) if lo == 1 else lo, min(hi + 1, n_tok + 1)):
            for i in range(n_tok - n + 1):
                out.append(' '.join(tokens[i:i + n]))
        return out

    def _char_ngrams(self, text):
        text = _WHITE.sub(' ', text)
        lo, hi = self.ngram_range
        L = len(text)
        if lo == 1:
            out = list(text); lo += 1
        else:
            out = []
        for n in range(lo, min(hi + 1, L + 1)):
            for i in range(L - n + 1):
                out.append(text[i:i + n])
        return out

    def _char_wb_ngrams(self, text):
        text = _WHITE.sub(' ', text)
        lo, hi = self.ngram_range
        out = []
        for w in text.split():
            w = ' ' + w + ' '
            wl = len(w)
            for n in range(lo, hi + 1):
                off = 0
                out.append(w[off:off + n])
                while off + n < wl:
                    off += 1
                    out.append(w[off:off + n])
                if off == 0:
                    break
        return out

    def build_analyzer(self):
        if callable(self.analyzer):
            dec = self._decode
            return lambda doc: self.analyzer(dec(doc))
        pre = self.build_preprocessor()
        if self.analyzer == 'char':
            return lambda doc: self._char_ngrams(pre(self._decode(doc)))
        if self.analyzer == 'char_wb':
            return lambda doc: self._char_wb_ngrams(pre(self._decode(doc)))
        if self.analyzer != 'word':
            raise ValueError(f'{self.analyzer} is not a valid tokenization scheme/analyzer')
        tok = self.build_tokenizer(); stop = self.get_stop_words()
        lo, hi = self.ngram_range
        if hi == 1 and stop is None:
            return lambda doc: tok(pre(self._decode(doc)))
        return lambda doc: self._word_ngrams(tok(pre(self._decode(doc))), stop)

    def _check_params(self):
        lo, hi = self.ngram_range
        if lo > hi:
            raise ValueError(f'Invalid value for ngram_range={self.ngram_range} lower boundary larger than the upper boundary.')


class CountVectorizer(_VectorizerMixin, BaseEstimator):
    def __init__(self, *, input='content', encoding='utf-8', decode_error='strict', strip_accents=None, lowercase=True,
                 preprocessor=None, tokenizer=None, stop_words=None, token_pattern=r'(?u)\b\w\w+\b', ngram_range=(1, 1),
                 analyzer='word', max_df=1.0, min_df=1, max_features=None, vocabulary=None, binary=False, dtype='float64'):
        self.input = input
        self.encoding = encoding
        self.decode_error = decode_error
        self.strip_accents = strip_accents
        self.lowercase = lowercase
        self.preprocessor = preprocessor
        self.tokenizer = tokenizer
        self.stop_words = stop_words
        self.token_pattern = token_pattern
        self.ngram_range = ngram_range
        self.analyzer = analyzer
        self.max_df = max_df
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary = vocabulary
        self.binary = binary
        self.dtype = dtype

    def _count(self, docs, vocab, grow):
        analyze = self.build_analyzer()
        data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
        for doc in docs:
            counts = {}
            for t in analyze(doc):
                j = vocab.get(t)
                if j is None:
                    if not grow:
                        continue
                    j = vocab[t] = len(vocab)
                counts[j] = counts.get(j, 0) + 1
            for j in sorted(counts):
                ind.append(j); data.append(float(counts[j]))
            ptr.append(len(ind))
        return CSR(data, ind, ptr, (len(ptr) - 1, len(vocab)))

    def _fixed_vocab(self):
        v = self.vocabulary
        if isinstance(v, dict):
            vocab = dict(v)
            if sorted(vocab.values()) != list(range(len(vocab))):
                raise ValueError('Vocabulary of size %d doesn\'t contain index %d.' % (len(vocab), len(vocab) - 1))
        else:
            vocab = {}
            for t in v:
                if t in vocab:
                    raise ValueError(f"Duplicate term in vocabulary: '{t}'")
                vocab[t] = len(vocab)
        if not vocab:
            raise ValueError('empty vocabulary passed to fit')
        return vocab

    def fit(self, raw_documents, y=None):
        self.fit_transform(raw_documents)
        return self

    def fit_transform(self, raw_documents, y=None):
        self._check_params()
        docs = _docs(raw_documents)
        if self.vocabulary is not None:
            self.vocabulary_ = self._fixed_vocab()
            X = self._count(docs, self.vocabulary_, grow=False)
            X.shape = (X.shape[0], len(self.vocabulary_))
            self._fixed = True
            return self._finish(X)
        self._fixed = False
        vocab = {}
        X = self._count(docs, vocab, grow=True)
        if not vocab:
            raise ValueError('empty vocabulary; perhaps the documents only contain stop words')
        n_doc = X.shape[0]
        # sorted vocabulary (scikit-learn's _sort_features)
        terms = sorted(vocab)
        remap = [0] * len(vocab)
        for new, t in enumerate(terms):
            remap[vocab[t]] = new
        X = self._remap(X, remap, len(terms))
        max_doc = self.max_df if isinstance(self.max_df, int) and not isinstance(self.max_df, bool) else self.max_df * n_doc
        min_doc = self.min_df if isinstance(self.min_df, int) and not isinstance(self.min_df, bool) else self.min_df * n_doc
        if max_doc < min_doc:
            raise ValueError('max_df corresponds to < documents than min_df')
        if max_doc < n_doc or min_doc > 1 or self.max_features is not None:
            df = [0] * len(terms); tf = [0.0] * len(terms)
            for j, v in zip(X.indices, X.data):
                df[j] += 1; tf[j] += v
            keep = [j for j in range(len(terms)) if min_doc <= df[j] <= max_doc]
            if self.max_features is not None and len(keep) > self.max_features:
                top = sorted(keep, key=lambda j: -tf[j])[:self.max_features]     # stable: ties keep the alphabetical order
                keep = sorted(top)
            if not keep:
                raise ValueError('After pruning, no terms remain. Try a lower min_df or a higher max_df.')
            new = [-1] * len(terms)
            for k, j in enumerate(keep):
                new[j] = k
            X = self._remap(X, new, len(keep))
            terms = [terms[j] for j in keep]
        self.vocabulary_ = {t: i for i, t in enumerate(terms)}
        return self._finish(X)

    @staticmethod
    def _remap(X, remap, p):
        data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
        d, c, r = X.data, X.indices, X.indptr
        for i in range(X.shape[0]):
            row = sorted((remap[c[t]], d[t]) for t in range(r[i], r[i + 1]) if remap[c[t]] >= 0)
            for j, v in row:
                ind.append(j); data.append(v)
            ptr.append(len(ind))
        return CSR(data, ind, ptr, (X.shape[0], p))

    def _finish(self, X):
        if self.binary:
            for t in range(len(X.data)):
                X.data[t] = 1.0
        return X

    def transform(self, raw_documents):
        if not hasattr(self, 'vocabulary_'):
            if self.vocabulary is None:
                raise AttributeError('This CountVectorizer instance is not fitted yet.')
            self.vocabulary_ = self._fixed_vocab()
        X = self._count(_docs(raw_documents), dict(self.vocabulary_), grow=False)
        X.shape = (X.shape[0], len(self.vocabulary_))
        return self._finish(X)

    def inverse_transform(self, X):
        inv = self.get_feature_names_out()
        if not isinstance(X, CSR):
            X = CSR.from_dense(X)
        return [[inv[X.indices[t]] for t in range(X.indptr[i], X.indptr[i + 1]) if X.data[t]] for i in range(X.shape[0])]

    def get_feature_names_out(self, input_features=None):
        inv = [None] * len(self.vocabulary_)
        for t, i in self.vocabulary_.items():
            inv[i] = t
        return inv


class TfidfTransformer(BaseEstimator):
    def __init__(self, *, norm='l2', use_idf=True, smooth_idf=True, sublinear_tf=False):
        self.norm = norm
        self.use_idf = use_idf
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf

    def fit(self, X, y=None):
        if not isinstance(X, CSR):
            X = CSR.from_scipy(X) if hasattr(X, 'tocsr') else CSR.from_dense(X)
        n, p = X.shape
        if self.use_idf:
            df = [0] * p
            for j, v in zip(X.indices, X.data):
                if v:
                    df[j] += 1
            s = int(self.smooth_idf)
            self.idf_ = [math.log((n + s) / (d + s)) + 1.0 for d in df]
        self.n_features_in_ = p
        return self

    def transform(self, X, copy=True):
        if not isinstance(X, CSR):
            X = CSR.from_scipy(X) if hasattr(X, 'tocsr') else CSR.from_dense(X)
        X = X.copy()
        d = X.data
        if self.sublinear_tf:
            for t in range(len(d)):
                if d[t] > 0:
                    d[t] = math.log(d[t]) + 1.0
        if self.use_idf:
            X.scale_columns(self.idf_)
        if self.norm:
            X.normalize_rows(self.norm)
        return X

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_feature_names_out(self, input_features=None):
        return list(input_features) if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)]


class TfidfVectorizer(CountVectorizer):
    def __init__(self, *, input='content', encoding='utf-8', decode_error='strict', strip_accents=None, lowercase=True,
                 preprocessor=None, tokenizer=None, analyzer='word', stop_words=None, token_pattern=r'(?u)\b\w\w+\b',
                 ngram_range=(1, 1), max_df=1.0, min_df=1, max_features=None, vocabulary=None, binary=False, dtype='float64',
                 norm='l2', use_idf=True, smooth_idf=True, sublinear_tf=False):
        super().__init__(input=input, encoding=encoding, decode_error=decode_error, strip_accents=strip_accents,
                         lowercase=lowercase, preprocessor=preprocessor, tokenizer=tokenizer, analyzer=analyzer,
                         stop_words=stop_words, token_pattern=token_pattern, ngram_range=ngram_range, max_df=max_df,
                         min_df=min_df, max_features=max_features, vocabulary=vocabulary, binary=binary, dtype=dtype)
        self.norm = norm
        self.use_idf = use_idf
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf

    def _tfidf(self):
        return TfidfTransformer(norm=self.norm, use_idf=self.use_idf, smooth_idf=self.smooth_idf, sublinear_tf=self.sublinear_tf)

    @property
    def idf_(self):
        return self._tfidf_.idf_

    def fit(self, raw_documents, y=None):
        self.fit_transform(raw_documents)
        return self

    def fit_transform(self, raw_documents, y=None):
        X = super().fit_transform(raw_documents)
        self._tfidf_ = self._tfidf().fit(X)
        return self._tfidf_.transform(X, copy=False)

    def transform(self, raw_documents):
        return self._tfidf_.transform(super().transform(raw_documents), copy=False)


# ---------------------------------------------------------------- hashing
def murmurhash3_32(key, seed=0, positive=False):
    """MurmurHash3 x86 32-bit of a str (utf-8) or bytes, signed unless positive (scikit-learn's murmurhash3_32)"""
    if isinstance(key, int):
        data = key.to_bytes(4, 'little', signed=True)
    else:
        data = key.encode('utf-8') if isinstance(key, str) else bytes(key)
    n = len(data); h = seed & 0xFFFFFFFF
    c1, c2 = 0xCC9E2D51, 0x1B873593
    nb = n // 4
    for i in range(nb):
        k = int.from_bytes(data[4 * i:4 * i + 4], 'little')
        k = (k * c1) & 0xFFFFFFFF; k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF; k = (k * c2) & 0xFFFFFFFF
        h ^= k; h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF; h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[4 * nb:]; k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xFFFFFFFF; k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF; k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= n
    h ^= h >> 16; h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13; h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    if positive:
        return h
    return h - (1 << 32) if h & 0x80000000 else h


class HashingVectorizer(_VectorizerMixin, BaseEstimator):
    def __init__(self, *, input='content', encoding='utf-8', decode_error='strict', strip_accents=None, lowercase=True,
                 preprocessor=None, tokenizer=None, stop_words=None, token_pattern=r'(?u)\b\w\w+\b', ngram_range=(1, 1),
                 analyzer='word', n_features=2 ** 20, binary=False, norm='l2', alternate_sign=True, dtype='float64'):
        self.input = input
        self.encoding = encoding
        self.decode_error = decode_error
        self.strip_accents = strip_accents
        self.lowercase = lowercase
        self.preprocessor = preprocessor
        self.tokenizer = tokenizer
        self.stop_words = stop_words
        self.token_pattern = token_pattern
        self.ngram_range = ngram_range
        self.analyzer = analyzer
        self.n_features = n_features
        self.binary = binary
        self.norm = norm
        self.alternate_sign = alternate_sign
        self.dtype = dtype

    def fit(self, X, y=None):
        self._check_params()
        return self

    def partial_fit(self, X, y=None):
        return self

    def transform(self, X):
        analyze = self.build_analyzer()
        data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
        cache = {}
        for doc in _docs(X):
            row = {}
            for t in analyze(doc):
                h = cache.get(t)
                if h is None:
                    h = cache[t] = murmurhash3_32(t, 0)
                j = abs(h) % self.n_features
                s = -1.0 if (self.alternate_sign and h < 0) else 1.0
                row[j] = row.get(j, 0.0) + s
            for j in sorted(row):
                v = row[j]
                if v != 0:
                    ind.append(j); data.append(1.0 if self.binary else v)
            ptr.append(len(ind))
        S = CSR(data, ind, ptr, (len(ptr) - 1, self.n_features))
        if self.norm:
            S.normalize_rows(self.norm)
        return S

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class FeatureHasher(BaseEstimator):
    """Names to columns by their hash, without a vocabulary: dicts, (name, value) pairs or plain strings"""
    def __init__(self, n_features=2 ** 20, *, input_type='dict', dtype='float64', alternate_sign=True):
        self.n_features = n_features
        self.input_type = input_type
        self.dtype = dtype
        self.alternate_sign = alternate_sign

    def fit(self, X=None, y=None):
        if self.input_type not in ('dict', 'pair', 'string'):
            raise ValueError(f"input_type must be 'dict', 'pair' or 'string', not {self.input_type!r}")
        return self

    def transform(self, raw_X):
        self.fit()
        rows = []
        for doc in raw_X:
            if self.input_type == 'string' and isinstance(doc, str):
                raise ValueError('Samples can not be a single string. The input must be an iterable over iterables of strings.')
            row = {}
            for f, v in (doc.items() if self.input_type == 'dict' else doc if self.input_type == 'pair' else ((t, 1) for t in doc)):
                if isinstance(v, str):
                    f, v = f'{f}={v}', 1
                if v == 0:
                    continue
                h = murmurhash3_32(f, 0)
                j = abs(h) % self.n_features
                row[j] = row.get(j, 0.0) + (-v if self.alternate_sign and h < 0 else v)
            rows.append(row)
        if not rows:
            raise ValueError('Cannot vectorize empty sequence.')
        return CSR.from_rows(rows, self.n_features)

    def fit_transform(self, X, y=None):
        return self.transform(X)


class DictVectorizer(BaseEstimator):
    def __init__(self, *, dtype='float64', separator='=', sparse=True, sort=True):
        self.dtype = dtype
        self.separator = separator
        self.sparse = sparse
        self.sort = sort

    def _items(self, d):
        for f, v in d.items():
            if isinstance(v, str):
                yield f'{f}{self.separator}{v}', 1.0
            elif isinstance(v, (list, tuple, set)):
                for s in v:
                    yield f'{f}{self.separator}{s}', 1.0
            elif v is None:
                continue
            else:
                yield f, float(v)

    def fit(self, X, y=None):
        names = {}
        for d in X:
            for f, _ in self._items(d):
                names.setdefault(f, len(names))
        fn = sorted(names) if self.sort else list(names)
        self.feature_names_ = fn
        self.vocabulary_ = {f: i for i, f in enumerate(fn)}
        return self

    def transform(self, X):
        rows = []
        for d in X:
            r = {}
            for f, v in self._items(d):
                j = self.vocabulary_.get(f)
                if j is not None:
                    r[j] = r.get(j, 0.0) + v
            rows.append(r)
        S = CSR.from_rows(rows, len(self.feature_names_))
        return S if self.sparse else S.toarray()

    def fit_transform(self, X, y=None):
        X = list(X)
        return self.fit(X).transform(X)

    def restrict(self, support, indices=False):
        """Keeps only the chosen features: a mask, or their numbers with indices=True"""
        support = support.tolist() if hasattr(support, 'tolist') else list(support)
        keep = support if indices else [i for i, on in enumerate(support) if on]
        self.feature_names_ = [self.feature_names_[i] for i in keep]
        self.vocabulary_ = {f: i for i, f in enumerate(self.feature_names_)}
        return self

    def inverse_transform(self, X, dict_type=dict):
        if not isinstance(X, CSR):
            X = CSR.from_dense(X)
        return [dict_type((self.feature_names_[X.indices[t]], X.data[t]) for t in range(X.indptr[i], X.indptr[i + 1]))
                for i in range(X.shape[0])]

    def get_feature_names_out(self, input_features=None):
        return list(self.feature_names_)


__all__ = ['CountVectorizer', 'TfidfTransformer', 'TfidfVectorizer', 'HashingVectorizer', 'DictVectorizer', 'FeatureHasher',
           'ENGLISH_STOP_WORDS', 'strip_accents_unicode', 'strip_accents_ascii', 'strip_tags', 'murmurhash3_32']
