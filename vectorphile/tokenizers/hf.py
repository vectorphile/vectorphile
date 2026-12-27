"""Hugging Face `tokenizers`-compatible tokenizers, in pure Python.

The same object model and the same JSON file format (tokenizer.json) as the Rust `tokenizers` library: a Tokenizer is a
pipeline of normalizer -> pre-tokenizer -> model -> post-processor, with a decoder for the way back, plus added tokens.
Files written by `tokenizers` load here and the other way round, and the algorithms follow the Rust implementation
(BPE merge order and trainer tie-breaking, WordPiece greedy matching, Unigram Viterbi and the SentencePiece EM trainer,
byte-level mapping, offset tracking), so pretrained tokenizers give the same ids, tokens and offsets.

    from vectorphile.tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers, decoders, processors

Offsets are character offsets into the input string, as in the Python bindings of `tokenizers`.
"""
from __future__ import annotations

import base64
import heapq
import json
import math
import os
import random
import re
import unicodedata
from collections import Counter

__all__ = ['Tokenizer', 'Encoding', 'AddedToken', 'Regex', 'NormalizedString', 'PreTokenizedString']

# ============================================================================ unicode helpers

_WS = frozenset('\t\n\x0b\x0c\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a'
                '\u2028\u2029\u202f\u205f\u3000')   # Unicode White_Space (Rust char::is_whitespace)
_ASCII_PUNCT = frozenset('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')


def _is_ws(c):
    return c in _WS


def _is_punc(c):
    return c in _ASCII_PUNCT or unicodedata.category(c)[0] == 'P'


def _is_numeric(c):
    return unicodedata.category(c) in ('Nd', 'Nl', 'No')


def _is_alnum(c):   # Rust char::is_alphanumeric: Alphabetic or Numeric
    cat = unicodedata.category(c)
    return cat[0] == 'L' or cat in ('Nd', 'Nl', 'No') or (cat in ('Mn', 'Mc', 'So') and c.isalpha())


def _is_chinese(cp):
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
            or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


_UCAT = None


def _ucat():
    """General-category ranges of every code point: {category: [(lo, hi), ...]}, cached on disk per Unicode version."""
    global _UCAT
    if _UCAT is not None:
        return _UCAT
    cache = os.path.join(os.environ.get('VECTORPHILE_CACHE') or os.path.join(os.path.expanduser('~'), '.cache', 'vectorphile'),
                         f'unicode-categories-{unicodedata.unidata_version}.json')
    try:
        with open(cache, encoding='utf-8') as f:
            _UCAT = {k: [tuple(r) for r in v] for k, v in json.load(f).items()}
            return _UCAT
    except (OSError, ValueError):
        pass
    cats, prev, start = {}, None, 0
    cat = unicodedata.category
    for cp in range(0x110000):
        c = cat(chr(cp))
        if c != prev:
            if prev is not None:
                cats.setdefault(prev, []).append((start, cp - 1))
            prev, start = c, cp
    cats.setdefault(prev, []).append((start, 0x10FFFF))
    _UCAT = cats
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, 'w', encoding='utf-8') as f:
            json.dump(cats, f)
    except OSError:
        pass
    return _UCAT


_PROP_ALIASES = {
    'letter': 'L', 'cased_letter': 'LC', 'uppercase_letter': 'Lu', 'lowercase_letter': 'Ll', 'titlecase_letter': 'Lt',
    'modifier_letter': 'Lm', 'other_letter': 'Lo', 'mark': 'M', 'combining_mark': 'M', 'nonspacing_mark': 'Mn',
    'spacing_mark': 'Mc', 'enclosing_mark': 'Me', 'number': 'N', 'decimal_number': 'Nd', 'digit': 'Nd', 'letter_number': 'Nl',
    'other_number': 'No', 'punctuation': 'P', 'punct': 'P', 'connector_punctuation': 'Pc', 'dash_punctuation': 'Pd',
    'open_punctuation': 'Ps', 'close_punctuation': 'Pe', 'initial_punctuation': 'Pi', 'final_punctuation': 'Pf',
    'other_punctuation': 'Po', 'symbol': 'S', 'math_symbol': 'Sm', 'currency_symbol': 'Sc', 'modifier_symbol': 'Sk',
    'other_symbol': 'So', 'separator': 'Z', 'space_separator': 'Zs', 'line_separator': 'Zl', 'paragraph_separator': 'Zp',
    'other': 'C', 'control': 'Cc', 'cntrl': 'Cc', 'format': 'Cf', 'surrogate': 'Cs', 'private_use': 'Co', 'unassigned': 'Cn',
}
# Scripts that appear in tokenizer patterns (Python's unicodedata has no script property): main blocks of each.
_SCRIPTS = {
    'han': [(0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5), (0x3005, 0x3005), (0x3007, 0x3007), (0x3021, 0x3029),
            (0x3038, 0x303B), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0x20000, 0x2A6DF),
            (0x2A700, 0x2EBE0), (0x2F800, 0x2FA1D), (0x30000, 0x323AF)],
    'hiragana': [(0x3041, 0x3096), (0x309D, 0x309F), (0x1B001, 0x1B11F), (0x1F200, 0x1F200)],
    'katakana': [(0x30A1, 0x30FA), (0x30FD, 0x30FF), (0x31F0, 0x31FF), (0x32D0, 0x32FE), (0x3300, 0x3357), (0xFF66, 0xFF6F),
                 (0xFF71, 0xFF9D), (0x1B000, 0x1B000)],
    'hangul': [(0x1100, 0x11FF), (0x302E, 0x302F), (0x3131, 0x318E), (0x3200, 0x321E), (0x3260, 0x327E), (0xA960, 0xA97C),
               (0xAC00, 0xD7A3), (0xD7B0, 0xD7FB), (0xFFA0, 0xFFDC)],
    'latin': [(0x41, 0x5A), (0x61, 0x7A), (0xAA, 0xAA), (0xBA, 0xBA), (0xC0, 0xD6), (0xD8, 0xF6), (0xF8, 0x2B8), (0x1E00, 0x1EFF),
              (0x2C60, 0x2C7F), (0xA722, 0xA7FF), (0xFB00, 0xFB06), (0xFF21, 0xFF3A), (0xFF41, 0xFF5A)],
    'greek': [(0x370, 0x373), (0x375, 0x377), (0x37A, 0x37D), (0x37F, 0x37F), (0x384, 0x384), (0x386, 0x386), (0x388, 0x3E1),
              (0x3F0, 0x3FF), (0x1F00, 0x1FFE)],
    'cyrillic': [(0x400, 0x52F), (0x1C80, 0x1C88), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)],
    'arabic': [(0x600, 0x604), (0x606, 0x60B), (0x60D, 0x61A), (0x61C, 0x61E), (0x620, 0x63F), (0x641, 0x64A), (0x656, 0x66F),
               (0x671, 0x6DC), (0x6DE, 0x6FF), (0x750, 0x77F), (0x8A0, 0x8FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFC)],
    'hebrew': [(0x591, 0x5C7), (0x5D0, 0x5EA), (0x5EF, 0x5F4), (0xFB1D, 0xFB4F)],
    'thai': [(0xE01, 0xE3A), (0xE40, 0xE5B)],
    'devanagari': [(0x900, 0x97F), (0xA8E0, 0xA8FF)],
}


def _merge_ranges(rs):
    rs = sorted(rs)
    out = []
    for a, b in rs:
        if out and a <= out[-1][1] + 1:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _prop_ranges(name):
    key = name.replace(' ', '_').replace('-', '_')
    low = key.lower()
    if low.startswith('is'):
        low = low[2:]
    if low in _SCRIPTS:
        return _SCRIPTS[low]
    if low in ('white_space', 'whitespace', 'space'):
        return _merge_ranges([(ord(c), ord(c)) for c in _WS])
    if low in ('alphabetic', 'alpha'):
        return _merge_ranges(_prop_ranges('L') + _prop_ranges('Nl') + _OTHER_ALPHA)
    if low in ('any',):
        return [(0, 0x10FFFF)]
    cat = _PROP_ALIASES.get(low, key)
    cats = _ucat()
    if cat == 'LC':
        return _merge_ranges(cats.get('Lu', []) + cats.get('Ll', []) + cats.get('Lt', []))
    if len(cat) == 1:
        rs = [r for k, v in cats.items() if k[0] == cat.upper() for r in v]
        if not rs:
            raise ValueError(f'Unknown Unicode property: {name}')
        return _merge_ranges(rs)
    if cat in cats:
        return cats[cat]
    raise ValueError(f'Unknown Unicode property: {name}')


_OTHER_ALPHA = [(0x24B6, 0x24E9), (0x1F130, 0x1F149), (0x1F150, 0x1F169), (0x1F170, 0x1F189)]


def _complement(rs):
    out, prev = [], 0
    for a, b in rs:
        if a > prev:
            out.append((prev, a - 1))
        prev = b + 1
    if prev <= 0x10FFFF:
        out.append((prev, 0x10FFFF))
    return out


def _esc(cp):
    return f'\\U{cp:08x}'


def _body(rs):
    return ''.join(_esc(a) if a == b else f'{_esc(a)}-{_esc(b)}' for a, b in rs)


_BODY_CACHE = {}


def _named_body(kind):
    if kind not in _BODY_CACHE:
        if kind == 's':
            rs = _prop_ranges('white_space')
        elif kind == 'w':   # Rust regex \w: Alphabetic, Mark, Decimal_Number, Connector_Punctuation, Join_Control
            rs = _merge_ranges(_prop_ranges('alphabetic') + _prop_ranges('M') + _prop_ranges('Nd') + _prop_ranges('Pc')
                               + [(0x200C, 0x200D)])
        else:
            rs = _prop_ranges('Nd')
        _BODY_CACHE[kind] = (rs, _body(rs), _body(_complement(rs)))
    return _BODY_CACHE[kind]


def _translate(pat):
    """Oniguruma / Rust-regex syntax (\\p{L}, Unicode \\s and \\w) -> Python `re`."""
    if '\\' not in pat:
        return pat
    out, i, n, depth = [], 0, len(pat), 0
    while i < n:
        c = pat[i]
        if c == '\\' and i + 1 < n:
            d = pat[i + 1]
            if d in 'pP':
                if i + 2 < n and pat[i + 2] == '{':
                    j = pat.index('}', i + 3)
                    name, i2 = pat[i + 3:j], j + 1
                else:
                    name, i2 = pat[i + 2], i + 3
                neg = d == 'P'
                if name.startswith('^'):
                    neg, name = not neg, name[1:]
                rs = _prop_ranges(name)
                if depth:
                    out.append(_body(_complement(rs) if neg else rs))
                else:
                    out.append(('[^' if neg else '[') + _body(rs) + ']')
                i = i2
                continue
            if d in 'sSwWdD':
                _, body, cbody = _named_body(d.lower())
                if d.islower():
                    out.append(body if depth else f'[{body}]')
                elif depth:
                    out.append(cbody)
                else:
                    out.append(f'[^{body}]')
                i += 2
                continue
            if d == 'A':
                out.append('\\A')
            elif d == 'z':
                out.append('\\Z')
            else:
                out.append(pat[i:i + 2])
            i += 2
            continue
        if c == '[':
            depth += 1
            out.append(c)
            i += 1
            if i < n and pat[i] == '^':
                out.append('^')
                i += 1
            if i < n and pat[i] == ']':
                out.append('\\]')
                i += 1
            continue
        if c == ']' and depth:
            depth -= 1
        elif c == '[' and depth:
            out.append('\\[')
            i += 1
            continue
        out.append(c)
        i += 1
    return ''.join(out)


_RX_CACHE = {}


def _compile(pat):
    rx = _RX_CACHE.get(pat)
    if rx is None:
        rx = _RX_CACHE[pat] = re.compile(_translate(pat))
    return rx


class Regex:
    """A regular expression pattern (Oniguruma syntax, as in `tokenizers`), for Split, Replace and similar components."""

    def __init__(self, pattern):
        self.pattern = pattern
        self._rx = _compile(pattern)

    def __repr__(self):
        return f'Regex({self.pattern!r})'


def _pattern_json(p):
    return {'Regex': p.pattern} if isinstance(p, Regex) else {'String': p}


def _pattern_from_json(j):
    if isinstance(j, dict):
        return Regex(j['Regex']) if 'Regex' in j else j['String']
    return j


def _rx_of(p):
    return p._rx if isinstance(p, Regex) else _compile(re.escape(p))


# GPT-2 byte <-> unicode table
def _bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTES_CHAR = _bytes_to_unicode()
CHAR_BYTES = {c: b for b, c in BYTES_CHAR.items()}
_BYTE_TRANS = [BYTES_CHAR[b] for b in range(256)]
GPT2_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

# ============================================================================ normalized / pre-tokenized strings


class NormalizedString:
    """A string being normalized, with the span of the original string that every normalized character came from."""
    __slots__ = ('original', 'normalized', '_al', '_off', '_track')

    def __init__(self, sequence='', _original=None, _track=True):
        self.original = sequence if _original is None else _original
        self.normalized = sequence
        self._al = None   # None: identity alignment shifted by _off
        self._off = 0
        self._track = _track

    def __repr__(self):
        return f'NormalizedString(original={self.original!r}, normalized={self.normalized!r})'

    def __len__(self):
        return len(self.normalized)

    def __str__(self):
        return self.normalized

    def __bool__(self):
        return True

    @property
    def is_empty(self):
        return not self.normalized

    # -- alignment
    def _aligns(self):
        if self._al is None:
            o = self._off
            return [(o + i, o + i + 1) for i in range(len(self.normalized))]
        return self._al

    def _span(self, a, b):
        n = len(self.normalized)
        if self._al is None:
            return (self._off + a, self._off + b)
        al = self._al
        if not al:
            return (self._off, self._off)
        if b > a:
            return (al[a][0], al[b - 1][1])
        p = al[a][0] if a < n else al[-1][1]
        return (p, p)

    def offsets_original(self):
        return self._span(0, len(self.normalized))

    def _slice(self, a, b):
        ns = NormalizedString.__new__(NormalizedString)
        ns.original, ns.normalized, ns._track = self.original, self.normalized[a:b], self._track
        if self._al is None:
            ns._al, ns._off = None, self._off + a
        else:
            ns._al = self._al[a:b]
            ns._off = ns._al[0][0] if ns._al else self._span(a, a)[0]
        return ns

    def _apply(self, new, src):
        """new normalized string; src[i] is the index of the old character the i-th new character came from."""
        if self._track:
            old = self._aligns()
            self._al = [old[i] for i in src]
            if self._al:
                self._off = self._al[0][0]
        self.normalized = new

    def _per_char(self, fn):
        s = self.normalized
        outs = [fn(c) for c in s]
        new = ''.join(outs)
        if len(new) == len(s):
            self.normalized = new
            return
        self._apply(new, [i for i, o in enumerate(outs) for _ in o])

    # -- operations (the Python API of tokenizers.NormalizedString)
    def nfd(self):
        self._unicode('NFD')

    def nfkd(self):
        self._unicode('NFKD')

    def nfc(self):
        self._unicode('NFC')

    def nfkc(self):
        self._unicode('NFKC')

    def _unicode(self, form):
        s = self.normalized
        if s.isascii():
            return
        new = unicodedata.normalize(form, s)
        if new == s:
            return
        if not self._track:
            self.normalized = new
            return
        out, src, i, n = [], [], 0, len(s)
        comb = unicodedata.combining
        while i < n:
            j = i + 1
            while j < n and (comb(s[j]) or 0x1160 <= ord(s[j]) <= 0x11FF):
                j += 1
            seg = unicodedata.normalize(form, s[i:j])
            if len(seg) == j - i:
                src.extend(range(i, j))
            else:   # composed or decomposed: map onto the cluster's characters in order, the rest to the last one
                src.extend(min(i + k, j - 1) for k in range(len(seg)))
            out.append(seg)
            i = j
        joined = ''.join(out)
        if joined != new:   # composition across clusters (rare): coarse alignment
            src = [min(k * n // max(1, len(new)), n - 1) for k in range(len(new))]
        self._apply(new, src)

    def lowercase(self):
        s = self.normalized
        if s.isascii():
            self.normalized = s.lower()
        else:
            self._per_char(str.lower)

    def uppercase(self):
        s = self.normalized
        if s.isascii():
            self.normalized = s.upper()
        else:
            self._per_char(str.upper)

    def filter(self, func):
        s = self.normalized
        keep = [i for i, c in enumerate(s) if func(c)]
        if len(keep) != len(s):
            self._apply(''.join(s[i] for i in keep), keep)

    def map(self, func):
        self._per_char(func)

    def for_each(self, func):
        for c in self.normalized:
            func(c)

    def prepend(self, s):
        if not self.normalized or not s:
            return
        self._apply(s + self.normalized, [0] * len(s) + list(range(len(self.normalized))))

    def append(self, s):
        if not self.normalized or not s:
            return
        n = len(self.normalized)
        self._apply(self.normalized + s, list(range(n)) + [n - 1] * len(s))

    def replace(self, pattern, content):
        s = self.normalized
        if isinstance(pattern, str) and len(pattern) == len(content):
            if len(pattern) == 1:
                self.normalized = s.replace(pattern, content)
                return
        rx = _rx_of(pattern)
        parts, src, last, changed = [], [], 0, False
        for m in rx.finditer(s):
            a, b = m.span()
            if a == b:
                continue
            changed = True
            parts.append(s[last:a])
            src.extend(range(last, a))
            parts.append(content)
            src.extend(min(a + k, b - 1) for k in range(len(content)))
            last = b
        if not changed:
            return
        parts.append(s[last:])
        src.extend(range(last, len(s)))
        new = ''.join(parts)
        if len(new) == len(s) and self._al is None and all(x == k for k, x in enumerate(src)):
            self.normalized = new
        else:
            self._apply(new, src)

    def lstrip(self):
        self._strip(True, False)

    def rstrip(self):
        self._strip(False, True)

    def strip(self):
        self._strip(True, True)

    def _strip(self, left, right):
        s = self.normalized
        a, b = 0, len(s)
        if left:
            while a < b and s[a] in _WS:
                a += 1
        if right:
            while b > a and s[b - 1] in _WS:
                b -= 1
        if (a, b) != (0, len(s)):
            ns = self._slice(a, b)
            self.normalized, self._al, self._off = ns.normalized, ns._al, ns._off

    def slice(self, rng):
        a, b = (rng.start, rng.stop) if isinstance(rng, range) else rng
        return self._slice(a, b)

    def split(self, pattern, behavior):
        return _split_ns(self, pattern, _behavior(behavior))


_BEHAVIORS = {'removed': 'removed', 'isolated': 'isolated', 'merged_with_previous': 'merged_with_previous',
              'merged_with_next': 'merged_with_next', 'contiguous': 'contiguous', 'mergedwithprevious': 'merged_with_previous',
              'mergedwithnext': 'merged_with_next'}
_BEHAVIOR_JSON = {'removed': 'Removed', 'isolated': 'Isolated', 'merged_with_previous': 'MergedWithPrevious',
                  'merged_with_next': 'MergedWithNext', 'contiguous': 'Contiguous'}


def _behavior(b):
    b = str(b).lower()
    if b not in _BEHAVIORS:
        raise ValueError(f'Wrong value for SplitDelimiterBehavior: {b}')
    return _BEHAVIORS[b]


def _find_matches(pattern, s, invert=False):
    """[(start, end, is_match)] covering s (the Pattern::find_matches of tokenizers)."""
    if not s:
        return [(0, 0, False)]
    out = []
    if callable(pattern) and not isinstance(pattern, (str, Regex)):
        last = 0
        for i, c in enumerate(s):
            if pattern(c):
                if last < i:
                    out.append((last, i, False))
                out.append((i, i + 1, True))
                last = i + 1
        if last < len(s):
            out.append((last, len(s), False))
    else:
        if isinstance(pattern, str) and len(pattern) == 1:
            ch = pattern
            return _find_matches(lambda c: c == ch, s, invert)
        rx = pattern if isinstance(pattern, re.Pattern) else _rx_of(pattern)
        prev = 0
        for m in rx.finditer(s):
            a, b = m.span()
            if prev != a:
                out.append((prev, a, False))
            out.append((a, b, True))
            prev = b
        if prev != len(s):
            out.append((prev, len(s), False))
    if invert:
        out = [(a, b, not m) for a, b, m in out]
    return out


def _split_spans(matches, behavior):
    if behavior == 'isolated':
        return [(a, b) for a, b, _ in matches]
    if behavior == 'removed':
        return [(a, b) for a, b, m in matches if not m]
    acc = []
    prev = False
    if behavior == 'contiguous':
        for a, b, m in matches:
            if m == prev:
                if acc:
                    acc[-1][1] = b
                else:
                    acc.append([a, b])
            else:
                acc.append([a, b])
            prev = m
        return [tuple(x) for x in acc]
    if behavior == 'merged_with_previous':
        for a, b, m in matches:
            if m and not prev:
                if acc:
                    acc[-1][1] = b
                else:
                    acc.append([a, b])
            else:
                acc.append([a, b])
            prev = m
        return [tuple(x) for x in acc]
    for a, b, m in reversed(matches):   # merged_with_next
        if m and not prev:
            if acc:
                acc[-1][0] = a
            else:
                acc.append([a, b])
        else:
            acc.append([a, b])
        prev = m
    return [tuple(x) for x in reversed(acc)]


def _split_ns(ns, pattern, behavior, invert=False):
    spans = _split_spans(_find_matches(pattern, ns.normalized, invert), behavior)
    return [ns._slice(a, b) for a, b in spans]


class PreTokenizedString:
    """A string split into pieces (NormalizedStrings), some already turned into tokens."""

    def __init__(self, sequence, _track=True):
        if isinstance(sequence, NormalizedString):
            self.original = sequence.original
            self.splits = [[sequence, None]]
        else:
            self.original = sequence
            self.splits = [[NormalizedString(sequence, _track=_track), None]]

    def split(self, func):
        new = []
        for i, (ns, toks) in enumerate(self.splits):
            if toks is not None:
                new.append([ns, toks])
                continue
            for piece in func(i, ns):
                if isinstance(piece, NormalizedString):
                    if piece.normalized:
                        new.append([piece, None])
                elif piece[0].normalized:
                    new.append([piece[0], piece[1]])
        self.splits = new

    def normalize(self, func):
        for ns, toks in self.splits:
            if toks is None:
                func(ns)

    def tokenize(self, func):
        for sp in self.splits:
            if sp[1] is None:
                sp[1] = list(func(sp[0].normalized))

    def get_splits(self, offset_referential='original', offset_type='char'):
        out = []
        for ns, toks in self.splits:
            off = ns.offsets_original() if offset_referential == 'original' else None
            out.append((ns.normalized, off, toks))
        return out

    def to_encoding(self, word_idx=None, type_id=0):
        ids, tokens, offsets, words = [], [], [], []
        for idx, (ns, toks) in enumerate(self.splits):
            if toks is None:
                raise RuntimeError('Split has not been tokenized, call `PreTokenizedString.tokenize` first')
            w = idx if word_idx is None else word_idx
            for tid, value, (a, b) in toks:
                ids.append(tid)
                tokens.append(value)
                offsets.append(ns._span(a, b))
                words.append(w)
        n = len(ids)
        return Encoding(ids, [type_id] * n, tokens, words, offsets, [0] * n, [1] * n)


# ============================================================================ added tokens


class AddedToken:
    def __init__(self, content='', single_word=False, lstrip=False, rstrip=False, normalized=None, special=False):
        self.content = str(content)
        self.single_word = bool(single_word)
        self.lstrip = bool(lstrip)
        self.rstrip = bool(rstrip)
        self.special = bool(special)
        self.normalized = (not special) if normalized is None else bool(normalized)

    def __repr__(self):
        return (f'AddedToken("{self.content}", rstrip={self.rstrip}, lstrip={self.lstrip}, single_word={self.single_word}, '
                f'normalized={self.normalized}, special={self.special})')

    def __str__(self):
        return self.content

    def __eq__(self, other):
        return isinstance(other, AddedToken) and other.content == self.content

    def __hash__(self):
        return hash(self.content)

    def __getstate__(self):
        return {'content': self.content, 'single_word': self.single_word, 'lstrip': self.lstrip, 'rstrip': self.rstrip,
                'normalized': self.normalized, 'special': self.special}

    def __setstate__(self, s):
        self.__init__(**s)

    def _json(self, i):
        return {'id': i, 'content': self.content, 'single_word': self.single_word, 'lstrip': self.lstrip, 'rstrip': self.rstrip,
                'normalized': self.normalized, 'special': self.special}


def _as_added(t, special):
    if isinstance(t, AddedToken):
        if special and not t.special:
            t = AddedToken(t.content, t.single_word, t.lstrip, t.rstrip, t.normalized, True)
        return t
    return AddedToken(t, special=special, normalized=not special)


class _AddedVocabulary:
    def __init__(self):
        self.map = {}        # content -> id
        self.map_r = {}      # id -> AddedToken
        self.added = []      # non-special, in order
        self.special = []    # special, in order
        self.special_set = set()
        self.encode_special_tokens = False
        self._rx_raw = self._rx_norm = None
        self._norm_content = {}
        self._raw_tokens = {}
        self._normalizer = None

    def __len__(self):
        return len(self.map)

    def token_to_id(self, token, model):
        i = self.map.get(token)
        return i if i is not None else model.token_to_id(token)

    def id_to_token(self, i, model):
        t = self.map_r.get(i)
        return self.surface(t) if t is not None else model.id_to_token(i)

    def surface(self, t):
        """The text of an added token as tokenizers reports it: normalized ones pass through the normalizer."""
        n = getattr(self, '_normalizer', None)
        return n.normalize_str(t.content) if (t.normalized and n is not None) else t.content

    def is_special(self, content):
        return content in self.special_set

    def add_tokens(self, tokens, model, normalizer):
        for t in tokens:
            if t.special and t.content and t.content not in self.special_set:
                self.special.append(t)
                self.special_set.add(t.content)
        ignored = 0
        vsize = model.get_vocab_size()
        for t in tokens:
            if not t.content or any(v.content == t.content for v in self.map_r.values()):
                ignored += 1
                continue
            new_id = self.token_to_id(t.content, model)
            if new_id is None:
                mx = max(self.map.values()) if self.map else None
                new_id = vsize if mx is None else (mx + 1 if (mx >= vsize or vsize == 0) else vsize)
            old = self.map.get(t.content)
            if old is not None and old != new_id:
                self.map_r.pop(old, None)
            self.map[t.content] = new_id
            self.map_r[new_id] = t
            if t.content not in self.special_set:
                self.added.append(t)
        self.refresh(model, normalizer)
        return len(tokens) - ignored

    def refresh(self, model, normalizer):
        self._normalizer = normalizer
        raw, norm = [], []
        self._norm_content = {}
        for t in list(self.special) + list(self.added):
            if t.content not in self.map and model.token_to_id(t.content) is None:
                continue
            if t.normalized and normalizer is not None:
                c = normalizer.normalize_str(t.content)
                self._norm_content[c] = t
                norm.append(c)
            elif t.normalized:
                self._norm_content[t.content] = t
                norm.append(t.content)
            else:
                raw.append(t.content)
        self._raw_tokens = {t.content: t for t in list(self.special) + list(self.added) if not t.normalized}

        def mk(contents):
            contents = sorted(set(c for c in contents if c), key=lambda c: -len(c))
            return re.compile('|'.join(re.escape(c) for c in contents)) if contents else None
        self._rx_raw, self._rx_norm = mk(raw), mk(norm)

    def _find(self, s, rx, lookup, model):
        if not s:
            return [(None, 0, 0)]
        if rx is None:
            return [(None, 0, len(s))]
        out, start_off = [], 0
        for m in rx.finditer(s):
            a, b = m.span()
            t = lookup[m.group()]
            if self.encode_special_tokens and t.content in self.special_set:
                continue
            if t.single_word:
                if (a > 0 and _is_alnum(s[a - 1])) or (b < len(s) and _is_alnum(s[b])):
                    continue
            if t.lstrip:
                na = a
                while na > 0 and s[na - 1] in _WS:
                    na -= 1
                a = max(na, start_off)
            if t.rstrip:
                while b < len(s) and s[b] in _WS:
                    b += 1
            if a < start_off:
                continue
            if start_off < a:
                out.append((None, start_off, a))
            out.append((self.token_to_id(t.content, model), a, b))
            start_off = b
        if start_off != len(s):
            out.append((None, start_off, len(s)))
        return out

    def _split_with(self, ns, rx, lookup, model):
        res = []
        for tid, a, b in self._find(ns.normalized, rx, lookup, model):
            piece = ns._slice(a, b)
            if tid is not None:
                res.append((piece, [(tid, piece.normalized, (0, len(piece.normalized)))]))
            else:
                res.append(piece)
        return res

    def extract_and_normalize(self, normalizer, sequence, model):
        pts = PreTokenizedString(sequence)
        pts.split(lambda _, ns: self._split_with(ns, self._rx_raw, self._raw_tokens, model))

        def second(_, ns):
            if normalizer is not None:
                normalizer.normalize(ns)
            return self._split_with(ns, self._rx_norm, self._norm_content, model)
        pts.split(second)
        return pts


# ============================================================================ encoding


class Encoding:
    """The output of a tokenizer: ids, tokens, offsets, masks, word and sequence ids."""
    __slots__ = ('ids', 'type_ids', 'tokens', 'words', 'offsets', 'special_tokens_mask', 'attention_mask', 'overflowing',
                 '_ranges')

    def __init__(self, ids=None, type_ids=None, tokens=None, words=None, offsets=None, special_tokens_mask=None,
                 attention_mask=None, overflowing=None, ranges=None):
        self.ids = list(ids or [])
        self.type_ids = list(type_ids or [])
        self.tokens = list(tokens or [])
        self.words = list(words or [])
        self.offsets = list(offsets or [])
        self.special_tokens_mask = list(special_tokens_mask or [])
        self.attention_mask = list(attention_mask or [])
        self.overflowing = list(overflowing or [])
        self._ranges = dict(ranges or {})

    def __repr__(self):
        return (f'Encoding(num_tokens={len(self.ids)}, attributes=[ids, type_ids, tokens, offsets, attention_mask, '
                f'special_tokens_mask, overflowing])')

    def __len__(self):
        return len(self.ids)

    def _copy(self):
        e = Encoding(self.ids, self.type_ids, self.tokens, self.words, self.offsets, self.special_tokens_mask,
                     self.attention_mask, [o._copy() for o in self.overflowing], self._ranges)
        return e

    @property
    def word_ids(self):
        return list(self.words)

    @property
    def n_sequences(self):
        return len(self._ranges) or 1

    def _range(self, seq):
        r = self._ranges.get(seq)
        return r if r is not None else (0, len(self.ids))

    @property
    def sequence_ids(self):
        out = [None] * len(self.ids)
        for s in range(self.n_sequences):
            a, b = self._range(s)
            for i in range(a, b):
                out[i] = s
        return out

    def set_sequence_id(self, sequence_id, _deep=False):
        self._ranges[sequence_id] = (0, len(self.ids))
        if _deep:
            for o in self.overflowing:
                o.set_sequence_id(sequence_id, True)

    def _set_type_ids(self, t):
        self.type_ids = [t] * len(self.ids)

    # -- navigation
    def token_to_sequence(self, token_index):
        for s, (a, b) in self._ranges.items():
            if a <= token_index < b:
                return s
        return 0 if not self._ranges and token_index < len(self.ids) else None

    def token_to_chars(self, token_index):
        return self.offsets[token_index] if 0 <= token_index < len(self.ids) else None

    def token_to_word(self, token_index):
        return self.words[token_index] if 0 <= token_index < len(self.ids) else None

    def word_to_tokens(self, word_index, sequence_index=0):
        a, b = self._range(sequence_index)
        idx = [i for i in range(a, b) if self.words[i] == word_index]
        return (idx[0], idx[-1] + 1) if idx else None

    def word_to_chars(self, word_index, sequence_index=0):
        t = self.word_to_tokens(word_index, sequence_index)
        if t is None:
            return None
        return (self.offsets[t[0]][0], self.offsets[t[1] - 1][1])

    def char_to_token(self, char_pos, sequence_index=0):
        a, b = self._range(sequence_index)
        for i in range(a, b):
            s, e = self.offsets[i]
            if s <= char_pos < e and not self.special_tokens_mask[i]:
                return i
        return None

    def char_to_word(self, char_pos, sequence_index=0):
        t = self.char_to_token(char_pos, sequence_index)
        return None if t is None else self.words[t]

    # -- edits
    def merge_with(self, pair, growing_offsets=False):
        overflowings = []
        for so in self.overflowing:
            n = so._copy()
            n.merge_with(pair._copy(), growing_offsets)
            overflowings.append(n)
            for oo in pair.overflowing:
                n = so._copy()
                n.merge_with(oo._copy(), growing_offsets)
                overflowings.append(n)
        for oo in pair.overflowing:
            n = self._copy()
            n.merge_with(oo._copy(), growing_offsets)
            overflowings.append(n)
        L = len(self.ids)
        for s, (a, b) in pair._ranges.items():
            self._ranges[s] = (L + a, L + b)
        self.ids += pair.ids
        self.type_ids += pair.type_ids
        self.tokens += pair.tokens
        self.words += pair.words
        start = self.offsets[-1][1] if (growing_offsets and self.offsets) else 0
        self.offsets += [(a + start, b + start) for a, b in pair.offsets]
        self.special_tokens_mask += pair.special_tokens_mask
        self.attention_mask += pair.attention_mask
        self.overflowing = overflowings

    @staticmethod
    def merge(encodings, growing_offsets=True):
        out = Encoding()
        for e in encodings:
            out.merge_with(e._copy() if isinstance(e, Encoding) else e, growing_offsets)
        return out

    def pad(self, length, direction='right', pad_id=0, pad_type_id=0, pad_token='[PAD]'):
        for o in self.overflowing:
            o.pad(length, direction, pad_id, pad_type_id, pad_token)
        n = length - len(self.ids)
        if n <= 0:
            return
        if str(direction).lower() == 'left':
            self.ids = [pad_id] * n + self.ids
            self.type_ids = [pad_type_id] * n + self.type_ids
            self.tokens = [pad_token] * n + self.tokens
            self.words = [None] * n + self.words
            self.attention_mask = [0] * n + self.attention_mask
            self.special_tokens_mask = [1] * n + self.special_tokens_mask
            self.offsets = [(0, 0)] * n + self.offsets
            self._ranges = {s: (a + n, b + n) for s, (a, b) in self._ranges.items()}
        else:
            self.ids += [pad_id] * n
            self.type_ids += [pad_type_id] * n
            self.tokens += [pad_token] * n
            self.words += [None] * n
            self.attention_mask += [0] * n
            self.special_tokens_mask += [1] * n
            self.offsets += [(0, 0)] * n

    def truncate(self, max_length, stride=0, direction='right'):
        n = len(self.ids)
        if max_length >= n:
            return
        if max_length == 0:
            old = self._copy()
            self.__init__()
            self.overflowing.append(old)
            return
        if stride >= max_length:
            raise ValueError(f'`stride` must be strictly less than `max_len={max_length}`')
        self._ranges = {}
        step = max_length - stride
        parts, end = [], False
        if str(direction).lower() == 'left':
            for stop in range(n - 1, -1, -step):
                stop += 1
                start = max(0, stop - max_length)
                if start < stop and not end:
                    end = start == 0
                    parts.append((start, stop))
        else:
            for start in range(0, n, step):
                if end:
                    break
                stop = min(start + max_length, n)
                end = stop == n
                parts.append((start, stop))

        def cut(a, b):
            return Encoding(self.ids[a:b], self.type_ids[a:b], self.tokens[a:b], self.words[a:b], self.offsets[a:b],
                            self.special_tokens_mask[a:b], self.attention_mask[a:b])
        first = cut(*parts[0])
        first.overflowing = [cut(a, b) for a, b in parts[1:]]
        for k in self.__slots__:
            setattr(self, k, getattr(first, k))


# ============================================================================ components: base


class _Component:
    _registry = None

    def __getstate__(self):
        return json.dumps(self._json())

    def __setstate__(self, s):
        obj = type(self)._from_json(json.loads(s))
        self.__dict__.update(obj.__dict__)

    def __repr__(self):
        j = self._json()
        args = ', '.join(f'{k}={v!r}' for k, v in j.items() if k != 'type')
        return f'{j.get("type", type(self).__name__)}({args})'

    def __eq__(self, other):
        return type(self) is type(other) and self._json() == other._json()

    __hash__ = object.__hash__

    @classmethod
    def custom(cls, obj):
        return _Custom(obj, cls)


class _Custom:
    """A component implemented in Python (Normalizer.custom(obj) and the like)."""

    def __init__(self, obj, kind):
        self.obj, self.kind = obj, kind

    def __getattr__(self, k):
        return getattr(self.obj, k)

    def _json(self):
        raise ValueError('Custom components cannot be serialized')


# ============================================================================ normalizers


class Normalizer(_Component):
    def normalize(self, ns):
        raise NotImplementedError

    def normalize_str(self, sequence):
        ns = NormalizedString(sequence, _track=False)
        self.normalize(ns)
        return ns.normalized


class _Simple(Normalizer):
    def _json(self):
        return {'type': type(self).__name__}

    @classmethod
    def _from_json(cls, j):
        return cls()


class NFD(_Simple):
    def normalize(self, ns):
        ns.nfd()


class NFKD(_Simple):
    def normalize(self, ns):
        ns.nfkd()


class NFC(_Simple):
    def normalize(self, ns):
        ns.nfc()


class NFKC(_Simple):
    def normalize(self, ns):
        ns.nfkc()


class Lowercase(_Simple):
    def normalize(self, ns):
        ns.lowercase()


class StripAccents(_Simple):
    def normalize(self, ns):
        if not ns.normalized.isascii():
            ns.filter(lambda c: unicodedata.category(c)[0] != 'M')


class Nmt(_Simple):
    """Removes control characters and maps unusual spaces to ' ' (as SentencePiece's nmt rules)."""
    _REMOVE = set(range(0x01, 0x09)) | {0x0B, 0x0E, 0x0F, 0x7F, 0x8F, 0x9F} | set(range(0x0E, 0x20))
    _SPACE = {0x0009, 0x000A, 0x000C, 0x000D, 0x1680, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2028, 0x2029, 0x2581,
              0xFEFF, 0xFFFD}

    def normalize(self, ns):
        rm = self._REMOVE
        ns.filter(lambda c: ord(c) not in rm)
        sp = self._SPACE
        ns.map(lambda c: ' ' if ord(c) in sp else c)


class Strip(Normalizer):
    def __init__(self, left=True, right=True):
        self.left, self.right = left, right

    def normalize(self, ns):
        ns._strip(self.left, self.right)

    def _json(self):
        return {'type': 'Strip', 'strip_left': self.left, 'strip_right': self.right}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('strip_left', True), j.get('strip_right', True))


class Replace(Normalizer):
    def __init__(self, pattern, content):
        self.pattern, self.content = pattern, content

    def normalize(self, ns):
        ns.replace(self.pattern, self.content)

    def _json(self):
        return {'type': 'Replace', 'pattern': _pattern_json(self.pattern), 'content': self.content}

    @classmethod
    def _from_json(cls, j):
        return cls(_pattern_from_json(j['pattern']), j['content'])


class Prepend(Normalizer):
    def __init__(self, prepend):
        self.prepend = prepend

    def normalize(self, ns):
        ns.prepend(self.prepend)

    def _json(self):
        return {'type': 'Prepend', 'prepend': self.prepend}

    @classmethod
    def _from_json(cls, j):
        return cls(j['prepend'])


class BertNormalizer(Normalizer):
    def __init__(self, clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True):
        self.clean_text, self.handle_chinese_chars = clean_text, handle_chinese_chars
        self.strip_accents, self.lowercase = strip_accents, lowercase

    def normalize(self, ns):
        if self.clean_text:
            def keep(c):
                if c in '\t\n\r':
                    return True
                return not (c == '\0' or c == '\ufffd' or unicodedata.category(c)[0] == 'C')
            ns.filter(keep)
            ns.map(lambda c: ' ' if c in _WS else c)
        if self.handle_chinese_chars and not ns.normalized.isascii():
            ns._per_char(lambda c: f' {c} ' if _is_chinese(ord(c)) else c)
        sa = self.lowercase if self.strip_accents is None else self.strip_accents
        if sa:
            ns.nfd()
            if not ns.normalized.isascii():
                ns.filter(lambda c: unicodedata.category(c) != 'Mn')
        if self.lowercase:
            ns.lowercase()

    def _json(self):
        return {'type': 'BertNormalizer', 'clean_text': self.clean_text, 'handle_chinese_chars': self.handle_chinese_chars,
                'strip_accents': self.strip_accents, 'lowercase': self.lowercase}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('clean_text', True), j.get('handle_chinese_chars', True), j.get('strip_accents'), j.get('lowercase', True))


class ByteLevelNormalizer(Normalizer):
    def normalize(self, ns):
        _byte_level(ns)

    def _json(self):
        return {'type': 'ByteLevel'}

    @classmethod
    def _from_json(cls, j):
        return cls()


class NormalizerSequence(Normalizer):
    def __init__(self, normalizers, _flatten=True):
        self.normalizers = [q for n in normalizers for q in (n.normalizers if _flatten and isinstance(n, NormalizerSequence) else [n])]

    def normalize(self, ns):
        for n in self.normalizers:
            n.normalize(ns)

    def __getitem__(self, i):
        return self.normalizers[i]

    def __len__(self):
        return len(self.normalizers)

    def _json(self):
        return {'type': 'Sequence', 'normalizers': [n._json() for n in self.normalizers]}

    @classmethod
    def _from_json(cls, j):
        return cls([_normalizer_from_json(x) for x in j['normalizers']], False)


class Precompiled(Normalizer):
    """SentencePiece's precompiled character map (a double-array trie of replacement rules), as in T5 and ALBERT."""

    def __init__(self, precompiled_charsmap):
        self.precompiled_charsmap = precompiled_charsmap
        raw = base64.b64decode(precompiled_charsmap) if isinstance(precompiled_charsmap, str) else bytes(precompiled_charsmap)
        size = int.from_bytes(raw[:4], 'little')
        import array
        self._trie = array.array('I')
        self._trie.frombytes(raw[4:4 + size])
        if self._trie.itemsize != 4:
            raise RuntimeError('unsupported platform')
        self._norm = raw[4 + size:]
        self._cache = {}

    def _search(self, key):
        t = self._trie
        if not t:
            return None
        pos = 0
        unit = t[pos]
        pos ^= (unit >> 10) << ((unit & (1 << 9)) >> 6)
        for c in key:
            pos ^= c
            if pos >= len(t):
                return None
            unit = t[pos]
            if (unit & ((1 << 31) | 0xFF)) != c:
                return None
            pos ^= (unit >> 10) << ((unit & (1 << 9)) >> 6)
            if (unit >> 8) & 1:
                return t[pos] & ((1 << 31) - 1)
        return None

    def _transform(self, chunk):
        r = self._cache.get(chunk)
        if r is None:
            idx = self._search(chunk.encode('utf-8'))
            if idx is None:
                r = False
            else:
                end = self._norm.find(b'\0', idx)
                r = self._norm[idx:end if end >= 0 else len(self._norm)].decode('utf-8', 'replace')
            self._cache[chunk] = r
        return r

    def normalize(self, ns):
        s = ns.normalized
        outs = []
        i, n = 0, len(s)
        while i < n:   # graphemes: a base character and the marks that follow it
            j = i + 1
            while j < n and (unicodedata.category(s[j])[0] == 'M' or s[j] in '\u200d\ufe0f\ufe0e'):
                j += 1
            g = s[i:j]
            r = self._transform(g) if len(g.encode('utf-8')) < 6 else False
            if r is not False:
                outs.append((r, list(range(i, j))))
            else:
                for k in range(i, j):
                    rk = self._transform(s[k])
                    outs.append((s[k] if rk is False else rk, [k]))
            i = j
        new_parts, src = [], []
        for r, idx in outs:
            new_parts.append(r)
            src.extend(idx[min(q, len(idx) - 1)] for q in range(len(r)))
        new = ''.join(new_parts)
        if new != s:
            ns._apply(new, src)

    def _json(self):
        return {'type': 'Precompiled', 'precompiled_charsmap': self.precompiled_charsmap}

    @classmethod
    def _from_json(cls, j):
        return cls(j['precompiled_charsmap'])


_NORMALIZERS = {'NFD': NFD, 'NFKD': NFKD, 'NFC': NFC, 'NFKC': NFKC, 'Lowercase': Lowercase, 'StripAccents': StripAccents,
                'Nmt': Nmt, 'Strip': Strip, 'Replace': Replace, 'Prepend': Prepend, 'BertNormalizer': BertNormalizer,
                'ByteLevel': ByteLevelNormalizer, 'Sequence': NormalizerSequence, 'Precompiled': Precompiled}


def _normalizer_from_json(j):
    if j is None:
        return None
    return _NORMALIZERS[j['type']]._from_json(j)


# ============================================================================ pre-tokenizers


class PreTokenizer(_Component):
    def pre_tokenize(self, pts):
        raise NotImplementedError

    def pre_tokenize_str(self, sequence):
        pts = PreTokenizedString(sequence)
        self.pre_tokenize(pts)
        return [(ns.normalized, ns.offsets_original()) for ns, _ in pts.splits]


class _SimplePT(PreTokenizer):
    def _json(self):
        return {'type': type(self).__name__}

    @classmethod
    def _from_json(cls, j):
        return cls()


_WHITESPACE_RX = None


class Whitespace(_SimplePT):
    """Splits on \\w+|[^\\w\\s]+ (word characters, or runs of punctuation)."""

    def pre_tokenize(self, pts):
        global _WHITESPACE_RX
        if _WHITESPACE_RX is None:
            _WHITESPACE_RX = _compile(r'\w+|[^\w\s]+')
        rx = _WHITESPACE_RX
        pts.split(lambda _, ns: _split_ns(ns, rx, 'removed', invert=True))


class WhitespaceSplit(_SimplePT):
    def pre_tokenize(self, pts):
        pts.split(lambda _, ns: _split_ns(ns, _is_ws, 'removed'))


class BertPreTokenizer(_SimplePT):
    def pre_tokenize(self, pts):
        pts.split(lambda _, ns: _split_ns(ns, _is_ws, 'removed'))
        pts.split(lambda _, ns: _split_ns(ns, _is_punc, 'isolated'))


class Punctuation(PreTokenizer):
    def __init__(self, behavior='isolated'):
        self.behavior = _behavior(behavior)

    def pre_tokenize(self, pts):
        pts.split(lambda _, ns: _split_ns(ns, _is_punc, self.behavior))

    def _json(self):
        return {'type': 'Punctuation', 'behavior': _BEHAVIOR_JSON[self.behavior]}

    @classmethod
    def _from_json(cls, j):
        return cls(_from_camel(j.get('behavior', 'Isolated')))


def _from_camel(s):
    return re.sub(r'(?<!^)([A-Z])', r'_\1', s).lower()


class Digits(PreTokenizer):
    def __init__(self, individual_digits=False):
        self.individual_digits = individual_digits

    def pre_tokenize(self, pts):
        beh = 'isolated' if self.individual_digits else 'contiguous'
        pts.split(lambda _, ns: _split_ns(ns, _is_numeric, beh))

    def _json(self):
        return {'type': 'Digits', 'individual_digits': self.individual_digits}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('individual_digits', False))


class CharDelimiterSplit(PreTokenizer):
    def __init__(self, delimiter):
        self.delimiter = delimiter

    def pre_tokenize(self, pts):
        d = self.delimiter
        pts.split(lambda _, ns: _split_ns(ns, lambda c: c == d, 'removed'))

    def _json(self):
        return {'type': 'CharDelimiterSplit', 'delimiter': self.delimiter}

    @classmethod
    def _from_json(cls, j):
        return cls(j['delimiter'])


class Split(PreTokenizer):
    def __init__(self, pattern, behavior, invert=False):
        self.pattern, self.behavior, self.invert = pattern, _behavior(behavior), invert

    def pre_tokenize(self, pts):
        p = self.pattern._rx if isinstance(self.pattern, Regex) else self.pattern
        if isinstance(p, str) and len(p) != 1:
            p = _compile(re.escape(p))
        pts.split(lambda _, ns: _split_ns(ns, p, self.behavior, self.invert))

    def _json(self):
        return {'type': 'Split', 'pattern': _pattern_json(self.pattern), 'behavior': _BEHAVIOR_JSON[self.behavior],
                'invert': self.invert}

    @classmethod
    def _from_json(cls, j):
        return cls(_pattern_from_json(j['pattern']), _from_camel(j['behavior']), j.get('invert', False))


class FixedLength(PreTokenizer):
    def __init__(self, length=5):
        self.length = length

    def pre_tokenize(self, pts):
        L = self.length

        def f(_, ns):
            n = len(ns.normalized)
            return [ns._slice(i, min(n, i + L)) for i in range(0, n, L)] if L else [ns]
        pts.split(f)

    def _json(self):
        return {'type': 'FixedLength', 'length': self.length}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('length', 5))


def _script(c):
    cp = ord(c)
    for name, rs in _SCRIPTS.items():
        for a, b in rs:
            if a <= cp <= b:
                return 'han' if name in ('hiragana', 'katakana') else name
    cat = unicodedata.category(c)
    if cat[0] in 'ZPSC' or cat in ('Nd', 'Lm') or c in _WS:
        return 'any'
    return 'other'


class UnicodeScripts(_SimplePT):
    """Splits where the writing system changes (Hiragana and Katakana count as Han, as in tokenizers)."""

    def pre_tokenize(self, pts):
        def f(_, ns):
            s = ns.normalized
            out, start, last = [], 0, None
            for i, c in enumerate(s):
                sc = 'any' if c == ' ' else _script(c)
                if sc != 'any' and last is not None and last != 'any' and sc != last:
                    out.append(ns._slice(start, i))
                    start = i
                if sc != 'any':
                    last = sc
            out.append(ns._slice(start, len(s)))
            return out
        pts.split(f)


def _byte_level(ns):
    s = ns.normalized
    if s.isascii():
        new = s.translate(_ASCII_BYTE_MAP)
        if new is not s:
            ns.normalized = new
        return
    out, src = [], []
    for i, c in enumerate(s):
        if ord(c) < 128:
            out.append(_BYTE_TRANS[ord(c)])
            src.append(i)
        else:
            bs = c.encode('utf-8', 'surrogatepass')
            out.append(''.join(_BYTE_TRANS[b] for b in bs))
            src.extend([i] * len(bs))
    new = ''.join(out)
    if len(new) == len(s):
        ns.normalized = new
    else:
        ns._apply(new, src)


_ASCII_BYTE_MAP = {b: BYTES_CHAR[b] for b in range(128)}


class ByteLevel(PreTokenizer):
    """GPT-2 byte-level pre-tokenization: optional prefix space, the GPT-2 split regex, then every UTF-8 byte as a character."""

    def __init__(self, add_prefix_space=True, use_regex=True, trim_offsets=True):
        self.add_prefix_space, self.use_regex, self.trim_offsets = add_prefix_space, use_regex, trim_offsets

    @staticmethod
    def alphabet():
        return [BYTES_CHAR[b] for b in range(256)]

    def pre_tokenize(self, pts):
        rx = _compile(GPT2_PATTERN)

        def f(_, ns):
            if self.add_prefix_space and not ns.normalized.startswith(' '):
                ns.prepend(' ')
            return _split_ns(ns, rx, 'isolated') if self.use_regex else [ns]
        pts.split(f)
        pts.normalize(_byte_level)

    # as a decoder / post-processor
    def decode_chain(self, tokens):
        return [_bytes_decode(''.join(tokens))]

    def decode(self, tokens):
        return ''.join(self.decode_chain(tokens))

    def process_encodings(self, encodings, add_special_tokens=True):
        if self.trim_offsets:
            for e in encodings:
                _process_offsets(e, self.add_prefix_space)
                for o in e.overflowing:
                    _process_offsets(o, self.add_prefix_space)
        for i, e in enumerate(encodings):
            e.set_sequence_id(i)
        return encodings

    def num_special_tokens_to_add(self, is_pair):
        return 0

    def process(self, encoding, pair=None, add_special_tokens=True):
        return _process(self, encoding, pair, add_special_tokens)

    def _json(self):
        return {'type': 'ByteLevel', 'add_prefix_space': self.add_prefix_space, 'trim_offsets': self.trim_offsets,
                'use_regex': self.use_regex}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('add_prefix_space', True), j.get('use_regex', True), j.get('trim_offsets', True))


def _bytes_decode(s):
    out = bytearray()
    for c in s:
        b = CHAR_BYTES.get(c)
        if b is None:
            out += c.encode('utf-8')
        else:
            out.append(b)
    return out.decode('utf-8', 'replace')


class Metaspace(PreTokenizer):
    """SentencePiece-style: spaces become the replacement character ('▁'), prepended to the text (always / first / never),
    and the text is split before each replacement character."""

    def __init__(self, replacement='▁', prepend_scheme='always', split=True, add_prefix_space=None):
        if len(replacement) != 1:
            raise ValueError('replacement must be a single character')
        self.replacement = replacement
        if add_prefix_space is not None:
            prepend_scheme = 'always' if add_prefix_space else 'never'
        self.prepend_scheme = str(prepend_scheme).lower()
        self.split = split

    def pre_tokenize(self, pts):
        r = self.replacement

        def f(_, ns):
            ns.replace(' ', r)
            if self.prepend_scheme == 'always':
                if not ns.normalized.startswith(r):
                    ns.prepend(r)
            elif self.prepend_scheme == 'first':
                if not ns.normalized.startswith(r) and ns.offsets_original()[0] == 0:
                    ns.prepend(r)
            return _split_ns(ns, lambda c: c == r, 'merged_with_next') if self.split else [ns]
        pts.split(f)

    def decode_chain(self, tokens):
        r = self.replacement
        out = []
        for i, t in enumerate(tokens):
            if i == 0 and self.prepend_scheme != 'never':
                out.append(t.replace(r, ''))
            else:
                out.append(t.replace(r, ' '))
        return out

    def decode(self, tokens):
        return ''.join(self.decode_chain(tokens))

    def _json(self):
        return {'type': 'Metaspace', 'replacement': self.replacement, 'prepend_scheme': self.prepend_scheme, 'split': self.split}

    @classmethod
    def _from_json(cls, j):
        if 'prepend_scheme' in j:
            ps = j['prepend_scheme']
        else:
            ps = 'always' if j.get('add_prefix_space', True) else 'never'
        return cls(j.get('replacement', j.get('str_rep', '▁')), ps, j.get('split', True))


class PreTokenizerSequence(PreTokenizer):
    def __init__(self, pretokenizers, _flatten=True):
        self.pretokenizers = [q for p in pretokenizers for q in (p.pretokenizers if _flatten and isinstance(p, PreTokenizerSequence) else [p])]

    def pre_tokenize(self, pts):
        for p in self.pretokenizers:
            p.pre_tokenize(pts)

    def __getitem__(self, i):
        return self.pretokenizers[i]

    def __len__(self):
        return len(self.pretokenizers)

    def _json(self):
        return {'type': 'Sequence', 'pretokenizers': [p._json() for p in self.pretokenizers]}

    @classmethod
    def _from_json(cls, j):
        return cls([_pretokenizer_from_json(x) for x in j['pretokenizers']], False)


_PRETOKENIZERS = {'Whitespace': Whitespace, 'WhitespaceSplit': WhitespaceSplit, 'BertPreTokenizer': BertPreTokenizer,
                  'Punctuation': Punctuation, 'Digits': Digits, 'CharDelimiterSplit': CharDelimiterSplit, 'Split': Split,
                  'ByteLevel': ByteLevel, 'Metaspace': Metaspace, 'Sequence': PreTokenizerSequence, 'FixedLength': FixedLength,
                  'UnicodeScripts': UnicodeScripts}


def _pretokenizer_from_json(j):
    if j is None:
        return None
    return _PRETOKENIZERS[j['type']]._from_json(j)


# ============================================================================ models


class Model(_Component):
    def tokenize(self, sequence):
        raise NotImplementedError

    def token_to_id(self, token):
        return self.vocab.get(token)

    def id_to_token(self, i):
        return self._r.get(i)

    def get_vocab(self):
        return dict(self.vocab)

    def get_vocab_size(self):
        return len(self.vocab)

    def _rev(self):
        self._r = {v: k for k, v in self.vocab.items()}

    def save(self, folder, prefix=None):
        name = (prefix + '-' if prefix else '') + 'vocab.json'
        p = os.path.join(folder, name)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        return [p]

    def _ordered_vocab(self):
        return dict(sorted(self.vocab.items(), key=lambda kv: kv[1]))


def _read_vocab(vocab):
    if isinstance(vocab, str):
        with open(vocab, encoding='utf-8') as f:
            return json.load(f)
    return dict(vocab or {})


class BPE(Model):
    def __init__(self, vocab=None, merges=None, cache_capacity=None, dropout=None, unk_token=None,
                 continuing_subword_prefix=None, end_of_word_suffix=None, fuse_unk=False, byte_fallback=False,
                 ignore_merges=False):
        if isinstance(vocab, str) and isinstance(merges, str):
            vocab, merges = BPE.read_file(vocab, merges)
        self.vocab = _read_vocab(vocab)
        self.merges = [tuple(m.split(' ', 1)) if isinstance(m, str) else tuple(m) for m in (merges or [])]
        if dropout is not None and not 0.0 <= float(dropout) <= 1.0:
            raise ValueError('dropout should be between 0 and 1')
        self.dropout = dropout
        self.unk_token = unk_token
        self.continuing_subword_prefix = continuing_subword_prefix
        self.end_of_word_suffix = end_of_word_suffix
        self.fuse_unk = fuse_unk
        self.byte_fallback = byte_fallback
        self.ignore_merges = ignore_merges
        self._cache_cap = 10000 if cache_capacity is None else cache_capacity
        self._build()

    def _build(self):
        self._rev()
        v = self.vocab
        pre = self.continuing_subword_prefix
        plen = len(pre) if pre else 0
        ranks = {}
        for rank, (a, b) in enumerate(self.merges):
            ia, ib = v.get(a), v.get(b)
            if ia is None or ib is None:
                raise ValueError(f'Merge token out of vocabulary: {a if ia is None else b}')
            new = a + (b[plen:] if pre and b.startswith(pre) else b)
            inew = v.get(new)
            if inew is None:
                raise ValueError(f'Merge token out of vocabulary: {new}')
            ranks[(ia, ib)] = (rank, inew)
        self._ranks = ranks
        self._cache = {}

    def __setattr__(self, k, val):
        object.__setattr__(self, k, val)
        if k in ('dropout', 'unk_token', 'fuse_unk', 'byte_fallback', 'ignore_merges', 'continuing_subword_prefix',
                 'end_of_word_suffix') and '_cache' in self.__dict__:
            self._cache = {}

    @staticmethod
    def read_file(vocab, merges):
        with open(vocab, encoding='utf-8') as f:
            v = json.load(f)
        ms = []
        with open(merges, encoding='utf-8') as f:
            for ln in f:
                ln = ln.rstrip('\r\n')
                if not ln or ln.startswith('#version'):
                    continue
                a, _, b = ln.partition(' ')
                ms.append((a, b))
        return v, ms

    @classmethod
    def from_file(cls, vocab, merges, **kw):
        v, m = cls.read_file(vocab, merges)
        return cls(v, m, **kw)

    def _symbols(self, w):
        v = self.vocab
        syms = []   # [id, start, end]
        unk = None
        pre, suf = self.continuing_subword_prefix, self.end_of_word_suffix
        n = len(w)
        for i, c in enumerate(w):
            s = c
            if pre and i:
                s = pre + s
            if suf and i == n - 1:
                s = s + suf
            tid = v.get(s)
            if tid is not None:
                if unk is not None:
                    syms.append(unk)
                    unk = None
                syms.append([tid, i, i + 1])
                continue
            if self.byte_fallback:
                ids = [v.get(f'<0x{b:02X}>') for b in s.encode('utf-8')]
                if all(x is not None for x in ids):
                    syms.extend([x, i, i + 1] for x in ids)
                    continue
            if self.unk_token is not None:
                uid = v.get(self.unk_token)
                if uid is None:
                    raise ValueError(f'Unk token `{self.unk_token}` not found in the vocabulary')
                if unk is not None and self.fuse_unk:
                    unk[2] = i + 1
                else:
                    if unk is not None:
                        syms.append(unk)
                    unk = [uid, i, i + 1]
        if unk is not None:
            syms.append(unk)
        return syms

    def _merge(self, syms):
        ranks = self._ranks
        n = len(syms)
        if n < 2:
            return syms
        drop = self.dropout
        alive = [True] * n
        prv = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        ids = [s[0] for s in syms]
        heap = []
        for i in range(n - 1):
            r = ranks.get((ids[i], ids[i + 1]))
            if r is not None:
                heap.append((r[0], i, r[1]))
        heapq.heapify(heap)
        skip = []
        rnd = random.random
        while heap:
            top = heapq.heappop(heap)
            if drop and rnd() < drop:
                skip.append(top)
                continue
            for s in skip:
                heapq.heappush(heap, s)
            skip.clear()
            _, pos, new_id = top
            if not alive[pos]:
                continue
            j = nxt[pos]
            if j >= n:
                continue
            r = ranks.get((ids[pos], ids[j]))
            if r is None or r[1] != new_id:
                continue
            ids[pos] = new_id
            syms[pos][2] = syms[j][2]
            alive[j] = False
            nxt[pos] = nxt[j]
            if nxt[j] < n:
                prv[nxt[j]] = pos
            p = prv[pos]
            if p >= 0:
                r = ranks.get((ids[p], new_id))
                if r is not None:
                    heapq.heappush(heap, (r[0], p, r[1]))
            q = nxt[pos]
            if q < n:
                r = ranks.get((new_id, ids[q]))
                if r is not None:
                    heapq.heappush(heap, (r[0], pos, r[1]))
        return [[ids[i], syms[i][1], syms[i][2]] for i in range(n) if alive[i]]

    def tokenize(self, sequence):
        if not sequence:
            return []
        use_cache = not self.dropout
        if use_cache:
            hit = self._cache.get(sequence)
            if hit is not None:
                return hit
        if self.ignore_merges and sequence in self.vocab:
            out = [(self.vocab[sequence], sequence, (0, len(sequence)))]
        else:
            r = self._r
            out = [(i, r[i], (a, b)) for i, a, b in self._merge(self._symbols(sequence))]
        if use_cache:
            if len(self._cache) >= self._cache_cap:
                self._cache.clear()
            self._cache[sequence] = out
        return out

    def clear_cache(self):
        self._cache = {}

    def resize_cache(self, capacity):
        self._cache_cap = capacity
        self._cache = {}

    def get_trainer(self):
        return BpeTrainer()

    def save(self, folder, prefix=None):
        out = super().save(folder, prefix)
        p = os.path.join(folder, (prefix + '-' if prefix else '') + 'merges.txt')
        with open(p, 'w', encoding='utf-8') as f:
            f.write('#version: 0.2\n')
            for a, b in self.merges:
                f.write(f'{a} {b}\n')
        return out + [p]

    def _json(self):
        return {'type': 'BPE', 'dropout': self.dropout, 'unk_token': self.unk_token,
                'continuing_subword_prefix': self.continuing_subword_prefix, 'end_of_word_suffix': self.end_of_word_suffix,
                'fuse_unk': self.fuse_unk, 'byte_fallback': self.byte_fallback, 'ignore_merges': self.ignore_merges,
                'vocab': self._ordered_vocab(), 'merges': [list(m) for m in self.merges]}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('vocab') or {}, j.get('merges') or [], dropout=j.get('dropout'), unk_token=j.get('unk_token'),
                   continuing_subword_prefix=j.get('continuing_subword_prefix'), end_of_word_suffix=j.get('end_of_word_suffix'),
                   fuse_unk=j.get('fuse_unk', False), byte_fallback=j.get('byte_fallback', False),
                   ignore_merges=j.get('ignore_merges', False))


class WordPiece(Model):
    def __init__(self, vocab=None, unk_token='[UNK]', max_input_chars_per_word=100, continuing_subword_prefix='##'):
        self.vocab = _read_vocab(vocab)
        self.unk_token = unk_token
        self.max_input_chars_per_word = max_input_chars_per_word
        self.continuing_subword_prefix = continuing_subword_prefix
        self._rev()

    @staticmethod
    def read_file(vocab):
        out = {}
        with open(vocab, encoding='utf-8') as f:
            for i, ln in enumerate(f):
                out[ln.rstrip('\r\n')] = i
        return out

    @classmethod
    def from_file(cls, vocab, **kw):
        return cls(cls.read_file(vocab), **kw)

    def _unk(self, n):
        uid = self.vocab.get(self.unk_token)
        if uid is None:
            raise ValueError('WordPiece error: Missing [UNK] token from the vocabulary')
        return [(uid, self.unk_token, (0, n))]

    def tokenize(self, sequence):
        n = len(sequence)
        if n > self.max_input_chars_per_word:
            return self._unk(n)
        v, pre = self.vocab, self.continuing_subword_prefix
        out, start = [], 0
        while start < n:
            end, cur = n, None
            while start < end:
                sub = sequence[start:end]
                if start > 0:
                    sub = pre + sub
                tid = v.get(sub)
                if tid is not None:
                    cur = (tid, sub, (start, end))
                    break
                end -= 1
            if cur is None:
                return self._unk(n)
            out.append(cur)
            start = end
        return out

    def get_trainer(self):
        return WordPieceTrainer()

    def save(self, folder, prefix=None):
        p = os.path.join(folder, (prefix + '-' if prefix else '') + 'vocab.txt')
        with open(p, 'w', encoding='utf-8') as f:
            for t in self._ordered_vocab():
                f.write(t + '\n')
        return [p]

    def _json(self):
        return {'type': 'WordPiece', 'unk_token': self.unk_token, 'continuing_subword_prefix': self.continuing_subword_prefix,
                'max_input_chars_per_word': self.max_input_chars_per_word, 'vocab': self._ordered_vocab()}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('vocab') or {}, j.get('unk_token', '[UNK]'), j.get('max_input_chars_per_word', 100),
                   j.get('continuing_subword_prefix', '##'))


class WordLevel(Model):
    def __init__(self, vocab=None, unk_token='<unk>'):
        self.vocab = _read_vocab(vocab)
        self.unk_token = unk_token
        self._rev()

    @classmethod
    def from_file(cls, vocab, unk_token='<unk>'):
        return cls(_read_vocab(vocab), unk_token)

    read_file = staticmethod(_read_vocab)

    def tokenize(self, sequence):
        tid = self.vocab.get(sequence)
        if tid is not None:
            return [(tid, sequence, (0, len(sequence)))]
        uid = self.vocab.get(self.unk_token)
        if uid is None:
            raise ValueError('WordLevel error: Missing [UNK] token from the vocabulary')
        return [(uid, self.unk_token, (0, len(sequence)))]

    def get_trainer(self):
        return WordLevelTrainer()

    def _json(self):
        return {'type': 'WordLevel', 'vocab': self._ordered_vocab(), 'unk_token': self.unk_token}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('vocab') or {}, j.get('unk_token', '<unk>'))


_UNK_PENALTY = 10.0


class Unigram(Model):
    """Unigram language model (Kudo 2018): Viterbi segmentation over the pieces' log probabilities."""

    def __init__(self, vocab=None, unk_id=None, byte_fallback=False):
        if vocab is None:
            vocab, unk_id = [('<unk>', 0.0)], 0
        self.pieces = [(str(p), float(s)) for p, s in vocab]
        self.unk_id = unk_id
        self.byte_fallback = byte_fallback
        if unk_id is not None and not 0 <= unk_id < len(self.pieces):
            raise ValueError('Unigram error: unk_id is out of the vocabulary')
        self._build()

    def _build(self):
        self.vocab = {}
        for i, (p, _) in enumerate(self.pieces):
            self.vocab.setdefault(p, i)
        self._r = {i: p for i, (p, _) in enumerate(self.pieces)}
        scores = [s for _, s in self.pieces if not math.isnan(s)]
        self.min_score = min(scores) if scores else 0.0
        self.max_len = max((len(p) for p, _ in self.pieces), default=1)
        # piece -> (id, score) for the lattice; keep the first id of duplicates
        self._lookup = {}
        for i, (p, s) in enumerate(self.pieces):
            if p not in self._lookup:
                self._lookup[p] = (i, s)
        self._cache = {}

    def get_vocab_size(self):
        return len(self.pieces)

    def get_vocab(self):
        return dict(self.vocab)

    def id_to_token(self, i):
        return self.pieces[i][0] if 0 <= i < len(self.pieces) else None

    def _matches(self, s, i):
        """(length, id, score) of the pieces starting at i, shortest first (common-prefix search order)."""
        lk = self._lookup
        out = []
        for L in range(1, min(self.max_len, len(s) - i) + 1):
            hit = lk.get(s[i:i + L])
            if hit is not None:
                out.append((L, hit[0], hit[1]))
        return out

    def _encode(self, s):
        n = len(s)
        unk_score = self.min_score - _UNK_PENALTY
        best = [None] * (n + 1)   # (score, start, id)
        best[0] = (0.0, None, None)
        for i in range(n):
            if best[i] is None:
                continue
            base = best[i][0]
            single = False
            for L, tid, sc in self._matches(s, i):
                cand = sc + base
                t = best[i + L]
                if t is None or t[1] is None or cand > t[0]:
                    best[i + L] = (cand, i, tid)
                if L == 1:
                    single = True
            if not single:
                cand = unk_score + base
                t = best[i + 1]
                if t is None or t[1] is None or cand > t[0]:
                    best[i + 1] = (cand, i, self.unk_id)
        out, tok_unk, end = [], [], n
        while end > 0:
            _, st, tid = best[end]
            if self.unk_id is not None and tid == self.unk_id:
                tok_unk.append(s[st:end])
            else:
                if tok_unk:
                    out.append(''.join(reversed(tok_unk)))
                    tok_unk = []
                out.append(s[st:end])
            end = st
        if tok_unk:
            out.append(''.join(reversed(tok_unk)))
        out.reverse()
        return out

    def encode(self, sequence):
        if not sequence:
            return []
        hit = self._cache.get(sequence)
        if hit is None:
            hit = self._encode(sequence)
            if len(self._cache) > 10000:
                self._cache.clear()
            self._cache[sequence] = hit
        return hit

    def tokenize(self, sequence):
        out, off = [], 0
        for piece in self.encode(sequence):
            L = len(piece)
            tid = self.vocab.get(piece)
            if tid is None:
                if self.byte_fallback:
                    bids = [self.vocab.get(f'<0x{b:02X}>') for b in piece.encode('utf-8')]
                    if all(b is not None for b in bids):
                        out.extend((b, f'<0x{bb:02X}>', (off, off + L)) for b, bb in zip(bids, piece.encode('utf-8')))
                        off += L
                        continue
                if self.unk_id is None:
                    raise ValueError('Unigram error: Encountered an unknown token but `unk_id` is missing')
                tid = self.unk_id
            out.append((tid, piece, (off, off + L)))
            off += L
        return out

    def get_trainer(self):
        return UnigramTrainer()

    def _json(self):
        return {'type': 'Unigram', 'unk_id': self.unk_id, 'vocab': [[p, s] for p, s in self.pieces], 'byte_fallback': self.byte_fallback}

    @classmethod
    def _from_json(cls, j):
        return cls([tuple(x) for x in j.get('vocab') or []] or None, j.get('unk_id'), j.get('byte_fallback', False))

    # -- lattice (training)
    def _lattice(self, s):
        """Nodes of the segmentation lattice: list of (start, length, id, score), in insertion order."""
        nodes = []
        unk_score = self.min_score - _UNK_PENALTY
        for i in range(len(s)):
            single = False
            for L, tid, sc in self._matches(s, i):
                nodes.append((i, L, tid, sc))
                if L == 1:
                    single = True
            if not single:
                nodes.append((i, 1, self.unk_id if self.unk_id is not None else 0, unk_score))
        return nodes


_MODELS = {'BPE': BPE, 'WordPiece': WordPiece, 'WordLevel': WordLevel, 'Unigram': Unigram}


def _model_from_json(j):
    t = j.get('type')
    if t is None:   # old files: guess from the fields
        t = 'Unigram' if isinstance(j.get('vocab'), list) else 'BPE' if 'merges' in j else 'WordPiece' if 'max_input_chars_per_word' in j else 'WordLevel'
    return _MODELS[t]._from_json(j)


# ============================================================================ trainers


def _special_list(tokens):
    return [_as_added(t, True) for t in (tokens or [])]


class Trainer(_Component):
    def _feed(self, iterator, process):
        words = Counter()
        for seq in iterator:
            if isinstance(seq, (list, tuple)):
                for s in seq:
                    words.update(process(s))
            else:
                words.update(process(seq))
        self.words = words


class BpeTrainer(Trainer):
    def __init__(self, vocab_size=30000, min_frequency=0, show_progress=True, special_tokens=None, limit_alphabet=None,
                 initial_alphabet=None, continuing_subword_prefix=None, end_of_word_suffix=None, max_token_length=None,
                 words=None):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.show_progress = show_progress
        self.special_tokens = _special_list(special_tokens)
        self.limit_alphabet = limit_alphabet
        self.initial_alphabet = sorted({c[0] for c in (initial_alphabet or []) if c})
        self.continuing_subword_prefix = continuing_subword_prefix
        self.end_of_word_suffix = end_of_word_suffix
        self.max_token_length = max_token_length
        self.words = Counter(words or {})

    def _json(self):
        return {'type': 'BpeTrainer', 'vocab_size': self.vocab_size, 'min_frequency': self.min_frequency}

    def _train_bpe(self, word_counts):
        w2id, id2w = {}, []

        def add(s):
            if s not in w2id:
                w2id[s] = len(id2w)
                id2w.append(s)
        for t in self.special_tokens:
            add(t.content)
        # alphabet
        alpha = Counter()
        for w, c in word_counts.items():
            for ch in w:
                alpha[ch] += c
        big = 1 << 62
        for ch in self.initial_alphabet:
            alpha[ch] = big
        kept = list(alpha.items())
        if self.limit_alphabet is not None and len(alpha) > self.limit_alphabet:
            kept.sort(key=lambda kv: kv[1])
            kept = kept[len(alpha) - self.limit_alphabet:]
        kept.sort(key=lambda kv: ord(kv[0]))
        for ch, _ in kept:
            add(ch)
        # words as id sequences
        pre, suf = self.continuing_subword_prefix, self.end_of_word_suffix
        words, counts = [], []
        for w, c in word_counts.items():
            ids = []
            n = len(w)
            for i, ch in enumerate(w):
                if ch not in w2id:
                    continue
                s = ch
                if pre and i:
                    s = pre + s
                if suf and i == n - 1:
                    s = s + suf
                add(s)
                ids.append(w2id[s])
            words.append(ids)
            counts.append(c)
        # pair counts
        pair_counts, where = {}, {}
        for wi, ids in enumerate(words):
            c = counts[wi]
            for k in range(len(ids) - 1):
                p = (ids[k], ids[k + 1])
                pair_counts[p] = pair_counts.get(p, 0) + c
                where.setdefault(p, set()).add(wi)
        # max-heap of (count desc, pair asc)
        heap = [(-pair_counts[p], p, pos) for p, pos in where.items() if pair_counts[p] > 0]
        heapq.heapify(heap)
        merges = []
        max_len = self.max_token_length
        plen = len(pre) if pre else 0
        while len(w2id) < self.vocab_size and heap:
            negc, pair, pos = heapq.heappop(heap)
            cur = pair_counts.get(pair, 0)
            if -negc != cur:
                heapq.heappush(heap, (-cur, pair, pos))
                continue
            if cur < 1 or self.min_frequency > cur:
                break
            a, b = id2w[pair[0]], id2w[pair[1]]
            if pre and b.startswith(pre):
                b = b[plen:]
            new = a + b
            if max_len is not None and len(new) > max_len:
                continue
            add(new)
            new_id = w2id[new]
            merges.append(pair)
            # merge in every word that has the pair
            upd = {}
            for wi in pos:
                ids = words[wi]
                c = counts[wi]
                i = 0
                while i < len(ids):
                    if ids[i] == pair[0] and i + 1 < len(ids) and ids[i + 1] == pair[1]:
                        if i > 0:
                            q = (ids[i - 1], pair[0])
                            pair_counts[q] = pair_counts.get(q, 0) - c
                            q = (ids[i - 1], new_id)
                            pair_counts[q] = pair_counts.get(q, 0) + c
                            upd.setdefault(q, set()).add(wi)
                        ids[i:i + 2] = [new_id]
                        if i < len(ids) - 1:
                            q = (pair[1], ids[i + 1])
                            pair_counts[q] = pair_counts.get(q, 0) - c
                            q = (new_id, ids[i + 1])
                            pair_counts[q] = pair_counts.get(q, 0) + c
                            upd.setdefault(q, set()).add(wi)
                    i += 1
            for q, qpos in upd.items():
                cnt = pair_counts[q]
                if cnt > 0:
                    heapq.heappush(heap, (-cnt, q, qpos))
        return w2id, [(id2w[a], id2w[b]) for a, b in merges]

    def train(self, model):
        w2id, merges = self._train_bpe(self.words)
        model.vocab = w2id
        model.merges = merges
        if self.continuing_subword_prefix is not None:
            model.continuing_subword_prefix = self.continuing_subword_prefix
        if self.end_of_word_suffix is not None:
            model.end_of_word_suffix = self.end_of_word_suffix
        model._build()
        return list(self.special_tokens)


class WordPieceTrainer(BpeTrainer):
    def __init__(self, vocab_size=30000, min_frequency=0, show_progress=True, special_tokens=None, limit_alphabet=None,
                 initial_alphabet=None, continuing_subword_prefix='##', end_of_word_suffix=None):
        super().__init__(vocab_size, min_frequency, show_progress, special_tokens, limit_alphabet, initial_alphabet,
                         continuing_subword_prefix, end_of_word_suffix)

    def _json(self):
        return {'type': 'WordPieceTrainer', 'vocab_size': self.vocab_size, 'min_frequency': self.min_frequency}

    def train(self, model):
        w2id, _ = self._train_bpe(self.words)
        model.vocab = w2id
        model.continuing_subword_prefix = self.continuing_subword_prefix or '##'
        model._rev()
        return list(self.special_tokens)


class WordLevelTrainer(Trainer):
    def __init__(self, vocab_size=30000, min_frequency=0, show_progress=True, special_tokens=None):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.show_progress = show_progress
        self.special_tokens = _special_list(special_tokens)
        self.words = Counter()

    def _json(self):
        return {'type': 'WordLevelTrainer', 'vocab_size': self.vocab_size, 'min_frequency': self.min_frequency}

    def train(self, model):
        ordered = sorted(self.words.items(), key=lambda kv: (-kv[1], kv[0]))
        seq = [t.content for t in self.special_tokens] + [w for w, n in ordered if n >= self.min_frequency]
        vocab = {}
        for i, w in enumerate(seq[:self.vocab_size]):
            vocab[w] = i
        model.vocab = vocab
        model._rev()
        return list(self.special_tokens)


def _digamma(x):
    r = 0.0
    while x < 7.0:
        r -= 1.0 / x
        x += 1.0
    x -= 0.5
    xx = 1.0 / x
    xx2 = xx * xx
    xx4 = xx2 * xx2
    return r + math.log(x) + xx2 / 24.0 - 7.0 / 960.0 * xx4 + 31.0 / 8064.0 * xx4 * xx2 - 127.0 / 30720.0 * xx4 * xx4


def _logsumexp(a, b, init):
    if init:
        return b
    hi, lo = (a, b) if a > b else (b, a)
    if hi > lo + 50.0:
        return hi
    return hi + math.log(math.exp(lo - hi) + 1.0)


class UnigramTrainer(Trainer):
    """The SentencePiece unigram trainer: seed pieces from frequent substrings, EM with a Dirichlet-process prior, pruning
    by the loss in likelihood, then the required characters and special tokens."""

    def __init__(self, vocab_size=8000, show_progress=True, special_tokens=None, shrinking_factor=0.75, unk_token=None,
                 max_piece_length=16, n_sub_iterations=2, initial_alphabet=None, seed_size=1_000_000):
        self.vocab_size = vocab_size
        self.show_progress = show_progress
        self.special_tokens = _special_list(special_tokens)
        self.shrinking_factor = shrinking_factor
        self.unk_token = unk_token
        self.max_piece_length = max_piece_length
        self.n_sub_iterations = n_sub_iterations
        self.initial_alphabet = sorted({c[0] for c in (initial_alphabet or []) if c})
        self.seed_size = seed_size
        self.words = Counter()

    def _json(self):
        return {'type': 'UnigramTrainer', 'vocab_size': self.vocab_size}

    def _seed(self, sentences):
        chars = Counter()
        for s, n in sentences:
            for c in s:
                chars[c] += n
        sub = {}   # substring -> [freq, first next char, branching]
        mx = self.max_piece_length
        for s, _ in sentences:
            L = len(s)
            for i in range(L):
                for j in range(i + 2, min(L, i + mx) + 1):
                    t = s[i:j]
                    nx = s[j] if j < L else '\0'
                    e = sub.get(t)
                    if e is None:
                        sub[t] = [1, nx, False]
                    else:
                        e[0] += 1
                        if not e[2] and e[1] != nx:
                            e[2] = True
        cand = [(f * len(t), t) for t, (f, _, br) in sub.items() if f > 1 and br]
        cand.sort(key=lambda x: (-x[0], x[1]))
        seeds = [(c, float(f)) for c, f in sorted(((c, f) for c, f in chars.items()), key=lambda x: (x[1], x[0]), reverse=True)]
        for score, t in cand:
            if len(seeds) >= self.seed_size:
                break
            seeds.append((t, float(score)))
        tot = math.log(sum(s for _, s in seeds))
        return [(p, math.log(s) - tot) for p, s in seeds]

    @staticmethod
    def _marginal(model, s, freq, expected):
        nodes = model._lattice(s)
        n = len(s)
        by_end = [[] for _ in range(n + 1)]
        by_begin = [[] for _ in range(n + 1)]
        for k, (b, L, _, _) in enumerate(nodes):
            by_begin[b].append(k)
            by_end[b + L].append(k)
        alpha = [0.0] * len(nodes)
        beta = [0.0] * len(nodes)
        # forward: alpha[node] = logsumexp over left nodes of alpha[l] + score[l]
        for pos in range(n + 1):
            for k in by_begin[pos] if pos < n else []:
                acc, first = 0.0, True
                for l in by_end[pos]:
                    acc = _logsumexp(acc, alpha[l] + nodes[l][3], first)
                    first = False
                alpha[k] = acc
        # eos alpha
        z, first = 0.0, True
        for l in by_end[n]:
            z = _logsumexp(z, alpha[l] + nodes[l][3], first)
            first = False
        for pos in range(n, 0, -1):
            for k in by_end[pos]:
                if pos == n:
                    beta[k] = 0.0
                    continue
                acc, first = 0.0, True
                for r in by_begin[pos]:
                    acc = _logsumexp(acc, beta[r] + nodes[r][3], first)
                    first = False
                beta[k] = acc
        for k, (_, _, tid, sc) in enumerate(nodes):
            expected[tid] += freq * math.exp(alpha[k] + sc + beta[k] - z)
        return freq * z

    @staticmethod
    def _viterbi(model, s):
        nodes = model._lattice(s)
        n = len(s)
        by_end = [[] for _ in range(n + 1)]
        for k, (b, L, _, _) in enumerate(nodes):
            by_end[b + L].append(k)
        best = [None] * (n + 1)   # (score, node index)
        best[0] = (0.0, -1)
        back = [0.0] * len(nodes)
        order = sorted(range(len(nodes)), key=lambda k: nodes[k][0])
        for k in order:
            b = nodes[k][0]
            if best[b] is None:
                continue
            back[k] = best[b][0] + nodes[k][3]
            e = b + nodes[k][1]
            if best[e] is None or back[k] > best[e][0]:
                best[e] = (back[k], k)
        out, pos = [], n
        while pos > 0 and best[pos] is not None:
            k = best[pos][1]
            out.append(nodes[k][2])
            pos = nodes[k][0]
        out.reverse()
        return out

    @staticmethod
    def _nbest2(model, s):
        """The two best segmentations (lists of ids)."""
        nodes = model._lattice(s)
        n = len(s)
        # k-best DP with k=2: best[pos] = list of (score, node, rank_of_prev)
        best = [[] for _ in range(n + 1)]
        best[0] = [(0.0, -1, -1)]
        for pos in range(n + 1):
            pass
        by_begin = [[] for _ in range(n + 1)]
        for k, (b, L, _, _) in enumerate(nodes):
            by_begin[b].append(k)
        for pos in range(n):
            for k in by_begin[pos]:
                e = pos + nodes[k][1]
                for r, (sc, _, _) in enumerate(best[pos]):
                    best[e].append((sc + nodes[k][3], k, r))
                best[e].sort(key=lambda x: -x[0])
                del best[e][2:]
        paths = []
        for r in range(len(best[n])):
            out, pos, rr = [], n, r
            while pos > 0:
                _, k, pr = best[pos][rr]
                out.append(nodes[k][2])
                pos, rr = nodes[k][0], pr
            out.reverse()
            paths.append(out)
        return paths

    def _prune(self, model, pieces, sentences):
        always = [True] * len(pieces)
        alts = [[] for _ in pieces]
        for i, (tok, _) in enumerate(pieces):
            if i == 0:
                always[i] = False
                continue
            nb = self._nbest2(model, tok)
            if len(nb) == 1:
                always[i] = True
            elif len(nb[0]) >= 2:
                always[i] = False
            elif len(nb[0]) == 1:
                always[i] = True
                alts[i] = list(nb[1])
        vsum = 0.0
        freq = [0.0] * len(pieces)
        inverted = [[] for _ in pieces]
        for si, (s, c) in enumerate(sentences):
            vsum += c
            for tid in self._viterbi(model, s):
                freq[tid] += c
                inverted[tid].append(si)
        total = sum(freq)
        logsum = math.log(total)
        cands = []
        new = [pieces[0]]
        for i, (tok, sc) in enumerate(pieces):
            if i == 0:
                continue
            if freq[i] == 0.0 and not always[i]:
                continue
            if not alts[i]:
                new.append((tok, sc))
                continue
            f = sum(sentences[k][1] for k in inverted[i])
            if f == 0.0:
                continue
            f /= vsum
            lp_sp = math.log(freq[i]) - logsum
            lsum_alt = math.log(total + freq[i] * (len(alts) - 1))
            lp_alt = 0.0
            for a in alts[i]:
                lp_alt += math.log(freq[a] + freq[i]) - lsum_alt
            cands.append((i, f * (lp_sp - lp_alt)))
        desired = self.vocab_size * 11 // 10
        pruned = max(desired, int(len(pieces) * self.shrinking_factor))
        cands.sort(key=lambda x: -x[1])
        for i, _ in cands:
            if len(new) == pruned:
                break
            new.append(pieces[i])
        return new

    def train(self, model):
        sentences = sorted(self.words.items())
        pieces = [('<UNK>', float('nan'))] + self._seed(sentences)
        desired = self.vocab_size * 11 // 10
        cur = None
        while True:
            for _ in range(self.n_sub_iterations):
                cur = Unigram(pieces, 0, False)
                expected = [0.0] * len(pieces)
                for s, c in sentences:
                    self._marginal(cur, s, c, expected)
                new, tot = [], 0.0
                for i, (f, (p, _)) in enumerate(zip(expected, pieces)):
                    if i == 0:
                        new.append((p, float('nan')))
                        continue
                    if f < 0.5:
                        continue
                    new.append((p, f))
                    tot += f
                ls = _digamma(tot)
                pieces = [(p, (_digamma(f) - ls) if i else f) for i, (p, f) in enumerate(new)]
            if len(pieces) <= desired:
                break
            cur = Unigram(pieces, 0, False)
            pieces = self._prune(cur, pieces, sentences)
        cur = Unigram(pieces, 0, False)
        # finalize
        required = sorted({c for s, _ in sentences for c in s} | set(self.initial_alphabet))
        existing = {p: s for p, s in cur.pieces}
        final, inserted, pen = [], {'<UNK>'}, 0.0
        for c in required:
            if c in existing:
                final.append((c, existing[c]))
            else:
                final.append((c, cur.min_score + pen))
                pen += 0.0001
            inserted.add(c)
        unk_id, need_unk = None, False
        if self.unk_token is not None:
            unk_id = next((i for i, t in enumerate(self.special_tokens) if t.content == self.unk_token), None)
            if unk_id is None:
                unk_id, need_unk = 0, True
        target = self.vocab_size - len(self.special_tokens) - (1 if need_unk else 0)
        for p, s in cur.pieces:
            if p in inserted:
                continue
            inserted.add(p)
            final.append((p, 0.0 if math.isnan(s) else s))
            if len(final) == target:
                break
        final.sort(key=lambda x: -x[1])
        specials = [(t.content, 0.0) for t in self.special_tokens]
        if need_unk:
            specials.insert(0, (self.unk_token, 0.0))
        new = Unigram(specials + final, unk_id, model.byte_fallback)
        model.__dict__.update(new.__dict__)
        return list(self.special_tokens)


# ============================================================================ decoders


class Decoder(_Component):
    def decode_chain(self, tokens):
        raise NotImplementedError

    def decode(self, tokens):
        return ''.join(self.decode_chain(list(tokens)))


class ByteLevelDecoder(Decoder):
    def __init__(self, add_prefix_space=True, trim_offsets=True, use_regex=True, **_):
        self.add_prefix_space, self.trim_offsets, self.use_regex = add_prefix_space, trim_offsets, use_regex

    def decode_chain(self, tokens):
        return [_bytes_decode(''.join(tokens))]

    def _json(self):
        return {'type': 'ByteLevel', 'add_prefix_space': self.add_prefix_space, 'trim_offsets': self.trim_offsets,
                'use_regex': self.use_regex}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('add_prefix_space', True), j.get('trim_offsets', True), j.get('use_regex', True))


def _cleanup(s):
    return (s.replace(' .', '.').replace(' ?', '?').replace(' !', '!').replace(' ,', ',').replace(" ' ", "'")
            .replace(" n't", "n't").replace(" 'm", "'m").replace(' do not', " don't").replace(" 's", "'s")
            .replace(" 've", "'ve").replace(" 're", "'re"))


class WordPieceDecoder(Decoder):
    def __init__(self, prefix='##', cleanup=True):
        self.prefix, self.cleanup = prefix, cleanup

    def decode_chain(self, tokens):
        out = []
        for i, t in enumerate(tokens):
            if i:
                if t.startswith(self.prefix):
                    t = t[len(self.prefix):]
                else:
                    t = ' ' + t
            if self.cleanup:
                t = _cleanup(t)
            out.append(t)
        return out

    def _json(self):
        return {'type': 'WordPiece', 'prefix': self.prefix, 'cleanup': self.cleanup}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('prefix', '##'), j.get('cleanup', True))


class MetaspaceDecoder(Metaspace):
    pass


class BPEDecoder(Decoder):
    def __init__(self, suffix='</w>'):
        self.suffix = suffix

    def decode_chain(self, tokens):
        n = len(tokens)
        return [t.replace(self.suffix, '' if i == n - 1 else ' ') for i, t in enumerate(tokens)]

    def _json(self):
        return {'type': 'BPEDecoder', 'suffix': self.suffix}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('suffix', '</w>'))


class Fuse(Decoder):
    def decode_chain(self, tokens):
        return [''.join(tokens)]

    def _json(self):
        return {'type': 'Fuse'}

    @classmethod
    def _from_json(cls, j):
        return cls()


class ReplaceDecoder(Decoder):
    def __init__(self, pattern, content):
        self.pattern, self.content = pattern, content

    def decode_chain(self, tokens):
        if isinstance(self.pattern, Regex):
            rx = self.pattern._rx
            return [rx.sub(lambda _: self.content, t) for t in tokens]
        return [t.replace(self.pattern, self.content) for t in tokens]

    def _json(self):
        return {'type': 'Replace', 'pattern': _pattern_json(self.pattern), 'content': self.content}

    @classmethod
    def _from_json(cls, j):
        return cls(_pattern_from_json(j['pattern']), j['content'])


_BYTE_TOKEN = re.compile(r'<0x([0-9A-Fa-f]{2})>\Z')


class ByteFallback(Decoder):
    def decode_chain(self, tokens):
        out, buf = [], bytearray()

        def flush():
            if buf:
                try:
                    out.append(bytes(buf).decode('utf-8'))
                except UnicodeDecodeError:
                    out.extend(['\ufffd'] * len(buf))
                buf.clear()
        for t in tokens:
            m = _BYTE_TOKEN.match(t) if len(t) == 6 else None
            if m:
                buf.append(int(m.group(1), 16))
            else:
                flush()
                out.append(t)
        flush()
        return out

    def _json(self):
        return {'type': 'ByteFallback'}

    @classmethod
    def _from_json(cls, j):
        return cls()


class StripDecoder(Decoder):
    def __init__(self, content=' ', left=0, right=0):
        self.content, self.left, self.right = content, left, right

    def decode_chain(self, tokens):
        out = []
        for t in tokens:
            a = 0
            while a < len(t) and a < self.left and t[a] == self.content:
                a += 1
            b = 0
            while b < len(t) - a and b < self.right and t[len(t) - 1 - b] == self.content:
                b += 1
            out.append(t[a:len(t) - b])
        return out

    def _json(self):
        return {'type': 'Strip', 'content': self.content, 'start': self.left, 'stop': self.right}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('content', ' '), j.get('start', 0), j.get('stop', 0))


class CTC(Decoder):
    def __init__(self, pad_token='<pad>', word_delimiter_token='|', cleanup=True):
        self.pad_token, self.word_delimiter_token, self.cleanup = pad_token, word_delimiter_token, cleanup

    def decode_chain(self, tokens):
        out, prev = [], object()
        for t in tokens:
            if t == prev:
                continue
            prev = t
            if t == self.pad_token:
                continue
            t = t.replace(self.word_delimiter_token, ' ')
            if self.cleanup:
                t = _cleanup(t)
            out.append(t)
        return out

    def _json(self):
        return {'type': 'CTC', 'pad_token': self.pad_token, 'word_delimiter_token': self.word_delimiter_token, 'cleanup': self.cleanup}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('pad_token', '<pad>'), j.get('word_delimiter_token', '|'), j.get('cleanup', True))


class DecoderSequence(Decoder):
    def __init__(self, decoders):
        self.decoders = list(decoders)

    def decode_chain(self, tokens):
        for d in self.decoders:
            tokens = d.decode_chain(tokens)
        return tokens

    def _json(self):
        return {'type': 'Sequence', 'decoders': [d._json() for d in self.decoders]}

    @classmethod
    def _from_json(cls, j):
        return cls([_decoder_from_json(x) for x in j['decoders']])


_DECODERS = {'ByteLevel': ByteLevelDecoder, 'WordPiece': WordPieceDecoder, 'Metaspace': MetaspaceDecoder, 'BPEDecoder': BPEDecoder,
             'Fuse': Fuse, 'Replace': ReplaceDecoder, 'ByteFallback': ByteFallback, 'Strip': StripDecoder, 'CTC': CTC,
             'Sequence': DecoderSequence}


def _decoder_from_json(j):
    if j is None:
        return None
    return _DECODERS[j['type']]._from_json(j)


# ============================================================================ post-processors


def _process_offsets(e, add_prefix_space):
    sp = BYTES_CHAR[32]
    for i, tok in enumerate(e.tokens):
        a, b = e.offsets[i]
        lead = 0
        while lead < len(tok) and (tok[lead] == sp or tok[lead] in _WS):
            lead += 1
        trail = 0
        while trail < len(tok) and (tok[len(tok) - 1 - trail] == sp or tok[len(tok) - 1 - trail] in _WS):
            trail += 1
        if lead or trail:
            if lead:
                first = i == 0 or a == 0
                if first and add_prefix_space and lead == 1:
                    lead = 0
                a = min(a + lead, b)
            if trail and b >= trail:
                b = max(b - trail, a)
            e.offsets[i] = (a, b)


def _process(proc, encoding, pair, add_special_tokens):
    encs = [encoding] if pair is None else [encoding, pair]
    for i, e in enumerate(encs):
        e.set_sequence_id(i, True)
    encs = proc.process_encodings(encs, add_special_tokens)
    return Encoding.merge(encs, False)


class PostProcessor(_Component):
    def process(self, encoding, pair=None, add_special_tokens=True):
        return _process(self, encoding, pair, add_special_tokens)


def _special_encoding(ids, tokens, type_id):
    n = len(ids)
    return Encoding(ids, [type_id] * n, tokens, [None] * n, [(0, 0)] * n, [1] * n, [1] * n)


class TemplateProcessing(PostProcessor):
    """Templates like "[CLS] $A [SEP]" and "[CLS] $A [SEP] $B:1 [SEP]:1"."""

    def __init__(self, single=None, pair=None, special_tokens=None):
        self.single = self._parse(single if single is not None else '$0')
        self.pair = self._parse(pair if pair is not None else '$A:0 $B:1')
        self.special_tokens = {}
        for st in special_tokens or []:
            if isinstance(st, dict):
                self.special_tokens[st['id']] = {'id': st['id'], 'ids': list(st['ids']), 'tokens': list(st['tokens'])}
            elif isinstance(st, tuple) or isinstance(st, list):
                a, b = st
                if isinstance(a, int):
                    a, b = b, a
                self.special_tokens[a] = {'id': a, 'ids': [b], 'tokens': [a]}
            else:
                raise ValueError('special_tokens must be (token, id) tuples or dicts')
        for piece in self.single + self.pair:
            if 'SpecialToken' in piece and piece['SpecialToken']['id'] not in self.special_tokens:
                raise ValueError(f"Missing SpecialToken(s) with id(s) `{piece['SpecialToken']['id']}`")

    @staticmethod
    def _parse(t):
        if isinstance(t, str):
            t = t.split()
        out = []
        for p in t:
            if isinstance(p, dict):
                out.append(p)
                continue
            name, _, tid = p.partition(':')
            tid = int(tid) if tid else 0
            if name.startswith('$'):
                seq = name[1:]
                if seq in ('', 'A', 'a'):
                    seq = 'A'
                elif seq in ('B', 'b'):
                    seq = 'B'
                elif seq.isdigit():
                    tid, seq = int(seq) if not _ else tid, 'A'
                out.append({'Sequence': {'id': seq, 'type_id': tid}})
            else:
                out.append({'SpecialToken': {'id': name, 'type_id': tid}})
        return out

    def num_special_tokens_to_add(self, is_pair):
        t = self.pair if is_pair else self.single
        return sum(len(self.special_tokens[p['SpecialToken']['id']]['ids']) for p in t if 'SpecialToken' in p)

    def process_encodings(self, encodings, add_special_tokens=True):
        t = self.pair if len(encodings) == 2 else self.single
        out = []
        for p in t:
            if 'Sequence' in p:
                i = 0 if p['Sequence']['id'] == 'A' else 1
                e = encodings[i]
                e._set_type_ids(p['Sequence']['type_id'])
                e.set_sequence_id(i, True)
                out.append(e._copy())
            elif add_special_tokens:
                st = self.special_tokens[p['SpecialToken']['id']]
                out.append(_special_encoding(st['ids'], st['tokens'], p['SpecialToken']['type_id']))
        return out

    def _json(self):
        return {'type': 'TemplateProcessing', 'single': self.single, 'pair': self.pair, 'special_tokens': self.special_tokens}

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('single'), j.get('pair'), list((j.get('special_tokens') or {}).values()))


class BertProcessing(PostProcessor):
    def __init__(self, sep, cls):
        self.sep, self.cls = tuple(sep), tuple(cls)

    def num_special_tokens_to_add(self, is_pair):
        return 3 if is_pair else 2

    def process_encodings(self, encodings, add_special_tokens=True):
        if not add_special_tokens:
            return encodings
        out = []
        for i, e in enumerate(encodings):
            n = len(e.ids)
            if i == 0:
                ne = Encoding([self.cls[1]] + e.ids + [self.sep[1]], [0] + e.type_ids + [0], [self.cls[0]] + e.tokens + [self.sep[0]],
                              [None] + e.words + [None], [(0, 0)] + e.offsets + [(0, 0)], [1] + [0] * n + [1], [1] * (n + 2),
                              ranges={0: (1, n + 1)})
            else:
                ne = Encoding(e.ids + [self.sep[1]], e.type_ids + [1], e.tokens + [self.sep[0]], e.words + [None],
                              e.offsets + [(0, 0)], [0] * n + [1], [1] * (n + 1), ranges={1: (0, n)})
            ne.overflowing = [self.process_encodings([o] if i == 0 else [Encoding(), o], True)[i] for o in e.overflowing]
            out.append(ne)
        return out

    def _json(self):
        return {'type': 'BertProcessing', 'sep': list(self.sep), 'cls': list(self.cls)}

    @classmethod
    def _from_json(cls, j):
        return cls(j['sep'], j['cls'])


class RobertaProcessing(PostProcessor):
    def __init__(self, sep, cls, trim_offsets=True, add_prefix_space=True):
        self.sep, self.cls, self.trim_offsets, self.add_prefix_space = tuple(sep), tuple(cls), trim_offsets, add_prefix_space

    def num_special_tokens_to_add(self, is_pair):
        return 4 if is_pair else 2

    def process_encodings(self, encodings, add_special_tokens=True):
        if self.trim_offsets:
            for e in encodings:
                _process_offsets(e, self.add_prefix_space)
                for o in e.overflowing:
                    _process_offsets(o, self.add_prefix_space)
        for e in encodings:
            e._set_type_ids(0)
        if not add_special_tokens:
            return encodings
        out = []
        for i, e in enumerate(encodings):
            n = len(e.ids)
            if i == 0:
                ne = Encoding([self.cls[1]] + e.ids + [self.sep[1]], [0] * (n + 2), [self.cls[0]] + e.tokens + [self.sep[0]],
                              [None] + e.words + [None], [(0, 0)] + e.offsets + [(0, 0)], [1] + [0] * n + [1], [1] * (n + 2),
                              ranges={0: (1, n + 1)})
            else:
                ne = Encoding([self.sep[1]] + e.ids + [self.sep[1]], [0] * (n + 2), [self.sep[0]] + e.tokens + [self.sep[0]],
                              [None] + e.words + [None], [(0, 0)] + e.offsets + [(0, 0)], [1] + [0] * n + [1], [1] * (n + 2),
                              ranges={1: (1, n + 1)})
            ne.overflowing = [self._wrap(o, i) for o in e.overflowing]
            out.append(ne)
        return out

    def _wrap(self, e, i):
        tr, self.trim_offsets = self.trim_offsets, False
        try:
            return self.process_encodings([e] if i == 0 else [Encoding(), e], True)[i]
        finally:
            self.trim_offsets = tr

    def _json(self):
        return {'type': 'RobertaProcessing', 'sep': list(self.sep), 'cls': list(self.cls), 'trim_offsets': self.trim_offsets,
                'add_prefix_space': self.add_prefix_space}

    @classmethod
    def _from_json(cls, j):
        return cls(j['sep'], j['cls'], j.get('trim_offsets', True), j.get('add_prefix_space', True))


class ByteLevelProcessor(ByteLevel):
    def __init__(self, trim_offsets=True, add_prefix_space=True, use_regex=True):
        super().__init__(add_prefix_space, use_regex, trim_offsets)

    @classmethod
    def _from_json(cls, j):
        return cls(j.get('trim_offsets', True), j.get('add_prefix_space', True), j.get('use_regex', True))


class ProcessorSequence(PostProcessor):
    def __init__(self, processors):
        self.processors = list(processors)

    def num_special_tokens_to_add(self, is_pair):
        return sum(p.num_special_tokens_to_add(is_pair) for p in self.processors)

    def process_encodings(self, encodings, add_special_tokens=True):
        for p in self.processors:
            encodings = p.process_encodings(encodings, add_special_tokens)
        return encodings

    def _json(self):
        return {'type': 'Sequence', 'processors': [p._json() for p in self.processors]}

    @classmethod
    def _from_json(cls, j):
        return cls([_processor_from_json(x) for x in j['processors']])


_PROCESSORS = {'TemplateProcessing': TemplateProcessing, 'BertProcessing': BertProcessing, 'RobertaProcessing': RobertaProcessing,
               'ByteLevel': ByteLevelProcessor, 'Sequence': ProcessorSequence}


def _processor_from_json(j):
    if j is None:
        return None
    return _PROCESSORS[j['type']]._from_json(j)


# ============================================================================ tokenizer


_STRATEGY = {'longest_first': 'LongestFirst', 'only_first': 'OnlyFirst', 'only_second': 'OnlySecond'}


class Tokenizer:
    def __init__(self, model):
        self._model = model
        self._normalizer = None
        self._pre_tokenizer = None
        self.post_processor = None
        self.decoder = None
        self._added = _AddedVocabulary()
        self._truncation = None
        self._padding = None

    # -- components
    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, m):
        self._model = m
        self._added.refresh(m, self._normalizer)

    @property
    def normalizer(self):
        return self._normalizer

    @normalizer.setter
    def normalizer(self, n):
        self._normalizer = n
        self._added.refresh(self._model, n)

    @property
    def pre_tokenizer(self):
        return self._pre_tokenizer

    @pre_tokenizer.setter
    def pre_tokenizer(self, p):
        self._pre_tokenizer = p

    @property
    def encode_special_tokens(self):
        return self._added.encode_special_tokens

    @encode_special_tokens.setter
    def encode_special_tokens(self, v):
        self._added.encode_special_tokens = bool(v)

    # -- vocabulary
    def get_vocab(self, with_added_tokens=True):
        v = self._model.get_vocab()
        if with_added_tokens:
            v.update(self._added.map)
        return v

    def get_vocab_size(self, with_added_tokens=True):
        return len(self.get_vocab(True)) if with_added_tokens else self._model.get_vocab_size()

    def get_added_tokens_decoder(self):
        return dict(sorted(self._added.map_r.items()))

    def token_to_id(self, token):
        return self._added.token_to_id(token, self._model)

    def id_to_token(self, id):
        return self._added.id_to_token(id, self._model)

    def add_tokens(self, tokens):
        return self._added.add_tokens([_as_added(t, False) for t in tokens], self._model, self._normalizer)

    def add_special_tokens(self, tokens):
        return self._added.add_tokens([_as_added(t, True) for t in tokens], self._model, self._normalizer)

    # -- truncation / padding
    def enable_truncation(self, max_length, stride=0, strategy='longest_first', direction='right'):
        if strategy not in _STRATEGY:
            raise ValueError('Unknown `strategy`')
        self._truncation = {'max_length': int(max_length), 'stride': int(stride), 'strategy': strategy, 'direction': direction}

    def no_truncation(self):
        self._truncation = None

    @property
    def truncation(self):
        return dict(self._truncation) if self._truncation else None

    def enable_padding(self, direction='right', pad_id=0, pad_type_id=0, pad_token='[PAD]', length=None, pad_to_multiple_of=None):
        self._padding = {'length': length, 'pad_to_multiple_of': pad_to_multiple_of, 'pad_id': pad_id, 'pad_token': pad_token,
                         'pad_type_id': pad_type_id, 'direction': direction}

    def no_padding(self):
        self._padding = None

    @property
    def padding(self):
        return dict(self._padding) if self._padding else None

    def num_special_tokens_to_add(self, is_pair):
        return self.post_processor.num_special_tokens_to_add(is_pair) if self.post_processor is not None else 0

    # -- encoding
    def _encode_single(self, sequence, type_id, word_idx=None):
        pts = self._added.extract_and_normalize(self._normalizer, sequence, self._model)
        if self._pre_tokenizer is not None:
            self._pre_tokenizer.pre_tokenize(pts)
        pts.tokenize(self._model.tokenize)
        return pts.to_encoding(word_idx, type_id)

    def _encode_input(self, seq, type_id, is_pretokenized):
        if is_pretokenized:
            if isinstance(seq, str):
                raise TypeError('is_pretokenized=True expects a list of words')
            return Encoding.merge([self._encode_single(w, type_id, i) for i, w in enumerate(seq)], False)
        if not isinstance(seq, str):
            raise TypeError('TextInputSequence must be str')
        return self._encode_single(seq, type_id)

    def _truncate(self, enc, pair, params):
        ml = params['max_length']
        stride, direction = params['stride'], params['direction']
        if ml == 0:
            enc.truncate(0, stride, direction)
            if pair is not None:
                pair.truncate(0, stride, direction)
            return enc, pair
        total = len(enc) + (len(pair) if pair is not None else 0)
        if total <= ml:
            return enc, pair
        to_remove = total - ml
        if params['strategy'] == 'longest_first':
            if pair is not None:
                n1, n2 = len(enc), len(pair)
                swap = n1 > n2
                if swap:
                    n1, n2 = n2, n1
                n2 = n1 if n1 > ml else max(n1, ml - n1)
                if n1 + n2 > ml:
                    n1 = ml // 2
                    n2 = n1 + ml % 2
                if swap:
                    n1, n2 = n2, n1
                enc.truncate(n1, stride, direction)
                pair.truncate(n2, stride, direction)
            else:
                enc.truncate(total - to_remove, stride, direction)
        else:
            target = enc if params['strategy'] == 'only_first' else pair
            if target is None:
                raise ValueError('Truncation error: Second sequence not provided')
            if len(target) > to_remove:
                target.truncate(len(target) - to_remove, stride, direction)
            else:
                raise ValueError('Truncation error: Sequence to truncate too short to respect the provided max_length')
        return enc, pair

    def post_process(self, encoding, pair=None, add_special_tokens=True):
        if self._truncation:
            n_added = self.num_special_tokens_to_add(pair is not None)
            params = self._truncation
            if add_special_tokens and n_added:
                params = dict(params, max_length=max(0, params['max_length'] - n_added))
            encoding, pair = self._truncate(encoding, pair, params)
        if self.post_processor is not None:
            out = self.post_processor.process(encoding, pair, add_special_tokens)
        elif pair is None:
            out = encoding
        else:
            encoding.set_sequence_id(0)
            pair.set_sequence_id(1)
            out = Encoding.merge([encoding, pair], False)
        if self._padding:
            self._pad([out])
        return out

    def _pad(self, encs):
        p = self._padding
        if not encs:
            return
        L = p['length'] if p['length'] is not None else max(len(e) for e in encs)
        m = p['pad_to_multiple_of']
        if m and L % m:
            L += m - L % m
        for e in encs:
            e.pad(L, p['direction'], p['pad_id'], p['pad_type_id'], p['pad_token'])

    def encode(self, sequence, pair=None, is_pretokenized=False, add_special_tokens=True):
        enc = self._encode_input(sequence, 0, is_pretokenized)
        penc = None if pair is None else self._encode_input(pair, 1, is_pretokenized)
        return self.post_process(enc, penc, add_special_tokens)

    def encode_batch(self, input, is_pretokenized=False, add_special_tokens=True):
        out = []
        padding, self._padding = self._padding, None
        try:
            for item in input:
                if isinstance(item, (tuple, list)) and not is_pretokenized and len(item) == 2:
                    out.append(self.encode(item[0], item[1], False, add_special_tokens))
                elif isinstance(item, (tuple, list)) and is_pretokenized and len(item) == 2 and not isinstance(item[0], str):
                    out.append(self.encode(item[0], item[1], True, add_special_tokens))
                else:
                    out.append(self.encode(item, None, is_pretokenized, add_special_tokens))
        finally:
            self._padding = padding
        if padding:
            self._pad(out)
        return out

    encode_batch_fast = encode_batch

    def decode(self, ids, skip_special_tokens=True):
        toks = []
        for i in ids:
            i = int(i)
            c = self._added.id_to_token(i, self._model)
            if c is None:
                continue
            if skip_special_tokens and c in self._added.special_set:
                continue
            toks.append(c)
        if self.decoder is not None:
            return self.decoder.decode(toks)
        return ' '.join(toks)

    def decode_batch(self, sequences, skip_special_tokens=True):
        return [self.decode(s, skip_special_tokens) for s in sequences]

    # -- training
    def _train_process(self, seq):
        ns = NormalizedString(seq, _track=False)
        if self._normalizer is not None:
            self._normalizer.normalize(ns)
        pts = PreTokenizedString(ns)
        if self._pre_tokenizer is not None:
            self._pre_tokenizer.pre_tokenize(pts)
        return [s.normalized for s, _ in pts.splits]

    def train_from_iterator(self, iterator, trainer=None, length=None):
        trainer = trainer or self._model.get_trainer()
        trainer._feed(iterator, self._train_process)
        specials = trainer.train(self._model)
        self._added.refresh(self._model, self._normalizer)
        self.add_special_tokens(specials)

    def train(self, files, trainer=None):
        if isinstance(files, str):
            files = [files]

        def lines():
            for fn in files:
                with open(fn, encoding='utf-8', newline='') as f:
                    yield from f
        self.train_from_iterator(lines(), trainer)

    # -- serialization
    def _json(self):
        tr = None
        if self._truncation:
            t = self._truncation
            tr = {'direction': t['direction'].capitalize(), 'max_length': t['max_length'], 'strategy': _STRATEGY[t['strategy']],
                  'stride': t['stride']}
        pd = None
        if self._padding:
            p = self._padding
            pd = {'strategy': {'Fixed': p['length']} if p['length'] is not None else 'BatchLongest',
                  'direction': p['direction'].capitalize(), 'pad_to_multiple_of': p['pad_to_multiple_of'], 'pad_id': p['pad_id'],
                  'pad_type_id': p['pad_type_id'], 'pad_token': p['pad_token']}
        added = [t._json(i) for i, t in sorted(self._added.map_r.items())]
        return {'version': '1.0', 'truncation': tr, 'padding': pd, 'added_tokens': added,
                'normalizer': self._normalizer._json() if self._normalizer is not None else None,
                'pre_tokenizer': self._pre_tokenizer._json() if self._pre_tokenizer is not None else None,
                'post_processor': self.post_processor._json() if self.post_processor is not None else None,
                'decoder': self.decoder._json() if self.decoder is not None else None,
                'model': self._model._json()}

    def to_str(self, pretty=False):
        return json.dumps(self._json(), ensure_ascii=False, indent=2 if pretty else None, separators=None if pretty else (',', ':'))

    def save(self, path, pretty=True):
        with open(path, 'w', encoding='utf-8') as f:
            f.write(self.to_str(pretty))

    @classmethod
    def from_str(cls, json_str):
        j = json.loads(json_str)
        tok = cls(_model_from_json(j['model']))
        tok._normalizer = _normalizer_from_json(j.get('normalizer'))
        tok._pre_tokenizer = _pretokenizer_from_json(j.get('pre_tokenizer'))
        tok.post_processor = _processor_from_json(j.get('post_processor'))
        tok.decoder = _decoder_from_json(j.get('decoder'))
        tr = j.get('truncation')
        if tr:
            tok._truncation = {'max_length': tr['max_length'], 'stride': tr.get('stride', 0),
                               'strategy': _from_camel(tr.get('strategy', 'LongestFirst')),
                               'direction': str(tr.get('direction', 'Right')).lower()}
        pd = j.get('padding')
        if pd:
            st = pd.get('strategy')
            tok._padding = {'length': st['Fixed'] if isinstance(st, dict) else None, 'pad_to_multiple_of': pd.get('pad_to_multiple_of'),
                            'pad_id': pd.get('pad_id', 0), 'pad_token': pd.get('pad_token', '[PAD]'),
                            'pad_type_id': pd.get('pad_type_id', 0), 'direction': str(pd.get('direction', 'Right')).lower()}
        av = tok._added
        for t in j.get('added_tokens') or []:
            at = AddedToken(t['content'], t.get('single_word', False), t.get('lstrip', False), t.get('rstrip', False),
                            t.get('normalized', not t.get('special', False)), t.get('special', False))
            av.map[at.content] = t['id']
            av.map_r[t['id']] = at
            if at.special:
                if at.content not in av.special_set:
                    av.special.append(at)
                    av.special_set.add(at.content)
            else:
                av.added.append(at)
        av.refresh(tok._model, tok._normalizer)
        return tok

    @classmethod
    def from_file(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls.from_str(f.read())

    @classmethod
    def from_buffer(cls, buffer):
        return cls.from_str(bytes(buffer).decode('utf-8'))

    @classmethod
    def from_pretrained(cls, identifier, revision='main', token=None, auth_token=None):
        """tokenizer.json of a Hugging Face Hub repository (cached under HF_HOME)."""
        from ..hub import hf_hub_download
        return cls.from_file(hf_hub_download(identifier, 'tokenizer.json', revision=revision, token=token or auth_token))

    def __getstate__(self):
        return {'json': self.to_str()}

    def __setstate__(self, s):
        self.__dict__.update(Tokenizer.from_str(s['json']).__dict__)

    def __repr__(self):
        return f'Tokenizer(vocab_size={self.get_vocab_size()}, model={type(self._model).__name__})'
