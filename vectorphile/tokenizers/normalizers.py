"""Normalizers (tokenizers.normalizers)."""
from .hf import (Normalizer, NFD, NFKD, NFC, NFKC, Lowercase, StripAccents, Nmt, Strip, Replace, Prepend, BertNormalizer,
                 Precompiled, ByteLevelNormalizer as ByteLevel, NormalizerSequence as Sequence)

__all__ = ['Normalizer', 'NFD', 'NFKD', 'NFC', 'NFKC', 'Lowercase', 'StripAccents', 'Nmt', 'Strip', 'Replace', 'Prepend',
           'BertNormalizer', 'Precompiled', 'ByteLevel', 'Sequence', 'unicode_normalizer_from_str']


def unicode_normalizer_from_str(normalizer):
    return {'nfc': NFC, 'nfd': NFD, 'nfkc': NFKC, 'nfkd': NFKD}[normalizer.lower()]()
