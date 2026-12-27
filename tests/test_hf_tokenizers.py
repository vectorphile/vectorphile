"""vectorphile.tokenizers: the Hugging Face `tokenizers`-compatible API. Expected values come from tokenizers 0.23."""
import json

import pytest

from vectorphile.tokenizers import (AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors,
                                    trainers)

TEXTS = ['Hello world, hello there!', 'the world is big']


def _bpe_hello():
    tok = Tokenizer(models.BPE(unk_token='[UNK]'))
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(TEXTS, trainer=trainers.BpeTrainer(vocab_size=60, special_tokens=['[PAD]', '[UNK]']))
    return tok


def test_bpe_training_matches_tokenizers():
    tok = _bpe_hello()
    m = json.loads(tok.to_str())['model']
    assert list(m['vocab'])[:16] == ['[PAD]', '[UNK]', '!', ',', 'b', 'd', 'e', 'g', 'h', 'i', 'l', 'o', 'r', 's', 't', 'w']
    assert m['merges'][:9] == [['h', 'e'], ['l', 'd'], ['l', 'l'], ['o', 'r'], ['t', 'he'], ['w', 'or'], ['he', 'll'], ['wor', 'ld'],
                               ['hell', 'o']]
    e = tok.encode('Hello, World!')
    assert e.ids == [24, 3, 23, 2]
    assert e.tokens == ['hello', ',', 'world', '!']
    assert e.offsets == [(0, 5), (5, 6), (7, 12), (12, 13)]
    assert e.word_ids == [0, 1, 2, 3]
    assert tok.decode(e.ids) == 'hello , world !'


def test_json_round_trip_and_pickle(tmp_path):
    import pickle
    tok = _bpe_hello()
    tok.post_processor = processors.TemplateProcessing(single='[PAD] $A [UNK]', pair='[PAD] $A [UNK] $B:1 [UNK]:1',
                                                       special_tokens=[('[PAD]', 0), ('[UNK]', 1)])
    p = tmp_path / 'tokenizer.json'
    tok.save(str(p))
    tok2 = Tokenizer.from_file(str(p))
    assert tok2.to_str() == tok.to_str()
    tok3 = pickle.loads(pickle.dumps(tok))
    assert tok3.encode('hello there', 'big world').ids == tok.encode('hello there', 'big world').ids


def test_template_pair_type_ids_and_sequence_ids():
    tok = _bpe_hello()
    tok.post_processor = processors.TemplateProcessing(single='[PAD] $A [UNK]', pair='[PAD] $A [UNK] $B:1 [UNK]:1',
                                                       special_tokens=[('[PAD]', 0), ('[UNK]', 1)])
    e = tok.encode('hello', 'world')
    assert e.tokens == ['[PAD]', 'hello', '[UNK]', 'world', '[UNK]']
    assert e.type_ids == [0, 0, 0, 1, 1]
    assert e.special_tokens_mask == [1, 0, 1, 0, 1]
    assert e.sequence_ids == [None, 0, None, 1, None]
    assert tok.num_special_tokens_to_add(True) == 3


def test_truncation_padding_overflow():
    tok = _bpe_hello()
    tok.enable_truncation(3, stride=1)
    tok.enable_padding(pad_id=0, pad_token='[PAD]')
    out = tok.encode_batch(['hello world hello there', 'big'])
    assert out[0].ids == [24, 23, 24]
    assert [o.ids for o in out[0].overflowing] == [[24, 28, 0]]   # overflowing parts are padded too
    assert out[1].ids == [29, 0, 0]
    assert out[1].attention_mask == [1, 0, 0]


def test_byte_level_is_lossless():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(TEXTS * 20, trainer=trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    for s in ['Héllo wörld 😀 数字', '  spaces\tand\nlines  ', '']:
        e = tok.encode(s)
        assert tok.decode(e.ids) == s
        assert all(0 <= a <= b <= len(s) for a, b in e.offsets)


def test_gpt4_split_regex_unicode_classes():
    pt = pre_tokenizers.Split(Regex(r"(?i:'s|'t)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+(?!\S)|\s+"), 'isolated')
    pieces = [p for p, _ in pt.pre_tokenize_str("It's 12345 café!")]
    assert ''.join(pieces) == "It's 12345 café!"
    assert '123' in pieces and '45' in pieces and ' café' in pieces


def test_wordpiece_and_bert_normalizer():
    vocab = {'[UNK]': 0, '[CLS]': 1, '[SEP]': 2, 'un': 3, '##aff': 4, '##able': 5, 'hello': 6, ',': 7}
    tok = Tokenizer(models.WordPiece(vocab, unk_token='[UNK]'))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.BertProcessing(('[SEP]', 2), ('[CLS]', 1))
    tok.decoder = decoders.WordPiece()
    e = tok.encode('Héllo, UNAFFABLE xyz')
    assert e.tokens == ['[CLS]', 'hello', ',', 'un', '##aff', '##able', '[UNK]', '[SEP]']
    assert e.offsets[1:7] == [(0, 5), (5, 6), (7, 9), (9, 12), (12, 16), (17, 20)]
    assert tok.decode(e.ids) == '[CLS] hello, unaffable [UNK] [SEP]'   # not registered as special tokens: kept
    tok.add_special_tokens(['[CLS]', '[SEP]'])
    assert tok.decode(tok.encode('Héllo, UNAFFABLE').ids) == 'hello, unaffable'


def test_unigram_train_and_encode():
    tok = Tokenizer(models.Unigram())
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    corpus = ['the cat sat on the mat', 'the dog sat on the log', 'a cat and a dog'] * 30
    tok.train_from_iterator(corpus, trainer=trainers.UnigramTrainer(vocab_size=40, special_tokens=['<unk>'], unk_token='<unk>'))
    assert tok.get_vocab_size() <= 40
    e = tok.encode('the cat sat')
    assert tok.decode(e.ids) == 'the cat sat'
    assert tok.token_to_id('<unk>') == 0


def test_added_tokens_split_before_model():
    tok = _bpe_hello()
    tok.add_special_tokens([AddedToken('<sep>', lstrip=True)])
    e = tok.encode('hello   <sep>world')
    assert e.tokens == ['hello', '   <sep>', 'world']
    assert tok.decode(e.ids) == 'hello world'
    assert tok.decode(e.ids, skip_special_tokens=False) == 'hello <sep> world'


def test_byte_fallback_and_sentencepiece_decoders():
    vocab = {'<unk>': 0, '▁hi': 1, '▁': 2}
    vocab.update({f'<0x{b:02X}>': 3 + b for b in range(256)})
    tok = Tokenizer(models.BPE(vocab, [], unk_token='<unk>', byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme='first')
    tok.decoder = decoders.Sequence([decoders.Replace('▁', ' '), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(' ', 1, 0)])
    e = tok.encode('hi é')
    assert e.tokens[-2:] == ['<0xC3>', '<0xA9>']
    assert tok.decode(e.ids) == 'hi é'
