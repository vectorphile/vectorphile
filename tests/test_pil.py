"""vectorphile.PIL on hand-made files (pixel equality with Pillow is checked where Pillow is installed)."""
import base64
import hashlib
import io
import struct
import zlib

import pytest

import vectorphile.numpy as vnp
from vectorphile._core import _vp_img as C
from vectorphile.PIL import Image

RGB = bytes(range(6 * 4 * 3))


def reopen(im, fmt):
    b = io.BytesIO()
    im.save(b, fmt)
    return Image.open(io.BytesIO(b.getvalue()))


@pytest.mark.parametrize('mode,ch', [('L', 1), ('LA', 2), ('RGB', 3), ('RGBA', 4), ('I;16', 2)])
def test_png_round_trip(mode, ch):
    im = Image.frombytes(mode, (6, 4), bytes((i * 37) % 256 for i in range(24 * ch)))
    back = reopen(im, 'PNG')
    assert (back.mode, back.size, back.tobytes(), back.format) == (mode, (6, 4), im.tobytes(), 'PNG')


def test_bmp_round_trip_and_arrays():
    im = Image.frombytes('RGB', (6, 4), RGB)
    assert reopen(im, 'BMP').tobytes() == RGB
    a = vnp.asarray(im)
    assert a.shape == (4, 6, 3) and str(a.dtype) == 'uint8' and Image.fromarray(a) == im
    assert Image.fromarray(a[:, ::2]).size == (3, 4)                        # a strided view
    with pytest.raises(TypeError):
        Image.fromarray(vnp.zeros((2, 2)))


def test_convert_resize_transpose():
    im = Image.frombytes('RGB', (6, 4), RGB)
    assert im.convert('L').tobytes()[0] == (1 * 38470 + 2 * 7471 + 32768) >> 16
    assert im.convert('RGBA').convert('RGB') == im
    assert Image.new('RGB', (9, 9), (1, 2, 3)).resize((4, 5)).getdata() == [(1, 2, 3)] * 20      # a flat image stays flat
    assert Image.frombytes('L', (2, 1), b'\x00\xff').resize((4, 2), 0).tobytes() == b'\0\0\xff\xff' * 2
    assert im.transpose(2).transpose(4) == im and im.transpose(5).transpose(5) == im and im.rotate(180) == im.transpose(3)
    assert im.crop((-1, 0, 2, 1)).tobytes() == b'\0\0\0' + RGB[:6]


def test_gif_lzw_and_junk():
    gif = b'GIF89a\x02\x00\x02\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff,\x00\x00\x00\x00\x02\x00\x02\x00\x00\x02\x03\x44\x02\x05\x00;'
    assert Image.open(io.BytesIO(gif)).size == (2, 2)
    for bad in (b'', b'\xff\xd8\xff\xe0', b'\x89PNG\r\n\x1a\n', gif[:30], b'II*\0\x08\0\0\0\0\0', b'BM' + b'\0' * 60, b'RIFF\0\0\0\0WEBP'):
        with pytest.raises(OSError):
            Image.open(io.BytesIO(bad))
    big = b'\x89PNG\r\n\x1a\n' + struct.pack('>I', 13) + b'IHDR' + struct.pack('>IIBBBBB', 60000, 60000, 8, 2, 0, 0, 0)
    with pytest.raises(Image.DecompressionBombError):
        Image.open(io.BytesIO(big + struct.pack('>I', zlib.crc32(big[12:]))))


def test_matches_pillow():
    P, np = pytest.importorskip('PIL.Image'), pytest.importorskip('numpy')
    rng = np.random.default_rng(0)
    for t in range(60):
        w, h, nw, nh = (int(v) for v in rng.integers(1, 60, 4))
        src = P.fromarray(rng.integers(0, 256, (h, w, 3), dtype='uint8'))
        b = io.BytesIO()
        src.save(b, 'JPEG', quality=int(rng.integers(10, 99)), progressive=bool(t % 2), subsampling=t % 3)
        a, v = P.open(io.BytesIO(b.getvalue())), Image.open(io.BytesIO(b.getvalue()))
        assert v.tobytes() == a.tobytes() and v.resize((nw, nh), t % 6).tobytes() == a.resize((nw, nh), t % 6).tobytes()
    with pytest.raises(ValueError):
        C.jpeg_decode(b.getvalue()[:200])

# Files written by libwebp; the hashes are of the pixels libwebp decodes.
WEBP = [
    ('lossy', 'RGB', (35, 21), '8ac6e6d4d6bdad4a',
     ('UklGRsoAAABXRUJQVlA4IL4AAABQBgCdASojABUAPu1kqU6ppSOiKqwBMB2JbACdMv/8qRoBoIayLhwU9WEbuJ7RbpCSaKgzdnKcNRU7OAD+8Qq1GbayZhmMQji78ifBZP'
      'gCoQTFxOlohCTr5HQV5HhRNflxVzftXR/VaMF+BDWMtFfr6gDUhEtFpzKULrycZf0UCUkCBbhVEbBfqXXerZ9JNM7baoqIZygOmNOjgkfPmMQre7SP+qbLhHM5EaqnGuq5'
      'oedwMn2bVaSFwEZuAAAA')),
    ('lossy_alpha', 'RGBA', (35, 21), 'bf7db21cb93f117a',
     ('UklGRt4AAABXRUJQVlA4WAoAAAAQAAAAIgAAFAAAQUxQSBUAAAABuYzof0BIQGj+3xaliAmYACqIdQEAVlA4IKIAAACwBQCdASojABUAPxF0sFGsJqSiqqwBgCIJbAC1Gz'
      '3AmMeBoL94569cL/aYH31uOsx1OsqiMAAA/uj10hnroLYUgvofNgBxNMe5QVqCXDsDxJnv3ix5fv/mfW/+DkElshbpfWRI3kCh7mnQFc1T/ieOPBC6qve0SSumAugqmzyN'
      '34z3V+SBQAAp5amHm45YSRWUTc0FxgasgimEts+G2EfIEAA=')),
    ('lossless', 'RGB', (11, 9), 'bfd12682ab9a94be',
     ('UklGRnoBAABXRUJQVlA4TG4BAAAvCgACABfjOpJspRrc7QvCJETScdcn56TBOpJkJfsEdxLQDMg/Gz7dnTtXkiSbVo/n3vusL+9/Ybb95j8AEjq4xAOJAeBK/T+HPtSAPY'
      'A/NfEBqUAxZEA6Xsd7458fgQ1W8IXVoCqJJFyEhVnGXbB9hFwCCxYL+yWIt99mbrAP1HOcGROAgcJLBYF5/llYs0EyCFODawS1lUt/OML51JfE676JaWyXbRbBEzfMZv9c'
      '/PSRF6bdUT5PpvwpvzfvLnmm+n8lMY1vzH2aM3cFf4ZwdPMvzKqlNcP9OCsUV3sg7omhbqCLr9Ui+PtdDdV+hn4a94NdkPsi5n+n95fDTZm5UtQ1jYQwm6mHITgIAIBsFc'
      '22ddu2bduI6H8AKEwGQZr98gJOYJDEUbKl/24P5OoSGcVUG6Gwz30PeA91zXi/En7b2Vaa7dYzfvbsIsdNZ12LxvaffPm0qnaHyWk6k831luNBPzWbFyaX0qi4+AM=')),
    ('lossless_alpha', 'RGBA', (11, 9), 'bba699720cae6ee0',
     ('UklGRpQBAABXRUJQVlA4TIcBAAAvCgACEM/iNrZtVdnf3XGJ6YP+KyBzou/ubbCRJFvJ4u4OB+L+KSmpu7/nOpJt09q+Nr5u/vHcLMxnP6ZtIwkKC1t2bNlV8P338RUsO7'
      'ZsWODahf3lgTgKAK5Z7b+y9EnpQM2UHD6AkEEiEZ3lIjClec2NCIv9dZVcFhHhQllo+YdIzpeab65dNFvZx2Rf0EdijvwiCO8zbTotyAFS3XGO/yPif3/yFRKSIAPtUSa2'
      'sNP9MXfj66qLKv3FYJVPMhKnN993UXVlk1JoWFhsC61C/23Dz5pMY7nWPYqBovjL/nur3f7TVOn587Oo6k0AnnL3hvasusLoMzxzNNKf/VcfkJ+nNDnQZVeuu4GDrJ8Qga'
      'pDiaZFGOqLQffquuy8svbPGuVRNx8cSJJk2oqebXzbtm3bvyP6H2AoPkmIsk/TwbGkXxE8hv1Hmv6FVMnrmn0UY+FUInrvWQ4yuXggeGkPRwNkD5FT4fYYv7vIn7+11vXZ'
      'mSywLZUr1elrPZ9ht69vjs1V47MEAA==')),
    ('palette', 'RGB', (35, 21), '3470ea5545c56169',
     ('UklGRlwAAABXRUJQVlA4TE8AAAAvIgAFABcgJk3x8FIsmOzNHyg1sWDyziB/0uY/+NGBmkhyG41K9SJhFIaQoRlCxpkDgIj+CwkSos0bvpL0DRUfaahCAxfFka77SnDkv0'
      'cAAA==')),
    ('animation', 'RGB', (35, 21), '3470ea5545c56169',
     ('UklGRggBAABXRUJQVlA4WAoAAAACAAAAIgAAFAAAQU5JTQYAAAAAAAAAAABBTk1GaAAAAAAAAAAAACIAABQAAAkAAAJWUDhMTwAAAC8iAAUAFyAmTfHwUiyY7M0fKDWxYP'
      'LOIH/S5j/40YGaSHIbjUr1ImEUhpChGULGmQOAiP4LCRKizRu+kvQNFR9pqEIDF8WRrvtKcOS/RwAAQU5NRmwAAAAAAAAAAAAiAAAUAAAJAAAAVlA4TFQAAAAvIgAFABcg'
      'Jk1gl/272kUsmNwjCj81sWDyziB/tEzmP+5OgKJIkhqiBEycH6IEVCDlntTZJAcBEf0XEiREmzcsx2xZTeZI18lpdqL1QpYjHPnvEQA=')),
]


@pytest.mark.parametrize('name,mode,size,digest,data', WEBP, ids=[w[0] for w in WEBP])
def test_webp(name, mode, size, digest, data):
    raw = base64.b64decode(data)
    im = Image.open(io.BytesIO(raw))
    assert (im.format, im.mode, im.size) == ('WEBP', mode, size)
    assert hashlib.sha256(im.tobytes()).hexdigest()[:16] == digest
    for n in range(12, len(raw) - 1, 7):                                # truncated anywhere: an error, never a crash
        with pytest.raises(OSError):
            Image.open(io.BytesIO(raw[:n]))
    for i in range(12, len(raw)):                                       # damaged anywhere: any result but a crash
        bad = bytearray(raw)
        bad[i] ^= 0x55
        try:
            Image.open(io.BytesIO(bytes(bad)))
        except (OSError, Image.DecompressionBombError):
            pass
