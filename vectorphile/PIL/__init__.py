"""vectorphile.PIL: the Pillow interface for reading, converting, resizing and writing images, on vectorphile's own codecs."""
from . import Image


class UnidentifiedImageError(OSError):
    pass


Image.UnidentifiedImageError = UnidentifiedImageError
__all__ = ['Image', 'UnidentifiedImageError']
