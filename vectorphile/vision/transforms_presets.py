"""torchvision.transforms._presets.ImageClassification: resize, centre crop, scale to [0, 1], normalise."""
from __future__ import annotations


class ImageClassification:
    def __init__(self, *, crop_size, resize_size=256, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), interpolation='bilinear', antialias=True):
        self.crop_size, self.resize_size, self.mean, self.std = [crop_size], [resize_size], list(mean), list(std)
        self.interpolation, self.antialias = str(interpolation).lower().replace('interpolationmode.', ''), antialias

    def __call__(self, img):
        """img: a (C, H, W) or (N, C, H, W) tensor (uint8 0..255 or float 0..1), an array, or a PIL image. Returns float32 normalised."""
        import vectorphile as vp
        from vectorphile.nn import functional as F
        if hasattr(img, 'convert') and hasattr(img, 'size'):           # PIL image
            from vectorphile._core.ndarray import array
            w, h = img.size; img = img.convert('RGB')
            x = vp.Tensor(array(list(img.tobytes()), dtype='uint8').reshape((h, w, 3))).permute(2, 0, 1)
        else:
            x = img if isinstance(img, vp.Tensor) else vp.tensor(img)
        one = x.ndim == 3
        if one: x = x.unsqueeze(0)
        is_int = 'int' in str(x.dtype)
        x = x.float()
        H, W = x.shape[-2:]; r = self.resize_size[0]
        nh, nw = (r, max(1, int(r * W / H))) if H <= W else (max(1, int(r * H / W)), r)
        mode = 'bicubic' if self.interpolation == 'bicubic' else 'bilinear' if self.interpolation == 'bilinear' else 'nearest'
        x = F.interpolate(x, size=(nh, nw), mode=mode, align_corners=False if mode != 'nearest' else None, antialias=self.antialias) if mode != 'nearest' \
            else F.interpolate(x, size=(nh, nw), mode='nearest')
        if is_int: x = x.round().clamp(0, 255) / 255.0                  # torchvision resizes uint8 images in uint8
        c = self.crop_size[0]; top, left = int(round((nh - c) / 2.0)), int(round((nw - c) / 2.0))
        x = x[..., top:top + c, left:left + c]
        m = vp.tensor(self.mean).view(1, -1, 1, 1); s = vp.tensor(self.std).view(1, -1, 1, 1)
        x = (x - m) / s
        return x[0] if one else x

    def __repr__(self):
        return (f'ImageClassification(\n    crop_size={self.crop_size}\n    resize_size={self.resize_size}\n    mean={self.mean}\n    std={self.std}\n'
                f'    interpolation=InterpolationMode.{self.interpolation.upper()}\n)')
