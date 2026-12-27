"""Generative models: VAE (Kingma & Welling 2013), DCGAN (Radford et al. 2015) and DDPM (Ho et al. 2020).

Built from vectorphile.nn layers, so they run on the C kernels and gradients reach every weight.
"""
from __future__ import annotations

import math as _math
from typing import List, Optional, Tuple

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module

try:
    from vectorphile._core.ndarray import NDArray
except Exception:                                    # pragma: no cover
    NDArray = type(None)


def _as_t(x) -> Tensor:
    if isinstance(x, Tensor):
        return x
    if isinstance(x, NDArray):
        return Tensor(x)
    return vp.tensor(x)


def _nd_linspace(start: float, stop: float, n: int) -> list:
    if n == 1:
        return [start]
    return [start + (stop - start) * i / (n - 1) for i in range(n)]


def _nd_cumprod(lst: list) -> list:
    out, acc = [], 1.0
    for v in lst:
        acc *= v
        out.append(acc)
    return out


# ── VAE ───────────────────────────────────────────────────────────────────────

class VAE(Module):
    """Fully connected variational autoencoder.

    Args:
        input_dim: flattened input size (784 for MNIST); inputs are expected in [0, 1]
        latent_dim: latent dimension
        hidden_dims: encoder hidden sizes (the decoder mirrors them)
        activation: 'relu' or 'silu'
    """

    def __init__(self, input_dim: int = 784, latent_dim: int = 20, hidden_dims: Optional[List[int]] = None,
                 activation: str = 'relu'):
        super().__init__()
        hidden_dims = list(hidden_dims or [512, 256])
        self.latent_dim, self.input_dim = latent_dim, input_dim
        self.activation = activation
        dims = [input_dim] + hidden_dims
        self.enc = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_dims))])
        self.mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.logvar = nn.Linear(hidden_dims[-1], latent_dim)
        ddims = [latent_dim] + hidden_dims[::-1] + [input_dim]
        self.dec = nn.ModuleList([nn.Linear(ddims[i], ddims[i + 1]) for i in range(len(ddims) - 1)])
        self.n_enc, self.n_dec = len(self.enc), len(self.dec)

    def _act(self, x):
        return F.relu(x) if self.activation == 'relu' else F.silu(x)

    def encode(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        h = _as_t(x).reshape(_as_t(x).shape[0], -1)
        for layer in self.enc:
            h = self._act(layer(h))
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """z = mu + eps * sigma, eps ~ N(0, I)."""
        return mu + vp.randn(*mu.shape) * (0.5 * logvar).exp()

    def decode_logits(self, z: Tensor) -> Tensor:
        h = z
        for layer in self.dec[:-1]:
            h = self._act(layer(h))
        return self.dec[-1](h)

    def decode(self, z: Tensor) -> Tensor:
        return F.sigmoid(self.decode_logits(z))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Returns (reconstruction, mu, logvar)."""
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar

    def elbo_loss(self, x: Tensor, beta: float = 1.0) -> Tensor:
        """Negative ELBO per sample: binary cross-entropy reconstruction + beta * KL(q(z|x) || N(0, I))."""
        x = _as_t(x).reshape(_as_t(x).shape[0], -1)
        mu, logvar = self.encode(x)
        logits = self.decode_logits(self.reparameterize(mu, logvar))
        rec = F.binary_cross_entropy_with_logits(logits, x, reduction='sum') / x.shape[0]
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum() / x.shape[0]
        return (rec + beta * kl).reshape(1)

    def sample(self, n: int) -> Tensor:
        with vp.no_grad():
            return self.decode(vp.randn(n, self.latent_dim))


# ── DCGAN ─────────────────────────────────────────────────────────────────────

class DCGANGenerator(Module):
    """DCGAN generator: z → 4x4 feature map → stride-2 transposed convolutions (BN + ReLU) → tanh image.

    Args: latent_dim, ngf (base channels), nc (image channels), image_size (power of 2, >= 16)."""

    def __init__(self, latent_dim: int = 100, ngf: int = 64, nc: int = 3, image_size: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        n_up = int(_math.log2(image_size)) - 3
        self.init_channels = c = ngf * (2 ** n_up)
        self.proj = nn.Linear(latent_dim, c * 16)
        self.proj_bn = nn.BatchNorm2d(c)
        ups, bns = [], []
        for _ in range(n_up):
            ups.append(nn.ConvTranspose2d(c, c // 2, 4, stride=2, padding=1, bias=False))
            bns.append(nn.BatchNorm2d(c // 2))
            c //= 2
        self.ups, self.bns = nn.ModuleList(ups), nn.ModuleList(bns)
        self.final = nn.ConvTranspose2d(c, nc, 4, stride=2, padding=1)
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Linear)):
                with vp.no_grad():
                    m.weight.copy_(vp.randn(*m.weight.shape) * 0.02)

    def forward(self, z: Tensor) -> Tensor:
        z = _as_t(z)
        h = F.relu(self.proj_bn(self.proj(z).reshape(z.shape[0], self.init_channels, 4, 4)))
        for up, bn in zip(self.ups, self.bns):
            h = F.relu(bn(up(h)))
        return vp.tanh(self.final(h))


class DCGANDiscriminator(Module):
    """DCGAN discriminator: stride-2 convolutions with LeakyReLU (batch norm after the first) → logit (B, 1)."""

    def __init__(self, ndf: int = 64, nc: int = 3, image_size: int = 64):
        super().__init__()
        n_down = int(_math.log2(image_size)) - 2
        convs, bns, c_in, c_out = [], [], nc, ndf
        for i in range(n_down):
            convs.append(nn.Conv2d(c_in, c_out, 4, stride=2, padding=1, bias=False))
            bns.append(nn.BatchNorm2d(c_out) if i > 0 else nn.Identity())
            c_in, c_out = c_out, c_out * 2
        self.convs, self.bns = nn.ModuleList(convs), nn.ModuleList(bns)
        self.final = nn.Linear(c_in * 4 * 4, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                with vp.no_grad():
                    m.weight.copy_(vp.randn(*m.weight.shape) * 0.02)

    def forward(self, x: Tensor) -> Tensor:
        h = _as_t(x)
        for conv, bn in zip(self.convs, self.bns):
            h = F.leaky_relu(bn(conv(h)), 0.2)
        return self.final(h.reshape(h.shape[0], -1))


class DCGAN(Module):
    """Generator + discriminator with the non-saturating GAN losses and an exact WGAN-GP gradient penalty."""

    def __init__(self, latent_dim: int = 100, ngf: int = 64, ndf: int = 64, nc: int = 3, image_size: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.generator = DCGANGenerator(latent_dim, ngf, nc, image_size)
        self.discriminator = DCGANDiscriminator(ndf, nc, image_size)

    def generate(self, n: int) -> Tensor:
        return self.generator(vp.randn(n, self.latent_dim))

    def discriminator_loss(self, real: Tensor, fake: Tensor) -> Tensor:
        """-log D(real) - log(1 - D(fake)), with fake detached from the generator."""
        dr, df = self.discriminator(real), self.discriminator(_as_t(fake).detach())
        return (F.binary_cross_entropy_with_logits(dr, vp.ones(*dr.shape))
                + F.binary_cross_entropy_with_logits(df, vp.zeros(*df.shape))).reshape(1)

    def generator_loss(self, fake: Tensor) -> Tensor:
        """Non-saturating generator loss: -log D(fake)."""
        df = self.discriminator(fake)
        return F.binary_cross_entropy_with_logits(df, vp.ones(*df.shape)).reshape(1)

    def gradient_penalty(self, real: Tensor, fake: Tensor, lam: float = 10.0) -> Tensor:
        """lam * E[(||grad_x D(x_hat)|| - 1)^2] on random interpolates x_hat (Gulrajani et al. 2017).
        Differentiable when the layers support second-order gradients."""
        real, fake = _as_t(real).detach(), _as_t(fake).detach()
        a = vp.rand(real.shape[0], *([1] * (real.dim() - 1)))
        x = (a * real + (1 - a) * fake).detach()
        x.requires_grad = True
        d = self.discriminator(x)
        try:
            g, = vp.autograd.grad(d.sum(), x, create_graph=True)
        except Exception:
            g, = vp.autograd.grad(d.sum(), x)
        norm = (g.reshape(g.shape[0], -1) ** 2).sum(dim=1).sqrt()
        return (lam * ((norm - 1) ** 2).mean()).reshape(1)

    def forward(self, z: Tensor) -> Tensor:
        return self.generator(z)


# ── DDPM ─────────────────────────────────────────────────────────────────────

class SinusoidalTimeEmbedding(Module):
    """Sinusoidal time-step embedding followed by a two-layer SiLU MLP: (B,) steps -> (B, embed_dim)."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj = nn.Linear(embed_dim, embed_dim * 4)
        self.out = nn.Linear(embed_dim * 4, embed_dim)

    def sinusoid(self, t) -> Tensor:
        t = _as_t(t if not isinstance(t, int) else [t]).float().reshape(-1)
        half = self.embed_dim // 2
        freq = vp.exp(-_math.log(10000) * vp.arange(half).float() / half)
        arg = t.unsqueeze(1) * freq.unsqueeze(0)
        return vp.cat([arg.cos(), arg.sin()], dim=1)

    def forward(self, t) -> Tensor:
        return self.out(F.silu(self.proj(self.sinusoid(t))))


def _groups(c: int, g: int) -> int:
    return _math.gcd(c, g) or 1


class ResBlock(Module):
    """UNet residual block with time conditioning: GN → SiLU → conv → + time → GN → SiLU → conv, plus a skip."""

    def __init__(self, in_c: int, out_c: int, time_dim: int, groups: int = 8, dropout: float = 0.0):
        super().__init__()
        self.gn1 = nn.GroupNorm(_groups(in_c, groups), in_c)
        self.c1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.t_proj = nn.Linear(time_dim, out_c)
        self.gn2 = nn.GroupNorm(_groups(out_c, groups), out_c)
        self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else None
        self.dropout = dropout

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        h = self.c1(F.silu(self.gn1(x)))
        h = h + self.t_proj(F.silu(_as_t(t_emb))).reshape(h.shape[0], h.shape[1], 1, 1)
        h = self.c2(F.dropout(F.silu(self.gn2(h)), self.dropout, self.training))
        return h + (self.skip(x) if self.skip is not None else x)


class DDPM(Module):
    """Denoising diffusion probabilistic model — Ho et al. 2020.

    Linear beta schedule, forward process q(x_t | x_0) = N(sqrt(ab_t) x_0, (1 - ab_t) I), an epsilon-predicting
    UNet with time-conditioned residual blocks and skip connections, the simple L2 objective, and ancestral
    sampling.

    forward(x0, t=None) -> (eps_pred, eps); loss = DDPM.mse_loss(eps_pred, eps).
    """

    def __init__(self, image_channels: int = 3, image_size: int = 32, base_channels: int = 64,
                 channel_mults: Tuple = (1, 2, 4, 8), num_res_blocks: int = 2, time_embed_dim: int = 128,
                 T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        self.T, self.image_channels, self.image_size = T, image_channels, image_size
        self.betas = _nd_linspace(beta_start, beta_end, T)
        self.alphas = [1.0 - b for b in self.betas]
        self.alpha_bars = _nd_cumprod(self.alphas)
        self.register_buffer('_ab', vp.tensor(self.alpha_bars))
        self.time_emb = SinusoidalTimeEmbedding(time_embed_dim)
        chans = [base_channels * m for m in channel_mults]
        self.stem = nn.Conv2d(image_channels, chans[0], 3, padding=1)
        down, skip_c, c = [], [chans[0]], chans[0]
        for level, out_c in enumerate(chans):
            for _ in range(num_res_blocks):
                down.append(ResBlock(c, out_c, time_embed_dim))
                c = out_c
                skip_c.append(c)
            if level < len(chans) - 1:
                down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                skip_c.append(c)
        self.down = nn.ModuleList(down)
        self.mid_block1 = ResBlock(c, c, time_embed_dim)
        self.mid_block2 = ResBlock(c, c, time_embed_dim)
        up = []
        for level, out_c in reversed(list(enumerate(chans))):
            for _ in range(num_res_blocks + 1):
                up.append(ResBlock(c + skip_c.pop(), out_c, time_embed_dim))
                c = out_c
            if level > 0:
                up.append(nn.Conv2d(c, c, 3, padding=1))           # after a 2x nearest upsample
        self.up = nn.ModuleList(up)
        self.out_gn = nn.GroupNorm(_groups(chans[0], 8), chans[0])
        self.out_conv = nn.Conv2d(chans[0], image_channels, 3, padding=1)
        with vp.no_grad():
            self.out_conv.weight.zero_()
            self.out_conv.bias.zero_()

    def _t(self, t, B: int) -> Tensor:
        if isinstance(t, int):
            return vp.full((B,), t).long()
        return _as_t(t).long().reshape(-1)

    def q_sample(self, x0, t, eps=None):
        """x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) eps. Returns (x_t, eps), as NDArrays if x0 is one."""
        nd = not isinstance(x0, Tensor)
        x0 = _as_t(x0)
        t = self._t(t, x0.shape[0])
        eps = vp.randn(*x0.shape) if eps is None else _as_t(eps)
        ab = self._ab[t].reshape(-1, *([1] * (x0.dim() - 1)))
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return (xt._data, eps._data) if nd else (xt, eps)

    def _unet_forward(self, x, t) -> Tensor:
        x = _as_t(x)
        temb = self.time_emb(self._t(t, x.shape[0]))
        h = self.stem(x)
        skips = [h]
        for blk in self.down:
            h = blk(h, temb) if isinstance(blk, ResBlock) else blk(h)
            skips.append(h)
        h = self.mid_block2(self.mid_block1(h, temb), temb)
        for blk in self.up:
            if isinstance(blk, ResBlock):
                s = skips.pop()
                if s.shape[2:] != h.shape[2:]:
                    H, W = min(s.shape[2], h.shape[2]), min(s.shape[3], h.shape[3])
                    s, h = s[:, :, :H, :W], h[:, :, :H, :W]
                h = blk(vp.cat([h, s], dim=1), temb)
            else:
                h = blk(F.interpolate(h, scale_factor=2, mode='nearest'))
        return self.out_conv(F.silu(self.out_gn(h)))

    def forward(self, x0, t=None) -> Tuple[Tensor, Tensor]:
        x0 = _as_t(x0)
        if t is None:
            t = vp.randint(0, self.T, (x0.shape[0],))
        xt, eps = self.q_sample(x0, t)
        return self._unet_forward(xt, t), eps

    @staticmethod
    def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
        return F.mse_loss(_as_t(pred), _as_t(target)).reshape(1)

    def p_sample(self, x_t, t: int):
        """One reverse step x_t -> x_{t-1} (Ho et al. eq. 11, with x0 clipped to [-1, 1])."""
        nd = not isinstance(x_t, Tensor)
        x_t = _as_t(x_t)
        with vp.no_grad():
            eps = self._unet_forward(x_t, t)
            ab, b, a = self.alpha_bars[t], self.betas[t], self.alphas[t]
            ab_p = self.alpha_bars[t - 1] if t > 0 else 1.0
            x0 = ((x_t - _math.sqrt(1 - ab) * eps) / _math.sqrt(ab)).clamp(-1.0, 1.0)
            mean = (_math.sqrt(ab_p) * b / (1 - ab)) * x0 + (_math.sqrt(a) * (1 - ab_p) / (1 - ab)) * x_t
            if t > 0:
                mean = mean + _math.sqrt(max(b * (1 - ab_p) / (1 - ab), 0.0)) * vp.randn(*x_t.shape)
        return mean._data if nd else mean

    def sample(self, shape: Tuple, n: Optional[int] = None) -> Tensor:
        """Full reverse diffusion from noise. shape: (C, H, W) with n, or (B, C, H, W)."""
        if n is not None:
            shape = (n,) + tuple(shape)
        x = vp.randn(*shape)
        for t in reversed(range(self.T)):
            x = self.p_sample(x, t)
        return x
