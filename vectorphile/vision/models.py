"""Image classification models with torchvision's names, constructors and parameter names.

get_model('resnet50', num_classes=10) builds the network; list_models() names every one. The modules are laid out the way
torchvision lays them out, so a state dict saved from torchvision loads here unchanged (load_state_dict / safetensors).
weights= takes torchvision's names ('DEFAULT', 'IMAGENET1K_V1', a Weights member or its string form such as
'ResNet50_Weights.DEFAULT'); the checkpoint is downloaded from torchvision's servers into the torch hub cache and loaded.
"""
from __future__ import annotations
import math
from functools import partial

from vectorphile import nn
from vectorphile.nn import functional as F

_REGISTRY = {}


def register_model(name=None):
    def deco(fn):
        key = name or fn.__name__

        def build(*, weights=None, progress=True, **kw):
            w = get_weight_for(key, weights)
            if w is not None: _weight_overrides(key, w, kw)
            model = fn(weights=None, **kw)
            if w is not None: _load_weights(key, model, w, progress, kw)
            return model
        build.__name__ = build.__qualname__ = key; build.__doc__ = fn.__doc__
        _REGISTRY[key] = build
        return build
    return deco


# ---------------------------------------------------------------- pretrained weights (torchvision's checkpoints)

_WTABLE = None


def _wtable():
    global _WTABLE
    if _WTABLE is None:
        import json, os
        with open(os.path.join(os.path.dirname(__file__), '_weights.json'), encoding='utf-8') as f: _WTABLE = json.load(f)
    return _WTABLE


class Weights:
    """One pretrained checkpoint of a model, like a member of a torchvision Weights enum: url, meta, transforms()."""
    def __init__(self, model, name, entry):
        self.model, self.name, self.url, self._e = model, name, entry['url'], entry
        self.meta = {**entry.get('meta', {}), 'categories': _wtable()['categories']}
        if 'num_params' in self.meta: pass
        self.value = self

    def transforms(self, **kw):
        t = {**self._e['transforms'], **kw}
        from vectorphile.vision.transforms_presets import ImageClassification
        return ImageClassification(crop_size=t['crop_size'][0], resize_size=t['resize_size'][0], mean=tuple(t['mean']), std=tuple(t['std']),
                                   interpolation=t.get('interpolation', 'bilinear'), antialias=t.get('antialias', True))

    def get_state_dict(self, progress=True, check_hash=False, *args, **kw):
        from vectorphile.hub import load_state_dict_from_url
        return load_state_dict_from_url(self.url, progress=progress, check_hash=check_hash)

    def __repr__(self): return f'{_wtable()["models"][self.model]["enum"]}.{self.name}'
    def __eq__(self, other): return isinstance(other, Weights) and other.url == self.url
    def __hash__(self): return hash(self.url)


class _WeightsEnum:
    def __init__(self, model):
        info = _wtable()['models'][model]; self._model = model; self.__name__ = info['enum']
        self._members = {n: Weights(model, n, e) for n, e in info['weights'].items()}
        self.DEFAULT = self._members[info['default']]

    def __getattr__(self, n):
        try: return self.__dict__['_members'][n]
        except KeyError: raise AttributeError(n) from None

    def __iter__(self): return iter(self._members.values())
    def __len__(self): return len(self._members)
    def __getitem__(self, n): return self.DEFAULT if n == 'DEFAULT' else self._members[n]
    def __repr__(self): return f'<weights {self.__name__}: {", ".join(self._members)}>'


def get_model_weights(name):
    """The weights of a model (by name or builder), as an enum-like object: .DEFAULT, .IMAGENET1K_V1, iteration."""
    name = getattr(name, '__name__', name)
    if name not in _wtable()['models']: raise ValueError(f'No pretrained weights for {name!r}')
    return _WeightsEnum(name)


def get_weight(name):
    """get_weight('ResNet50_Weights.IMAGENET1K_V2') -> that Weights."""
    enum, _, member = name.partition('.')
    for model, info in _wtable()['models'].items():
        if info['enum'] == enum: return _WeightsEnum(model)[member]
    raise ValueError(f'Unknown weights enum {enum!r}')


def get_weight_for(model, weights):
    if weights in (None, False): return None
    if isinstance(weights, Weights):
        if weights.model != model: raise ValueError(f'{weights!r} are not weights of {model}')
        return weights
    if weights is True: weights = 'DEFAULT'
    if isinstance(weights, str):
        if '.' in weights: return get_weight_for(model, get_weight(weights))
        return get_model_weights(model)[weights]
    raise TypeError(f'weights must be None, a name or a Weights, not {type(weights).__name__}')


def _weight_overrides(model, w, kw):
    n = len(w.meta['categories'])
    if kw.get('num_classes', n) != n: raise ValueError(f'The parameter num_classes is expected to be {n} with these weights, got {kw["num_classes"]}')
    kw['num_classes'] = n
    if model.startswith('vit_') and w.meta.get('min_size'): kw['image_size'] = w.meta['min_size'][0]
    if model in ('googlenet', 'inception_v3'):
        kw['_aux_wanted'] = kw.get('aux_logits', False); kw['transform_input'] = True; kw['aux_logits'] = True; kw['init_weights'] = False


def _load_weights(model_name, model, w, progress, kw):
    import re
    sd = w.get_state_dict(progress=progress, check_hash=True)
    if model_name.startswith('densenet'):
        pat = re.compile(r'^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$')
        sd = {(pat.sub(lambda m: m.group(1) + m.group(2), k)): v for k, v in sd.items()}
    model.load_state_dict(sd)
    if model_name in ('googlenet', 'inception_v3') and not kw.get('_aux_wanted'):
        model.aux_logits = False
        if model_name == 'googlenet': model.aux1 = model.aux2 = None
        else: model.AuxLogits = None


def list_models(module=None, include=None, exclude=None):
    """Names of every model, sorted (module, include and exclude are accepted for torchvision compatibility)."""
    import fnmatch
    names = sorted(_REGISTRY)
    if include: names = [n for n in names if any(fnmatch.fnmatch(n, p) for p in ([include] if isinstance(include, str) else include))]
    if exclude: names = [n for n in names if not any(fnmatch.fnmatch(n, p) for p in ([exclude] if isinstance(exclude, str) else exclude))]
    return names


def get_model_builder(name):
    try: return _REGISTRY[name.lower()]
    except KeyError: raise ValueError(f'Unknown model {name!r}') from None


def get_model(name, **config):
    return get_model_builder(name)(**config)


def _no_weights(weights, kw):
    """Builders get weights=None: register_model loads pretrained weights after building."""
    kw.pop('progress', None); kw.pop('_aux_wanted', None)


def _init_conv_bn(model, zero_init_residual=False, bn_cls=None):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)


# ================================================================ ResNet / ResNeXt / Wide ResNet

def conv3x3(i, o, stride=1, groups=1, dilation=1):
    return nn.Conv2d(i, o, 3, stride=stride, padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(i, o, stride=1):
    return nn.Conv2d(i, o, 1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        if groups != 1 or base_width != 64: raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        self.conv1 = conv3x3(inplanes, planes, stride); self.bn1 = norm_layer(planes); self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes); self.bn2 = norm_layer(planes)
        self.downsample = downsample; self.stride = stride

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + (self.downsample(x) if self.downsample is not None else x))


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        self.conv1 = conv1x1(inplanes, width); self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation); self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion); self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True); self.downsample = downsample; self.stride = stride

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + (self.downsample(x) if self.downsample is not None else x))


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000, zero_init_residual=False, groups=1, width_per_group=64,
                 replace_stride_with_dilation=None, norm_layer=None):
        super().__init__()
        self._norm_layer = norm_layer = norm_layer or nn.BatchNorm2d
        self.inplanes, self.dilation, self.groups, self.base_width = 64, 1, groups, width_per_group
        rswd = replace_stride_with_dilation or [False, False, False]
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False); self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], 2, rswd[0])
        self.layer3 = self._make_layer(block, 256, layers[2], 2, rswd[1])
        self.layer4 = self._make_layer(block, 512, layers[3], 2, rswd[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        _init_conv_bn(self)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck): nn.init.zeros_(m.bn3.weight)
                elif isinstance(m, BasicBlock): nn.init.zeros_(m.bn2.weight)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer, downsample, prev = self._norm_layer, None, self.dilation
        if dilate: self.dilation *= stride; stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(conv1x1(self.inplanes, planes * block.expansion, stride), norm_layer(planes * block.expansion))
        layers = [block(self.inplanes, planes, stride, downsample, self.groups, self.base_width, prev, norm_layer)]
        self.inplanes = planes * block.expansion
        layers += [block(self.inplanes, planes, groups=self.groups, base_width=self.base_width, dilation=self.dilation, norm_layer=norm_layer)
                   for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.avgpool(x).flatten(1))


def _resnet(block, layers, weights, kw):
    _no_weights(weights, kw)
    return ResNet(block, layers, **kw)


@register_model()
def resnet18(*, weights=None, **kw): return _resnet(BasicBlock, [2, 2, 2, 2], weights, kw)
@register_model()
def resnet34(*, weights=None, **kw): return _resnet(BasicBlock, [3, 4, 6, 3], weights, kw)
@register_model()
def resnet50(*, weights=None, **kw): return _resnet(Bottleneck, [3, 4, 6, 3], weights, kw)
@register_model()
def resnet101(*, weights=None, **kw): return _resnet(Bottleneck, [3, 4, 23, 3], weights, kw)
@register_model()
def resnet152(*, weights=None, **kw): return _resnet(Bottleneck, [3, 8, 36, 3], weights, kw)
@register_model()
def resnext50_32x4d(*, weights=None, **kw): return _resnet(Bottleneck, [3, 4, 6, 3], weights, {'groups': 32, 'width_per_group': 4, **kw})
@register_model()
def resnext101_32x8d(*, weights=None, **kw): return _resnet(Bottleneck, [3, 4, 23, 3], weights, {'groups': 32, 'width_per_group': 8, **kw})
@register_model()
def resnext101_64x4d(*, weights=None, **kw): return _resnet(Bottleneck, [3, 4, 23, 3], weights, {'groups': 64, 'width_per_group': 4, **kw})
@register_model()
def wide_resnet50_2(*, weights=None, **kw): return _resnet(Bottleneck, [3, 4, 6, 3], weights, {'width_per_group': 128, **kw})
@register_model()
def wide_resnet101_2(*, weights=None, **kw): return _resnet(Bottleneck, [3, 4, 23, 3], weights, {'width_per_group': 128, **kw})


def _init_cls(model, linear_std=0.01, conv_mode='fan_out'):
    """torchvision's usual scheme: Kaiming-normal convolutions, unit norms, small-normal linear layers, zero biases."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode=conv_mode, nonlinearity='relu')
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            if m.weight is not None: nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear) and linear_std is not None:
            nn.init.normal_(m.weight, 0, linear_std)
            if m.bias is not None: nn.init.zeros_(m.bias)


def _make_divisible(v, divisor=8, min_value=None):
    new_v = max(min_value or divisor, int(v + divisor / 2) // divisor * divisor)
    return new_v + divisor if new_v < 0.9 * v else new_v


class Conv2dNormActivation(nn.Sequential):
    """Convolution, normalisation and activation (torchvision.ops.Conv2dNormActivation): children 0, 1, 2."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, groups=1, norm_layer=nn.BatchNorm2d,
                 activation_layer=nn.ReLU, dilation=1, inplace=True, bias=None):
        if padding is None:
            padding = ((kernel_size - 1) // 2 * dilation) if isinstance(kernel_size, int) else tuple((k - 1) // 2 * dilation for k in kernel_size)
        if bias is None: bias = norm_layer is None
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation, groups=groups, bias=bias)]
        if norm_layer is not None: layers.append(norm_layer(out_channels))
        if activation_layer is not None: layers.append(activation_layer() if activation_layer in (nn.Hardsigmoid, nn.Sigmoid, nn.GELU) else _act(activation_layer, inplace))
        super().__init__(*layers)
        self.out_channels = out_channels


def _act(cls, inplace):
    if inplace is None: return cls()
    try: return cls(inplace=inplace)
    except TypeError: return cls()


class SqueezeExcitation(nn.Module):
    def __init__(self, input_channels, squeeze_channels, activation=nn.ReLU, scale_activation=nn.Sigmoid):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(input_channels, squeeze_channels, 1); self.fc2 = nn.Conv2d(squeeze_channels, input_channels, 1)
        self.activation = activation(); self.scale_activation = scale_activation()

    def forward(self, x):
        return x * self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))


# ================================================================ AlexNet, VGG, SqueezeNet

class AlexNet(nn.Module):
    def __init__(self, num_classes=1000, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, stride=4, padding=2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(256 * 36, 4096), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                        nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Linear(4096, num_classes))

    def forward(self, x): return self.classifier(self.avgpool(self.features(x)).flatten(1))


@register_model()
def alexnet(*, weights=None, **kw): _no_weights(weights, kw); return AlexNet(**kw)


_VGG = {'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
        'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
        'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
        'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M']}


class VGG(nn.Module):
    def __init__(self, features, num_classes=1000, init_weights=True, dropout=0.5):
        super().__init__()
        self.features = features; self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(nn.Linear(512 * 49, 4096), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(4096, 4096),
                                        nn.ReLU(True), nn.Dropout(dropout), nn.Linear(4096, num_classes))
        if init_weights: _init_cls(self)

    def forward(self, x): return self.classifier(self.avgpool(self.features(x)).flatten(1))


def _vgg_layers(cfg, bn):
    layers, c = [], 3
    for v in cfg:
        if v == 'M': layers.append(nn.MaxPool2d(2, 2))
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1)] + ([nn.BatchNorm2d(v)] if bn else []) + [nn.ReLU(inplace=True)]; c = v
    return nn.Sequential(*layers)


def _vgg(cfg, bn, weights, kw): _no_weights(weights, kw); return VGG(_vgg_layers(_VGG[cfg], bn), **kw)


for _name, _cfg in (('vgg11', 'A'), ('vgg13', 'B'), ('vgg16', 'D'), ('vgg19', 'E')):
    for _bn in (False, True):
        register_model(_name + ('_bn' if _bn else ''))(lambda *, weights=None, _c=_cfg, _b=_bn, **kw: _vgg(_c, _b, weights, kw))


class Fire(nn.Module):
    def __init__(self, inplanes, squeeze, e1, e3):
        super().__init__()
        self.squeeze = nn.Conv2d(inplanes, squeeze, 1); self.squeeze_activation = nn.ReLU(inplace=True)
        self.expand1x1 = nn.Conv2d(squeeze, e1, 1); self.expand1x1_activation = nn.ReLU(inplace=True)
        self.expand3x3 = nn.Conv2d(squeeze, e3, 3, padding=1); self.expand3x3_activation = nn.ReLU(inplace=True)

    def forward(self, x):
        from vectorphile import cat
        x = self.squeeze_activation(self.squeeze(x))
        return cat([self.expand1x1_activation(self.expand1x1(x)), self.expand3x3_activation(self.expand3x3(x))], 1)


class SqueezeNet(nn.Module):
    def __init__(self, version='1_0', num_classes=1000, dropout=0.5):
        super().__init__()
        self.num_classes = num_classes
        mp = lambda: nn.MaxPool2d(3, 2, ceil_mode=True)
        if version == '1_0':
            self.features = nn.Sequential(nn.Conv2d(3, 96, 7, stride=2), nn.ReLU(inplace=True), mp(), Fire(96, 16, 64, 64), Fire(128, 16, 64, 64),
                                          Fire(128, 32, 128, 128), mp(), Fire(256, 32, 128, 128), Fire(256, 48, 192, 192), Fire(384, 48, 192, 192),
                                          Fire(384, 64, 256, 256), mp(), Fire(512, 64, 256, 256))
        elif version == '1_1':
            self.features = nn.Sequential(nn.Conv2d(3, 64, 3, stride=2), nn.ReLU(inplace=True), mp(), Fire(64, 16, 64, 64), Fire(128, 16, 64, 64),
                                          mp(), Fire(128, 32, 128, 128), Fire(256, 32, 128, 128), mp(), Fire(256, 48, 192, 192),
                                          Fire(384, 48, 192, 192), Fire(384, 64, 256, 256), Fire(512, 64, 256, 256))
        else: raise ValueError(f'Unsupported SqueezeNet version {version}: 1_0 or 1_1 expected')
        final_conv = nn.Conv2d(512, num_classes, 1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), final_conv, nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m is final_conv: nn.init.normal_(m.weight, 0.0, 0.01)
                else: nn.init.kaiming_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x): return self.classifier(self.features(x)).flatten(1)


@register_model()
def squeezenet1_0(*, weights=None, **kw): _no_weights(weights, kw); return SqueezeNet('1_0', **kw)
@register_model()
def squeezenet1_1(*, weights=None, **kw): _no_weights(weights, kw); return SqueezeNet('1_1', **kw)


# ================================================================ DenseNet

class _DenseLayer(nn.Module):
    def __init__(self, num_input_features, growth_rate, bn_size, drop_rate, memory_efficient=False):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(num_input_features); self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(num_input_features, bn_size * growth_rate, 1, stride=1, bias=False)
        self.norm2 = nn.BatchNorm2d(bn_size * growth_rate); self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate, 3, stride=1, padding=1, bias=False)
        self.drop_rate = float(drop_rate)

    def forward(self, inputs):
        from vectorphile import cat
        x = cat(inputs, 1) if isinstance(inputs, (list, tuple)) else inputs
        out = self.conv2(self.relu2(self.norm2(self.conv1(self.relu1(self.norm1(x))))))
        return F.dropout(out, p=self.drop_rate, training=self.training) if self.drop_rate > 0 else out


class _DenseBlock(nn.ModuleDict):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate, memory_efficient=False):
        super().__init__()
        for i in range(num_layers):
            self[f'denselayer{i + 1}'] = _DenseLayer(num_input_features + i * growth_rate, growth_rate, bn_size, drop_rate)

    def forward(self, x):
        from vectorphile import cat
        feats = [x]
        for _, layer in self.items(): feats.append(layer(feats))
        return cat(feats, 1)


class _Transition(nn.Sequential):
    def __init__(self, num_input_features, num_output_features):
        super().__init__()
        self.norm = nn.BatchNorm2d(num_input_features); self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(num_input_features, num_output_features, 1, stride=1, bias=False)
        self.pool = nn.AvgPool2d(2, 2)


class DenseNet(nn.Module):
    def __init__(self, growth_rate=32, block_config=(6, 12, 24, 16), num_init_features=64, bn_size=4, drop_rate=0, num_classes=1000,
                 memory_efficient=False):
        super().__init__()
        from collections import OrderedDict
        self.features = nn.Sequential(OrderedDict([('conv0', nn.Conv2d(3, num_init_features, 7, stride=2, padding=3, bias=False)),
                                                   ('norm0', nn.BatchNorm2d(num_init_features)), ('relu0', nn.ReLU(inplace=True)),
                                                   ('pool0', nn.MaxPool2d(3, 2, 1))]))
        n = num_init_features
        for i, num_layers in enumerate(block_config):
            self.features.add_module(f'denseblock{i + 1}', _DenseBlock(num_layers, n, bn_size, growth_rate, drop_rate))
            n += num_layers * growth_rate
            if i != len(block_config) - 1:
                self.features.add_module(f'transition{i + 1}', _Transition(n, n // 2)); n //= 2
        self.features.add_module('norm5', nn.BatchNorm2d(n))
        self.classifier = nn.Linear(n, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear): nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(F.adaptive_avg_pool2d(F.relu(self.features(x)), (1, 1)).flatten(1))


def _densenet(g, cfg, init, weights, kw): _no_weights(weights, kw); return DenseNet(g, cfg, init, **kw)


@register_model()
def densenet121(*, weights=None, **kw): return _densenet(32, (6, 12, 24, 16), 64, weights, kw)
@register_model()
def densenet161(*, weights=None, **kw): return _densenet(48, (6, 12, 36, 24), 96, weights, kw)
@register_model()
def densenet169(*, weights=None, **kw): return _densenet(32, (6, 12, 32, 32), 64, weights, kw)
@register_model()
def densenet201(*, weights=None, **kw): return _densenet(32, (6, 12, 48, 32), 64, weights, kw)


# ================================================================ MobileNet v2 / v3

class InvertedResidual(nn.Module):
    """MobileNetV2 block."""
    def __init__(self, inp, oup, stride, expand_ratio, norm_layer=None):
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        hidden = int(round(inp * expand_ratio)); self.stride = stride
        self.use_res_connect = stride == 1 and inp == oup
        layers = [Conv2dNormActivation(inp, hidden, 1, norm_layer=norm_layer, activation_layer=nn.ReLU6)] if expand_ratio != 1 else []
        layers += [Conv2dNormActivation(hidden, hidden, stride=stride, groups=hidden, norm_layer=norm_layer, activation_layer=nn.ReLU6),
                   nn.Conv2d(hidden, oup, 1, 1, 0, bias=False), norm_layer(oup)]
        self.conv = nn.Sequential(*layers); self.out_channels = oup; self._is_cn = stride > 1

    def forward(self, x): return x + self.conv(x) if self.use_res_connect else self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=1000, width_mult=1.0, inverted_residual_setting=None, round_nearest=8, block=None, norm_layer=None, dropout=0.2):
        super().__init__()
        block = block or InvertedResidual; norm_layer = norm_layer or nn.BatchNorm2d
        setting = inverted_residual_setting or [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]
        c_in = _make_divisible(32 * width_mult, round_nearest); self.last_channel = _make_divisible(1280 * max(1.0, width_mult), round_nearest)
        feats = [Conv2dNormActivation(3, c_in, stride=2, norm_layer=norm_layer, activation_layer=nn.ReLU6)]
        for t, c, n, s in setting:
            out = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                feats.append(block(c_in, out, s if i == 0 else 1, expand_ratio=t, norm_layer=norm_layer)); c_in = out
        feats.append(Conv2dNormActivation(c_in, self.last_channel, 1, norm_layer=norm_layer, activation_layer=nn.ReLU6))
        self.features = nn.Sequential(*feats)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.last_channel, num_classes))
        _init_cls(self)

    def forward(self, x): return self.classifier(F.adaptive_avg_pool2d(self.features(x), (1, 1)).flatten(1))


@register_model()
def mobilenet_v2(*, weights=None, **kw): _no_weights(weights, kw); return MobileNetV2(**kw)


class InvertedResidualConfig:
    def __init__(self, input_channels, kernel, expanded_channels, out_channels, use_se, activation, stride, dilation, width_mult):
        adj = lambda c: _make_divisible(c * width_mult, 8)
        self.input_channels, self.kernel, self.expanded_channels, self.out_channels = adj(input_channels), kernel, adj(expanded_channels), adj(out_channels)
        self.use_se, self.use_hs, self.stride, self.dilation = use_se, activation == 'HS', stride, dilation


class InvertedResidualV3(nn.Module):
    def __init__(self, cnf, norm_layer, se_layer=partial(SqueezeExcitation, scale_activation=nn.Hardsigmoid)):
        super().__init__()
        if not 1 <= cnf.stride <= 2: raise ValueError('illegal stride value')
        self.use_res_connect = cnf.stride == 1 and cnf.input_channels == cnf.out_channels
        act = nn.Hardswish if cnf.use_hs else nn.ReLU
        layers = []
        if cnf.expanded_channels != cnf.input_channels:
            layers.append(Conv2dNormActivation(cnf.input_channels, cnf.expanded_channels, 1, norm_layer=norm_layer, activation_layer=act))
        stride = 1 if cnf.dilation > 1 else cnf.stride
        layers.append(Conv2dNormActivation(cnf.expanded_channels, cnf.expanded_channels, cnf.kernel, stride, dilation=cnf.dilation,
                                           groups=cnf.expanded_channels, norm_layer=norm_layer, activation_layer=act))
        if cnf.use_se: layers.append(se_layer(cnf.expanded_channels, _make_divisible(cnf.expanded_channels // 4, 8)))
        layers.append(Conv2dNormActivation(cnf.expanded_channels, cnf.out_channels, 1, norm_layer=norm_layer, activation_layer=None))
        self.block = nn.Sequential(*layers); self.out_channels = cnf.out_channels; self._is_cn = cnf.stride > 1

    def forward(self, x): return x + self.block(x) if self.use_res_connect else self.block(x)


class MobileNetV3(nn.Module):
    def __init__(self, inverted_residual_setting, last_channel, num_classes=1000, block=None, norm_layer=None, dropout=0.2):
        super().__init__()
        block = block or InvertedResidualV3; norm_layer = norm_layer or partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)
        first = inverted_residual_setting[0].input_channels
        layers = [Conv2dNormActivation(3, first, 3, stride=2, norm_layer=norm_layer, activation_layer=nn.Hardswish)]
        layers += [block(c, norm_layer) for c in inverted_residual_setting]
        lin = inverted_residual_setting[-1].out_channels; lout = 6 * lin
        layers.append(Conv2dNormActivation(lin, lout, 1, norm_layer=norm_layer, activation_layer=nn.Hardswish))
        self.features = nn.Sequential(*layers); self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Linear(lout, last_channel), nn.Hardswish(inplace=True), nn.Dropout(dropout, inplace=True), nn.Linear(last_channel, num_classes))
        _init_cls(self)

    def forward(self, x): return self.classifier(self.avgpool(self.features(x)).flatten(1))


def _mobilenet_v3_conf(arch, width_mult=1.0, reduced_tail=False, dilated=False):
    r = 2 if reduced_tail else 1; d = 2 if dilated else 1
    b = partial(InvertedResidualConfig, width_mult=width_mult); adj = lambda c: _make_divisible(c * width_mult, 8)
    if arch == 'mobilenet_v3_large':
        s = [b(16, 3, 16, 16, False, 'RE', 1, 1), b(16, 3, 64, 24, False, 'RE', 2, 1), b(24, 3, 72, 24, False, 'RE', 1, 1),
             b(24, 5, 72, 40, True, 'RE', 2, 1), b(40, 5, 120, 40, True, 'RE', 1, 1), b(40, 5, 120, 40, True, 'RE', 1, 1),
             b(40, 3, 240, 80, False, 'HS', 2, 1), b(80, 3, 200, 80, False, 'HS', 1, 1), b(80, 3, 184, 80, False, 'HS', 1, 1),
             b(80, 3, 184, 80, False, 'HS', 1, 1), b(80, 3, 480, 112, True, 'HS', 1, 1), b(112, 3, 672, 112, True, 'HS', 1, 1),
             b(112, 5, 672, 160 // r, True, 'HS', 2, d), b(160 // r, 5, 960 // r, 160 // r, True, 'HS', 1, d),
             b(160 // r, 5, 960 // r, 160 // r, True, 'HS', 1, d)]
        return s, adj(1280 // r)
    s = [b(16, 3, 16, 16, True, 'RE', 2, 1), b(16, 3, 72, 24, False, 'RE', 2, 1), b(24, 3, 88, 24, False, 'RE', 1, 1),
         b(24, 5, 96, 40, True, 'HS', 2, 1), b(40, 5, 240, 40, True, 'HS', 1, 1), b(40, 5, 240, 40, True, 'HS', 1, 1),
         b(40, 5, 120, 48, True, 'HS', 1, 1), b(48, 5, 144, 48, True, 'HS', 1, 1), b(48, 5, 288, 96 // r, True, 'HS', 2, d),
         b(96 // r, 5, 576 // r, 96 // r, True, 'HS', 1, d), b(96 // r, 5, 576 // r, 96 // r, True, 'HS', 1, d)]
    return s, adj(1024 // r)


@register_model()
def mobilenet_v3_large(*, weights=None, **kw):
    _no_weights(weights, kw); s, last = _mobilenet_v3_conf('mobilenet_v3_large', **{k: kw.pop(k) for k in ('width_mult', 'reduced_tail', 'dilated') if k in kw})
    return MobileNetV3(s, last, **kw)
@register_model()
def mobilenet_v3_small(*, weights=None, **kw):
    _no_weights(weights, kw); s, last = _mobilenet_v3_conf('mobilenet_v3_small', **{k: kw.pop(k) for k in ('width_mult', 'reduced_tail', 'dilated') if k in kw})
    return MobileNetV3(s, last, **kw)


# ================================================================ ShuffleNet v2, MNASNet

def channel_shuffle(x, groups):
    b, c, h, w = x.shape
    return x.view(b, groups, c // groups, h, w).transpose(1, 2).contiguous().view(b, -1, h, w)


class ShuffleInvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride):
        super().__init__()
        if not 1 <= stride <= 3: raise ValueError('illegal stride value')
        self.stride = stride; bf = oup // 2
        dw = lambda i, o, s: nn.Conv2d(i, o, 3, s, 1, bias=False, groups=i)
        self.branch1 = nn.Sequential(dw(inp, inp, stride), nn.BatchNorm2d(inp), nn.Conv2d(inp, bf, 1, 1, 0, bias=False), nn.BatchNorm2d(bf),
                                     nn.ReLU(inplace=True)) if stride > 1 else nn.Sequential()
        self.branch2 = nn.Sequential(nn.Conv2d(inp if stride > 1 else bf, bf, 1, 1, 0, bias=False), nn.BatchNorm2d(bf), nn.ReLU(inplace=True),
                                     dw(bf, bf, stride), nn.BatchNorm2d(bf), nn.Conv2d(bf, bf, 1, 1, 0, bias=False), nn.BatchNorm2d(bf), nn.ReLU(inplace=True))

    def forward(self, x):
        from vectorphile import cat
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1); out = cat([x1, self.branch2(x2)], 1)
        else: out = cat([self.branch1(x), self.branch2(x)], 1)
        return channel_shuffle(out, 2)


class ShuffleNetV2(nn.Module):
    def __init__(self, stages_repeats, stages_out_channels, num_classes=1000, inverted_residual=None):
        super().__init__()
        block = inverted_residual or ShuffleInvertedResidual; self._stage_out_channels = stages_out_channels
        c_in, c_out = 3, stages_out_channels[0]
        self.conv1 = nn.Sequential(nn.Conv2d(c_in, c_out, 3, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)); c_in = c_out
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        for name, reps, c_out in zip(('stage2', 'stage3', 'stage4'), stages_repeats, stages_out_channels[1:]):
            setattr(self, name, nn.Sequential(block(c_in, c_out, 2), *[block(c_out, c_out, 1) for _ in range(reps - 1)])); c_in = c_out
        c_out = stages_out_channels[-1]
        self.conv5 = nn.Sequential(nn.Conv2d(c_in, c_out, 1, 1, 0, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))
        self.fc = nn.Linear(c_out, num_classes)

    def forward(self, x):
        x = self.stage4(self.stage3(self.stage2(self.maxpool(self.conv1(x)))))
        return self.fc(self.conv5(x).mean([2, 3]))


for _n, _c in (('x0_5', [24, 48, 96, 192, 1024]), ('x1_0', [24, 116, 232, 464, 1024]), ('x1_5', [24, 176, 352, 704, 1024]), ('x2_0', [24, 244, 488, 976, 2048])):
    register_model('shufflenet_v2_' + _n)(lambda *, weights=None, _c=_c, **kw: (_no_weights(weights, kw), ShuffleNetV2([4, 8, 4], _c, **kw))[1])

_BN_MOMENTUM = 1 - 0.9997


class _MnasInvertedResidual(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, expansion_factor, bn_momentum=0.1):
        super().__init__()
        mid = in_ch * expansion_factor; self.apply_residual = in_ch == out_ch and stride == 1
        self.layers = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid, momentum=bn_momentum), nn.ReLU(inplace=True),
                                    nn.Conv2d(mid, mid, kernel_size, padding=kernel_size // 2, stride=stride, groups=mid, bias=False),
                                    nn.BatchNorm2d(mid, momentum=bn_momentum), nn.ReLU(inplace=True),
                                    nn.Conv2d(mid, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch, momentum=bn_momentum))

    def forward(self, x): return self.layers(x) + x if self.apply_residual else self.layers(x)


def _stack(i, o, k, s, e, r, m):
    return nn.Sequential(_MnasInvertedResidual(i, o, k, s, e, m), *[_MnasInvertedResidual(o, o, k, 1, e, m) for _ in range(r - 1)])


def _round_to_multiple_of(val, divisor, round_up_bias=0.9):
    new = max(divisor, int(val + divisor / 2) // divisor * divisor)
    return new if new >= round_up_bias * val else new + divisor


class MNASNet(nn.Module):
    def __init__(self, alpha, num_classes=1000, dropout=0.2):
        super().__init__()
        self.alpha = alpha; d = [_round_to_multiple_of(x * alpha, 8) for x in (32, 16, 24, 40, 80, 96, 192, 320)]; m = _BN_MOMENTUM
        self.layers = nn.Sequential(
            nn.Conv2d(3, d[0], 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(d[0], momentum=m), nn.ReLU(inplace=True),
            nn.Conv2d(d[0], d[0], 3, padding=1, stride=1, groups=d[0], bias=False), nn.BatchNorm2d(d[0], momentum=m), nn.ReLU(inplace=True),
            nn.Conv2d(d[0], d[1], 1, padding=0, stride=1, bias=False), nn.BatchNorm2d(d[1], momentum=m),
            _stack(d[1], d[2], 3, 2, 3, 3, m), _stack(d[2], d[3], 5, 2, 3, 3, m), _stack(d[3], d[4], 5, 2, 6, 3, m),
            _stack(d[4], d[5], 3, 1, 6, 2, m), _stack(d[5], d[6], 5, 2, 6, 4, m), _stack(d[6], d[7], 3, 1, 6, 1, m),
            nn.Conv2d(d[7], 1280, 1, padding=0, stride=1, bias=False), nn.BatchNorm2d(1280, momentum=m), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(nn.Dropout(dropout, inplace=True), nn.Linear(1280, num_classes))
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode='fan_out', nonlinearity='relu')
                if mod.bias is not None: nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.BatchNorm2d): nn.init.ones_(mod.weight); nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, mode='fan_out', nonlinearity='sigmoid'); nn.init.zeros_(mod.bias)

    def forward(self, x): return self.classifier(self.layers(x).mean([2, 3]))


for _n, _a in (('0_5', 0.5), ('0_75', 0.75), ('1_0', 1.0), ('1_3', 1.3)):
    register_model('mnasnet' + _n)(lambda *, weights=None, _a=_a, **kw: (_no_weights(weights, kw), MNASNet(_a, **kw))[1])


# ================================================================ GoogLeNet, Inception v3

class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, **kw):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kw); self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x): return F.relu(self.bn(self.conv(x)))


class Inception(nn.Module):
    def __init__(self, in_channels, ch1x1, ch3x3red, ch3x3, ch5x5red, ch5x5, pool_proj, conv_block=None):
        super().__init__()
        cb = conv_block or BasicConv2d
        self.branch1 = cb(in_channels, ch1x1, kernel_size=1)
        self.branch2 = nn.Sequential(cb(in_channels, ch3x3red, kernel_size=1), cb(ch3x3red, ch3x3, kernel_size=3, padding=1))
        self.branch3 = nn.Sequential(cb(in_channels, ch5x5red, kernel_size=1), cb(ch5x5red, ch5x5, kernel_size=3, padding=1))
        self.branch4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1, ceil_mode=True), cb(in_channels, pool_proj, kernel_size=1))

    def forward(self, x):
        from vectorphile import cat
        return cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], 1)


class InceptionAux(nn.Module):
    def __init__(self, in_channels, num_classes, conv_block=None, dropout=0.7):
        super().__init__()
        self.conv = (conv_block or BasicConv2d)(in_channels, 128, kernel_size=1)
        self.fc1 = nn.Linear(2048, 1024); self.fc2 = nn.Linear(1024, num_classes); self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.conv(F.adaptive_avg_pool2d(x, (4, 4))).flatten(1)
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class GoogLeNetOutputs(tuple):
    def __new__(cls, logits, aux_logits2, aux_logits1):
        t = super().__new__(cls, (logits, aux_logits2, aux_logits1)); t.logits, t.aux_logits2, t.aux_logits1 = logits, aux_logits2, aux_logits1
        return t


def _transform_input(x):
    from vectorphile import cat
    c0 = x[:, 0:1] * (0.229 / 0.5) + (0.485 - 0.5) / 0.5
    c1 = x[:, 1:2] * (0.224 / 0.5) + (0.456 - 0.5) / 0.5
    c2 = x[:, 2:3] * (0.225 / 0.5) + (0.406 - 0.5) / 0.5
    return cat([c0, c1, c2], 1)


def _trunc_init(model, default_std):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, mean=0.0, std=float(getattr(m, 'stddev', default_std)), a=-2, b=2)
        elif isinstance(m, nn.BatchNorm2d): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)


class GoogLeNet(nn.Module):
    def __init__(self, num_classes=1000, aux_logits=True, transform_input=False, init_weights=None, blocks=None, dropout=0.2, dropout_aux=0.7):
        super().__init__()
        self.aux_logits, self.transform_input = aux_logits, transform_input
        mp = lambda k, s: nn.MaxPool2d(k, s, ceil_mode=True)
        self.conv1 = BasicConv2d(3, 64, kernel_size=7, stride=2, padding=3); self.maxpool1 = mp(3, 2)
        self.conv2 = BasicConv2d(64, 64, kernel_size=1); self.conv3 = BasicConv2d(64, 192, kernel_size=3, padding=1); self.maxpool2 = mp(3, 2)
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32); self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64); self.maxpool3 = mp(3, 2)
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64); self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64); self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128); self.maxpool4 = mp(2, 2)
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128); self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)
        if aux_logits:
            self.aux1 = InceptionAux(512, num_classes, dropout=dropout_aux); self.aux2 = InceptionAux(528, num_classes, dropout=dropout_aux)
        else: self.aux1 = self.aux2 = None
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)); self.dropout = nn.Dropout(p=dropout); self.fc = nn.Linear(1024, num_classes)
        if init_weights is None or init_weights: _trunc_init(self, 0.01)

    def forward(self, x):
        if self.transform_input: x = _transform_input(x)
        x = self.maxpool2(self.conv3(self.conv2(self.maxpool1(self.conv1(x)))))
        x = self.maxpool3(self.inception3b(self.inception3a(x)))
        x = self.inception4a(x)
        aux1 = self.aux1(x) if self.aux1 is not None and self.training else None
        x = self.inception4d(self.inception4c(self.inception4b(x)))
        aux2 = self.aux2(x) if self.aux2 is not None and self.training else None
        x = self.maxpool4(self.inception4e(x))
        x = self.fc(self.dropout(self.avgpool(self.inception5b(self.inception5a(x))).flatten(1)))
        return GoogLeNetOutputs(x, aux2, aux1) if self.training and self.aux_logits and aux1 is not None else x


@register_model()
def googlenet(*, weights=None, **kw): _no_weights(weights, kw); return GoogLeNet(**kw)


class InceptionA(nn.Module):
    def __init__(self, in_channels, pool_features, conv_block=None):
        super().__init__(); cb = conv_block or BasicConv2d
        self.branch1x1 = cb(in_channels, 64, kernel_size=1)
        self.branch5x5_1 = cb(in_channels, 48, kernel_size=1); self.branch5x5_2 = cb(48, 64, kernel_size=5, padding=2)
        self.branch3x3dbl_1 = cb(in_channels, 64, kernel_size=1); self.branch3x3dbl_2 = cb(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = cb(96, 96, kernel_size=3, padding=1); self.branch_pool = cb(in_channels, pool_features, kernel_size=1)

    def forward(self, x):
        from vectorphile import cat
        return cat([self.branch1x1(x), self.branch5x5_2(self.branch5x5_1(x)), self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))),
                    self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1))], 1)


class InceptionB(nn.Module):
    def __init__(self, in_channels, conv_block=None):
        super().__init__(); cb = conv_block or BasicConv2d
        self.branch3x3 = cb(in_channels, 384, kernel_size=3, stride=2)
        self.branch3x3dbl_1 = cb(in_channels, 64, kernel_size=1); self.branch3x3dbl_2 = cb(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = cb(96, 96, kernel_size=3, stride=2)

    def forward(self, x):
        from vectorphile import cat
        return cat([self.branch3x3(x), self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))), F.max_pool2d(x, 3, stride=2)], 1)


class InceptionC(nn.Module):
    def __init__(self, in_channels, channels_7x7, conv_block=None):
        super().__init__(); cb = conv_block or BasicConv2d; c7 = channels_7x7
        self.branch1x1 = cb(in_channels, 192, kernel_size=1)
        self.branch7x7_1 = cb(in_channels, c7, kernel_size=1); self.branch7x7_2 = cb(c7, c7, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7_3 = cb(c7, 192, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_1 = cb(in_channels, c7, kernel_size=1); self.branch7x7dbl_2 = cb(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_3 = cb(c7, c7, kernel_size=(1, 7), padding=(0, 3)); self.branch7x7dbl_4 = cb(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_5 = cb(c7, 192, kernel_size=(1, 7), padding=(0, 3)); self.branch_pool = cb(in_channels, 192, kernel_size=1)

    def forward(self, x):
        from vectorphile import cat
        b7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
        bd = self.branch7x7dbl_5(self.branch7x7dbl_4(self.branch7x7dbl_3(self.branch7x7dbl_2(self.branch7x7dbl_1(x)))))
        return cat([self.branch1x1(x), b7, bd, self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1))], 1)


class InceptionD(nn.Module):
    def __init__(self, in_channels, conv_block=None):
        super().__init__(); cb = conv_block or BasicConv2d
        self.branch3x3_1 = cb(in_channels, 192, kernel_size=1); self.branch3x3_2 = cb(192, 320, kernel_size=3, stride=2)
        self.branch7x7x3_1 = cb(in_channels, 192, kernel_size=1); self.branch7x7x3_2 = cb(192, 192, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7x3_3 = cb(192, 192, kernel_size=(7, 1), padding=(3, 0)); self.branch7x7x3_4 = cb(192, 192, kernel_size=3, stride=2)

    def forward(self, x):
        from vectorphile import cat
        b7 = self.branch7x7x3_4(self.branch7x7x3_3(self.branch7x7x3_2(self.branch7x7x3_1(x))))
        return cat([self.branch3x3_2(self.branch3x3_1(x)), b7, F.max_pool2d(x, 3, stride=2)], 1)


class InceptionE(nn.Module):
    def __init__(self, in_channels, conv_block=None):
        super().__init__(); cb = conv_block or BasicConv2d
        self.branch1x1 = cb(in_channels, 320, kernel_size=1)
        self.branch3x3_1 = cb(in_channels, 384, kernel_size=1)
        self.branch3x3_2a = cb(384, 384, kernel_size=(1, 3), padding=(0, 1)); self.branch3x3_2b = cb(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch3x3dbl_1 = cb(in_channels, 448, kernel_size=1); self.branch3x3dbl_2 = cb(448, 384, kernel_size=3, padding=1)
        self.branch3x3dbl_3a = cb(384, 384, kernel_size=(1, 3), padding=(0, 1)); self.branch3x3dbl_3b = cb(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch_pool = cb(in_channels, 192, kernel_size=1)

    def forward(self, x):
        from vectorphile import cat
        b3 = self.branch3x3_1(x); b3 = cat([self.branch3x3_2a(b3), self.branch3x3_2b(b3)], 1)
        bd = self.branch3x3dbl_2(self.branch3x3dbl_1(x)); bd = cat([self.branch3x3dbl_3a(bd), self.branch3x3dbl_3b(bd)], 1)
        return cat([self.branch1x1(x), b3, bd, self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1))], 1)


class InceptionAuxV3(nn.Module):
    def __init__(self, in_channels, num_classes, conv_block=None):
        super().__init__(); cb = conv_block or BasicConv2d
        self.conv0 = cb(in_channels, 128, kernel_size=1); self.conv1 = cb(128, 768, kernel_size=5); self.conv1.stddev = 0.01
        self.fc = nn.Linear(768, num_classes); self.fc.stddev = 0.001

    def forward(self, x):
        x = self.conv1(self.conv0(F.avg_pool2d(x, 5, stride=3)))
        return self.fc(F.adaptive_avg_pool2d(x, (1, 1)).flatten(1))


class Inception3(nn.Module):
    def __init__(self, num_classes=1000, aux_logits=True, transform_input=False, inception_blocks=None, init_weights=None, dropout=0.5):
        super().__init__()
        self.aux_logits, self.transform_input = aux_logits, transform_input
        self.Conv2d_1a_3x3 = BasicConv2d(3, 32, kernel_size=3, stride=2); self.Conv2d_2a_3x3 = BasicConv2d(32, 32, kernel_size=3)
        self.Conv2d_2b_3x3 = BasicConv2d(32, 64, kernel_size=3, padding=1); self.maxpool1 = nn.MaxPool2d(3, 2)
        self.Conv2d_3b_1x1 = BasicConv2d(64, 80, kernel_size=1); self.Conv2d_4a_3x3 = BasicConv2d(80, 192, kernel_size=3); self.maxpool2 = nn.MaxPool2d(3, 2)
        self.Mixed_5b = InceptionA(192, 32); self.Mixed_5c = InceptionA(256, 64); self.Mixed_5d = InceptionA(288, 64)
        self.Mixed_6a = InceptionB(288); self.Mixed_6b = InceptionC(768, 128); self.Mixed_6c = InceptionC(768, 160)
        self.Mixed_6d = InceptionC(768, 160); self.Mixed_6e = InceptionC(768, 192)
        self.AuxLogits = InceptionAuxV3(768, num_classes) if aux_logits else None
        self.Mixed_7a = InceptionD(768); self.Mixed_7b = InceptionE(1280); self.Mixed_7c = InceptionE(2048)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)); self.dropout = nn.Dropout(p=dropout); self.fc = nn.Linear(2048, num_classes)
        if init_weights is None or init_weights: _trunc_init(self, 0.1)

    def forward(self, x):
        if self.transform_input: x = _transform_input(x)
        x = self.maxpool1(self.Conv2d_2b_3x3(self.Conv2d_2a_3x3(self.Conv2d_1a_3x3(x))))
        x = self.maxpool2(self.Conv2d_4a_3x3(self.Conv2d_3b_1x1(x)))
        x = self.Mixed_6e(self.Mixed_6d(self.Mixed_6c(self.Mixed_6b(self.Mixed_6a(self.Mixed_5d(self.Mixed_5c(self.Mixed_5b(x))))))))
        aux = self.AuxLogits(x) if self.AuxLogits is not None and self.training else None
        x = self.Mixed_7c(self.Mixed_7b(self.Mixed_7a(x)))
        x = self.fc(self.dropout(self.avgpool(x).flatten(1)))
        if self.training and self.aux_logits and aux is not None:
            out = (x, aux); return type('InceptionOutputs', (tuple,), {'logits': property(lambda s: s[0]), 'aux_logits': property(lambda s: s[1])})(out)
        return x


@register_model()
def inception_v3(*, weights=None, **kw): _no_weights(weights, kw); return Inception3(**kw)


# ================================================================ shared pieces for the modern families

class StochasticDepth(nn.Module):
    """Drops whole residual branches while training (torchvision.ops.StochasticDepth); mode 'row' (per sample) or 'batch'."""
    def __init__(self, p, mode='row'):
        super().__init__(); self.p, self.mode = p, mode

    def forward(self, x):
        if not self.training or self.p == 0.0: return x
        import vectorphile as vp
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1) if self.mode == 'row' else (1,) * x.ndim
        noise = (vp.rand(*shape) < keep).float()
        return x * (noise / keep if keep > 0 else noise)

    def extra_repr(self): return f'p={self.p}, mode={self.mode}'


class Permute(nn.Module):
    def __init__(self, dims): super().__init__(); self.dims = list(dims)
    def forward(self, x): return x.permute(*self.dims)


class MLP(nn.Sequential):
    """torchvision.ops.MLP: Linear, [norm], activation, Dropout for each hidden size, then Linear and Dropout."""
    def __init__(self, in_channels, hidden_channels, norm_layer=None, activation_layer=nn.ReLU, inplace=None, bias=True, dropout=0.0):
        layers, d = [], in_channels
        for h in hidden_channels[:-1]:
            layers.append(nn.Linear(d, h, bias=bias))
            if norm_layer is not None: layers.append(norm_layer(h))
            layers += [activation_layer() if inplace is None else _act(activation_layer, inplace), nn.Dropout(dropout)]; d = h
        layers += [nn.Linear(d, hidden_channels[-1], bias=bias), nn.Dropout(dropout)]
        super().__init__(*layers)


# ================================================================ EfficientNet v1 / v2

class _MBConvConfig:
    def __init__(self, expand_ratio, kernel, stride, input_channels, out_channels, num_layers, block):
        self.expand_ratio, self.kernel, self.stride = expand_ratio, kernel, stride
        self.input_channels, self.out_channels, self.num_layers, self.block = input_channels, out_channels, num_layers, block

    @staticmethod
    def adjust_channels(c, width_mult, min_value=None): return _make_divisible(c * width_mult, 8, min_value)

    def copy(self):
        import copy
        return copy.copy(self)


class MBConvConfig(_MBConvConfig):
    def __init__(self, expand_ratio, kernel, stride, input_channels, out_channels, num_layers, width_mult=1.0, depth_mult=1.0, block=None):
        super().__init__(expand_ratio, kernel, stride, self.adjust_channels(input_channels, width_mult), self.adjust_channels(out_channels, width_mult),
                         int(math.ceil(num_layers * depth_mult)), block or MBConv)


class FusedMBConvConfig(_MBConvConfig):
    def __init__(self, expand_ratio, kernel, stride, input_channels, out_channels, num_layers, block=None):
        super().__init__(expand_ratio, kernel, stride, input_channels, out_channels, num_layers, block or FusedMBConv)


class MBConv(nn.Module):
    def __init__(self, cnf, stochastic_depth_prob, norm_layer, se_layer=SqueezeExcitation):
        super().__init__()
        if not 1 <= cnf.stride <= 2: raise ValueError('illegal stride value')
        self.use_res_connect = cnf.stride == 1 and cnf.input_channels == cnf.out_channels
        exp = cnf.adjust_channels(cnf.input_channels, cnf.expand_ratio); layers = []
        if exp != cnf.input_channels: layers.append(Conv2dNormActivation(cnf.input_channels, exp, 1, norm_layer=norm_layer, activation_layer=nn.SiLU))
        layers.append(Conv2dNormActivation(exp, exp, cnf.kernel, cnf.stride, groups=exp, norm_layer=norm_layer, activation_layer=nn.SiLU))
        layers.append(se_layer(exp, max(1, cnf.input_channels // 4), activation=partial(nn.SiLU, inplace=True)))
        layers.append(Conv2dNormActivation(exp, cnf.out_channels, 1, norm_layer=norm_layer, activation_layer=None))
        self.block = nn.Sequential(*layers); self.stochastic_depth = StochasticDepth(stochastic_depth_prob, 'row'); self.out_channels = cnf.out_channels

    def forward(self, x):
        r = self.block(x)
        return self.stochastic_depth(r) + x if self.use_res_connect else r


class FusedMBConv(nn.Module):
    def __init__(self, cnf, stochastic_depth_prob, norm_layer):
        super().__init__()
        if not 1 <= cnf.stride <= 2: raise ValueError('illegal stride value')
        self.use_res_connect = cnf.stride == 1 and cnf.input_channels == cnf.out_channels
        exp = cnf.adjust_channels(cnf.input_channels, cnf.expand_ratio)
        if exp != cnf.input_channels:
            layers = [Conv2dNormActivation(cnf.input_channels, exp, cnf.kernel, cnf.stride, norm_layer=norm_layer, activation_layer=nn.SiLU),
                      Conv2dNormActivation(exp, cnf.out_channels, 1, norm_layer=norm_layer, activation_layer=None)]
        else:
            layers = [Conv2dNormActivation(cnf.input_channels, cnf.out_channels, cnf.kernel, cnf.stride, norm_layer=norm_layer, activation_layer=nn.SiLU)]
        self.block = nn.Sequential(*layers); self.stochastic_depth = StochasticDepth(stochastic_depth_prob, 'row'); self.out_channels = cnf.out_channels

    forward = MBConv.forward


class EfficientNet(nn.Module):
    def __init__(self, inverted_residual_setting, dropout, stochastic_depth_prob=0.2, num_classes=1000, norm_layer=None, last_channel=None):
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        layers = [Conv2dNormActivation(3, inverted_residual_setting[0].input_channels, 3, stride=2, norm_layer=norm_layer, activation_layer=nn.SiLU)]
        total = sum(c.num_layers for c in inverted_residual_setting); bid = 0
        for cnf in inverted_residual_setting:
            stage = []
            for _ in range(cnf.num_layers):
                b = cnf.copy()
                if stage: b.input_channels, b.stride = b.out_channels, 1
                stage.append(b.block(b, stochastic_depth_prob * float(bid) / total, norm_layer)); bid += 1
            layers.append(nn.Sequential(*stage))
        lin = inverted_residual_setting[-1].out_channels; lout = last_channel if last_channel is not None else 4 * lin
        layers.append(Conv2dNormActivation(lin, lout, 1, norm_layer=norm_layer, activation_layer=nn.SiLU))
        self.features = nn.Sequential(*layers); self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout, inplace=True), nn.Linear(lout, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                r = 1.0 / math.sqrt(m.out_features); nn.init.uniform_(m.weight, -r, r); nn.init.zeros_(m.bias)

    def forward(self, x): return self.classifier(self.avgpool(self.features(x)).flatten(1))


def _efficientnet_conf(arch, width_mult=1.0, depth_mult=1.0):
    if arch.startswith('efficientnet_b'):
        b = partial(MBConvConfig, width_mult=width_mult, depth_mult=depth_mult)
        return [b(1, 3, 1, 32, 16, 1), b(6, 3, 2, 16, 24, 2), b(6, 5, 2, 24, 40, 2), b(6, 3, 2, 40, 80, 3), b(6, 5, 1, 80, 112, 3),
                b(6, 5, 2, 112, 192, 4), b(6, 3, 1, 192, 320, 1)], None
    Fu, Mb = FusedMBConvConfig, MBConvConfig
    if arch == 'efficientnet_v2_s':
        return [Fu(1, 3, 1, 24, 24, 2), Fu(4, 3, 2, 24, 48, 4), Fu(4, 3, 2, 48, 64, 4), Mb(4, 3, 2, 64, 128, 6), Mb(6, 3, 1, 128, 160, 9),
                Mb(6, 3, 2, 160, 256, 15)], 1280
    if arch == 'efficientnet_v2_m':
        return [Fu(1, 3, 1, 24, 24, 3), Fu(4, 3, 2, 24, 48, 5), Fu(4, 3, 2, 48, 80, 5), Mb(4, 3, 2, 80, 160, 7), Mb(6, 3, 1, 160, 176, 14),
                Mb(6, 3, 2, 176, 304, 18), Mb(6, 3, 1, 304, 512, 5)], 1280
    return [Fu(1, 3, 1, 32, 32, 4), Fu(4, 3, 2, 32, 64, 7), Fu(4, 3, 2, 64, 96, 7), Mb(4, 3, 2, 96, 192, 10), Mb(6, 3, 1, 192, 224, 19),
            Mb(6, 3, 2, 224, 384, 25), Mb(6, 3, 1, 384, 640, 7)], 1280


_EFF = {'b0': (1.0, 1.0, 0.2, None), 'b1': (1.0, 1.1, 0.2, None), 'b2': (1.1, 1.2, 0.3, None), 'b3': (1.2, 1.4, 0.3, None), 'b4': (1.4, 1.8, 0.4, None),
        'b5': (1.6, 2.2, 0.4, 'slow'), 'b6': (1.8, 2.6, 0.5, 'slow'), 'b7': (2.0, 3.1, 0.5, 'slow')}


def _efficientnet(arch, weights, kw):
    _no_weights(weights, kw)
    if arch.startswith('efficientnet_b'):
        w, d, drop, nm = _EFF[arch[-2:]]
        setting, last = _efficientnet_conf(arch, w, d)
        if nm: kw.setdefault('norm_layer', partial(nn.BatchNorm2d, eps=0.001, momentum=0.01))
    else:
        setting, last = _efficientnet_conf(arch); drop = {'s': 0.2, 'm': 0.3, 'l': 0.4}[arch[-1]]
        kw.setdefault('norm_layer', partial(nn.BatchNorm2d, eps=1e-03))
    return EfficientNet(setting, kw.pop('dropout', drop), last_channel=last, **kw)


for _v in list(_EFF) + ['v2_s', 'v2_m', 'v2_l']:
    register_model('efficientnet_' + _v)(lambda *, weights=None, _a='efficientnet_' + _v, **kw: _efficientnet(_a, weights, kw))


# ================================================================ RegNet

class SimpleStemIN(Conv2dNormActivation):
    def __init__(self, width_in, width_out, norm_layer, activation_layer):
        super().__init__(width_in, width_out, kernel_size=3, stride=2, norm_layer=norm_layer, activation_layer=activation_layer)


class BottleneckTransform(nn.Sequential):
    def __init__(self, width_in, width_out, stride, norm_layer, activation_layer, group_width, bottleneck_multiplier, se_ratio):
        from collections import OrderedDict
        w_b = int(round(width_out * bottleneck_multiplier)); g = w_b // group_width; layers = OrderedDict()
        layers['a'] = Conv2dNormActivation(width_in, w_b, 1, 1, norm_layer=norm_layer, activation_layer=activation_layer)
        layers['b'] = Conv2dNormActivation(w_b, w_b, 3, stride, groups=g, norm_layer=norm_layer, activation_layer=activation_layer)
        if se_ratio: layers['se'] = SqueezeExcitation(w_b, int(round(se_ratio * width_in)), activation=activation_layer)
        layers['c'] = Conv2dNormActivation(w_b, width_out, 1, 1, norm_layer=norm_layer, activation_layer=None)
        super().__init__(layers)


class ResBottleneckBlock(nn.Module):
    def __init__(self, width_in, width_out, stride, norm_layer, activation_layer, group_width=1, bottleneck_multiplier=1.0, se_ratio=None):
        super().__init__()
        self.proj = Conv2dNormActivation(width_in, width_out, 1, stride, norm_layer=norm_layer, activation_layer=None) \
            if width_in != width_out or stride != 1 else None
        self.f = BottleneckTransform(width_in, width_out, stride, norm_layer, activation_layer, group_width, bottleneck_multiplier, se_ratio)
        self.activation = _act(activation_layer, True)

    def forward(self, x): return self.activation((self.proj(x) if self.proj is not None else x) + self.f(x))


class AnyStage(nn.Sequential):
    def __init__(self, width_in, width_out, stride, depth, block_constructor, norm_layer, activation_layer, group_width, bottleneck_multiplier,
                 se_ratio=None, stage_index=0):
        super().__init__()
        for i in range(depth):
            self.add_module(f'block{stage_index}-{i}', block_constructor(width_in if i == 0 else width_out, width_out, stride if i == 0 else 1, norm_layer,
                                                                         activation_layer, group_width, bottleneck_multiplier, se_ratio))


def _f32(v):
    import struct
    return struct.unpack('f', struct.pack('f', v))[0]


class BlockParams:
    def __init__(self, depths, widths, group_widths, bottleneck_multipliers, strides, se_ratio=None):
        self.depths, self.widths, self.group_widths, self.bottleneck_multipliers, self.strides, self.se_ratio = (
            depths, widths, group_widths, bottleneck_multipliers, strides, se_ratio)

    @classmethod
    def from_init_params(cls, depth, w_0, w_a, w_m, group_width, bottleneck_multiplier=1.0, se_ratio=None, **kw):
        """The stage widths and depths of the RegNet design space (Radosavovic et al. 2020), in float32 as torchvision does."""
        QUANT, STRIDE = 8, 2
        if w_a < 0 or w_0 <= 0 or w_m <= 1 or w_0 % 8: raise ValueError('Invalid RegNet settings')
        lw = math.log(w_m)
        cont = [_f32(_f32(i * _f32(w_a)) + w_0) for i in range(depth)]
        cap = [round(_f32(_f32(math.log(_f32(c / w_0))) / _f32(lw))) for c in cont]
        widths = [int(round(_f32(_f32(w_0 * _f32(_f32(w_m) ** c)) / QUANT)) * QUANT) for c in cap]
        n_stages = len(set(widths))
        splits = [w != wp or r != rp for w, wp, r, rp in zip(widths + [0], [0] + widths, widths + [0], [0] + widths)]
        stage_widths = [w for w, t in zip(widths, splits[:-1]) if t]
        idx = [d for d, t in enumerate(splits) if t]
        stage_depths = [b - a for a, b in zip(idx[:-1], idx[1:])]
        bms = [bottleneck_multiplier] * n_stages; gws = [group_width] * n_stages
        w_bot = [int(w * b) for w, b in zip(stage_widths, bms)]
        gws = [min(g, wb) for g, wb in zip(gws, w_bot)]
        w_bot = [_make_divisible(wb, g) for wb, g in zip(w_bot, gws)]
        stage_widths = [int(wb / b) for wb, b in zip(w_bot, bms)]
        return cls(stage_depths, stage_widths, gws, bms, [STRIDE] * n_stages, se_ratio)

    def _get_expanded_params(self):
        return zip(self.widths, self.strides, self.depths, self.group_widths, self.bottleneck_multipliers)


class RegNet(nn.Module):
    def __init__(self, block_params, num_classes=1000, stem_width=32, stem_type=None, block_type=None, norm_layer=None, activation=None):
        super().__init__()
        from collections import OrderedDict
        stem_type = stem_type or SimpleStemIN; norm_layer = norm_layer or nn.BatchNorm2d
        block_type = block_type or ResBottleneckBlock; activation = activation or nn.ReLU
        self.stem = stem_type(3, stem_width, norm_layer, activation); cur = stem_width; blocks = []
        for i, (w, s, d, g, b) in enumerate(block_params._get_expanded_params()):
            blocks.append((f'block{i + 1}', AnyStage(cur, w, s, d, block_type, norm_layer, activation, g, b, block_params.se_ratio, stage_index=i + 1))); cur = w
        self.trunk_output = nn.Sequential(OrderedDict(blocks)); self.avgpool = nn.AdaptiveAvgPool2d((1, 1)); self.fc = nn.Linear(cur, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels; nn.init.normal_(m.weight, 0.0, math.sqrt(2.0 / fan_out))
            elif isinstance(m, nn.BatchNorm2d): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear): nn.init.normal_(m.weight, 0.0, 0.01); nn.init.zeros_(m.bias)

    def forward(self, x): return self.fc(self.avgpool(self.trunk_output(self.stem(x))).flatten(1))


_REGNET = {'y_400mf': (16, 48, 27.89, 2.09, 8, 0.25), 'y_800mf': (14, 56, 38.84, 2.4, 16, 0.25), 'y_1_6gf': (27, 48, 20.71, 2.65, 24, 0.25),
           'y_3_2gf': (21, 80, 42.63, 2.66, 24, 0.25), 'y_8gf': (17, 192, 76.82, 2.19, 56, 0.25), 'y_16gf': (18, 200, 106.23, 2.48, 112, 0.25),
           'y_32gf': (20, 232, 115.89, 2.53, 232, 0.25), 'y_128gf': (27, 456, 160.83, 2.52, 264, 0.25),
           'x_400mf': (22, 24, 24.48, 2.54, 16, None), 'x_800mf': (16, 56, 35.73, 2.28, 16, None), 'x_1_6gf': (18, 80, 34.01, 2.25, 24, None),
           'x_3_2gf': (25, 88, 26.31, 2.25, 48, None), 'x_8gf': (23, 80, 49.56, 2.88, 120, None), 'x_16gf': (22, 216, 55.59, 2.1, 128, None),
           'x_32gf': (23, 320, 69.86, 2.0, 168, None)}


def _regnet(key, weights, kw):
    _no_weights(weights, kw); d, w0, wa, wm, g, se = _REGNET[key]
    kw.setdefault('norm_layer', partial(nn.BatchNorm2d, eps=1e-05, momentum=0.1))
    return RegNet(BlockParams.from_init_params(depth=d, w_0=w0, w_a=wa, w_m=wm, group_width=g, se_ratio=se), **kw)


for _k in _REGNET:
    register_model('regnet_' + _k)(lambda *, weights=None, _k=_k, **kw: _regnet(_k, weights, kw))


# ================================================================ ConvNeXt

class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of an (N, C, H, W) tensor."""
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class CNBlock(nn.Module):
    def __init__(self, dim, layer_scale, stochastic_depth_prob, norm_layer=None):
        super().__init__()
        import vectorphile as vp
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.block = nn.Sequential(nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=True), Permute([0, 2, 3, 1]), norm_layer(dim),
                                   nn.Linear(dim, 4 * dim, bias=True), nn.GELU(), nn.Linear(4 * dim, dim, bias=True), Permute([0, 3, 1, 2]))
        self.layer_scale = nn.Parameter(vp.ones(dim, 1, 1) * layer_scale)
        self.stochastic_depth = StochasticDepth(stochastic_depth_prob, 'row')

    def forward(self, x): return self.stochastic_depth(self.layer_scale * self.block(x)) + x


class CNBlockConfig:
    def __init__(self, input_channels, out_channels, num_layers): self.input_channels, self.out_channels, self.num_layers = input_channels, out_channels, num_layers


class ConvNeXt(nn.Module):
    def __init__(self, block_setting, stochastic_depth_prob=0.0, layer_scale=1e-6, num_classes=1000, block=None, norm_layer=None):
        super().__init__()
        block = block or CNBlock; norm_layer = norm_layer or partial(LayerNorm2d, eps=1e-6)
        layers = [Conv2dNormActivation(3, block_setting[0].input_channels, kernel_size=4, stride=4, padding=0, norm_layer=norm_layer,
                                       activation_layer=None, bias=True)]
        total = sum(c.num_layers for c in block_setting); bid = 0
        for cnf in block_setting:
            stage = []
            for _ in range(cnf.num_layers):
                stage.append(block(cnf.input_channels, layer_scale, stochastic_depth_prob * bid / (total - 1.0))); bid += 1
            layers.append(nn.Sequential(*stage))
            if cnf.out_channels is not None:
                layers.append(nn.Sequential(norm_layer(cnf.input_channels), nn.Conv2d(cnf.input_channels, cnf.out_channels, kernel_size=2, stride=2)))
        self.features = nn.Sequential(*layers); self.avgpool = nn.AdaptiveAvgPool2d(1)
        last = block_setting[-1]; lout = last.out_channels if last.out_channels is not None else last.input_channels
        self.classifier = nn.Sequential(norm_layer(lout), nn.Flatten(1), nn.Linear(lout, num_classes))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x): return self.classifier(self.avgpool(self.features(x)))


_CONVNEXT = {'tiny': ([(96, 192, 3), (192, 384, 3), (384, 768, 9), (768, None, 3)], 0.1),
             'small': ([(96, 192, 3), (192, 384, 3), (384, 768, 27), (768, None, 3)], 0.4),
             'base': ([(128, 256, 3), (256, 512, 3), (512, 1024, 27), (1024, None, 3)], 0.5),
             'large': ([(192, 384, 3), (384, 768, 3), (768, 1536, 27), (1536, None, 3)], 0.5)}


def _convnext(k, weights, kw):
    _no_weights(weights, kw); cfg, sd = _CONVNEXT[k]
    return ConvNeXt([CNBlockConfig(*c) for c in cfg], stochastic_depth_prob=kw.pop('stochastic_depth_prob', sd), **kw)


for _k in _CONVNEXT:
    register_model('convnext_' + _k)(lambda *, weights=None, _k=_k, **kw: _convnext(_k, weights, kw))


# ================================================================ Vision Transformer

class MLPBlock(MLP):
    def __init__(self, in_dim, mlp_dim, dropout):
        super().__init__(in_dim, [mlp_dim, in_dim], activation_layer=nn.GELU, inplace=None, dropout=dropout)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.normal_(m.bias, std=1e-6)


class EncoderBlock(nn.Module):
    def __init__(self, num_heads, hidden_dim, mlp_dim, dropout, attention_dropout, norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.num_heads = num_heads
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=attention_dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout); self.ln_2 = norm_layer(hidden_dim); self.mlp = MLPBlock(hidden_dim, mlp_dim, dropout)

    def forward(self, input):
        x = self.ln_1(input)
        x, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.dropout(x) + input
        return x + self.mlp(self.ln_2(x))


class Encoder(nn.Module):
    def __init__(self, seq_length, num_layers, num_heads, hidden_dim, mlp_dim, dropout, attention_dropout, norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        import vectorphile as vp
        from collections import OrderedDict
        self.pos_embedding = nn.Parameter(nn.init.normal_(vp.empty(1, seq_length, hidden_dim), std=0.02))
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.Sequential(OrderedDict((f'encoder_layer_{i}', EncoderBlock(num_heads, hidden_dim, mlp_dim, dropout, attention_dropout, norm_layer))
                                                for i in range(num_layers)))
        self.ln = norm_layer(hidden_dim)

    def forward(self, x): return self.ln(self.layers(self.dropout(x + self.pos_embedding)))


class VisionTransformer(nn.Module):
    def __init__(self, image_size, patch_size, num_layers, num_heads, hidden_dim, mlp_dim, dropout=0.0, attention_dropout=0.0, num_classes=1000,
                 representation_size=None, norm_layer=partial(nn.LayerNorm, eps=1e-6), conv_stem_configs=None):
        super().__init__()
        import vectorphile as vp
        from collections import OrderedDict
        if image_size % patch_size: raise ValueError('Input shape indivisible by patch size!')
        self.image_size, self.patch_size, self.hidden_dim, self.mlp_dim = image_size, patch_size, hidden_dim, mlp_dim
        self.attention_dropout, self.dropout, self.num_classes, self.representation_size, self.norm_layer = (
            attention_dropout, dropout, num_classes, representation_size, norm_layer)
        if conv_stem_configs is not None: raise NotImplementedError('conv_stem_configs is not supported')
        self.conv_proj = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        seq = (image_size // patch_size) ** 2
        self.class_token = nn.Parameter(vp.zeros(1, 1, hidden_dim)); seq += 1
        self.encoder = Encoder(seq, num_layers, num_heads, hidden_dim, mlp_dim, dropout, attention_dropout, norm_layer)
        self.seq_length = seq
        heads = OrderedDict()
        if representation_size is None: heads['head'] = nn.Linear(hidden_dim, num_classes)
        else:
            heads['pre_logits'] = nn.Linear(hidden_dim, representation_size); heads['act'] = nn.Tanh(); heads['head'] = nn.Linear(representation_size, num_classes)
        self.heads = nn.Sequential(heads)
        fan_in = 3 * patch_size * patch_size
        nn.init.trunc_normal_(self.conv_proj.weight, std=math.sqrt(1 / fan_in)); nn.init.zeros_(self.conv_proj.bias)
        if 'pre_logits' in heads:
            nn.init.trunc_normal_(heads['pre_logits'].weight, std=math.sqrt(1 / heads['pre_logits'].in_features)); nn.init.zeros_(heads['pre_logits'].bias)
        nn.init.zeros_(heads['head'].weight); nn.init.zeros_(heads['head'].bias)

    def _process_input(self, x):
        n, c, h, w = x.shape; p = self.patch_size
        if h != self.image_size or w != self.image_size: raise ValueError(f'Wrong image size: expected {self.image_size}, got {h}x{w}')
        x = self.conv_proj(x)
        return x.reshape(n, self.hidden_dim, (h // p) * (w // p)).permute(0, 2, 1)

    def forward(self, x):
        from vectorphile import cat
        x = self._process_input(x); n = x.shape[0]
        x = self.encoder(cat([self.class_token.expand(n, -1, -1), x], 1))
        return self.heads(x[:, 0])


_VIT = {'b_16': (16, 12, 12, 768, 3072), 'b_32': (32, 12, 12, 768, 3072), 'l_16': (16, 24, 16, 1024, 4096), 'l_32': (32, 24, 16, 1024, 4096),
        'h_14': (14, 32, 16, 1280, 5120)}


def _vit(k, weights, kw):
    _no_weights(weights, kw); p, L, H, D, M = _VIT[k]
    return VisionTransformer(kw.pop('image_size', 224), p, L, H, D, M, **kw)


for _k in _VIT:
    register_model('vit_' + _k)(lambda *, weights=None, _k=_k, **kw: _vit(_k, weights, kw))


# ================================================================ Swin Transformer v1 / v2

def _patch_merging_pad(x):
    from vectorphile import cat
    H, W, _ = x.shape[-3:]
    if H % 2 or W % 2: x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
    return cat([x[..., 0::2, 0::2, :], x[..., 1::2, 0::2, :], x[..., 0::2, 1::2, :], x[..., 1::2, 1::2, :]], -1)


class PatchMerging(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__(); self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False); self.norm = norm_layer(4 * dim)

    def forward(self, x): return self.reduction(self.norm(_patch_merging_pad(x)))


class PatchMergingV2(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__(); self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False); self.norm = norm_layer(2 * dim)

    def forward(self, x): return self.norm(self.reduction(_patch_merging_pad(x)))


def _get_relative_position_bias(table, index, window_size):
    N = window_size[0] * window_size[1]
    return table[index].view(N, N, -1).permute(2, 0, 1).contiguous().unsqueeze(0)


_MASKS = {}


def _shift_mask(pad_H, pad_W, ws, ss):
    """The (windows, N, N) additive mask that keeps shifted windows from attending across the wrap-around."""
    key = (pad_H, pad_W, tuple(ws), tuple(ss))
    m = _MASKS.get(key)
    if m is None:
        from vectorphile._core.ndarray import array
        lab = [[0] * pad_W for _ in range(pad_H)]; count = 0
        hs = ((0, pad_H - ws[0]), (pad_H - ws[0], pad_H - ss[0]), (pad_H - ss[0], pad_H))
        wsl = ((0, pad_W - ws[1]), (pad_W - ws[1], pad_W - ss[1]), (pad_W - ss[1], pad_W))
        for h0, h1 in hs:
            for w0, w1 in wsl:
                for i in range(h0, h1):
                    for j in range(w0, w1): lab[i][j] = count
                count += 1
        wins = []
        for bi in range(pad_H // ws[0]):
            for bj in range(pad_W // ws[1]):
                wins.append([lab[bi * ws[0] + a][bj * ws[1] + b] for a in range(ws[0]) for b in range(ws[1])])
        m = _MASKS[key] = array([[[0.0 if r[p] == r[q] else -100.0 for q in range(len(r))] for p in range(len(r))] for r in wins], dtype='float32')
    return m


def shifted_window_attention(input, qkv_weight, proj_weight, relative_position_bias, window_size, num_heads, shift_size, attention_dropout=0.0,
                             dropout=0.0, qkv_bias=None, proj_bias=None, logit_scale=None, training=True):
    import vectorphile as vp
    from vectorphile.core.tensor import Tensor
    B, H, W, C = input.shape
    pad_r = (window_size[1] - W % window_size[1]) % window_size[1]; pad_b = (window_size[0] - H % window_size[0]) % window_size[0]
    x = F.pad(input, (0, 0, 0, pad_r, 0, pad_b)) if pad_r or pad_b else input
    _, pad_H, pad_W, _ = x.shape
    shift_size = list(shift_size)
    if window_size[0] >= pad_H: shift_size[0] = 0
    if window_size[1] >= pad_W: shift_size[1] = 0
    if sum(shift_size) > 0: x = vp.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
    nW = (pad_H // window_size[0]) * (pad_W // window_size[1]); N = window_size[0] * window_size[1]
    x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * nW, N, C)
    if logit_scale is not None and qkv_bias is not None:
        L = qkv_bias.numel() // 3
        qkv_bias = vp.cat([qkv_bias[:L], qkv_bias[L:2 * L] * 0.0, qkv_bias[2 * L:]], 0)
    qkv = F.linear(x, qkv_weight, qkv_bias).reshape(x.shape[0], N, 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    if logit_scale is not None:
        attn = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
        attn = attn * vp.clamp(logit_scale, max=math.log(100.0)).exp()
    else:
        attn = (q * (C // num_heads) ** -0.5) @ k.transpose(-2, -1)
    attn = attn + relative_position_bias
    if sum(shift_size) > 0:
        mask = Tensor(_shift_mask(pad_H, pad_W, window_size, shift_size))
        attn = (attn.view(B, nW, num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)).view(-1, num_heads, N, N)
    attn = F.dropout(F.softmax(attn, dim=-1), p=attention_dropout, training=training)
    x = (attn @ v).transpose(1, 2).reshape(x.shape[0], N, C)
    x = F.dropout(F.linear(x, proj_weight, proj_bias), p=dropout, training=training)
    x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C).permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
    if sum(shift_size) > 0: x = vp.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
    return x[:, :H, :W, :].contiguous() if pad_r or pad_b else x


def _relative_position_index(ws):
    from vectorphile._core.ndarray import array
    coords = [(i, j) for i in range(ws[0]) for j in range(ws[1])]
    idx = [((a[0] - b[0] + ws[0] - 1) * (2 * ws[1] - 1)) + (a[1] - b[1] + ws[1] - 1) for a in coords for b in coords]
    return array(idx, dtype='int64')


class ShiftedWindowAttention(nn.Module):
    def __init__(self, dim, window_size, shift_size, num_heads, qkv_bias=True, proj_bias=True, attention_dropout=0.0, dropout=0.0):
        super().__init__()
        if len(window_size) != 2 or len(shift_size) != 2: raise ValueError('window_size and shift_size must be of length 2')
        self.window_size, self.shift_size, self.num_heads = list(window_size), list(shift_size), num_heads
        self.attention_dropout, self.dropout = attention_dropout, dropout
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias); self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.define_relative_position_bias_table(); self.define_relative_position_index()

    def define_relative_position_bias_table(self):
        import vectorphile as vp
        self.relative_position_bias_table = nn.Parameter(vp.zeros((2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1), self.num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def define_relative_position_index(self):
        self.register_buffer('relative_position_index', _relative_position_index(self.window_size))

    def get_relative_position_bias(self):
        return _get_relative_position_bias(self.relative_position_bias_table, self.relative_position_index, self.window_size)

    def forward(self, x):
        return shifted_window_attention(x, self.qkv.weight, self.proj.weight, self.get_relative_position_bias(), self.window_size, self.num_heads,
                                        shift_size=self.shift_size, attention_dropout=self.attention_dropout, dropout=self.dropout,
                                        qkv_bias=self.qkv.bias, proj_bias=self.proj.bias, training=self.training)


class ShiftedWindowAttentionV2(ShiftedWindowAttention):
    def __init__(self, dim, window_size, shift_size, num_heads, qkv_bias=True, proj_bias=True, attention_dropout=0.0, dropout=0.0):
        import vectorphile as vp
        super().__init__(dim, window_size, shift_size, num_heads, qkv_bias, proj_bias, attention_dropout, dropout)
        self.logit_scale = nn.Parameter(vp.log(vp.ones(num_heads, 1, 1) * 10))
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True), nn.ReLU(inplace=True), nn.Linear(512, num_heads, bias=False))
        if qkv_bias:
            L = self.qkv.bias.numel() // 3; b = self.qkv.bias._data.to_flat_list()
            for i in range(L, 2 * L): b[i] = 0.0
            nn.init._put(self.qkv.bias, __import__('vectorphile')._core.ndarray.array(b, dtype='float32'))

    def define_relative_position_bias_table(self):
        from vectorphile._core.ndarray import array
        wh, ww = self.window_size; rows = []
        for i in range(-(wh - 1), wh):
            row = []
            for j in range(-(ww - 1), ww):
                c = []
                for v, w in ((i, wh), (j, ww)):
                    t = v / (w - 1) * 8 if w > 1 else 0.0
                    c.append(math.copysign(math.log2(abs(t) + 1.0) / 3.0, t) if t else 0.0)
                row.append(c)
            rows.append(row)
        self.register_buffer('relative_coords_table', array([rows], dtype='float32'))

    def get_relative_position_bias(self):
        import vectorphile as vp
        b = _get_relative_position_bias(self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads), self.relative_position_index, self.window_size)
        return 16 * vp.sigmoid(b)

    def forward(self, x):
        return shifted_window_attention(x, self.qkv.weight, self.proj.weight, self.get_relative_position_bias(), self.window_size, self.num_heads,
                                        shift_size=self.shift_size, attention_dropout=self.attention_dropout, dropout=self.dropout,
                                        qkv_bias=self.qkv.bias, proj_bias=self.proj.bias, logit_scale=self.logit_scale, training=self.training)


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size, shift_size, mlp_ratio=4.0, dropout=0.0, attention_dropout=0.0, stochastic_depth_prob=0.0,
                 norm_layer=nn.LayerNorm, attn_layer=ShiftedWindowAttention):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn_layer(dim, window_size, shift_size, num_heads, attention_dropout=attention_dropout, dropout=dropout)
        self.stochastic_depth = StochasticDepth(stochastic_depth_prob, 'row'); self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, [int(dim * mlp_ratio), dim], activation_layer=nn.GELU, inplace=None, dropout=dropout)
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.normal_(m.bias, std=1e-6)

    def forward(self, x):
        x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        return x + self.stochastic_depth(self.mlp(self.norm2(x)))


class SwinTransformerBlockV2(SwinTransformerBlock):
    def __init__(self, dim, num_heads, window_size, shift_size, mlp_ratio=4.0, dropout=0.0, attention_dropout=0.0, stochastic_depth_prob=0.0,
                 norm_layer=nn.LayerNorm, attn_layer=ShiftedWindowAttentionV2):
        super().__init__(dim, num_heads, window_size, shift_size, mlp_ratio, dropout, attention_dropout, stochastic_depth_prob, norm_layer, attn_layer)

    def forward(self, x):
        x = x + self.stochastic_depth(self.norm1(self.attn(x)))
        return x + self.stochastic_depth(self.norm2(self.mlp(x)))


class SwinTransformer(nn.Module):
    def __init__(self, patch_size, embed_dim, depths, num_heads, window_size, mlp_ratio=4.0, dropout=0.0, attention_dropout=0.0,
                 stochastic_depth_prob=0.1, num_classes=1000, norm_layer=None, block=None, downsample_layer=PatchMerging):
        super().__init__()
        self.num_classes = num_classes; block = block or SwinTransformerBlock; norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-5)
        layers = [nn.Sequential(nn.Conv2d(3, embed_dim, kernel_size=tuple(patch_size), stride=tuple(patch_size)), Permute([0, 2, 3, 1]), norm_layer(embed_dim))]
        total = sum(depths); bid = 0
        for i_stage in range(len(depths)):
            stage = []; dim = embed_dim * 2 ** i_stage
            for i_layer in range(depths[i_stage]):
                stage.append(block(dim, num_heads[i_stage], window_size=window_size, shift_size=[0 if i_layer % 2 == 0 else w // 2 for w in window_size],
                                   mlp_ratio=mlp_ratio, dropout=dropout, attention_dropout=attention_dropout,
                                   stochastic_depth_prob=stochastic_depth_prob * float(bid) / (total - 1), norm_layer=norm_layer)); bid += 1
            layers.append(nn.Sequential(*stage))
            if i_stage < len(depths) - 1: layers.append(downsample_layer(dim, norm_layer))
        self.features = nn.Sequential(*layers)
        nf = embed_dim * 2 ** (len(depths) - 1)
        self.norm = norm_layer(nf); self.permute = Permute([0, 3, 1, 2]); self.avgpool = nn.AdaptiveAvgPool2d(1); self.flatten = nn.Flatten(1)
        self.head = nn.Linear(nf, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x): return self.head(self.flatten(self.avgpool(self.permute(self.norm(self.features(x))))))


_SWIN = {'t': (96, [2, 2, 6, 2], [3, 6, 12, 24], 0.2), 's': (96, [2, 2, 18, 2], [3, 6, 12, 24], 0.3), 'b': (128, [2, 2, 18, 2], [4, 8, 16, 32], 0.5)}


def _swin(k, v2, weights, kw):
    _no_weights(weights, kw); e, d, h, sd = _SWIN[k]
    extra = dict(block=SwinTransformerBlockV2, downsample_layer=PatchMergingV2) if v2 else {}
    return SwinTransformer([4, 4], e, d, h, [8, 8] if v2 else [7, 7], stochastic_depth_prob=kw.pop('stochastic_depth_prob', sd), **extra, **kw)


for _k in _SWIN:
    register_model('swin_' + _k)(lambda *, weights=None, _k=_k, **kw: _swin(_k, False, weights, kw))
    register_model('swin_v2_' + _k)(lambda *, weights=None, _k=_k, **kw: _swin(_k, True, weights, kw))


# ================================================================ MaxViT

def _conv_out(size, k, s, p): return ((size[0] - k + 2 * p) // s + 1, (size[1] - k + 2 * p) // s + 1)


class MaxVitMBConv(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_ratio, squeeze_ratio, stride, activation_layer, norm_layer, p_stochastic_dropout=0.0):
        super().__init__()
        from collections import OrderedDict
        mid = int(out_channels * expansion_ratio); sqz = int(out_channels * squeeze_ratio)
        self.stochastic_depth = StochasticDepth(p_stochastic_dropout, mode='row') if p_stochastic_dropout else nn.Identity()
        proj = []
        if stride != 1 or in_channels != out_channels:
            proj = [nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=True)]
            if stride == 2: proj = [nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)] + proj
        self.proj = nn.Sequential(*proj)
        L = OrderedDict()
        L['pre_norm'] = norm_layer(in_channels)
        L['conv_a'] = Conv2dNormActivation(in_channels, mid, 1, 1, 0, activation_layer=activation_layer, norm_layer=norm_layer, inplace=None)
        L['conv_b'] = Conv2dNormActivation(mid, mid, 3, stride, 1, activation_layer=activation_layer, norm_layer=norm_layer, groups=mid, inplace=None)
        L['squeeze_excitation'] = SqueezeExcitation(mid, sqz, activation=nn.SiLU)
        L['conv_c'] = nn.Conv2d(mid, out_channels, kernel_size=1, bias=True)
        self.layers = nn.Sequential(L)

    def forward(self, x): return self.proj(x) + self.stochastic_depth(self.layers(x))


class RelativePositionalMultiHeadAttention(nn.Module):
    def __init__(self, feat_dim, head_dim, max_seq_len):
        super().__init__()
        import vectorphile as vp
        from vectorphile._core.ndarray import array
        if feat_dim % head_dim: raise ValueError(f'feat_dim: {feat_dim} must be divisible by head_dim: {head_dim}')
        self.n_heads, self.head_dim = feat_dim // head_dim, head_dim
        self.size = int(math.sqrt(max_seq_len)); self.max_seq_len = max_seq_len
        self.to_qkv = nn.Linear(feat_dim, self.n_heads * head_dim * 3); self.scale_factor = feat_dim ** -0.5
        self.merge = nn.Linear(head_dim * self.n_heads, feat_dim)
        self.relative_position_bias_table = nn.Parameter(vp.empty((2 * self.size - 1) * (2 * self.size - 1), self.n_heads))
        self.register_buffer('relative_position_index', _relative_position_index([self.size, self.size]).reshape((max_seq_len, max_seq_len)))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def get_relative_positional_bias(self):
        b = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(self.max_seq_len, self.max_seq_len, -1)
        return b.permute(2, 0, 1).contiguous().unsqueeze(0)

    def forward(self, x):
        B, G, P, D = x.shape; H, DH = self.n_heads, self.head_dim
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (t.reshape(B, G, P, H, DH).permute(0, 1, 3, 2, 4) for t in (q, k, v))
        att = F.softmax((q @ (k * self.scale_factor).transpose(-2, -1)) + self.get_relative_positional_bias(), dim=-1)
        return self.merge((att @ v).permute(0, 1, 3, 2, 4).reshape(B, G, P, D))


class SwapAxes(nn.Module):
    def __init__(self, a, b): super().__init__(); self.a, self.b = a, b
    def forward(self, x): return x.transpose(self.a, self.b)


class WindowPartition(nn.Module):
    def forward(self, x, p):
        B, C, H, W = x.shape
        return x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p, C)


class WindowDepartition(nn.Module):
    def forward(self, x, p, h_partitions, w_partitions):
        B, G, PP, C = x.shape
        return x.reshape(B, h_partitions, w_partitions, p, p, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, h_partitions * p, w_partitions * p)


class PartitionAttentionLayer(nn.Module):
    def __init__(self, in_channels, head_dim, partition_size, partition_type, grid_size, mlp_ratio, activation_layer, norm_layer,
                 attention_dropout, mlp_dropout, p_stochastic_dropout):
        super().__init__()
        self.n_heads, self.head_dim = in_channels // head_dim, head_dim
        self.n_partitions = grid_size[0] // partition_size; self.partition_type = partition_type; self.grid_size = grid_size
        if partition_type not in ('grid', 'window'): raise ValueError('partition_type must be either "grid" or "window"')
        self.p, self.g = (partition_size, self.n_partitions) if partition_type == 'window' else (self.n_partitions, partition_size)
        self.partition_op, self.departition_op = WindowPartition(), WindowDepartition()
        self.partition_swap = SwapAxes(-2, -3) if partition_type == 'grid' else nn.Identity()
        self.departition_swap = SwapAxes(-2, -3) if partition_type == 'grid' else nn.Identity()
        self.attn_layer = nn.Sequential(norm_layer(in_channels), RelativePositionalMultiHeadAttention(in_channels, head_dim, partition_size ** 2),
                                        nn.Dropout(attention_dropout))
        self.mlp_layer = nn.Sequential(nn.LayerNorm(in_channels), nn.Linear(in_channels, in_channels * mlp_ratio), activation_layer(),
                                       nn.Linear(in_channels * mlp_ratio, in_channels), nn.Dropout(mlp_dropout))
        self.stochastic_dropout = StochasticDepth(p_stochastic_dropout, mode='row')

    def forward(self, x):
        gh, gw = self.grid_size[0] // self.p, self.grid_size[1] // self.p
        x = self.partition_swap(self.partition_op(x, self.p))
        x = x + self.stochastic_dropout(self.attn_layer(x))
        x = x + self.stochastic_dropout(self.mlp_layer(x))
        return self.departition_op(self.departition_swap(x), self.p, gh, gw)


class MaxVitLayer(nn.Module):
    def __init__(self, in_channels, out_channels, squeeze_ratio, expansion_ratio, stride, norm_layer, activation_layer, head_dim, mlp_ratio,
                 mlp_dropout, attention_dropout, p_stochastic_dropout, partition_size, grid_size):
        super().__init__()
        from collections import OrderedDict
        L = OrderedDict()
        L['MBconv'] = MaxVitMBConv(in_channels, out_channels, expansion_ratio, squeeze_ratio, stride, activation_layer, norm_layer, p_stochastic_dropout)
        for kind in ('window', 'grid'):
            L[f'{kind}_attention'] = PartitionAttentionLayer(out_channels, head_dim, partition_size, kind, grid_size, mlp_ratio, activation_layer,
                                                             nn.LayerNorm, attention_dropout, mlp_dropout, p_stochastic_dropout)
        self.layers = nn.Sequential(L)

    def forward(self, x): return self.layers(x)


class MaxVitBlock(nn.Module):
    def __init__(self, in_channels, out_channels, squeeze_ratio, expansion_ratio, norm_layer, activation_layer, head_dim, mlp_ratio, mlp_dropout,
                 attention_dropout, partition_size, input_grid_size, n_layers, p_stochastic):
        super().__init__()
        if len(p_stochastic) != n_layers: raise ValueError(f'p_stochastic must have length n_layers={n_layers}, got {len(p_stochastic)}')
        self.layers = nn.ModuleList(); self.grid_size = _conv_out(input_grid_size, 3, 2, 1)
        for idx, p in enumerate(p_stochastic):
            self.layers.append(MaxVitLayer(in_channels if idx == 0 else out_channels, out_channels, squeeze_ratio, expansion_ratio, 2 if idx == 0 else 1,
                                           norm_layer, activation_layer, head_dim, mlp_ratio, mlp_dropout, attention_dropout, p, partition_size, self.grid_size))

    def forward(self, x):
        for layer in self.layers: x = layer(x)
        return x


class MaxVit(nn.Module):
    def __init__(self, input_size, stem_channels, partition_size, block_channels, block_layers, head_dim, stochastic_depth_prob, norm_layer=None,
                 activation_layer=nn.GELU, squeeze_ratio=0.25, expansion_ratio=4, mlp_ratio=4, mlp_dropout=0.0, attention_dropout=0.0, num_classes=1000):
        super().__init__()
        norm_layer = norm_layer or partial(nn.BatchNorm2d, eps=1e-3, momentum=0.01)
        size = tuple(input_size); s = _conv_out(size, 3, 2, 1)
        for _ in block_channels:
            s = _conv_out(s, 3, 2, 1)
            if s[0] % partition_size or s[1] % partition_size:
                raise ValueError(f'Input size {input_size} is not divisible by partition size {partition_size} at every block')
        self.stem = nn.Sequential(
            Conv2dNormActivation(3, stem_channels, 3, stride=2, norm_layer=norm_layer, activation_layer=activation_layer, bias=False, inplace=None),
            Conv2dNormActivation(stem_channels, stem_channels, 3, stride=1, norm_layer=None, activation_layer=None, bias=True))
        size = _conv_out(size, 3, 2, 1); self.partition_size = partition_size
        self.blocks = nn.ModuleList()
        total = sum(block_layers); ps = [stochastic_depth_prob * i / (total - 1) if total > 1 else 0.0 for i in range(total)]; pi = 0
        for cin, cout, n in zip([stem_channels] + list(block_channels[:-1]), block_channels, block_layers):
            self.blocks.append(MaxVitBlock(cin, cout, squeeze_ratio, expansion_ratio, norm_layer, activation_layer, head_dim, mlp_ratio, mlp_dropout,
                                           attention_dropout, partition_size, size, n, ps[pi:pi + n]))
            size = self.blocks[-1].grid_size; pi += n
        c = block_channels[-1]
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.LayerNorm(c), nn.Linear(c, c), nn.Tanh(), nn.Linear(c, num_classes, bias=False))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks: x = b(x)
        return self.classifier(x)


@register_model()
def maxvit_t(*, weights=None, **kw):
    _no_weights(weights, kw)
    return MaxVit(kw.pop('input_size', (224, 224)), 64, 7, [64, 128, 256, 512], [2, 2, 5, 2], 32, kw.pop('stochastic_depth_prob', 0.2), **kw)
