"""A fitted decision tree as text or as a Graphviz drawing."""
import io

import vectorphile.numpy as np
from vectorphile.ml._arr import fitted
from vectorphile.ml.tree import Tree

__all__ = ['export_text', 'export_graphviz']


def _num(v, digits):
    """A rounded number the way an array prints it: whole numbers without a fraction stay floats"""
    return str(round(float(v), digits))


def export_text(decision_tree, *, feature_names=None, class_names=None, max_depth=10, spacing=3, decimals=2, show_weights=False):
    """The rules of the tree, one line per test"""
    fitted(decision_tree, 'tree_'); t = decision_tree.tree_; by_class = t.task == 0
    if max_depth < 0 or spacing < 1 or decimals < 0: raise ValueError('max_depth and decimals must be 0 or more and spacing 1 or more.')
    if feature_names is not None and len(feature_names) != t.n_features: raise ValueError(f'feature_names must contain {t.n_features} elements, got {len(feature_names)}')
    if by_class and class_names is not None and len(class_names) != t.n_out: raise ValueError(f'When `class_names` is an array, it should contain as many items as `decision_tree.classes_`. Got {len(class_names)} while the tree was fitted with {t.n_out} classes.')
    names = class_names if class_names is not None else getattr(decision_tree, 'classes_', None); F, T, L, R = t.feature.tolist(), t.threshold.tolist(), t.children_left.tolist(), t.children_right.tolist()
    V = t.value[:, 0, :].tolist(); W = t.weighted_n_node_samples.tolist() if show_weights else None; out = []; below = [1] * len(L)
    for k in range(len(L) - 1, -1, -1):
        if L[k] >= 0: below[k] = 1 + max(below[L[k]], below[R[k]])
    stack = [(0, 1, None)]
    while stack:
        k, depth, line = stack.pop()
        if line is not None: out.append(line)
        if k < 0: continue
        dent = (('|' + ' ' * spacing) * depth)[:-spacing] + '-' * spacing
        if depth <= max_depth + 1 and L[k] >= 0:
            name = feature_names[F[k]] if feature_names is not None else f'feature_{F[k]}'; at = f'{T[k]:.{decimals}f}'
            stack += [(R[k], depth + 1, f'{dent} {name} >  {at}'), (L[k], depth + 1, f'{dent} {name} <= {at}')]
        elif L[k] < 0:
            if by_class:
                text = f' class: {names[max(range(len(V[k])), key=V[k].__getitem__)]}'
                if show_weights: text = ' weights: [' + ', '.join(f'{v * W[k]:.{decimals}f}' for v in V[k]) + ']' + text
            else: text = f' value: [{V[k][0]:.{decimals}f}]'
            out.append(dent + text)
        else: out.append(f'{dent} truncated branch of depth {below[k]}')
    return '\n'.join(out) + '\n'


def _colors(n):
    """n hues spread evenly around the colour wheel"""
    out, s, v = [], 0.75, 0.9; c = s * v; m = v - c
    for h in np.arange(25, 385, 360.0 / n).astype('int64').tolist():
        q = h / 60.0; x = c * (1 - abs(q % 2 - 1)); out.append([int(255 * (z + m)) for z in [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x), (c, x, 0)][int(q)]])
    return out


def _rgb(c):
    """A colour given as '#rrggbb' or three numbers from 0 to 1"""
    if isinstance(c, str):
        if len(c) != 7 or c[0] != '#': raise ValueError(f"fill_colors takes '#rrggbb' or (r, g, b), not {c!r}")
        return [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    return [int(round(255 * float(v))) for v in c]


def export_graphviz(decision_tree, out_file=None, *, max_depth=None, feature_names=None, class_names=None, label='all', filled=False, leaves_parallel=False, impurity=True, node_ids=False, proportion=False,
                    rotate=False, rounded=False, special_characters=False, precision=3, fontname='helvetica', fill_colors=None):
    """The tree in the DOT language of Graphviz: a string, or written to out_file (a name or an open file)"""
    if isinstance(decision_tree, Tree): t, criterion = decision_tree, 'impurity'
    else: fitted(decision_tree, 'tree_'); t, criterion = decision_tree.tree_, decision_tree.criterion
    if feature_names is not None and len(feature_names) != t.n_features: raise ValueError(f'Length of feature_names, {len(feature_names)} does not match number of features, {t.n_features}')
    if label not in ('all', 'root', 'none'): raise ValueError(f"label must be 'all', 'root' or 'none', not {label!r}")
    F, T, L, R, N, W, I = (v.tolist() for v in (t.feature, t.threshold, t.children_left, t.children_right, t.n_node_samples, t.weighted_n_node_samples, t.impurity)); V = t.value[:, 0, :].tolist(); K = t.n_out
    hash_, sub, end, le, br, close, start = ('&#35;', '<SUB>', '</SUB>', '&le;', '<br/>', '>', '<') if special_characters else ('#', '[', ']', '<=', '\\n', '"', '"')
    esc = lambda s: str(s).replace('"', '\\"')
    if filled:
        if fill_colors is not None and len(fill_colors) != K: raise ValueError(f'fill_colors has {len(fill_colors)} elements but tree has {K} classes')
        shades = [_rgb(c) for c in fill_colors] if fill_colors is not None else _colors(K); flat = [v[0] for v in V]; low, high = min(flat), max(flat)

    def fill(k):
        if K == 1: base = shades[0]; a = 0.0 if low == high else (V[k][0] - low) / (high - low)
        else: s = sorted(V[k], reverse=True); base = shades[max(range(K), key=V[k].__getitem__)]; a = (s[0] - s[1]) / (1 - s[1])
        return '#' + ''.join(f'{int(round(a * c + (1 - a) * 255, 0)):02x}' for c in base)

    def text(k):
        said = label == 'all' or label == 'root' and k == 0; lines = []
        if node_ids: lines.append(('node ' if said else '') + hash_ + str(k))
        if L[k] >= 0: lines.append(f'{esc(feature_names[F[k]]) if feature_names is not None else f"x{sub}{F[k]}{end}"} {le} {_num(T[k], precision)}')
        if impurity: lines.append((f'{criterion} = ' if said else '') + _num(I[k], precision))
        lines.append(('samples = ' if said else '') + (f'{round(100.0 * N[k] / N[0], 1)}%' if proportion else str(N[k])))
        v = V[k] if proportion or K == 1 else [q * W[k] for q in V[k]]; whole = K > 1 and not proportion and all(float(q).is_integer() for q in v); v = [str(int(q)) if whole else _num(q, precision) for q in v]
        lines.append(('value = ' if said else '') + (v[0] if K == 1 else '[' + ', '.join(v) + ']'))
        if class_names is not None and class_names is not False and K > 1:
            j = max(range(K), key=V[k].__getitem__); lines.append(('class = ' if said else '') + (f'y{sub}{j}{end}' if class_names is True else esc(class_names[j])))
        return start + br.join(lines) + close

    style = [s for s, on in (('filled', filled), ('rounded', rounded)) if on]; out = ['digraph Tree {\n', 'node [shape=box' + (f', style="{", ".join(style)}", color="black"' if style else '') + f', fontname="{fontname}"] ;\n']
    if leaves_parallel: out.append('graph [ranksep=equally, splines=polyline] ;\n')
    out.append(f'edge [fontname="{fontname}"] ;\n')
    if rotate: out.append('rankdir=LR ;\n')
    ranks = {'leaves': []}; stack = [(0, -1, 0)]
    while stack:
        k, up, depth = stack.pop(); shown = max_depth is None or depth <= max_depth
        ranks.setdefault(str(depth) if shown and L[k] >= 0 else 'leaves', []).append(str(k))
        out.append(f'{k} [label={text(k)}' + (f', fillcolor="{fill(k)}"' if filled else '') + '] ;\n' if shown else f'{k} [label="(...)"' + (', fillcolor="#C0C0C0"' if filled else '') + '] ;\n')
        if up >= 0: out.append(f'{up} -> {k}' + (f' [labeldistance=2.5, labelangle={(-45 if rotate else 45) * (1 if k == 1 else -1)}, headlabel="{k == 1}"]' if up == 0 and shown else '') + ' ;\n')
        if shown and L[k] >= 0: stack += [(R[k], k, depth + 1), (L[k], k, depth + 1)]
    if leaves_parallel: out += ['{rank=same ; ' + '; '.join(ranks[r]) + '} ;\n' for r in sorted(ranks)]
    out = ''.join(out) + '}'
    if out_file is None: return out
    if isinstance(out_file, str):
        with io.open(out_file, 'w', encoding='utf-8') as f: f.write(out)
    else: out_file.write(out)
