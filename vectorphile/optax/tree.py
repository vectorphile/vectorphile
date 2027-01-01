"""The same tree arithmetic under its short names (optax.tree), plus the tree walkers themselves"""
from . import _tree as _T

add = _T.tree_add
add_scale = _T.tree_add_scale
allclose = _T.tree_allclose
batch_shape = _T.tree_batch_shape
bias_correction = _T.tree_bias_correction
cast = _T.tree_cast
cast_like = _T.tree_cast_like
clip = _T.tree_clip
conj = _T.tree_conj
div = _T.tree_div
dtype = _T.tree_dtype
full_like = _T.tree_full_like
get = _T.tree_get
get_all_with_path = _T.tree_get_all_with_path
map_params = _T.tree_map_params
max = _T.tree_max          # noqa: A001
min = _T.tree_min          # noqa: A001
mul = _T.tree_mul
norm = _T.tree_norm
ones_like = _T.tree_ones_like
random_like = _T.tree_random_like
real = _T.tree_real
scale = _T.tree_scale
set = _T.tree_set          # noqa: A001
size = _T.tree_size
split_key_like = _T.tree_split_key_like
sub = _T.tree_sub
sum = _T.tree_sum          # noqa: A001
update_infinity_moment = _T.tree_update_infinity_moment
update_moment = _T.tree_update_moment
update_moment_per_elem_norm = _T.tree_update_moment_per_elem_norm
vdot = _T.tree_vdot
where = _T.tree_where
zeros_like = _T.tree_zeros_like

map = _T.tree_map          # noqa: A001
leaves = _T.tree_leaves
flatten = _T.tree_flatten
unflatten = _T.tree_unflatten
structure = _T.tree_structure
reduce = _T.tree_reduce
leaves_with_path = _T.tree_leaves_with_path
