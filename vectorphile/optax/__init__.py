"""vectorphile.optax: Optax's interface, on vectorphile arrays.

An optimizer here is what it is in Optax: a pair of pure functions,

    state = opt.init(params)
    updates, state = opt.update(grads, state, params)
    params = optax.apply_updates(params, updates)

built by chaining small gradient transformations.  ``params`` is any nesting of
dicts, lists, tuples and named tuples whose leaves are vectorphile arrays (or
vectorphile Tensors, which are unwrapped on the way in).

    from vectorphile import optax
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3, weight_decay=1e-2))

Names, argument names, defaults and state fields follow Optax 0.2.9.  Two things
differ by design: a step counter is a Python whole number where Optax holds a
32-bit array, and random keys are plain tuples of whole numbers, so the noise
``add_noise`` draws is normal but is not the stream JAX would draw.
"""
from . import _tree
from . import losses, projections, schedules, tree, tree_utils
from ._linesearch import (BacktrackingLinesearchInfo, ScaleByBacktrackingLinesearchState, ScaleByZoomLinesearchState, ZoomLinesearchInfo,
                          lbfgs, scale_by_backtracking_linesearch, scale_by_zoom_linesearch, value_and_grad_from_state)
from ._alias import (adabelief, adadelta, adafactor, adagrad, adam, adamax, adamaxw, adamw, adan, amsgrad, fromage, lamb, lars, lion, nadam,
                     nadamw, noisy_sgd, novograd, optimistic_adam, optimistic_adam_v2, optimistic_gradient_descent, polyak_sgd, radam,
                     rmsprop, rprop, sgd, sign_sgd, signum, sm3, yogi)
from ._base import (EmptyState, GradientTransformation, GradientTransformationExtraArgs, NO_PARAMS_MSG, Schedule, TransformInitFn,
                    TransformUpdateExtraArgsFn, TransformUpdateFn, identity, init_empty_state, set_to_zero, stateless, stateless_with_tree_map,
                    with_extra_args_support)
from ._transform import (AddDecayedWeightsState, AddNoiseState, ApplyEvery, EmaState, FactoredState, NonNegativeParamsState,
                         ScaleByAdaDeltaState, ScaleByAdamState, ScaleByAdanState, ScaleByAmsgradState, ScaleByBeliefState,
                         ScaleByDistanceOverGradientsState, ScaleByLBFGSState, ScaleByLionState, ScaleByNovogradState,
                         ScaleByOptimisticGradientState, ScaleByRmsState, ScaleByRmsWithCountState, ScaleByRpropState, ScaleByRssState,
                         ScaleByRStdDevState, ScaleByRStdDevWithCountState, ScaleByScheduleState, ScaleBySM3State, ScaleByTrustRatioState,
                         ScaleState, TraceState, WeightDecaySchedule, ZeroNansState, adaptive_grad_clip, add_decayed_weights, add_noise,
                         apply_every, apply_updates, bias_correction, centralize, clip, clip_by_block_rms, clip_by_global_norm, ema,
                         global_norm, incremental_update, keep_params_nonnegative, normalize_by_update_norm, per_example_global_norm_clip,
                         per_example_layer_norm_clip, periodic_update, safe_increment, safe_norm, safe_root_mean_squares, scale,
                         scale_by_adadelta, scale_by_adam, scale_by_adamax, scale_by_adan, scale_by_amsgrad, scale_by_belief,
                         scale_by_distance_over_gradients, scale_by_factored_rms, scale_by_lbfgs, scale_by_learning_rate, scale_by_lion,
                         scale_by_novograd, scale_by_optimistic_gradient, scale_by_param_block_norm, scale_by_param_block_rms,
                         scale_by_polyak, scale_by_radam, scale_by_rms, scale_by_rprop, scale_by_rss, scale_by_schedule, scale_by_sign,
                         scale_by_sm3, scale_by_stddev, scale_by_trust_ratio, scale_by_yogi, trace, unitwise_clip, unitwise_norm,
                         update_infinity_moment, update_moment, update_moment_per_elem_norm, zero_nans)
from ._wrappers import (ApplyIfFiniteState, ConditionallyMaskState, ConditionallyTransformState, LookaheadParams, LookaheadState, MaskedNode,
                        MaskedState, MonitorState, MultiSteps, MultiStepsState, MultiTransformState, PartitionState,
                        ShouldSkipUpdateFunction, SnapshotState, apply_if_finite, chain, conditionally_mask, conditionally_transform, flatten,
                        freeze, lookahead, masked, measure_with_ema, monitor, multi_transform, named_chain, partition, selective_transform,
                        skip_large_updates, skip_not_finite, snapshot)
from .losses import (convex_kl_divergence, cosine_distance, cosine_similarity, ctc_loss, ctc_loss_with_forward_probs, hinge_loss, huber_loss,
                     kl_divergence, l2_loss, log_cosh, ntxent, poly_loss_cross_entropy, safe_softmax_cross_entropy,
                     sigmoid_binary_cross_entropy, sigmoid_focal_loss, smooth_labels, softmax_cross_entropy,
                     softmax_cross_entropy_with_integer_labels, squared_error)
from .schedules import (InjectHyperparamsState, constant_schedule, cosine_decay_schedule, cosine_onecycle_schedule, exponential_decay,
                        inject_hyperparams, join_schedules, linear_onecycle_schedule, linear_schedule, piecewise_constant_schedule,
                        piecewise_interpolate_schedule, polynomial_schedule, sgdr_schedule, warmup_constant_schedule,
                        warmup_cosine_decay_schedule, warmup_exponential_decay_schedule)

__version__ = '0.2.9'

from . import assignment, contrib, microbatching, perturbations, second_order
from ._linalg import matrix_inverse_pth_root, nnls, power_iteration, scale_gradient
from ._tree import DictKey, GetAttrKey, NamedTupleKey, ParamsPlaceholder, SequenceKey
