"""What a program sees through ONNX Runtime's Python interface, as plain values.

probe(ort, np, models, folder) is run twice: by scripts/make_onnxruntime_reference.py with ONNX Runtime and NumPy,
and by tests/test_onnxruntime_api.py with vectorphile.onnxruntime and vectorphile.numpy.  The two results must match.
"""
import json
import os
import threading


def _args(items): return [[a.name, a.type, a.shape] for a in items]


def _error(fn):
    try: fn()
    except Exception as e:      # noqa: BLE001
        return [c.__name__ for c in type(e).__mro__ if c.__name__ in ('Fail', 'InvalidArgument', 'NoSuchFile', 'InvalidProtobuf', 'InvalidGraph', 'NotImplemented', 'RuntimeException', 'ValueError', 'TypeError', 'RuntimeError')][:1]
    return 'no error'


def _values(outs): return [[str(o.dtype), list(o.shape), o.astype('float64').reshape(-1).tolist()] for o in outs]


def probe(ort, np, models, folder):
    out = {}
    m1, m2 = models['linear'], models['two']
    x = np.asarray([[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]], dtype='float32')
    w = np.asarray([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]], dtype='float32')

    # a session and what the model says about itself
    s = ort.InferenceSession(m1, providers=['CPUExecutionProvider'])
    out['inputs'] = _args(s.get_inputs()); out['outputs'] = _args(s.get_outputs()); out['overridable'] = _args(s.get_overridable_initializers())
    meta = s.get_modelmeta()
    out['meta'] = [meta.producer_name, meta.graph_name, meta.domain, meta.description, meta.graph_description, meta.version, [list(p) for p in sorted(meta.custom_metadata_map.items())]]
    out['providers'] = s.get_providers(); out['provider_options'] = sorted(s.get_provider_options())
    out['cpu_available'] = 'CPUExecutionProvider' in ort.get_available_providers(); out['cpu_known'] = 'CPUExecutionProvider' in ort.get_all_providers()
    out['device'] = ort.get_device(); out['version_is_text'] = isinstance(ort.get_version_string(), str) and ort.get_version_string() == ort.__version__

    # running
    out['run'] = _values(s.run(None, {'X': x}))
    out['run_named'] = _values(s.run(['Y'], {'X': x}))
    out['run_twice_named'] = _values(s.run(['Y', 'Y'], {'X': x}))
    out['run_override'] = _values(s.run(None, {'X': x, 'W': w}))
    out['run_with_options'] = _values(s.run(None, {'X': x}, ort.RunOptions()))
    out['run_batch_of_5'] = [list(o.shape) for o in s.run(None, {'X': np.zeros((5, 3), dtype='float32')})]
    out['err_wrong_name'] = _error(lambda: s.run(None, {'Q': x}))
    out['err_missing'] = _error(lambda: s.run(None, {}))
    out['err_wrong_type'] = _error(lambda: s.run(None, {'X': x.astype('float64')}))
    out['err_wrong_rank'] = _error(lambda: s.run(None, {'X': x[0]}))
    out['err_wrong_size'] = _error(lambda: s.run(None, {'X': np.zeros((2, 4), dtype='float32')}))
    out['err_wrong_output'] = _error(lambda: s.run(['nope'], {'X': x}))
    out['err_no_file'] = _error(lambda: ort.InferenceSession(os.path.join(folder, 'not_there.onnx'), providers=['CPUExecutionProvider']))
    out['err_not_a_model'] = _error(lambda: ort.InferenceSession(b'\xff\xff\xff\xff not a model', providers=['CPUExecutionProvider']))
    out['err_unknown_operator'] = _error(lambda: ort.InferenceSession(models['unknown'], providers=['CPUExecutionProvider']))

    # a model from a file; two inputs and two outputs
    path = os.path.join(folder, 'two.onnx')
    with open(path, 'wb') as f: f.write(m2)
    t = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    out['two_inputs'] = _args(t.get_inputs()); out['two_outputs'] = _args(t.get_outputs())
    feed = {'A': np.asarray([3, 4], dtype='int64'), 'B': np.asarray([[1.5, 2.5], [0.5, -1.0], [2.0, 2.0]], dtype='float32')}
    out['two_run'] = _values(t.run(None, feed)); out['two_run_one'] = _values(t.run(['T'], feed)); out['two_run_reversed'] = _values(t.run(['T', 'S'], feed))

    # options
    o = ort.SessionOptions()
    out['session_defaults'] = [o.enable_cpu_mem_arena, o.enable_mem_pattern, o.enable_mem_reuse, o.enable_profiling, int(o.execution_mode), int(o.graph_optimization_level), o.inter_op_num_threads,
                               o.intra_op_num_threads, o.log_severity_level, o.log_verbosity_level, o.logid, o.optimized_model_filepath, o.profile_file_prefix, o.use_deterministic_compute]
    o.add_session_config_entry('session.load_model_format', 'ONNX'); out['config_entry'] = o.get_session_config_entry('session.load_model_format')
    out['err_no_config_entry'] = _error(lambda: o.get_session_config_entry('never.set'))
    r = ort.RunOptions(); out['run_defaults'] = [r.log_severity_level, r.log_verbosity_level, r.logid, r.terminate, r.only_execute_path_to_fetches]
    r.add_run_config_entry('a.b', '1'); out['run_entry'] = r.get_run_config_entry('a.b')
    L, E = ort.GraphOptimizationLevel, ort.ExecutionMode
    out['enums'] = [int(L.ORT_DISABLE_ALL), int(L.ORT_ENABLE_BASIC), int(L.ORT_ENABLE_EXTENDED), int(L.ORT_ENABLE_ALL), int(E.ORT_SEQUENTIAL), int(E.ORT_PARALLEL), L.ORT_ENABLE_ALL == L.ORT_ENABLE_ALL, L.ORT_ENABLE_ALL.name]

    # the same answers at every optimization level, and with a size named in the model fixed
    for name, level in (('off', L.ORT_DISABLE_ALL), ('basic', L.ORT_ENABLE_BASIC), ('all', L.ORT_ENABLE_ALL)):
        o = ort.SessionOptions(); o.graph_optimization_level = level
        out['run_optimization_' + name] = _values(ort.InferenceSession(m1, o, providers=['CPUExecutionProvider']).run(None, {'X': x}))
    o = ort.SessionOptions(); o.add_free_dimension_override_by_name('batch', 2)
    fixed = ort.InferenceSession(m1, o, providers=['CPUExecutionProvider'])
    out['fixed_inputs'] = _args(fixed.get_inputs()); out['fixed_run'] = _values(fixed.run(None, {'X': x}))
    o = ort.SessionOptions(); held = ort.OrtValue.ortvalue_from_numpy(w); o.add_initializer('W', held)       # ONNX Runtime reads the value's memory later: it must stay alive
    out['added_initializer'] = _values(ort.InferenceSession(m1, o, providers=['CPUExecutionProvider']).run(None, {'X': x}))
    out['options_returned'] = s.get_session_options().profile_file_prefix

    # values
    v = ort.OrtValue.ortvalue_from_numpy(x)
    out['ortvalue'] = [v.shape(), v.data_type(), v.element_type(), v.is_tensor(), v.is_sparse_tensor(), v.is_tensor_sequence(), v.has_value(), v.device_name(), v.numpy().reshape(-1).tolist()]
    z = ort.OrtValue.ortvalue_from_shape_and_type([2, 3], np.int64, 'cpu')
    out['ortvalue_empty'] = [z.shape(), z.data_type(), z.element_type(), list(z.numpy().shape), str(z.numpy().dtype)]
    out['ortvalue_kinds'] = [[ort.OrtValue.ortvalue_from_numpy(np.zeros((1,), dtype=d)).data_type(), ort.OrtValue.ortvalue_from_numpy(np.zeros((1,), dtype=d)).element_type()]
                             for d in ('float32', 'float64', 'float16', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64', 'bool')]
    got = s.run_with_ort_values(['Y'], {'X': v})
    out['run_with_ort_values'] = [type(got[0]).__name__, got[0].shape(), got[0].data_type(), got[0].numpy().reshape(-1).tolist()]

    # bindings
    b = s.io_binding(); b.bind_cpu_input('X', x); b.bind_output('Y'); s.run_with_iobinding(b)
    out['binding'] = _values(b.copy_outputs_to_cpu()); out['binding_values'] = [[type(q).__name__, q.shape()] for q in b.get_outputs()]
    b = s.io_binding(); b.bind_ortvalue_input('X', v); target = ort.OrtValue.ortvalue_from_shape_and_type([2, 2], np.float32, 'cpu'); b.bind_ortvalue_output('Y', target); s.run_with_iobinding(b)
    out['binding_into_value'] = target.numpy().reshape(-1).tolist()
    b.clear_binding_inputs(); b.clear_binding_outputs()

    # profiling
    o = ort.SessionOptions(); o.enable_profiling = True; o.profile_file_prefix = os.path.join(folder, 'profile')
    p = ort.InferenceSession(m1, o, providers=['CPUExecutionProvider']); p.run(None, {'X': x}); name = p.end_profiling()
    with open(name) as f: events = json.load(f)
    nodes = [e for e in events if e.get('cat') == 'Node']
    out['profile'] = [name.startswith(os.path.join(folder, 'profile')), name.endswith('.json'), isinstance(events, list), len(nodes) > 0,
                      all(k in nodes[0] for k in ('name', 'dur', 'ts', 'ph', 'pid', 'tid', 'args')), 'op_name' in nodes[0]['args'], p.get_profiling_start_time_ns() > 0]

    # in the background
    done, box = threading.Event(), {}
    def finished(results, user_data, error): box.update(results=results, user_data=user_data, error=error); done.set()
    s.run_async(None, {'X': x}, finished, 'mine'); done.wait(30)
    out['run_async'] = [_values(box['results']), box['user_data'], box['error']]

    # the ONNX backend interface
    from_backend = ort.backend.prepare(m1).run([x]) if hasattr(ort, 'backend') else __import__('onnxruntime.backend').backend.prepare(m1).run([x])
    out['backend'] = _values(from_backend)
    return out
