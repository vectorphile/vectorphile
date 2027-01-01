"""The ONNX backend interface (onnxruntime.backend): prepare a model once, run it many times"""
from __future__ import annotations


class OnnxRuntimeBackendRep:
    """A prepared model. run(inputs) takes one array, a list of arrays in the order of the model's inputs, or a dict by name."""
    def __init__(self, session): self._session = session

    def run(self, inputs, **kwargs):
        names = [a.name for a in self._session.get_inputs()]
        if isinstance(inputs, dict): feed = inputs
        elif isinstance(inputs, (list, tuple)):
            if len(inputs) != len(names): raise RuntimeError('Model expects %d inputs, %d were given' % (len(names), len(inputs)))
            feed = dict(zip(names, inputs))
        else:
            if len(names) != 1: raise RuntimeError('Model expects %d inputs' % (len(names),))
            feed = {names[0]: inputs}
        return self._session.run(None, feed, kwargs.get('run_options'))


def supports_device(device): return str(device).upper().split(':')[0] == 'CPU'


def is_compatible(model, device=None, **kwargs):
    """Whether vectorphile can run every operator of the model (on the CPU)"""
    from vectorphile.onnxruntime import InferenceSession
    if device is not None and not supports_device(device): return False
    try: InferenceSession(model)
    except (NotImplementedError, ValueError): return False
    return True


def prepare(model, device=None, **kwargs):
    from vectorphile.onnxruntime import InferenceSession, SessionOptions
    if device is not None and not supports_device(device): raise RuntimeError("Incompatible device expected '%s', got 'CPU'" % (device,))
    options = SessionOptions()
    for k, v in kwargs.items():
        if hasattr(options, k): setattr(options, k, v)
    return OnnxRuntimeBackendRep(model if isinstance(model, InferenceSession) else InferenceSession(model, options))


def run(model, inputs, device=None, **kwargs): return prepare(model, device, **kwargs).run(inputs)
