"""Job-scoped wall times. No CUDA estimates or media in the measurements."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_active = ContextVar("job_measurements", default=None)


@contextmanager
def collect(report):
    token = _active.set(report.setdefault("model_times", {}))
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def measure(name):
    table = _active.get()
    if table is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        slot = table.get(name, {"seconds": 0.0, "calls": 0})
        table[name] = dict(seconds=round(slot["seconds"] + elapsed, 6), calls=slot["calls"] + 1)


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            with measure(name):
                return fn(*args, **kwargs)

        return call

    return decorate


class ObservedSession:
    def __init__(self, net, name):
        self.net = net
        self.run = timed(name + ".run")(net.run)

    def __getattr__(self, name):
        return getattr(self.net, name)


def observe_session(net, name):
    return ObservedSession(net, name) if _active.get() is not None else net


class MeasuredASR:
    """Include faster-whisper's lazy iterator but exclude caller-side processing."""

    def __init__(self, model):
        self.model = model

    def transcribe(self, *args, **kwargs):
        with measure("whisper.ru"):
            segments, info = self.model.transcribe(*args, **kwargs)
            return list(segments), info

    def __getattr__(self, name):
        return getattr(self.model, name)
