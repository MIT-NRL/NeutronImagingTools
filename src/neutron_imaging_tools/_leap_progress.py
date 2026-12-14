"""Read iteration notices from LEAP's Python solvers without restarting them."""

from contextlib import contextmanager
from contextvars import ContextVar
import re
from threading import Lock


_ITERATION = re.compile(r"(RWLS|SART|SIRT|ML-?TR|ASDPOCS) iteration ([0-9]+) of ([0-9]+)")
_SOLVER_LOG_NAMES = {"SIRT": {"SIRT", "SART"}, "ASDPOCS": {"ASDPOCS", "SART"},
                     "MLTR": {"MLTR", "ML-TR"}}
_LISTENER = ContextVar("leap_iteration_listener", default=None)
_PATCHES = {}
_LOCK = Lock()
_MISSING = object()


@contextmanager
def report_iterations(module, model, method, total, callback):
    """Scope LEAP's ordinary Python log messages to this task's callback.

    LEAP has no public per-iteration callback. Its Python solvers print an
    iteration notice before each step with the ordinary warning level enabled.
    Forward every print normally, including those from other threads, and
    leave the cost logging setting and all native kernels alone.
    """
    namespace = vars(module)
    key = id(namespace)
    names = _SOLVER_LOG_NAMES.get(method, {method})
    last = 0

    def listen(args):
        nonlocal last
        if len(args) != 1 or not isinstance(args[0], str):
            return
        match = _ITERATION.fullmatch(args[0].strip())
        if match is not None and match[1] in names:
            step = int(match[2])
            if last < step <= total and int(match[3]) == total:
                last = step
                callback(step)

    with _LOCK:
        if key in _PATCHES:
            count, previous, relay = _PATCHES[key]
            _PATCHES[key] = count + 1, previous, relay
        else:
            previous = namespace.get("print", _MISSING)
            forward = print if previous is _MISSING else previous

            def relay(*args, **kwargs):
                active = _LISTENER.get()
                if active is not None and active[0] is namespace:
                    active[1](args)
                return forward(*args, **kwargs)

            _PATCHES[key] = 1, previous, relay
            namespace["print"] = relay

    token = _LISTENER.set((namespace, listen))
    warnings = getattr(model, "print_warnings", _MISSING)
    try:
        if warnings is not _MISSING:
            model.print_warnings = True
        yield
    finally:
        if warnings is not _MISSING:
            model.print_warnings = warnings
        _LISTENER.reset(token)
        with _LOCK:
            count, previous, relay = _PATCHES[key]
            if count > 1:
                _PATCHES[key] = count - 1, previous, relay
            else:
                del _PATCHES[key]
                if namespace.get("print") is relay:
                    if previous is _MISSING:
                        del namespace["print"]
                    else:
                        namespace["print"] = previous
