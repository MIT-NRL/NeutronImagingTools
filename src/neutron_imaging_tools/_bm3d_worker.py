"""Give each processing job its own lazily initialized Rayon pool."""

from contextlib import contextmanager, suppress
from importlib import import_module
import os
from pathlib import Path
import pickle
import subprocess
import sys
from threading import local


_OPERATIONS = {
    "denoise": ("bm3dornl.bm3d_rust", "bm3d_ring_artifact_removal_2d"),
    "bm3d": ("bm3dornl.bm3d", "bm3d_ring_artifact_removal"),
    "fourier_svd": ("bm3dornl.fourier_svd", "fourier_svd_removal"),
}
_CURRENT = local()


class _Worker:
    def __init__(self, cpus):
        self.cpus = cpus
        self.process = None

    def run(self, operation, image, params):
        if self.process is None:
            self.process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                env={**os.environ, "RAYON_NUM_THREADS": str(self.cpus)},
            )
        try:
            pickle.dump((operation, image, params), self.process.stdin, protocol=5)
            self.process.stdin.flush()
            success, result = pickle.load(self.process.stdout)
        except (BrokenPipeError, EOFError) as exc:
            raise RuntimeError("The BM3D worker exited while processing an image") from exc
        if not success:
            raise result
        return result

    def close(self):
        if self.process is not None:
            try:
                with suppress(BrokenPipeError):
                    self.process.stdin.close()
                self.process.wait()
            finally:
                self.process.stdout.close()


@contextmanager
def worker_scope(cpus):
    """Reuse one native worker throughout a preview or a full workflow stage."""
    previous = getattr(_CURRENT, "worker", None)
    if previous is not None and previous.cpus == cpus:
        yield
        return
    worker = _CURRENT.worker = _Worker(cpus)
    try:
        yield
    finally:
        _CURRENT.worker = previous
        worker.close()


def worker_overhead_bytes(image_bytes):
    """Reserve space for the isolated Python runtime and its transfer buffers."""
    if getattr(_CURRENT, "worker", None) is None:
        return 0
    return 192 * 1024**2 + 2 * image_bytes


def run_bm3d(operation, image, params, *, backend=None):
    worker = getattr(_CURRENT, "worker", None)
    if worker is not None:
        return worker.run(operation, image, params)
    if backend is not None:
        return backend(image, **params)
    return _run_native(operation, image, params)


def _run_native(operation, image, params):
    module, function = _OPERATIONS[operation]
    return getattr(import_module(module), function)(image, **params)


def main():
    # Keep Python and native log messages out of the private response pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        while True:
            try:
                operation, image, params = pickle.load(sys.stdin.buffer)
            except EOFError:
                return
            try:
                response = True, _run_native(operation, image, params)
            except (ValueError, TypeError, ImportError, MemoryError, OSError, RuntimeError) as exc:
                response = False, exc
            except Exception as exc:
                response = False, RuntimeError(f"BM3D failed: {exc}")
            pickle.dump(response, reply, protocol=5)
            reply.flush()
            del response, image


if __name__ == "__main__":
    main()
