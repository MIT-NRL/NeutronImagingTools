from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from neutron_imaging_tools._leap_progress import report_iterations


@pytest.mark.parametrize("method,log_name", [
    ("RWLS", "RWLS"), ("SIRT", "SART"), ("MLTR", "ML-TR"), ("ASDPOCS", "ASDPOCS"),
])
def test_recognizes_iterations_without_changing_leap_logging(method, log_name):
    output = []
    iterations = []
    module = SimpleNamespace(print=output.append)
    model = SimpleNamespace(print_warnings=False, print_cost=False)
    with report_iterations(module, model, method, 3, iterations.append):
        assert model.print_warnings and not model.print_cost
        for line in (
            f"{log_name} iteration 1 of 3", f"{log_name} iteration 1 of 3",
            "unrelated diagnostic", f"{log_name} iteration 2 of 100",
            f"{log_name} iteration 2 of 3", f"{log_name} iteration 3 of 3",
        ):
            module.print(line)
    assert iterations == [1, 2, 3]
    assert len(output) == 6
    assert module.print == output.append
    assert not model.print_warnings


def test_iteration_callbacks_are_isolated_across_threads():
    module = SimpleNamespace(print=lambda *_: None)
    barrier = Barrier(2, timeout=5)

    def reconstruction(first):
        iterations = []
        with report_iterations(module, SimpleNamespace(), "RWLS", 3, iterations.append):
            module.print(f"RWLS iteration {first} of 3")
            barrier.wait()
            module.print("RWLS iteration 3 of 3")
        return iterations

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(reconstruction, (1, 2))) == [[1, 3], [2, 3]]


def test_cancellation_restores_original_leap_namespace_and_model_logging():
    module = SimpleNamespace()
    model = SimpleNamespace(print_warnings=False)

    def cancel(_):
        raise InterruptedError("stop")

    with pytest.raises(InterruptedError, match="stop"):
        with report_iterations(module, model, "RWLS", 3, cancel):
            module.print("RWLS iteration 1 of 3")
    assert not hasattr(module, "print")
    assert not model.print_warnings
