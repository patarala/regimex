"""A pinned CPU runtime must be available before a neural model performs any work."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from regimex.resource_limits import ThreadBudgetExceeded, require_thread_budget


@pytest.mark.parametrize("limit", ["", "0", "many", "-1", "1.5", "2,4"])
def test_invalid_openmp_process_limit_is_a_capacity_failure(
    monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    monkeypatch.setenv("OMP_THREAD_LIMIT", limit)
    with pytest.raises(ThreadBudgetExceeded, match="positive decimal integer"):
        require_thread_budget(1)


def test_neural_training_and_loading_check_the_budget_at_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from test_routed_experts import sample
    from test_tcn_backend import inputs, policy

    from regimex.backends.routed_experts import RoutedExpertsBackend
    from regimex.backends.segment_moe import SegmentMoEBackend
    from regimex.backends.tcn import TCNBackend
    from regimex.directions import AnalysisConfig
    from regimex.model_registry import (
        InferenceRuntime,
        RoutedExpertsParameters,
        SegmentMoEParameters,
        TCNParameters,
        TrainingRuntime,
    )

    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    training, validation = sample(), inputs("other")
    for backend, params in (
        (TCNBackend(), TCNParameters()),
        (SegmentMoEBackend(), SegmentMoEParameters()),
        (RoutedExpertsBackend(), RoutedExpertsParameters()),
    ):
        with pytest.raises(ThreadBudgetExceeded, match="Requested 2 CPU threads"):
            backend.fit(
                training,
                validation,
                parameters=params,
                policy=policy(),
                analysis=AnalysisConfig(),
                runtime=TrainingRuntime(threads=2),
                evaluator=lambda _: 0.0,
            )
        with pytest.raises(ThreadBudgetExceeded, match="Requested 2 CPU threads"):
            backend.load_bundle(
                tmp_path, manifest_sha256="0" * 64, runtime=InferenceRuntime(threads=2)
            )


@pytest.mark.parametrize(
    ("limit", "dynamic", "message"), [(1, "false", "permits 1"), (2, "true", "OMP_DYNAMIC=FALSE")]
)
def test_native_openmp_settings_can_only_run_compatible_pytorch_requests(
    limit: int, dynamic: str, message: str
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.backends.openmp.is_available():
        pytest.skip("This PyTorch build has no OpenMP runtime")
    # Native runtime settings are set at interpreter startup. Exercise them in a fresh process.
    script = """
import os, sys
import torch
from regimex.resource_limits import ThreadBudgetExceeded
from regimex.torch_runtime import _openmp_runtime, configure_torch_threads

def blocked():
    try:
        configure_torch_threads(2)
    except ThreadBudgetExceeded as error:
        assert sys.argv[1] in str(error), error
    else:
        raise AssertionError('The incompatible CPU runtime was accepted')

blocked()
configure_torch_threads(1)
x = torch.arange(64 * 32, dtype=torch.float64).reshape(64, 32)
assert torch.equal(x.sum(1), torch.arange(64, dtype=torch.float64) * 1024 + 496)
if _openmp_runtime() is not None:
    # Removing startup options from the environment does not release a live native limit.
    os.environ.pop('OMP_THREAD_LIMIT')
    os.environ.pop('OMP_DYNAMIC')
    blocked()
"""
    subprocess.run(
        [sys.executable, "-c", script, message],
        env={
            **os.environ,
            "OMP_THREAD_LIMIT": str(limit),
            "OMP_DYNAMIC": dynamic,
            "OMP_NUM_THREADS": "1",
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
