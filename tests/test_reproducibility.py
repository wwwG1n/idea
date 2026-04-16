import os
import pathlib
import sys

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.reproducibility import (  # noqa: E402
    DEFAULT_CUBLAS_WORKSPACE_CONFIG,
    set_global_seed,
)


def _patch_cuda_seed_calls(monkeypatch):
    monkeypatch.setattr(torch.cuda, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)


def test_set_global_seed_sets_cublas_workspace_config_for_deterministic_cuda(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _patch_cuda_seed_calls(monkeypatch)

    deterministic_calls = []
    monkeypatch.setattr(
        torch,
        "use_deterministic_algorithms",
        lambda enabled: deterministic_calls.append(enabled),
    )

    set_global_seed(7, deterministic=True)

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == DEFAULT_CUBLAS_WORKSPACE_CONFIG
    assert deterministic_calls == [True]


def test_set_global_seed_preserves_existing_cublas_workspace_config(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _patch_cuda_seed_calls(monkeypatch)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda enabled: None)

    set_global_seed(11, deterministic=True)

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"


def test_set_global_seed_does_not_set_cublas_workspace_config_when_not_deterministic(
    monkeypatch,
):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _patch_cuda_seed_calls(monkeypatch)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda enabled: None)

    set_global_seed(13, deterministic=False)

    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
