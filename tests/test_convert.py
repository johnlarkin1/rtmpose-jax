"""Converter strictness and the save/load round trip. Needs no PyTorch reference model."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from rtmpose_jax import RTMPOSE_T, init_variables
from rtmpose_jax.convert import (
    ConversionError,
    convert_state_dict,
    load_torch_checkpoint,
    load_variables,
    save_variables,
)


@pytest.fixture(scope="module")
def state() -> dict[str, np.ndarray[Any, Any]]:
    return _as_torch_state(init_variables(RTMPOSE_T, seed=1))


def _as_torch_state(variables: dict[str, dict[str, Any]]) -> dict[str, np.ndarray[Any, Any]]:
    """Write Flax variables out under PyTorch names and layouts, the converter's inverse."""
    state: dict[str, np.ndarray[Any, Any]] = {}
    for layer, value in variables["params"].items():
        if not isinstance(value, dict):
            state[layer] = np.asarray(value)
            continue
        for name, array in value.items():
            a = np.asarray(array)
            if name == "kernel":
                state[f"{layer}.weight"] = a.transpose(3, 2, 0, 1) if a.ndim == 4 else a.T
            else:
                state[f"{layer}.{'weight' if name == 'scale' else 'bias'}"] = a
    for layer, stats in variables["batch_stats"].items():
        state[f"{layer}.running_mean"] = np.asarray(stats["mean"])
        state[f"{layer}.running_var"] = np.asarray(stats["var"])
        state[f"{layer}.num_batches_tracked"] = np.zeros((), np.int64)
    return state


def test_layouts_and_names(state: dict[str, np.ndarray[Any, Any]]) -> None:
    variables = convert_state_dict(state, RTMPOSE_T)

    depthwise = "backbone.stage1.1.blocks.0.conv2.depthwise_conv.conv"
    kernel = variables["params"][depthwise]["kernel"]
    assert kernel.shape == (5, 5, 1, 24)
    np.testing.assert_array_equal(kernel[1, 3, 0, 7], state[f"{depthwise}.weight"][7, 0, 1, 3])
    np.testing.assert_array_equal(
        variables["params"]["head.cls_x"]["kernel"], state["head.cls_x.weight"].T
    )
    np.testing.assert_array_equal(variables["params"]["head.gau.gamma"], state["head.gau.gamma"])
    np.testing.assert_array_equal(
        variables["batch_stats"]["backbone.stem.0.bn"]["var"],
        state["backbone.stem.0.bn.running_var"],
    )


def test_keys_outside_the_model_are_ignored(state: dict[str, np.ndarray[Any, Any]]) -> None:
    extra = {**state, "data_preprocessor.mean": np.zeros((3, 1, 1), np.float32)}
    assert convert_state_dict(extra, RTMPOSE_T)["params"].keys() == (
        convert_state_dict(state, RTMPOSE_T)["params"].keys()
    )


def test_missing_key_is_named(state: dict[str, np.ndarray[Any, Any]]) -> None:
    broken = {k: v for k, v in state.items() if k != "head.gau.res_scale.scale"}
    with pytest.raises(ConversionError, match=r"missing params/head\.gau\.res_scale\.scale"):
        convert_state_dict(broken, RTMPOSE_T)


def test_unexpected_key_is_named(state: dict[str, np.ndarray[Any, Any]]) -> None:
    broken = {**state, "head.gau.w": np.zeros((33,), np.float32)}
    with pytest.raises(ConversionError, match=r"unexpected head\.gau\.w"):
        convert_state_dict(broken, RTMPOSE_T)


def test_wrong_size_is_reported_as_shape_mismatches(state: dict[str, np.ndarray[Any, Any]]) -> None:
    broken = {**state, "head.cls_y.weight": np.zeros((256, 256), np.float32)}
    with pytest.raises(ConversionError, match=r"shape of params/head\.cls_y/kernel"):
        convert_state_dict(broken, RTMPOSE_T)


def test_save_and_load_round_trip(state: dict[str, np.ndarray[Any, Any]], tmp_path: Path) -> None:
    variables = convert_state_dict(state, RTMPOSE_T)
    path = tmp_path / "weights.npz"
    metadata = {"license": "test-only", "source": "seeded random weights"}

    save_variables(path, variables, metadata)
    loaded, loaded_metadata = load_variables(path)

    assert loaded_metadata == metadata
    assert loaded["params"].keys() == variables["params"].keys()
    assert loaded["batch_stats"].keys() == variables["batch_stats"].keys()
    np.testing.assert_array_equal(
        loaded["params"]["head.mlp.0.g"], variables["params"]["head.mlp.0.g"]
    )
    np.testing.assert_array_equal(
        loaded["batch_stats"]["backbone.stem.0.bn"]["mean"],
        variables["batch_stats"]["backbone.stem.0.bn"]["mean"],
    )


def test_load_torch_checkpoint_allows_numpy_metadata(
    state: dict[str, np.ndarray[Any, Any]], tmp_path: Path
) -> None:
    path = tmp_path / "rtmpose.pth"
    tensors = {key: torch.tensor(value) for key, value in state.items()}
    meta = {"dataset_meta": {"sigmas": np.array([0.026, 0.025], np.float32)}}
    torch.save({"state_dict": tensors, "meta": meta}, path)

    loaded = load_torch_checkpoint(path)

    assert loaded.keys() == state.keys()
    convert_state_dict(loaded, RTMPOSE_T)
