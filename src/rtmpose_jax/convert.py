"""Convert an mmpose RTMPose ``state_dict`` to Flax variables, and save or load them.

The conversion itself needs only NumPy. ``load_torch_checkpoint`` is the one function that
imports ``torch``, lazily, so inference with converted weights has no PyTorch dependency.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rtmpose_jax.config import RTMPOSE_M, RTMPoseConfig
from rtmpose_jax.model import init_variables

Variables = dict[str, dict[str, Any]]

_WRAPPER_KEYS = ("state_dict", "model", "model_state_dict")
_MODEL_PREFIXES = ("backbone.", "head.")
_METADATA_KEY = "__metadata__"
_MAX_PROBLEMS_SHOWN = 10


class ConversionError(ValueError):
    """The checkpoint does not match the architecture it is being converted to."""


def convert_state_dict(
    state_dict: Mapping[str, npt.ArrayLike], config: RTMPoseConfig = RTMPOSE_M
) -> Variables:
    """Map PyTorch names and layouts onto the Flax tree of ``RTMPose(config)``.

    Convolution weights go from ``(out, in / groups, height, width)`` to
    ``(height, width, in / groups, out)`` and linear weights from ``(out, in)`` to
    ``(in, out)``. Bare parameters keep their layout. Keys outside ``backbone.`` and ``head.``
    (the data pre-processor's mean and standard deviation, for example) are ignored; inside
    them an unexpected key, a missing key or a shape mismatch raises ``ConversionError``.
    """
    template = _flatten(init_variables(config))
    expected = {key: tuple(array.shape) for key, array in template.items()}
    flat: dict[str, npt.NDArray[Any]] = {}
    unexpected: list[str] = []
    for key, value in state_dict.items():
        if not key.startswith(_MODEL_PREFIXES) or key.endswith("num_batches_tracked"):
            continue
        array = np.asarray(value, dtype=np.float32)
        layer, _, leaf = key.rpartition(".")
        if f"params/{key}" in expected:
            target = f"params/{key}"
        elif leaf == "weight" and array.ndim == 4:
            target, array = f"params/{layer}/kernel", array.transpose(2, 3, 1, 0)
        elif leaf == "weight" and array.ndim == 2:
            target, array = f"params/{layer}/kernel", array.transpose(1, 0)
        elif leaf == "weight" and array.ndim == 1:
            target = f"params/{layer}/scale"
        elif leaf == "bias":
            target = f"params/{layer}/bias"
        elif leaf == "running_mean":
            target = f"batch_stats/{layer}/mean"
        elif leaf == "running_var":
            target = f"batch_stats/{layer}/var"
        else:
            target = key
        if target not in expected:
            unexpected.append(key)
            continue
        flat[target] = np.ascontiguousarray(array)

    problems = [f"missing {key}" for key in sorted(expected.keys() - flat.keys())]
    problems += [f"unexpected {key}" for key in sorted(unexpected)]
    problems += [
        f"shape of {key} is {flat[key].shape}, expected {expected[key]}"
        for key in sorted(flat)
        if flat[key].shape != expected[key]
    ]
    if problems:
        shown = "; ".join(problems[:_MAX_PROBLEMS_SHOWN])
        hidden = len(problems) - _MAX_PROBLEMS_SHOWN
        more = f" (and {hidden} more)" if hidden > 0 else ""
        raise ConversionError(f"checkpoint does not match the model: {shown}{more}")
    return _unflatten(flat)


def load_torch_checkpoint(path: Path) -> dict[str, npt.NDArray[Any]]:
    """Read a ``.pth`` file and return its ``state_dict`` as NumPy arrays.

    Loads with ``weights_only=True``, so a checkpoint cannot run code when it is opened.
    """
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "reading a PyTorch checkpoint needs torch: install rtmpose-jax[torch]"
        ) from exc

    # mmpose checkpoints carry dataset metadata as pickled NumPy arrays beside the weights.
    # Allow exactly the NumPy array types through, nothing that can run code.
    # NumPy 2 renamed ``numpy.core`` to ``numpy._core``; the old name warns there.
    core: Any = getattr(np, "_core", None) or np.core
    reconstruct = core.multiarray._reconstruct
    numpy_types: list[Any] = [
        # NumPy 2 moved it: published checkpoints name the old path, new ones the current path.
        (reconstruct, "numpy.core.multiarray._reconstruct"),
        reconstruct,
        np.ndarray,
        np.dtype,
        *{type(np.dtype(t)) for t in (np.float32, np.float64, np.int64, np.int32, np.uint8)},
    ]
    with torch.serialization.safe_globals(numpy_types):
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    for wrapper in _WRAPPER_KEYS:
        if isinstance(loaded, dict) and isinstance(loaded.get(wrapper), dict):
            loaded = loaded[wrapper]
            break
    if not isinstance(loaded, dict) or not all(
        isinstance(v, torch.Tensor) for v in loaded.values()
    ):
        raise ConversionError(f"{path} does not hold a state_dict")
    return {str(key): value.numpy() for key, value in loaded.items()}


def save_variables(
    path: Path, variables: Mapping[str, Mapping[str, Any]], metadata: Mapping[str, str]
) -> None:
    """Write variables to an ``.npz`` file with ``metadata`` (provenance, licence) alongside."""
    arrays: dict[str, npt.NDArray[Any]] = {
        key: np.asarray(array) for key, array in _flatten(variables).items()
    }
    encoded = json.dumps(dict(metadata), sort_keys=True).encode()
    arrays[_METADATA_KEY] = np.frombuffer(encoded, dtype=np.uint8)
    # numpy types savez's keyword arrays as its ``allow_pickle`` flag; the call itself is fine.
    np.savez(path, **arrays)  # type: ignore[arg-type]


def load_variables(path: Path) -> tuple[Variables, dict[str, str]]:
    """Read variables written by ``save_variables``."""
    flat: dict[str, npt.NDArray[Any]] = {}
    metadata: dict[str, str] = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            if key == _METADATA_KEY:
                metadata = json.loads(archive[key].tobytes().decode())
            else:
                flat[key] = archive[key]
    return _unflatten(flat), metadata


def _flatten(variables: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for collection, layers in variables.items():
        for layer, value in layers.items():
            if isinstance(value, Mapping):
                flat.update({f"{collection}/{layer}/{n}": a for n, a in value.items()})
            else:
                flat[f"{collection}/{layer}"] = value
    return flat


def _unflatten(flat: Mapping[str, npt.NDArray[Any]]) -> Variables:
    variables: Variables = {"params": {}, "batch_stats": {}}
    for key, array in flat.items():
        collection, layer, *rest = key.split("/")
        if rest:
            variables[collection].setdefault(layer, {})[rest[0]] = array
        else:
            variables[collection][layer] = array
    return variables
