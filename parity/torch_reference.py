"""Build the upstream PyTorch RTMPose (mmpose's CSPNeXt and RTMCCHead) as the parity reference.

mmpose imports the compiled ``mmcv.ops`` and ``mmdet`` for heads RTMPose does not use. Neither
is installed here (see ``parity/setup_reference.sh``), so both are replaced by placeholders
before mmpose is imported. Nothing RTMPose runs touches them.
"""

import sys
import types
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from rtmpose_jax import RTMPoseConfig

FloatArray = npt.NDArray[np.float32]


class Reference(torch.nn.Module):
    """Backbone and head under the names an mmpose checkpoint uses."""

    def __init__(self, backbone: torch.nn.Module, head: torch.nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        simcc_x, simcc_y = self.head(self.backbone(images))
        return simcc_x, simcc_y


def build_reference(config: RTMPoseConfig) -> Reference:
    """The upstream network for ``config`` in eval mode, built as the mmpose configs build it."""
    _install_placeholders()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mmpose.models.backbones import CSPNeXt  # noqa: PLC0415
        from mmpose.models.heads import RTMCCHead  # noqa: PLC0415

    size = (config.input_width, config.input_height)
    backbone = CSPNeXt(
        arch="P5",
        expand_ratio=0.5,
        deepen_factor=config.deepen_factor,
        widen_factor=config.widen_factor,
        out_indices=(4,),
        channel_attention=True,
        norm_cfg={"type": "BN"},
        act_cfg={"type": "SiLU"},
    )
    head = RTMCCHead(
        in_channels=config.stages[-1].out_channels,
        out_channels=config.num_keypoints,
        input_size=size,
        in_featuremap_size=(config.input_width // 32, config.input_height // 32),
        simcc_split_ratio=config.simcc_split_ratio,
        final_layer_kernel_size=config.final_layer_kernel_size,
        gau_cfg={
            "hidden_dims": config.hidden_dims,
            "s": config.attention_dims,
            "expansion_factor": config.expansion_factor,
            "dropout_rate": 0.0,
            "drop_path": 0.0,
            "act_fn": "SiLU",
            "use_rel_bias": False,
            "pos_enc": False,
        },
        loss={"type": "KLDiscretLoss", "use_target_weight": True, "beta": 10.0},
        decoder={
            "type": "SimCCLabel",
            "input_size": size,
            "sigma": (4.9, 5.66),
            "simcc_split_ratio": config.simcc_split_ratio,
            "normalize": False,
            "use_dark": False,
        },
    )
    return Reference(backbone, head).eval()


def _install_placeholders() -> None:
    if "mmcv.ops" not in sys.modules:
        ops = types.ModuleType("mmcv.ops")
        ops.__getattr__ = _placeholder_attribute  # type: ignore[method-assign]
        sys.modules["mmcv.ops"] = ops
    if "mmdet" not in sys.modules:
        mmdet = types.ModuleType("mmdet")
        utils = types.ModuleType("mmdet.utils")
        utils.ConfigType = dict  # type: ignore[attr-defined]
        utils.reduce_mean = lambda tensor: tensor  # type: ignore[attr-defined]
        mmdet.utils = utils  # type: ignore[attr-defined]
        sys.modules["mmdet"] = mmdet
        sys.modules["mmdet.utils"] = utils


def _placeholder_attribute(name: str) -> type[torch.nn.Module]:
    if name.startswith("__"):
        raise AttributeError(name)
    return _Placeholder


class _Placeholder(torch.nn.Module):
    """Stands in for any class mmpose imports from ``mmcv.ops``."""


def randomize(model: torch.nn.Module, seed: int) -> None:
    """Give every tensor, the batch-norm running statistics included, a seeded non-trivial value."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("num_batches_tracked"):
                continue
            noise = torch.randn(tensor.shape, generator=generator)
            if name.endswith("running_var"):
                tensor.copy_(0.5 + noise.abs())
            elif name.endswith((".g", ".scale", "bn.weight")):
                tensor.copy_(1.0 + 0.1 * noise)
            elif name.endswith(("bias", "running_mean", "beta")):
                tensor.copy_(0.1 * noise)
            elif name.endswith("gamma"):
                tensor.copy_(1.0 + 0.3 * noise)
            else:
                fan_in = tensor[0].numel()
                tensor.copy_(noise * (2.0 / fan_in) ** 0.5)


def state_dict_numpy(model: torch.nn.Module) -> dict[str, FloatArray]:
    return {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}


def torch_forward(model: torch.nn.Module, images_nchw: FloatArray) -> dict[str, npt.NDArray[Any]]:
    """Eval-mode upstream SimCC logits for an NCHW batch."""
    with torch.no_grad():
        simcc_x, simcc_y = model(torch.from_numpy(images_nchw))
    return {"simcc_x": simcc_x.numpy(), "simcc_y": simcc_y.numpy()}
