"""RTMPose top-down pose estimator in Flax: CSPNeXt backbone and SimCC head.

A port of the model in mmpose (https://github.com/open-mmlab/mmpose, Apache-2.0):
``models/backbones/cspnext.py`` and ``models/heads/coord_cls_heads/rtmcc_head.py``. The network
takes a person crop and returns, for each keypoint, one classification over horizontal bins
and one over vertical bins (SimCC).

Arrays are NHWC. Every layer is a direct child of ``RTMPose`` named with the PyTorch
``state_dict`` prefix it was ported from (``backbone.stage2.1.blocks.0.conv1.conv``), so the
parameter tree is flat and maps one to one onto an mmpose checkpoint.

Not ported: the flip test mmpose runs by default, the decoding of SimCC bins to coordinates,
the crop pre-processing, and the training losses.
"""

import math
from collections.abc import Mapping
from dataclasses import field
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from rtmpose_jax.config import RTMPOSE_M, RTMPoseConfig
from rtmpose_jax.layers import conv_module, csp_layer, scale_norm

_SPP_KERNELS = (5, 9, 13)


def predict(
    config: RTMPoseConfig, variables: Mapping[str, Any], images: jax.Array
) -> dict[str, jax.Array]:
    """Run ``RTMPose(config)`` on NHWC ``images`` in inference mode. Safe to ``jax.jit``."""
    # Flax types ``apply`` as returning its variable collections; here it is the output dict.
    out: dict[str, jax.Array] = RTMPose(config).apply(variables, images, train=False)  # type: ignore[assignment]
    return out


def init_variables(
    config: RTMPoseConfig = RTMPOSE_M, *, seed: int = 0
) -> dict[str, dict[str, Any]]:
    """Randomly initialised ``{"params", "batch_stats"}`` for ``config``."""
    dummy = jnp.zeros((1, config.input_height, config.input_width, 3), jnp.float32)
    variables = RTMPose(config).init(jax.random.PRNGKey(seed), dummy)
    return {"params": dict(variables["params"]), "batch_stats": dict(variables["batch_stats"])}


class RTMPose(nn.Module):
    """RTMPose.

    Call with ``(batch, input_height, input_width, 3)`` normalised RGB crops. Returns
    ``simcc_x`` ``(batch, num_keypoints, horizontal bins)`` and ``simcc_y``
    ``(batch, num_keypoints, vertical bins)`` logits, as mmpose's head does. With
    ``train=True`` the batch statistics are used and ``batch_stats`` must be mutable.
    """

    config: RTMPoseConfig = field(default_factory=lambda: RTMPOSE_M)

    @nn.compact
    def __call__(self, images: jax.Array, train: bool = False) -> dict[str, jax.Array]:
        cfg = self.config
        expected = (cfg.input_height, cfg.input_width, 3)
        if images.ndim != 4 or images.shape[1:] != expected:
            raise ValueError(f"expected (batch, {expected}) NHWC input, got {images.shape}")
        return self._head(self._backbone(images, train))

    def _backbone(self, x: jax.Array, train: bool) -> jax.Array:
        stages = self.config.stages
        stem = stages[0].in_channels
        x = conv_module(x, stem // 2, 3, "backbone.stem.0", train, stride=2)
        x = conv_module(x, stem // 2, 3, "backbone.stem.1", train)
        x = conv_module(x, stem, 3, "backbone.stem.2", train)
        for number, stage in enumerate(stages, start=1):
            prefix = f"backbone.stage{number}"
            channels = stage.out_channels
            x = conv_module(x, channels, 3, f"{prefix}.0", train, stride=2)
            layer = 1
            if stage.spatial_pyramid_pool:
                x = conv_module(x, channels // 2, 1, f"{prefix}.1.conv1", train)
                # Flax leaves ``max_pool`` unannotated. It pads with -inf, as PyTorch does.
                pooled = [
                    nn.max_pool(x, (k, k), strides=(1, 1), padding=((k // 2, k // 2),) * 2)  # type: ignore[no-untyped-call]
                    for k in _SPP_KERNELS
                ]
                x = jnp.concatenate([x, *pooled], axis=-1)
                x = conv_module(x, channels, 1, f"{prefix}.1.conv2", train)
                layer = 2
            x = csp_layer(x, stage, f"{prefix}.{layer}", train)
        return x

    def _head(self, features: jax.Array) -> dict[str, jax.Array]:
        cfg = self.config
        batch = features.shape[0]
        pad = cfg.final_layer_kernel_size // 2
        heatmaps = nn.Conv(
            cfg.num_keypoints,
            (cfg.final_layer_kernel_size,) * 2,
            padding=((pad, pad), (pad, pad)),
            name="head.final_layer",
        )(features)
        # One token per keypoint, its features the flattened low-resolution heatmap.
        tokens = heatmaps.transpose(0, 3, 1, 2).reshape(batch, cfg.num_keypoints, -1)
        ones = nn.initializers.ones
        tokens = scale_norm(tokens, self.param("head.mlp.0.g", ones, (1,)))
        tokens = nn.Dense(cfg.hidden_dims, use_bias=False, name="head.mlp.1")(tokens)
        tokens = self._gated_attention_unit(tokens)

        bins_x, bins_y = cfg.simcc_bins
        return {
            "simcc_x": nn.Dense(bins_x, use_bias=False, name="head.cls_x")(tokens),
            "simcc_y": nn.Dense(bins_y, use_bias=False, name="head.cls_y")(tokens),
        }

    def _gated_attention_unit(self, tokens: jax.Array) -> jax.Array:
        """mmpose ``RTMCCBlock``: self-attention, no relative bias, with a scaled residual."""
        cfg = self.config
        ones = nn.initializers.ones
        expanded = cfg.hidden_dims * cfg.expansion_factor
        size = cfg.attention_dims
        x = scale_norm(tokens, self.param("head.gau.ln.g", ones, (1,)))
        uv = nn.silu(nn.Dense(2 * expanded + size, use_bias=False, name="head.gau.uv")(x))
        u, v, base = uv[..., :expanded], uv[..., expanded : 2 * expanded], uv[..., 2 * expanded :]
        uniform = nn.initializers.uniform(1.0)
        gamma = self.param("head.gau.gamma", uniform, (2, size))
        beta = self.param("head.gau.beta", uniform, (2, size))
        base = base[:, :, None, :] * gamma + beta
        scores = base[:, :, 0] @ base[:, :, 1].transpose(0, 2, 1)
        kernel = jnp.square(nn.relu(scores / math.sqrt(size)))
        x = nn.Dense(cfg.hidden_dims, use_bias=False, name="head.gau.o")(u * (kernel @ v))
        scale = self.param("head.gau.res_scale.scale", ones, (cfg.hidden_dims,))
        return tokens * scale + x
