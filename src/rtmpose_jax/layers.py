"""Building blocks. Each creates its Flax layers under the module that calls it."""

import flax.linen as nn
import jax
import jax.numpy as jnp

from rtmpose_jax.config import StageSpec

# PyTorch ``BatchNorm2d(momentum=0.1)`` keeps 0.9 of the running value, which is Flax's 0.9.
_BN_MOMENTUM = 0.9
_BN_EPSILON = 1e-5
_SCALE_NORM_EPSILON = 1e-5
_BLOCK_KERNEL = 5


def csp_layer(x: jax.Array, stage: StageSpec, prefix: str, train: bool) -> jax.Array:
    """mmpose ``CSPLayer`` with ``CSPNeXtBlock`` blocks and channel attention."""
    channels = stage.out_channels
    mid = channels // 2
    short = conv_module(x, mid, 1, f"{prefix}.short_conv", train)
    main = conv_module(x, mid, 1, f"{prefix}.main_conv", train)
    for index in range(stage.blocks):
        block = f"{prefix}.blocks.{index}"
        y = conv_module(main, mid, 3, f"{block}.conv1", train)
        y = conv_module(y, mid, _BLOCK_KERNEL, f"{block}.conv2.depthwise_conv", train, groups=mid)
        y = conv_module(y, mid, 1, f"{block}.conv2.pointwise_conv", train)
        main = main + y if stage.residual else y
    x = jnp.concatenate([main, short], axis=-1)

    pooled = x.mean(axis=(1, 2), keepdims=True)
    weights = nn.Conv(2 * mid, (1, 1), name=f"{prefix}.attention.fc")(pooled)
    x = x * nn.hard_sigmoid(weights)
    return conv_module(x, channels, 1, f"{prefix}.final_conv", train)


def conv_module(
    x: jax.Array,
    features: int,
    kernel: int,
    prefix: str,
    train: bool,
    *,
    stride: int = 1,
    groups: int = 1,
) -> jax.Array:
    """mmcv ``ConvModule``: convolution without bias, batch norm, SiLU."""
    pad = kernel // 2
    x = nn.Conv(
        features,
        (kernel, kernel),
        strides=(stride, stride),
        padding=((pad, pad), (pad, pad)),
        feature_group_count=groups,
        use_bias=False,
        name=f"{prefix}.conv",
    )(x)
    x = nn.BatchNorm(
        use_running_average=not train,
        momentum=_BN_MOMENTUM,
        epsilon=_BN_EPSILON,
        name=f"{prefix}.bn",
    )(x)
    return nn.silu(x)


def scale_norm(x: jax.Array, gain: jax.Array) -> jax.Array:
    """mmpose ``ScaleNorm``: divide by the RMS over the last axis, times a learned scalar."""
    norm = jnp.linalg.norm(x, axis=-1, keepdims=True) * x.shape[-1] ** -0.5
    return x / jnp.maximum(norm, _SCALE_NORM_EPSILON) * gain
