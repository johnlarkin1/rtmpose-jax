"""Shapes, configuration and training-mode behaviour. Needs no PyTorch reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rtmpose_jax import (
    RTMPOSE_L,
    RTMPOSE_M,
    RTMPOSE_S,
    RTMPOSE_T,
    RTMPose,
    RTMPoseConfig,
    init_variables,
    predict,
)

# "Params (M)" for the 256x192 body models in mmpose's projects/rtmpose/README.md.
PUBLISHED_PARAMETERS_M = {RTMPOSE_T: 3.34, RTMPOSE_S: 5.47, RTMPOSE_M: 13.59, RTMPOSE_L: 27.66}


@pytest.mark.parametrize("config", list(PUBLISHED_PARAMETERS_M))
def test_parameter_count_matches_published_size(config: RTMPoseConfig) -> None:
    params = init_variables(config)["params"]
    count = sum(
        int(np.prod(a.shape))
        for value in params.values()
        for a in (value.values() if isinstance(value, dict) else [value])
    )
    assert round(count / 1e6, 2) == PUBLISHED_PARAMETERS_M[config]


def test_output_shapes() -> None:
    out = predict(RTMPOSE_T, init_variables(RTMPOSE_T), jnp.zeros((2, 256, 192, 3)))
    assert out["simcc_x"].shape == (2, 17, 384)
    assert out["simcc_y"].shape == (2, 17, 512)


def test_train_mode_updates_batch_stats_and_has_gradients() -> None:
    variables = init_variables(RTMPOSE_T, seed=1)
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 256, 192, 3))

    def loss(params: dict[str, jax.Array]) -> tuple[jax.Array, dict[str, jax.Array]]:
        out, updates = RTMPose(RTMPOSE_T).apply(
            {"params": params, "batch_stats": variables["batch_stats"]},
            x,
            train=True,
            mutable=["batch_stats"],
        )
        return jnp.mean(out["simcc_x"] ** 2), updates["batch_stats"]

    (value, new_stats), grads = jax.value_and_grad(loss, has_aux=True)(variables["params"])

    assert np.isfinite(float(value))
    assert float(jnp.abs(grads["backbone.stem.0.conv"]["kernel"]).max()) > 0.0
    assert not np.allclose(
        new_stats["backbone.stem.0.bn"]["mean"],
        variables["batch_stats"]["backbone.stem.0.bn"]["mean"],
    )


def test_config_and_input_errors() -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        RTMPoseConfig(deepen_factor=0.67, widen_factor=0.75, input_height=250)
    with pytest.raises(ValueError, match="NHWC"):
        predict(RTMPOSE_T, init_variables(RTMPOSE_T), jnp.zeros((1, 3, 256, 192)))
