"""The Flax port must reproduce the upstream PyTorch model (mmpose).

Seeded random weights, so no checkpoint and no network are needed. The published checkpoints
are checked by ``parity/check_parity.py``. Skipped when the mmpose reference is not installed
(``parity/setup_reference.sh``).
"""

import jax
import numpy as np
import pytest

pytest.importorskip("mmpose")

from parity.metrics import compare
from parity.torch_reference import (
    build_reference,
    randomize,
    state_dict_numpy,
    torch_forward,
)
from rtmpose_jax import RTMPOSE_M, RTMPOSE_T, RTMPoseConfig, predict
from rtmpose_jax.convert import convert_state_dict

# Random weights give logits in the thousands, so the bound is relative to their range.
# float32 round-off lands near 1e-6 of it; a wrong layer is off by orders more.
RELATIVE_TOLERANCE = 5e-5

WHOLEBODY_LIKE = RTMPoseConfig(
    deepen_factor=0.33, widen_factor=0.5, input_height=384, input_width=288, num_keypoints=26
)


@pytest.mark.parametrize(("config", "seed"), [(RTMPOSE_T, 0), (RTMPOSE_M, 1), (WHOLEBODY_LIKE, 2)])
def test_matches_upstream_pytorch(config: RTMPoseConfig, seed: int) -> None:
    reference = build_reference(config)
    randomize(reference, seed)
    variables = convert_state_dict(state_dict_numpy(reference), config)
    shape = (2, 3, config.input_height, config.input_width)
    images = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
    expected = torch_forward(reference, images)

    got = jax.jit(lambda x: predict(config, variables, x))(
        jax.numpy.asarray(images.transpose(0, 2, 3, 1))
    )

    assert expected["simcc_x"].shape == (2, config.num_keypoints, config.simcc_bins[0])
    assert expected["simcc_y"].shape == (2, config.num_keypoints, config.simcc_bins[1])
    report = compare(expected, got)
    assert report.max_relative_diff < RELATIVE_TOLERANCE
    assert report.bin_agreement == 1.0


def test_parity_check_catches_a_wrong_weight() -> None:
    config = RTMPOSE_T
    reference = build_reference(config)
    randomize(reference, 3)
    state = state_dict_numpy(reference)
    key = "backbone.stage3.1.blocks.0.conv2.depthwise_conv.bn.running_var"
    state[key] = state[key] * 1.5
    variables = convert_state_dict(state, config)
    shape = (1, 3, config.input_height, config.input_width)
    images = np.random.default_rng(3).standard_normal(shape, dtype=np.float32)

    got = predict(config, variables, jax.numpy.asarray(images.transpose(0, 2, 3, 1)))

    report = compare(torch_forward(reference, images), got)
    assert report.max_relative_diff > 10 * RELATIVE_TOLERANCE
