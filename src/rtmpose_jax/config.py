"""Architecture settings and the released configurations."""

from dataclasses import dataclass
from typing import NamedTuple

_BACKBONE_STRIDE = 32


class StageSpec(NamedTuple):
    """One CSPNeXt stage."""

    in_channels: int
    out_channels: int
    blocks: int
    residual: bool
    spatial_pyramid_pool: bool


# CSPNeXt "P5", before the width and depth factors are applied.
_P5 = (
    StageSpec(64, 128, 3, residual=True, spatial_pyramid_pool=False),
    StageSpec(128, 256, 6, residual=True, spatial_pyramid_pool=False),
    StageSpec(256, 512, 6, residual=True, spatial_pyramid_pool=False),
    StageSpec(512, 1024, 3, residual=False, spatial_pyramid_pool=True),
)


@dataclass(frozen=True, slots=True)
class RTMPoseConfig:
    """Architecture settings, named as in the mmpose RTMPose configs."""

    deepen_factor: float
    widen_factor: float
    input_height: int = 256
    input_width: int = 192
    num_keypoints: int = 17
    simcc_split_ratio: float = 2.0
    final_layer_kernel_size: int = 7
    hidden_dims: int = 256
    attention_dims: int = 128
    expansion_factor: int = 2

    def __post_init__(self) -> None:
        if self.input_height % _BACKBONE_STRIDE or self.input_width % _BACKBONE_STRIDE:
            raise ValueError(
                f"input size {self.input_height}x{self.input_width} is not divisible by "
                f"{_BACKBONE_STRIDE}"
            )
        if self.deepen_factor <= 0 or self.widen_factor <= 0:
            raise ValueError("deepen_factor and widen_factor must be positive")

    @property
    def stages(self) -> tuple[StageSpec, ...]:
        """The P5 stages with the width and depth factors applied."""
        return tuple(
            stage._replace(
                in_channels=int(stage.in_channels * self.widen_factor),
                out_channels=int(stage.out_channels * self.widen_factor),
                blocks=max(round(stage.blocks * self.deepen_factor), 1),
            )
            for stage in _P5
        )

    @property
    def simcc_bins(self) -> tuple[int, int]:
        """Number of (horizontal, vertical) bins."""
        return (
            int(self.input_width * self.simcc_split_ratio),
            int(self.input_height * self.simcc_split_ratio),
        )


# mmpose ``rtmpose-{t,s,m,l}_8xb256-420e_coco-256x192.py``.
RTMPOSE_T = RTMPoseConfig(deepen_factor=0.167, widen_factor=0.375)
RTMPOSE_S = RTMPoseConfig(deepen_factor=0.33, widen_factor=0.5)
RTMPOSE_M = RTMPoseConfig(deepen_factor=0.67, widen_factor=0.75)
RTMPOSE_L = RTMPoseConfig(deepen_factor=1.0, widen_factor=1.0)
SIZES = {"t": RTMPOSE_T, "s": RTMPOSE_S, "m": RTMPOSE_M, "l": RTMPOSE_L}
