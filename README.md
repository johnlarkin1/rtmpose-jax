# rtmpose-jax

> original reference repo: <https://github.com/open-mmlab/mmpose>

A JAX/Flax port of the **RTMPose** top-down pose estimator
([open-mmlab/mmpose](https://github.com/open-mmlab/mmpose), Apache-2.0): the CSPNeXt backbone
and the SimCC head, with a converter for mmpose checkpoints and a parity check against mmpose.

| Size | Config | Parameters |
|---|---|---|
| Tiny | `RTMPOSE_T` | 3.34 M |
| Small | `RTMPOSE_S` | 5.47 M |
| Medium | `RTMPOSE_M` | 13.59 M |
| Large | `RTMPOSE_L` | 27.66 M |

The defaults are the 17-keypoint 256x192 body models. Other input sizes and keypoint counts
(384x288, 26 keypoints and so on) are a matter of `RTMPoseConfig` fields; one such configuration
is in the parity tests. The parameter counts are tested against the figures mmpose publishes.

Not ported: the horizontal-flip test that mmpose runs by default, decoding SimCC bins to
coordinates, the person-crop pre-processing, and the training losses. The network returns the
raw SimCC logits, as mmpose's head does.

## What is here

| Path | What it does |
|---|---|
| `src/rtmpose_jax/model.py` | The network in Flax (`RTMPose`, `RTMPoseConfig`). NHWC, inference and training mode. |
| `src/rtmpose_jax/layers.py` | The building blocks the network is assembled from. |
| `src/rtmpose_jax/config.py` | Architecture settings and the released configurations. |
| `src/rtmpose_jax/convert.py` | mmpose `state_dict` to Flax variables; `.npz` save and load with provenance metadata. |
| `tests/` | Shapes, configuration errors and converter strictness. Needs no reference model. |
| `parity/` | Development only, not installed: everything that compares against mmpose. |
| `parity/test_parity.py` | Parity on seeded random weights. |
| `parity/check_parity.py` | Parity on a checkpoint or on seeded random weights, any size. |
| `parity/benchmark.py` | Forward-pass timing, Flax against PyTorch. |
| `parity/setup_reference.sh` | Installs the mmpose reference. |

## Use

```bash
uv sync                       # or: pip install -e ".[torch]"
uv run rtmpose-jax convert rtmpose-m.pth _rnd/rtmpose-m.npz --size m \
    --license "<licence of the checkpoint and its training data>" \
    --source "<where the checkpoint came from>"
```

```python
from pathlib import Path

import jax
import jax.numpy as jnp

from rtmpose_jax import RTMPOSE_M, load_variables, predict

variables, metadata = load_variables(Path("_rnd/rtmpose-m.npz"))
estimate = jax.jit(lambda crops: predict(RTMPOSE_M, variables, crops))

crops = jnp.zeros((1, 256, 192, 3))  # normalised RGB person crops, NHWC
out = estimate(crops)
out["simcc_x"]  # (1, 17, 384) logits over horizontal bins
out["simcc_y"]  # (1, 17, 512) logits over vertical bins
x = out["simcc_x"].argmax(-1) / 2.0  # pixel x in the crop (split ratio 2)
```

Every layer is a direct child of `RTMPose` named with its mmpose `state_dict` prefix
(`backbone.stage2.1.blocks.0.conv1.conv`), so the parameter tree is flat and reads one to one
against a checkpoint. The converter ignores keys outside `backbone.` and `head.` and fails on
anything inside them that it cannot place.

## Parity

Measured on 2026-11-26 on a 4-core x86_64 Linux CPU, float32, jax 0.12.1, flax 0.12.12,
torch 2.15.0, against mmpose 1.3.2 in eval mode, with `parity/check_parity.py --size t s m l`
(batch of 2, seed 0).

### Seeded random weights

Every tensor is randomised, including the batch-norm running statistics. This is what
`parity/test_parity.py` runs, because it needs no download.

Random weights make the logits very large, so the difference is given relative to their range.

| Size | Reference logit range | Max abs diff | Relative to range | Same best bin |
|---|---|---|---|---|
| Tiny | -3847 to 4249 | 1.2e-02 | 1.5e-06 | 100% |
| Small | -9664 to 9343 | 3.6e-02 | 1.9e-06 | 100% |
| Medium | -1524 to 1363 | 5.0e-03 | 1.7e-06 | 100% |
| Large | -3319 to 3729 | 1.6e-02 | 2.3e-06 | 100% |

"Same best bin" means the highest-scoring bin agrees for every keypoint on both axes (68
comparisons per size). One test corrupts a running variance and confirms the check fails.

### Published checkpoints

Measured on 2026-11-27, same machine and versions, on the "body7" 256x192 checkpoints from
`download.openmmlab.com/mmpose/v1/projects/rtmposev1/`, with `parity/check_parity.py --size
<size> --checkpoint <file>` (batch of 2, seed 0, **noise inputs, not real person crops**).

| Size | Checkpoint hash (from its file name) | Max abs diff | Same best bin |
|---|---|---|---|
| Tiny | `026a1439` | 4.2e-06 | 100% |
| Small | `acd4a1ef` | 2.3e-06 | 100% |
| Medium | `e48f03d0` | 3.7e-06 | 100% |
| Large | `4dba18fc` | 3.2e-06 | 100% |

On noise inputs the trained logits span roughly -0.36 to 0.28. The checkpoints pickle a few
NumPy objects in their metadata, which the loader allows explicitly while keeping
`weights_only=True`. See the licence section before using these weights for anything.

## Speed

`parity/benchmark.py --size t m`, same machine, CPU only, batch 1, median of 10 after warm-up:

| Size | PyTorch (eager) | JAX (jit) | JAX first call |
|---|---|---|---|
| Tiny | 14.9 ms | 15.8 ms | 0.6 s |
| Medium | 27.8 ms | 52.1 ms | 0.8 s |

On this CPU the port is level with PyTorch for Tiny and about 1.9 times slower for Medium. It
has not been profiled or tuned. **No GPU or Apple Silicon numbers have been measured.**

## Weights and licences

The code is Apache-2.0, as is mmpose (see `NOTICE.md`).

I'm trying to get better at jax, and these are pertinent models to some other lighter research
work I'm doing. I don't ship any weights with this repo. Again, this is for research only. If
you convert anything using this repo (`rtmpose-jax convert`), you'll need to provide the license and
source, and both are stored in the output file that's generated.

Some other repos in a similar gist:

- [wasb-jax](https://github.com/johnlarkin1/wasb-jax): the WASB ball detector in Flax/JAX
- [rfdetr-jax](https://github.com/johnlarkin1/rfdetr-jax): RF-DETR object detection in Flax/JAX

## Development

```bash
uv sync
uv run pytest                 # tests/ only: no reference model needed
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Parity against PyTorch lives in `parity/`. The mmpose reference it compares against is not a
declared dependency; a script installs it into the environment (Python 3.12 only), and
`--no-sync` keeps uv from removing it again:

```bash
parity/setup_reference.sh     # see the script for why mmpose needs special handling
uv run --no-sync pytest parity
uv run --no-sync mypy parity
uv run --no-sync python -m parity.check_parity --size t s m l
uv run --no-sync python -m parity.benchmark --size t m
```

In training mode PyTorch updates the batch-norm running variance with the unbiased batch
variance and Flax uses the biased one, so fine-tuning will not track a PyTorch run bit for bit.
Inference is unaffected.

## Authorship

Written by John Larkin with substantial help from Claude, Anthropic's AI model, which wrote much of
the code.
