# Third-party notices

rtmpose-jax is a port of RTMPose from [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose),
Copyright 2018-2020 Open-MMLab, licensed under the Apache License, Version 2.0 (that
repository's `LICENSE` on the `main` branch, read on 2026-11-26).

`src/rtmpose_jax/model.py`, `layers.py` and `config.py` are a reimplementation in Flax of mmpose 1.3.2's
`models/backbones/cspnext.py`, `models/backbones/csp_darknet.py` (`SPPBottleneck`),
`models/utils/csp_layer.py`, `models/utils/rtmcc_block.py`, `models/utils/transformer.py`
(`ScaleNorm`) and `models/heads/coord_cls_heads/rtmcc_head.py`.

No upstream source file is copied into this repository. The parity tests import the `mmpose`
package from PyPI as the reference.

## Model weights

This repository contains no model weights. See "Weights and licences" in the README.
