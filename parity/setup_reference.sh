#!/usr/bin/env bash
# Install the PyTorch reference (mmpose) that the parity tests compare against.
#
# mmpose's own dependency list pulls in the compiled mmcv ops and mmdet, which RTMPose does not
# use and which rarely build cleanly. This installs mmpose without them; parity/torch_reference.py
# stubs the two unused imports in-process. Run it after `uv sync`, then use `uv run --no-sync`.
set -euo pipefail
cd "$(dirname "$0")/.."
uv pip install "mmengine==0.10.7" "mmcv-lite==2.1.0" opencv-python-headless scipy munkres \
    json_tricks six cython setuptools wheel
uv pip install --no-build-isolation xtcocotools
uv pip install --no-deps "mmpose==1.3.2"
