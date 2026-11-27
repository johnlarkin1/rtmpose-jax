"""Check the Flax port against upstream PyTorch, on a checkpoint or on seeded random weights.

    uv run --no-sync python -m parity.check_parity --size m --checkpoint _rnd/rtmpose-m.pth
    uv run --no-sync python -m parity.check_parity --size t s m l

Needs the mmpose reference (``parity/setup_reference.sh``). Exits non-zero when the largest
difference, relative to the reference's logit range, exceeds ``--tolerance``.
"""

import argparse
import sys
from pathlib import Path

import jax
import numpy as np
import torch

from parity.metrics import compare
from parity.torch_reference import (
    build_reference,
    randomize,
    state_dict_numpy,
    torch_forward,
)
from rtmpose_jax import SIZES, predict
from rtmpose_jax.convert import convert_state_dict, load_torch_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", nargs="+", choices=sorted(SIZES), default=["m"])
    parser.add_argument("--checkpoint", type=Path, help="mmpose .pth for a single --size")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=5e-5)
    args = parser.parse_args()
    if args.checkpoint is not None and len(args.size) != 1:
        parser.error("--checkpoint needs exactly one --size")

    ok = True
    for size in args.size:
        config = SIZES[size]
        reference = build_reference(config)
        if args.checkpoint is None:
            randomize(reference, args.seed)
        else:
            state = load_torch_checkpoint(args.checkpoint)
            model_state = {
                k: torch.from_numpy(v)
                for k, v in state.items()
                if k.startswith(("backbone.", "head."))
            }
            reference.load_state_dict(model_state)
        variables = convert_state_dict(state_dict_numpy(reference), config)
        shape = (args.batch_size, 3, config.input_height, config.input_width)
        images = np.random.default_rng(args.seed).standard_normal(shape, dtype=np.float32)
        nhwc = jax.numpy.asarray(images.transpose(0, 2, 3, 1))
        got = jax.jit(lambda x, c=config, v=variables: predict(c, v, x))(nhwc)
        report = compare(torch_forward(reference, images), got)
        source = "random weights" if args.checkpoint is None else args.checkpoint.name
        sys.stdout.write(f"rtmpose-{size} ({source})\n  " + "\n  ".join(report.lines()) + "\n")
        ok = ok and report.max_relative_diff < args.tolerance and report.bin_agreement == 1.0
    sys.stdout.write("PASS\n" if ok else "FAIL\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
