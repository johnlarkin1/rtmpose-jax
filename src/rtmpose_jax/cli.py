"""Command line entry point: ``rtmpose-jax convert CHECKPOINT OUTPUT --size ...``."""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path

from rtmpose_jax.config import SIZES
from rtmpose_jax.convert import convert_state_dict, load_torch_checkpoint, save_variables


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rtmpose-jax", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="convert a PyTorch checkpoint to .npz")
    convert.add_argument("checkpoint", type=Path, help="upstream .pth file")
    convert.add_argument("output", type=Path, help=".npz file to write")
    convert.add_argument("--size", choices=sorted(SIZES), required=True)
    convert.add_argument(
        "--license",
        required=True,
        help="licence of the checkpoint, including its training data (stored in the file)",
    )
    convert.add_argument("--source", required=True, help="where the checkpoint came from (URL)")
    args = parser.parse_args(argv)

    variables = convert_state_dict(load_torch_checkpoint(args.checkpoint), SIZES[args.size])
    metadata = {
        "architecture": f"rtmpose-{args.size}",
        "license": args.license,
        "source": args.source,
        "source_file": args.checkpoint.name,
        "source_sha256": _sha256(args.checkpoint),
    }
    save_variables(args.output, variables, metadata)
    tensors = sum(
        len(v) if isinstance(v, dict) else 1
        for layers in variables.values()
        for v in layers.values()
    )
    sys.stdout.write(f"wrote {tensors} tensors to {args.output}\n")
    return 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
