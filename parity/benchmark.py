"""Time the Flax port against upstream PyTorch on this machine.

    uv run --no-sync python -m parity.benchmark --size t m

Median wall time of a forward pass after warm-up, with seeded random weights (speed does not
depend on the weight values). JAX compilation time is reported separately.
"""

import argparse
import platform
import statistics
import sys
import time
from collections.abc import Callable

import jax
import numpy as np
import torch

from parity.torch_reference import build_reference, randomize, state_dict_numpy
from rtmpose_jax import SIZES, predict
from rtmpose_jax.convert import convert_state_dict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", nargs="+", choices=sorted(SIZES), default=["m"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    sys.stdout.write(
        f"{platform.machine()} {platform.system()}, {torch.get_num_threads()} torch threads, "
        f"jax {jax.__version__} on {jax.devices()[0].platform}, torch {torch.__version__} on cpu, "
        f"batch {args.batch_size}, median of {args.repeats}\n"
    )
    for size in args.size:
        config = SIZES[size]
        reference = build_reference(config)
        randomize(reference, 0)
        variables = convert_state_dict(state_dict_numpy(reference), config)
        apply = jax.jit(lambda x, c=config, v=variables: predict(c, v, x)["simcc_x"])
        shape = (args.batch_size, 3, config.input_height, config.input_width)
        images = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
        x_torch = torch.from_numpy(images)
        x_jax = jax.numpy.asarray(images.transpose(0, 2, 3, 1))

        def run_torch(batch: torch.Tensor = x_torch, net: torch.nn.Module = reference) -> None:
            net(batch)

        def run_jax(batch: jax.Array = x_jax, fn: Callable[[jax.Array], jax.Array] = apply) -> None:
            fn(batch).block_until_ready()

        start = time.perf_counter()
        run_jax()
        compile_s = time.perf_counter() - start
        with torch.inference_mode():
            run_torch()
            torch_ms = _median_ms(run_torch, args.repeats)
        jax_ms = _median_ms(run_jax, args.repeats)
        sys.stdout.write(
            f"rtmpose-{size}: torch {torch_ms:8.1f} ms   jax {jax_ms:8.1f} ms   "
            f"(jax/torch {jax_ms / torch_ms:.2f}x, jax first call {compile_s:.1f} s)\n"
        )
    return 0


def _median_ms(run: Callable[[], None], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


if __name__ == "__main__":
    raise SystemExit(main())
