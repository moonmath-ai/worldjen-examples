#!/usr/bin/env python3
"""
SDK example: LTX-2 (LTX-Video 2.0) + worldjen.run() using real prompts from the package.

Prompts are loaded from embedded text files under ``worldjen/prompts/`` (one file
per dimension, one prompt per line). This is the same path ``worldjen.run()``
uses internally—no mocking.

**Workload:** Each dimension has on the order of ~100 prompts. This example
uses a single dimension, so you will generate and upload that many videos. For a
minimal local smoke test, use ``tests/test_run_integration.py`` (it patches
``get_prompts`` to a single prompt).

**Setup:**
  export WORLDJEN_API_KEY=...
  # optional: export WORLDJEN_API_URL=https://www.worldjen.com

**Run:**

  pip install worldjen
  pip install -r requirements.txt
  python run_ltx_single_dimension.py

Requires CUDA, Apple Silicon (MPS), or CPU; frame/step counts scale down on CPU.
"""

from __future__ import annotations

import os
import sys

import worldjen
from worldjen import Dimensions, run


def _infer_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16, (121, 40)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16, (65, 20)
    return torch.device("cpu"), torch.float32, (9, 4)


def _ltx2_pipeline():
    import torch
    from diffusers import LTX2Pipeline

    device, dtype, (default_frames, default_steps) = _infer_device()
    pipe = LTX2Pipeline.from_pretrained(
        "Lightricks/LTX-2",
        torch_dtype=dtype,
    )
    pipe.to(device)
    return pipe, device, default_frames, default_steps


def main() -> int:
    api_key = os.environ.get("WORLDJEN_API_KEY")
    if not api_key:
        print("Set WORLDJEN_API_KEY in the environment.", file=sys.stderr)
        return 1

    worldjen.config(
        api_key=api_key,
        api_url=os.environ.get("WORLDJEN_API_URL"),
    )

    import torch

    # Load the LTX-2 pipeline and get device-appropriate configuration.
    pipe, device, num_frames, num_steps = _ltx2_pipeline()

    # Single dimension: prompts come from ``worldjen/prompts/dynamic_degree.txt``.
    # For every dimension at once, use: dimensions=[Dimensions.ALL]
    # For several dimensions (merged prompts): e.g.
    #   dimensions=[Dimensions.DYNAMIC_DEGREE, Dimensions.MOTION_SMOOTHNESS]
    dimensions = [Dimensions.DYNAMIC_DEGREE]

    # ``run()`` parameters (pipeline + dimensions + run metadata). Everything in
    # ``pipeline_kwargs`` is forwarded to each pipeline call (LTX2 ``__call__``).
    # LTX-2 constraints: width/height divisible by 32, num_frames divisible by 8 + 1.
    pipeline_kwargs = {
        "width": 768,
        "height": 512,
        "num_frames": num_frames,
        "num_inference_steps": num_steps,
        "guidance_scale": 4.0,
        "negative_prompt": "worst quality, low quality, blurry, distorted, glitchy",
        "generator": torch.Generator(device="cpu").manual_seed(42),
    }
    result = run(
        pipe,
        dimensions,
        run_name="sdk-example-ltx2-single-dimension",
        model_id="Lightricks/LTX-2",
        wait_for_evals=False,
        **pipeline_kwargs,
    )

    print("run_id:", result.run_id)
    print("status:", result.status)
    print("videos:", len(result.video_paths))
    if result.error_message:
        print("error:", result.error_message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
