"""Sweep configuration and grid expansion for the vLLM energy runner."""

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

BATCH_SIZES = [8, 16, 32, 64, 128, 256]
INPUT_LENS = [256, 4096, 16384]  # 1024 is covered by the batch block
PREFILL_LENS = [256, 1024, 4096, 16384]
OUTPUT_LENS = [64, 256, 2048, 4096]  # 512 is covered by the batch block
REALISTIC_OUTPUT_CAP = 4096
FIXED_BATCH = 64


class ModelSpec(BaseModel):
    model_id: str
    revision: str
    architecture: Literal["dense", "moe"]
    total_params_b: float
    active_params_b: float
    weight_precision: str
    max_model_len: int


class Config(BaseModel):
    block: Literal["batch", "input", "prefill", "output", "realistic"]
    max_num_seqs: int
    input_len: int | None
    output_len: int | None
    dataset: Literal["random", "lm-arena-chat"]
    repeat_idx: int = 0

    @property
    def key(self) -> str:
        if self.dataset == "lm-arena-chat":
            body = f"{self.block}-b{self.max_num_seqs}-arena-o{self.output_len}"
        else:
            body = f"{self.block}-b{self.max_num_seqs}-i{self.input_len}-o{self.output_len}"
        return f"{body}-r{self.repeat_idx}"

    @property
    def concurrency(self) -> int:
        return math.ceil(1.5 * self.max_num_seqs)


class Sweep(BaseModel):
    name: str
    model: ModelSpec
    gpu: str
    gpu_count: int
    expected_gpu: str
    vllm_args: list[str]
    # extra environment for `vllm serve` (e.g. recipe-mandated timeouts); recorded per run
    vllm_env: dict[str, str] = {}
    # Modal region pin. None = any region (list price); records then carry no facility block,
    # only the probed location, so no eu-north PUE/grid values are attached.
    region: str | None = "eu-north"
    blocks: list[str]
    repeats_of: str | None = None
    repeats: int = 1
    realistic_prompts: str | None = None
    batch_subset: list[int] | None = None
    # Which pinned vLLM image serves the sweep (digests live in modal_app.py). "v0.33.0" is the
    # benchmark pin; "nightly" exists only for models the release cannot serve (Inkling-2-Mini).
    vllm_image: Literal["v0.33.0", "nightly"] = "v0.33.0"


def load_sweep(path: str | Path) -> Sweep:
    with open(path) as f:
        return Sweep.model_validate(yaml.safe_load(f))


def _random(block: str, b: int, i: int, o: int) -> Config:
    return Config(block=block, max_num_seqs=b, input_len=i, output_len=o, dataset="random")


def _block_configs(sweep: Sweep, block: str) -> list[Config]:
    if block == "batch":
        sizes = sweep.batch_subset if sweep.batch_subset is not None else BATCH_SIZES
        return [_random("batch", b, 1024, 512) for b in sizes]
    if block == "input":
        return [_random("input", FIXED_BATCH, i, 512) for i in INPUT_LENS]
    if block == "prefill":
        return [_random("prefill", FIXED_BATCH, i, 1) for i in PREFILL_LENS]
    if block == "output":
        return [_random("output", FIXED_BATCH, 512, o) for o in OUTPUT_LENS]
    if block == "realistic":
        return [
            Config(
                block="realistic",
                max_num_seqs=FIXED_BATCH,
                input_len=None,
                output_len=REALISTIC_OUTPUT_CAP,
                dataset="lm-arena-chat",
            )
        ]
    raise ValueError(f"unknown block: {block}")


def _skip_reason(config: Config, max_model_len: int) -> str | None:
    needed = (config.input_len or 0) + (config.output_len or 0)
    if needed > max_model_len:
        return f"input_len + output_len = {needed} exceeds max_model_len {max_model_len}"
    return None


def expand_grid(sweep: Sweep) -> list[tuple[Config, str | None]]:
    configs: list[Config] = []
    for block in sweep.blocks:
        configs.extend(_block_configs(sweep, block))

    if sweep.repeats_of and sweep.repeats > 1:
        base = next((c for c in configs if c.key == sweep.repeats_of), None)
        if base is None:
            raise ValueError(f"repeats_of {sweep.repeats_of!r} is not in the expanded grid")
        configs.extend(base.model_copy(update={"repeat_idx": r}) for r in range(1, sweep.repeats))

    return [(c, _skip_reason(c, sweep.model.max_model_len)) for c in configs]
