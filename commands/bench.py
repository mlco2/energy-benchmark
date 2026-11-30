"""
Benchmarking methods and hooks

The hooks are meant to measure free RAM and energy usage 
before/after model load and during inference.
"""

import datetime
import itertools
import json
import os
import pathlib
import platform
import subprocess
import time
import click
import pynvml
import requests
import yaml
from click_aliases import ClickAliasedGroup
from typing import List, Optional

from codecarbon import EmissionsTracker
from codecarbon.output_methods.base_output import BaseOutput, EmissionsData
from commands import machine
from utils.logging import logger
from energy_benchmark.settings import settings

NUM_INFERENCES = 10
DEFAULT_PROMPT = "Why is the sky blue?"


def cli():
    pass


cli.__doc__ = __doc__
cli = click.group(cls=ClickAliasedGroup)(cli)
#######################################################################

# from measures import tasmota, pirad
# measures = [tasmota.Measure(), pirad.Measure()]
measures = []

class MeasuresOutputHandler(BaseOutput):
    """
    use with:
    tracker = EmissionsTracker(output_handlers=[MeasuresOutputHandler()])
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MeasuresOutputHandler, cls).__new__(cls)
            cls._init = False
        return cls._instance

    def __init__(self):
        if self._init:
            return
        self._init = True
        self.workdir = pathlib.Path(".")
        self.filename = f"events"

        self.step = ""
        self.context = {
            "num_inferences": NUM_INFERENCES,
            "hostname": platform.node(),
            "settings": settings.model_dump(),
        }

    def write_metadata(self):
        """
        write metadata to json file
        """
        with open(self.workdir / f"{self.filename}.meta.json", "w") as f:
            json.dump(self.context, f)

    def live_out(self, total: EmissionsData, delta: EmissionsData):
        # logger.info({"message": "OutputHandler.Live out"})
        # logger.info({"total": total.__dict__, "delta": delta.__dict__})
        data = {
            "message": "all measures",
            # "context": self.context,
            "step": self.step,
            "codecarbon": {"total": total.__dict__, "delta": delta.__dict__},
        }
        for measure in measures:
            # logger.info(measure.get_measure())
            data[measure.name] = measure.get_measure()
        logger.info(data)

    # def out(self, total: EmissionsData, delta: EmissionsData):
    #     self.live_out(total, delta)


def get_tracker() -> EmissionsTracker:
    return EmissionsTracker(
        project_name="test-project",
        experiment_name="test-experiment",
        measure_power_secs=1,
        api_call_interval=1,
        save_to_api=False,
        save_to_file=True,
        # save_to_logger=True,
        on_csv_write="append",
        logger_preamble="-",
        output_handlers=[MeasuresOutputHandler()],
        tracking_mode="machine",
    )


def get_measures():
    data = {
        "message": "measures",
    }
    for measure in measures:
        data[measure.name] = measure.get_measure()
    return data


def pre_bench_hook():
    logger.info("Starting benchmark")
    try:
        pynvml.nvmlInit()
    except:
        ...
    try:
        logger.info(machine._ram())
    except:
        ...
    logger.info(get_measures())
    MeasuresOutputHandler().step = "benchmark"


def post_model_load_hook():
    logger.info("Model loaded")
    try:
        logger.info(machine._ram())
    except:
        ...
    logger.info(get_measures())
    MeasuresOutputHandler().step = ""


def post_bench_hook():
    MeasuresOutputHandler().step = ""
    try:
        logger.info(machine._ram())
    except:
        ...
    logger.info(get_measures())
    MeasuresOutputHandler().write_metadata()
    logger.info("Benchmarking finished")


def baseline(tracker):
    MeasuresOutputHandler().step = "baseline"
    logger.info("Getting baseline")
    # tracker.start()
    time.sleep(10)
    # tracker.stop()
    logger.info("Baseline done")
    MeasuresOutputHandler().step = ""


def _llamacpp(*, 
              model: str = None,
              repo_id: str = None,
              filename: str = None,
              num_inferences=NUM_INFERENCES
              ):
    # TODO: check if model is gguf file or hf model

    tracker = get_tracker()
    tracker.start()
    baseline(tracker)

    # load model
    import llama_cpp

    logger.info("Starting tracker [loading]")

    if model:
        model = llama_cpp.Llama(
            **settings.llama_cpp_load_options,
            model_path=model
        )
    elif repo_id:
        model = llama_cpp.Llama.from_pretrained(
            **settings.llama_cpp_load_options,
            repo_id=repo_id,
            filename=filename,
        )    
    else: 
        raise Exception("No model specified")    
    MeasuresOutputHandler().context["n_gpu_layers"] = model.model_params.n_gpu_layers

    # Load pre-trained model and tokenizer
    MeasuresOutputHandler().step = "loading"
    post_model_load_hook()

    logger.info("Starting tracker [inference]")
    MeasuresOutputHandler().step = "benchmark"
    # Generate text
    generated_text = []
    MeasuresOutputHandler().context["total_tokens"] = 0

    pre_bench_hook()

    # inference
    for i in range(NUM_INFERENCES):
        res = model(
            DEFAULT_PROMPT,
        )
        num_tokens = res["usage"]["completion_tokens"]
        MeasuresOutputHandler().context["total_tokens"] += num_tokens

    logger.info("Tracker stopped")
    post_bench_hook()
    baseline(tracker)
    tracker.stop()
    


@click.argument("model")
@cli.command()
def llamacpp(model: str):
    """
    runs llama.cpp on model ;
    """
    _llamacpp(model)


@click.argument("model")
@cli.command()
def ollama(model: str):
    """
    using ollama server running on
    OLLAMA_HOST
    ./cli.py bench ollama dolphin-mistral
    """
    OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "localhost:11434")
    tracker = get_tracker()
    tracker.start()
    baseline(tracker)

    # load model
    requests.post(
        f"http://{OLLAMA_HOST}/api/generate",
        json={"model": model, "prompt": "-"},
    )
    pre_bench_hook()
    # tracker.stop()

    # tracker.start()

    for i in range(NUM_INFERENCES):
        res = requests.post(
            f"http://{OLLAMA_HOST}/api/generate",
            json={
                "model": model,
                "prompt": DEFAULT_PROMPT,
                "stream": False,
                "options": {
                    "num_predict": 10_000,  # set a limit
                },
            },
        )

    """
    https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-completion
    "total_duration":1500404361,
    "load_duration":4771393,
    "prompt_eval_count":34,
    "prompt_eval_duration":2000000,
    "eval_count":232,
    "eval_duration":1492000000
    total_duration: time spent generating the response
    load_duration: time spent in nanoseconds loading the model
    prompt_eval_count: number of tokens in the prompt
    prompt_eval_duration: time spent in nanoseconds evaluating the prompt
    eval_count: number of tokens in the response
    eval_duration: time in nanoseconds spent generating the response
    context: an encoding of the conversation used in this response, this can be sent in the next request to keep a conversational memory
    """

    post_bench_hook()
    baseline(tracker)
    tracker.stop()


"""
ollama => jsonl unless stream false
res.content.decode().split("\n")[18]
"""


@click.argument("model_name")
@cli.command()
def torch(model_name: str):
    """
    ./cli.py bench torch HuggingFaceTB/SmolLM2-135M
    """
    _torch(model_name)


def _torch(model_name: str, num_inferences=NUM_INFERENCES):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tracker = get_tracker()
    tracker.start()

    pre_bench_hook()
    baseline(tracker)

    def print_gpu_usage(gpu_id):
        try:
            print(
                f">>>> GPU memoy: {pynvml.nvmlDeviceGetMemoryInfo(gpu_device).used / 1024**3:.2f} GB on {gpu_mem} GB"
            )
            print(
                f">>>> GPU usage: Load {pynvml.nvmlDeviceGetUtilizationRates(gpu_device).gpu} %, memory {pynvml.nvmlDeviceGetUtilizationRates(gpu_device).memory} %"
            )
        except:
            ...

    # logging_logger
    # output_handlers
    # ...
    # output_handlers: Optional[List[BaseOutput]] = _sentinel,
    # logging_logger: Optional[LoggerOutput] = _sentinel,
    logger.info("Starting tracker [loading]")
    # tracker.start()

    if torch.cuda.is_available():
        print("Using GPU")
        device = "cuda:0"
        gpu_device = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_mem = pynvml.nvmlDeviceGetMemoryInfo(gpu_device).total / 1024**3
        print_gpu_usage(gpu_device)
    else:
        print("Using CPU")
        device = "cpu"
        gpu_device = None

    # Load pre-trained model and tokenizer
    MeasuresOutputHandler().step = "loading"
    model = AutoModelForCausalLM.from_pretrained(model_name, force_download=False)
    tokenizer = AutoTokenizer.from_pretrained(model_name, force_download=False)
    post_model_load_hook()

    # tracker.stop()
    logger.info("Starting tracker [inference]")
    # tracker.start()
    MeasuresOutputHandler().step = "benchmark"
    # Generate text
    generated_text = []
    MeasuresOutputHandler().context["total_tokens"] = 0
    for _ in range(num_inferences):
        input_text = "CodeCarbon is a library that "
        input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
        model.to(device)
        MeasuresOutputHandler().context["device"] = device
        output = model.generate(
            input_ids, max_length=100, num_return_sequences=3, do_sample=True
        )
        num_tokens = output.shape[1]
        MeasuresOutputHandler().context["total_tokens"] += num_tokens
        generated_text.append(tokenizer.batch_decode(output, skip_special_tokens=True))
        if gpu_device:
            print_gpu_usage(gpu_device)

    # Stop tracking
    # tracker.stop()
    logger.info("Tracker stopped")

    print("=" * 30)
    print(generated_text[-1])
    print("=" * 30)
    post_bench_hook()
    baseline(tracker)
    tracker.stop()
    # print(tracker.final_emissions_data)


@click.argument("runner")  # , descriptor="torch|docker|ollama")
@click.argument("config_file")  # , descriptor="YAML configuration file")
@cli.command()
def run(config_file: str, runner: str):
    """
    Run a series of benchmarks described in a yaml
    ex: bench.py config.yaml torch
    """
    import utils.logging

    utils.logging.logHandler

    with open(pathlib.Path(config_file), "r") as file:
        bench_config = yaml.safe_load(file)

    bench_name = pathlib.Path(config_file).resolve().parts[-1].split(".")[0]
    MeasuresOutputHandler().context["bench"] = bench_name

    log_path = (pathlib.Path(".") / f"bench-{bench_name}.jsonl").resolve()
    # utils.logging.logHandler.baseFilename = log_path

    for idx, run in enumerate(bench_config["runs"]):
        log_path = (pathlib.Path(".") / f"bench-{bench_name}-{idx}.jsonl").resolve()
        # utils.logging.logHandler.baseFilename = log_path
        utils.logging.set_file(log_path)
        MeasuresOutputHandler().workdir = pathlib.Path(".")
        MeasuresOutputHandler().filename = f"bench-{bench_name}-{idx}"
        MeasuresOutputHandler().context["model"] = model = run["model"]
        MeasuresOutputHandler().context["num_inferences"] = count = run["count"]

        if runner == "torch":
            _torch(model_name=model, num_inferences=count)
        if runner == "llamacpp":
            _llamacpp(repo_id=model, filename=run["filename"],  num_inferences=count)
        else:
            raise Exception("Only torch runner is supported")


@cli.command()
@click.argument("sweep_yaml", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", "out_dir", default="results", show_default=True, help="Output directory")
@click.option("--dry-run", is_flag=True, help="List configs and skip reasons; no GPU needed")
@click.option("--redo", default="", help="Comma-separated config keys to re-run (new record appended)")
def vllm(sweep_yaml: str, out_dir: str, dry_run: bool, redo: str):
    """
    Run a vLLM energy sweep from a YAML (ML.ENERGY-compatible records).
    ex: bench.py vllm benchmarks/vllm/pilot-lfm2.5-24b-a2b.yaml --dry-run
    """
    # Heavy imports stay inside the function so --dry-run works without NVML/vLLM.
    from energy_benchmark.vllm_runner.config import expand_grid, load_sweep

    sweep = load_sweep(sweep_yaml)
    if dry_run:
        for cfg, reason in expand_grid(sweep):
            click.echo(f"{cfg.key} {reason if reason else 'pending'}")
        return

    from energy_benchmark.vllm_runner.wiring import run_real_sweep

    facility = pathlib.Path(__file__).resolve().parent.parent / "facilities" / "modal-eu-north.yaml"
    from energy_benchmark.vllm_runner.redo import parse_redo

    try:
        redo_keys = parse_redo(redo, {c.key for c, _ in expand_grid(sweep)})
    except ValueError as exc:
        raise click.UsageError(str(exc))
    records = run_real_sweep(sweep, pathlib.Path(out_dir), facility, redo=redo_keys or None)
    click.echo(f"records: {records}")
