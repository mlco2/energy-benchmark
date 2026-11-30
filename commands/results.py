"""
Tools to parse and analyze json files generated
"""

import datetime
import json
import os
import pathlib
from typing import List, Optional

import click
import numpy as np
from click_aliases import ClickAliasedGroup


def cli():
    pass


cli.__doc__ = __doc__
cli = click.group(cls=ClickAliasedGroup)(cli)
#######################################################################


def get_power(line):
    try:
        delta = line["codecarbon"]["delta"]
        return delta["cpu_power"] + delta["gpu_power"] + delta["ram_power"]
    except:
        return 0


def get_power_tasmota(line):
    try:
        return line["tasmota"]["data"]["Power"]
    except:
        return 0


def get_metadata(filename: str):
    with open(pathlib.Path(filename).with_suffix(".meta.json")) as f:
        return json.load(f)

def _parse_results(filename: str):
    lines = []
    context = get_metadata(filename)
    
    with open(pathlib.Path(filename).with_suffix(".jsonl")) as f:        
        for line in f.readlines():
            lines.append(json.loads(line))

    timeline_data = [
        (
            datetime.datetime.fromisoformat(l["timestamp"]),
            l.get("step", ""),
            get_power(l),
            get_power_tasmota(l),
        )
        for l in lines
    ]

    baseline_data = [x for x in timeline_data if x[1] == "baseline"]
    measures_data = [x for x in timeline_data if x[1] == "benchmark"]
    loading_data = [x for x in timeline_data if x[1] == "loading"]
    other_data = [x for x in timeline_data if x[1] == ""]

    # get average baseline power
    baseline_power = sum([get_power(x) for x in baseline_data]) / len(baseline_data)

    # inference duration
    inference_start = datetime.datetime.fromisoformat(
        [l for l in lines if l["message"] == "Starting tracker [inference]"][0][
            "timestamp"
        ]
    )
    inference_stop = datetime.datetime.fromisoformat(
        [l for l in lines if l["message"] == "Benchmarking finished"][0]["timestamp"]
    )
    inference_duration_s = (inference_stop - inference_start).total_seconds()
    print(f"{inference_duration_s=}")

    # power use during inference
    inference_data = [get_power(l) for l in lines if l.get("step") == "benchmark"]
    inference_power = sum(inference_data) / len(inference_data)
    print(f"{inference_power=}")

    # energy use
    energy_use = (inference_power - baseline_power) * inference_duration_s
    print(f"{energy_use=} J")

    # per inference
    num_inferences = context["num_inferences"]
    print(f"=> {energy_use/num_inferences=} J per inference")

    # per token
    num_tokens = context["total_tokens"]
    print(f"=> {energy_use/num_tokens=} J per token")

    # tokens per second
    print(f"=> {num_tokens/inference_duration_s=} tokens per second")

    return {
        "energy": energy_use,
        "energy_per_token": energy_use / num_tokens,
        "energy_per_inference": energy_use / num_inferences,
        "inference_time": inference_duration_s,
        "num_tokens": num_tokens,
        "num_inferences": num_inferences,
    }


@click.argument("filename", type=str)
@cli.command()
def parse_results(filename):
    """
    parse jsonl file
    """
    results = _parse_results(filename)
    print(json.dumps(results, indent=4))


@cli.command("vllm-gates")
@click.argument("records_jsonl", type=click.Path(exists=True, dir_okay=False))
def vllm_gates(records_jsonl):
    """Check pilot gates over a vLLM runner records.jsonl (exit 1 on any failure)."""
    from energy_benchmark.vllm_runner.gates import check_gates

    records = []
    with open(records_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    results = check_gates(records)
    for name, passed, detail in results:
        click.echo(f"{name:<22} {'PASS' if passed else 'FAIL'}  {detail}")
    raise SystemExit(0 if all(p for _, p, _ in results) else 1)


@cli.command("vllm-summary")
@click.argument("results_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--out", default="results/summary", type=click.Path(file_okay=False))
def vllm_summary(results_dir, out):
    """Summarize vLLM runner records: summary.csv, fit.json, models.json."""
    from pathlib import Path

    from energy_benchmark.vllm_runner.analysis import load_records, write_outputs

    res = write_outputs(load_records(Path(results_dir)), Path(out))
    click.echo(f"{len(res['rows'])} rows written to {out}")


@cli.command("vllm-recompute")
@click.argument("records", type=click.Path(exists=True, dir_okay=False))
@click.argument("raw_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("out", type=click.Path(dir_okay=False))
def vllm_recompute(records, raw_dir, out):
    """Recompute window-dependent fields of ok records from raw samples (R11 rule)."""
    from pathlib import Path

    from energy_benchmark.vllm_runner.recompute import recompute_records

    click.echo(str(recompute_records(Path(records), Path(raw_dir), Path(out))))
