# setup

```
poetry install
```
This will not install dependencies for all tasks. Only enough for cli helpers.
You might need torch, transformers...
```pip install -r requirements/inference.txt```

Some dependencies might not be needed, to install everything:
```
poetry install --extras "download measure llm"
```

# run a benchmark 

To run a single model:
```
make clean; make torch
```

This will output 2 files:
- emissions.csv
- events.jsonl

You can use the files in ./notebooks to analyze the results.


To run a complete set from a yaml file:
```
./cli.py bench run benchmarks/smollm2-135m.yaml torch
./cli.py results parse-results bench-smollm2-135m-1.jsonl
```

# using docker
You can use the cli script to get a shell in a container or run a task in docker:
```
./cli.py docker build
./cli.py docker shell
cd /build
poetry run ./cli.py bench torch HuggingFaceTB/SmolLM2-135M
```
Or to run a command: 
```
/cli.py docker bench torch HuggingFaceTB/SmolLM2-135M
```

Useful folders:
- /app: llama.cpp
- /build: this app

You can also run the container directly. See commands/docker.py for an example with cuda and powercap.

# settings
Some settings can be set using a .env file or env vars.

- LLAMA_CPP_LOAD_OPTIONS: json providing additional options to `from_pretrained`
  ex: '{"n_gpu_layers":30,"n_threads":"1","n_batch":1}'

# links

# vLLM energy runner

Install (reproducible under the dependency cooldown, valid on macOS and Linux x86_64):

```bash
uv venv && uv pip install -r requirements/vllm-runner.lock.txt && uv pip install -e . --no-deps
```

Run a sweep on Modal (the app has several entrypoints, so name `::main`):

```bash
modal run modal_app.py::main --sweep benchmarks/vllm/pilot-lfm2.5-24b-a2b.yaml --download-only  # weights, CPU
modal run modal_app.py::main --sweep benchmarks/vllm/pilot-lfm2.5-24b-a2b.yaml
modal volume get energy-results pilot-lfm2.5-24b-a2b ./results/
./cli.py results vllm-gates results/pilot-lfm2.5-24b-a2b/records.jsonl
```

`requirements/vllm-runner.lock.txt` is resolved against the fixed-date cutoff in `[tool.uv] exclude-newer`
(`pyproject.toml`). Bump that date deliberately, then regenerate the lock with the command in its header.
