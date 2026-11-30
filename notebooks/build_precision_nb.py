"""Builds notebooks/precision-bf16-fp8-int4.ipynb (run from the repo root with the project venv):

    uv run python notebooks/build_precision_nb.py notebooks/precision-bf16-fp8-int4.ipynb
    uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace notebooks/precision-bf16-fp8-int4.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

out = Path(sys.argv[1])
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Weight precision and per-token energy: BF16 vs FP8 vs INT4, prefill vs decode

**Question.** How much energy per token does lower weight precision save, and is the saving the same when the GPU is
reading the prompt (**prefill**) and when it is writing the answer (**decode**)?

**Setup.** Four models already measured in BF16 on Modal eu-north were re-run with two quantized checkpoints each, using the
same vLLM 0.33.0 image, flags, GPU, region and `max_model_len`. Only the checkpoint changes; vLLM picks the kernels from the
checkpoint's `quantization_config` (no `--quantization` flag).

| Model | Architecture | GPU | FP8 checkpoint (W8A8) | INT4 checkpoint (W4A16) |
|---|---|---|---|---|
| Qwen3.8-27B | dense | H100 | `Qwen/Qwen3.8-27B-FP8` (official, 128×128 blocks) | `RedHatAI/Qwen3.8-27B-INT4` (group 128) |
| Gemma-4-31B | dense | H200 | `RedHatAI/gemma-4-31B-it-FP8-dynamic` (per channel) | `google/gemma-4-31B-it-qat-w4a16-ct` (official, quantization-aware training, group 32) |
| Gemma-4-26B-A4B | MoE, 4B active | H100 | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (per channel) | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` (community, group 32) |
| LFM2.5-24B-A2B | hybrid MoE, 2B active | H100 | `LiquidAI/LFM2.5-24B-A2B-FP8` (official, blocks) | `cyankiwi/LFM2.5-24B-A2B-AWQ-INT4` (community, group 32) |

- **FP8 W8A8**: weights *and* activations in FP8, so matrix multiplies run on Hopper's FP8 tensor cores (2× BF16 peak FLOPs).
- **INT4 W4A16**: only the weights are 4-bit; they are unpacked to BF16 inside the kernel (Marlin) and the math stays BF16.

**Grid** (reduced to fit the remaining credit): decode at batch 8, 64, 256 with 1024 prompt / 512 output tokens, and the
4 prefill points (batch 64, prompts of 256 to 16384 tokens, 1 output token). One run per point. Exact revisions are in
`benchmarks/vllm/*-{fp8,int4}.yaml`; the research log is `docs/research-log/2026-11-27-precision-dimension.md`.
""")

code(r"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from IPython.display import display

from energy_benchmark.vllm_runner.record import latest_by_key

ROOT = Path.cwd() if (Path.cwd() / "results").exists() else Path.cwd().parent
RESULTS = ROOT / "results"

MODELS = {  # base sweep dir -> (label, architecture, GPU)
    "qwen3.8-27b": ("Qwen3.8-27B", "dense", "H100"),
    "gemma-4-31b-it-h200": ("Gemma-4-31B", "dense", "H200"),
    "gemma-4-26b-a4b-it": ("Gemma-4-26B-A4B", "MoE", "H100"),
    "lfm2.5-24b-a2b": ("LFM2.5-24B-A2B", "MoE", "H100"),
}
PRECS = ["bf16", "fp8", "int4"]
# Okabe-Ito: neutral gray for the baseline, blue / orange for the two quantized variants; markers double the encoding.
COLOR = {"bf16": "#555555", "fp8": "#0072B2", "int4": "#E69F00"}
MARK = {"bf16": "o", "fp8": "s", "int4": "^"}
LABEL = {"bf16": "BF16", "fp8": "FP8 (W8A8)", "int4": "INT4 (W4A16)"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2, "lines.markersize": 7})

def load(d):
    # The bf16 bases were recomputed offline with the R11 window rule; the new sweeps already run it live.
    p = d / "records.recomputed.jsonl"
    p = p if p.exists() else d / "records.jsonl"
    recs = latest_by_key([json.loads(l) for l in p.read_text().splitlines() if l.strip()])
    return [r for r in recs if r.get("config_key") and r.get("status") == "ok"]

rows = []
for base, (label, arch, gpu) in MODELS.items():
    for prec in PRECS:
        d = RESULTS / (base if prec == "bf16" else f"{base}-{prec}")
        for r in load(d):
            if r["config_block"] not in ("batch", "prefill"):
                continue
            dur = r["steady_state_duration_seconds"]
            rows.append({
                "model": label, "arch": arch, "gpu": gpu, "prec": prec, "checkpoint": r["model_id"],
                "block": r["config_block"], "B": r["max_num_seqs"], "in_len": r["input_len"],
                "repeat": r["repeat_idx"],
                "j_out": r["energy_per_token_joules"], "j_out_net": r["energy_per_token_joules_idle_subtracted"],
                "j_in": r["energy_per_input_token_joules"],
                "power_w": r["avg_power_watts"], "out_tok_s": r["output_throughput_tokens_per_sec"],
                "in_tok_s": r["window_prompt_tokens"] / dur if dur else np.nan,
                "eff_batch": r["avg_batch_size"], "kv_limited": r["kv_limited"], "stable": r["is_stable"],
                "itl_p50_ms": r["median_itl_ms"], "ttft_p50_ms": (r.get("ttft_ms") or {}).get("median"),
                "window_s": dur,
            })
df = pd.DataFrame(rows)
ORDER = list(m[0] for m in MODELS.values())
df["model"] = pd.Categorical(df["model"], ORDER, ordered=True)
print(df.groupby(["model", "prec"], observed=True).size().unstack())
""")

md(r"""
BF16 has the full batch curve (b8 to b256, plus three repeats at b64); the quantized variants have b8, b64, b256 and the
four prefill points. The comparisons below use only the points both share (`repeat 0`).

## 1. Headline: change in energy per token vs BF16

Decode is **joules per output token** (batch block); prefill is **joules per prompt token** (1-token outputs, so the
whole window is prompt processing).
""")

code(r"""
def metric(r):
    return r["j_in"] if r["block"] == "prefill" else r["j_out"]

shared = df[(df.repeat == 0) & ((df.block == "prefill") | df.B.isin([8, 64, 256]))].copy()
shared["J"] = shared.apply(metric, axis=1)
shared["point"] = np.where(shared.block == "batch", "decode b" + shared.B.astype(str),
                           "prefill " + shared.in_len.astype(str))
wide = shared.pivot_table(index=["model", "point"], columns="prec", values="J", observed=True)
POINTS = ["decode b8", "decode b64", "decode b256", "prefill 256", "prefill 1024", "prefill 4096", "prefill 16384"]
wide = wide.reindex(pd.MultiIndex.from_product([ORDER, POINTS], names=["model", "point"]))
pct = pd.DataFrame({p: 100 * (wide[p] / wide["bf16"] - 1) for p in ["fp8", "int4"]})

tbl = wide.round(4).join(pct.round(0).add_suffix(" %"))
display(tbl)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, p in zip(axes, ["fp8", "int4"]):
    m = pct[p].unstack("point")[POINTS].loc[ORDER]
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-50, vmax=50, aspect="auto")  # blue = saving, red = cost; 0 = white
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:+.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 30 else "black")
    ax.set_xticks(range(len(POINTS)), [s.replace(" ", "\n") for s in POINTS], fontsize=8)
    ax.set_yticks(range(len(ORDER)), ORDER)
    ax.set_title(f"{LABEL[p]} vs BF16: change in J/token")
    ax.grid(False)
    ax.axvline(2.5, color="black", lw=1)
fig.colorbar(im, ax=axes, shrink=0.8, label="% change (negative = saves energy)")
plt.show()
""")

md(r"""
**Reading the map.** Left of the black line is decode, right is prefill.

- **FP8 saves energy in both phases.** Decode −12% to −40%; prefill −30% to −35% on the dense models, less on the MoE models.
- **INT4 saves energy in decode only, and mostly at small batch.** In prefill it is within ±5% of BF16 everywhere
  (the LFM2.5 256-token point is an outlier, see §4).
- **On the dense Gemma-4-31B, INT4's decode saving disappears by batch 64** (−7%, then +1% at b256), while FP8 keeps saving.

The next sections check *why*, and how much of the batch-256 numbers is a capacity effect rather than a precision effect.
""")

md(r"""
## 2. Decode: energy per output token vs batch size

Lines are the nominal batch (`--max-num-seqs`). At small batch, decode is limited by reading the weights from memory, so
fewer bytes per weight should help directly. At large batch, the weight read is shared across many requests and the
matrix math starts to dominate.
""")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, model in zip(axes, ORDER):
    for p in PRECS:
        s = df[(df.model == model) & (df.prec == p) & (df.block == "batch") & (df.repeat == 0)].sort_values("B")
        ax.plot(s.B, s.j_out, marker=MARK[p], color=COLOR[p], label=LABEL[p])
    rep = df[(df.model == model) & (df.prec == "bf16") & (df.block == "batch") & (df.B == 64)]
    ax.plot(rep.B, rep.j_out, ls="none", marker="_", ms=14, color=COLOR["bf16"])  # bf16 b64 repeats r0..r2
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter()); ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks([8, 16, 32, 64, 128, 256])
    g = df[df.model == model].gpu.iloc[0]
    ax.set_title(f"{model} ({g})", fontsize=10); ax.set_xlabel("batch (max concurrent requests)")
axes[0].set_ylabel("J per output token (log)")
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
### Run-to-run noise

BF16 has three repeats at batch 64 (the dashes in the plot). Their spread is the noise floor for a single-run comparison.
""")

code(r"""
rep = df[(df.prec == "bf16") & (df.block == "batch") & (df.B == 64)].groupby("model", observed=True).j_out
noise = pd.DataFrame({"mean": rep.mean(), "min": rep.min(), "max": rep.max(), "n": rep.size()})
noise["spread % (max/min - 1)"] = 100 * (noise["max"] / noise["min"] - 1)
display(noise.round(4))
""")

md(r"""
Same-day repeats agree within 1%, so every change discussed here (≥ 4%) is well above measurement noise. Day-to-day and
node-to-node drift is not covered by these repeats (see caveats).
""")

md(r"""
## 3. The capacity confound at batch 256

All models use the same `max_model_len` and GPU memory budget in every precision. Smaller weights leave more memory for
the KV cache, so at batch 256 more requests actually fit at once. The **effective batch** (`avg_batch_size`: mean running
requests in the steady window) shows it:
""")

code(r"""
eff = shared[shared.block == "batch"].pivot_table(index=["model", "B"], columns="prec", values="eff_batch", observed=True)
display(eff[PRECS].round(0))
""")

md(r"""
So part of the batch-256 saving comes from running bigger batches, not from cheaper arithmetic. Plotting energy per token
against the **effective** batch separates the two: if a variant's point sits on the BF16 curve, its saving is only the
extra capacity; if it sits below, precision itself helps.
""")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, model in zip(axes, ORDER):
    for p in PRECS:
        s = df[(df.model == model) & (df.prec == p) & (df.block == "batch") & (df.repeat == 0)].sort_values("eff_batch")
        ax.plot(s.eff_batch, s.j_out, marker=MARK[p], color=COLOR[p], label=LABEL[p])
        last = s.iloc[-1]
        ax.annotate(f"b{last.B}", (last.eff_batch, last.j_out), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter()); ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_title(model, fontsize=10); ax.set_xlabel("effective batch (mean running requests)")
axes[0].set_ylabel("J per output token (log)")
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

code(r"""
# Precision effect at matched effective batch: interpolate BF16 in log-log at the variant's effective batch.
# NaN = the variant runs a bigger batch than BF16 ever reached on this GPU (pure capacity gain, no BF16 reference).
out = []
for model in ORDER:
    b = df[(df.model == model) & (df.prec == "bf16") & (df.block == "batch") & (df.repeat == 0)].sort_values("eff_batch")
    lx, ly = np.log(b.eff_batch.values), np.log(b.j_out.values)
    for p in ["fp8", "int4"]:
        for _, r in df[(df.model == model) & (df.prec == p) & (df.block == "batch")].iterrows():
            x = np.log(r.eff_batch)
            # 3% slack at the ends: b8 runs at 7.8-8.0 effective, which is the same point.
            ref = np.exp(np.interp(x, lx, ly)) if lx.min() - 0.03 <= x <= lx.max() + 0.03 else np.nan
            nom = b[b.B == r.B].j_out.iloc[0]
            out.append({"model": model, "prec": p, "B": r.B, "eff_batch": round(r.eff_batch),
                        "vs BF16 same nominal B %": 100 * (r.j_out / nom - 1),
                        "vs BF16 same effective batch %": 100 * (r.j_out / ref - 1)})
matched = pd.DataFrame(out).set_index(["model", "prec", "B"])
display(matched.round(0))
""")

md(r"""
At batch 8 and 64 the effective batch matches across precisions, so both columns agree. At batch 256 the variants often run
batches BF16 could never reach (NaN): that part of the saving is real for an operator (same GPU, more users served per
joule), but it is a **memory-capacity** effect, and it would shrink on a GPU with more memory or a shorter context limit.
LFM2.5 is the clean case: it fits ~254 concurrent requests in every precision.
""")

md(r"""
## 4. Prefill: energy per prompt token vs prompt length

Prefill processes the whole prompt in large matrix multiplies; it is limited by arithmetic, not memory. Only a format
that makes the arithmetic cheaper should help.
""")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, model in zip(axes, ORDER):
    for p in PRECS:
        s = df[(df.model == model) & (df.prec == p) & (df.block == "prefill")].sort_values("in_len")
        ax.plot(s.in_len, s.j_in * 1000, marker=MARK[p], color=COLOR[p], label=LABEL[p])
        uns = s[~s.stable.astype(bool)]
        ax.plot(uns.in_len, uns.j_in * 1000, ls="none", marker="o", ms=13, mfc="none", mec="#999999")
    ax.set_xscale("log", base=2); ax.set_ylim(bottom=0)
    ax.set_xticks([256, 1024, 4096, 16384]); ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_title(model, fontsize=10); ax.set_xlabel("prompt length (tokens)")
axes[0].set_ylabel("mJ per prompt token")
axes[0].legend(fontsize=8)
fig.text(0.01, -0.02, "Hollow gray rings: steady window flagged unstable (short window).", fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
- **FP8 cuts prefill by about a third on the dense models** (Qwen, Gemma-31B), consistent with FP8 tensor cores doing
  the same multiplies at higher throughput per joule.
- **On the MoE models the FP8 prefill saving is smaller** (Gemma-26B-A4B −16% to −22%, LFM2.5 −4% to −7%). With only
  2–4B active parameters, the expert matrix multiplies are a smaller share of prefill time; attention, routing and
  (for LFM2.5) its convolution layers stay in BF16.
- **INT4 W4A16 does nothing for prefill**: the math is still BF16, plus a dequantization step. Qwen is slightly worse (+1% to +5%).
- In Gemma-4 the FP8 saving narrows as the prompt grows (−35% → −30% for 31B, −22% → −16% for 26B-A4B): attention,
  which grows with prompt length, is not quantized.
- **LFM2.5 INT4 at 256 tokens (+14%)** is the one outlier: prompt throughput fell 31% while power fell 21%, so the GPU
  was under-used rather than working harder. Short prompts give short, noisy windows (the 256-token point is flagged
  unstable in BF16 too), so treat it as unconfirmed.
""")

md(r"""
## 5. Where the saving comes from: power vs speed

Energy per token = average power ÷ tokens per second. A saving can come from the GPU drawing less power, or from finishing
the same tokens faster at similar power.
""")

code(r"""
dec = []
for (model, point), g in shared.groupby(["model", "point"], observed=True):
    g = g.set_index("prec")
    if "bf16" not in g.index:
        continue
    tput = "in_tok_s" if point.startswith("prefill") else "out_tok_s"
    for p in ["fp8", "int4"]:
        if p in g.index:
            dec.append({"model": model, "point": point, "prec": p,
                        "power %": 100 * (g.loc[p, "power_w"] / g.loc["bf16", "power_w"] - 1),
                        "throughput %": 100 * (g.loc[p, tput] / g.loc["bf16", tput] - 1),
                        "J/token %": 100 * (g.loc[p, "J"] / g.loc["bf16", "J"] - 1)})
dec = pd.DataFrame(dec)
dec["point"] = pd.Categorical(dec.point, POINTS, ordered=True)
display(dec.sort_values(["model", "prec", "point"]).set_index(["model", "prec", "point"]).round(0))
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 5))
for p in ["fp8", "int4"]:
    for phase, mk in [("decode", MARK[p]), ("prefill", "x" if p == "int4" else "+")]:
        s = dec[(dec.prec == p) & dec.point.astype(str).str.startswith(phase)]
        ax.scatter(s["throughput %"], s["power %"], marker=mk, color=COLOR[p], s=45, label=f"{LABEL[p]}, {phase}")
x = np.linspace(-20, 120, 50)
for k in [0, -20, -40]:  # iso-energy lines: (1+P)/(1+T) = 1+k
    ax.plot(x, 100 * ((1 + k / 100) * (1 + x / 100) - 1), color="#bbbbbb", lw=1, zorder=0)
    ax.text(x[-1], 100 * ((1 + k / 100) * (1 + x[-1] / 100) - 1), f" {k:+d}% J/tok", fontsize=7, va="center", color="#777")
ax.axhline(0, color="#999", lw=0.8); ax.axvline(0, color="#999", lw=0.8)
ax.set_xlim(-35, 125); ax.set_ylim(-30, 25)
ax.set_xlabel("throughput change vs BF16 (%)"); ax.set_ylabel("average power change vs BF16 (%)")
ax.set_title("Each point: one model × one config", fontsize=10)
ax.legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.show()
""")

md(r"""
**Almost all of the saving is speed, not lower power.** In prefill, power is identical (0% change) in every run: the GPU
sits at its power limit whatever the format, so energy per token moves one-for-one with prompt throughput (FP8 +41% to
+54% on the dense models → −30% to −35% energy). In decode, power stays within ±7% except at batch 8 on the MoE models
and Gemma-31B INT4, where it moves by 13–16%; the bulk of every decode saving is still throughput.

For estimation this means: on a power-capped datacenter GPU, a precision's energy effect ≈ its throughput effect. Kernel
benchmarks (tokens/s) are a good proxy for energy here, and "same throughput, lower power" is the wrong mental model.
The one point that breaks the pattern is LFM2.5 INT4 at 256-token prompts: throughput −31% *and* power −21%, i.e. the GPU
was under-used during a short window (see §4).
""")

md(r"""
## 6. Does subtracting idle power change the picture?

`energy_per_token_joules_idle_subtracted` removes the GPU's loaded-idle draw (what it burns doing nothing with the model
resident). If quantization mostly saves the fixed idle share by finishing faster, the net saving would be smaller.
""")

code(r"""
d = shared[shared.block == "batch"].pivot_table(index=["model", "point"], columns="prec", values=["j_out", "j_out_net"], observed=True)
cmp = pd.DataFrame({f"{p} gross %": 100 * (d["j_out"][p] / d["j_out"]["bf16"] - 1) for p in ["fp8", "int4"]} |
                   {f"{p} net-of-idle %": 100 * (d["j_out_net"][p] / d["j_out_net"]["bf16"] - 1) for p in ["fp8", "int4"]})
display(cmp.round(0))
""")

md(r"""
Net of idle, every change moves by at most 4 percentage points and no sign flips: the savings are not an artefact of
finishing sooner and skipping idle draw.
""")

md(r"""
## 7. Latency side effects

Not an energy metric, but it is the other half of the trade: median inter-token latency (decode speed seen by one user)
and median time to first token.
""")

code(r"""
lat = shared[shared.block == "batch"].pivot_table(index=["model", "point"], columns="prec",
                                                  values=["itl_p50_ms", "ttft_p50_ms"], observed=True)
display(lat.round(0))
""")

md(r"""
- **Batch 8 and 64:** quantized runs are faster for each user too (inter-token latency 10–45% lower), so there is no
  trade-off: less energy and lower latency.
- **Batch 256:** inter-token latency gets *worse* with FP8/INT4 (e.g. Qwen 32 → 40 → 58 ms) because more requests now run
  at once (§3), while time to first token drops sharply (Qwen 92 s → 35 s → 13 s) because fewer requests wait in the queue.
  The extra capacity is spent on concurrency, not on per-user speed. LFM2.5, which was not capacity-limited, gets faster on both.
""")

md(r"""
## 8. Caveats

- **One run per point.** The BF16 b64 repeats in §2 give the noise floor; differences within it (a few %) are not findings.
  The BF16 runs were made on earlier days (same region, image and flags; not necessarily the same physical GPU).
- **Checkpoints differ in quality and provenance.** Two INT4 checkpoints are community builds (cyankiwi AWQ); Gemma-31B
  INT4 is Google's quantization-aware checkpoint. Group sizes differ (32 vs 128). Accuracy was **not** measured here, so
  this is energy at equal *workload*, not at equal *answer quality*.
- **Batch 256 mixes precision and capacity** (§3). Report b8/b64 as the precision effect and b256 as precision + capacity.
- **Only the weights (and for FP8, the activations) are quantized.** The KV cache stays BF16 in every run; FP8 KV cache
  would add a further, separate capacity gain.
- **Kernel-specific.** W4A16 here runs on Marlin kernels on Hopper. On Blackwell (native FP4) or with W4A8 kernels the
  INT4 prefill result would likely differ.
- **The prefill 256-token point** is flagged unstable in several runs, including BF16 (short windows).
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, out)
print("wrote", out)
