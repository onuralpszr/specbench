# `specbench`

A lightweight CLI and Python tool for benchmarking **speculative decoding** in [`llama.cpp`](https://github.com/ggml-org/llama.cpp).

`specbench` sweeps across draft token counts (`--spec-draft-n-max`) and task capabilities (**coding**, **multimodal**, **knowledge work**, or your own custom prompt suites), measures token acceptance rates, throughput speedup, and extra GPU memory overhead, and publishes clean, appendable results to a Hugging Face Hub dataset for you to visualize and check the best setup to get ultimate speed-up.

https://github.com/user-attachments/assets/a4938c9c-aaa2-473a-b60a-425375d0d960

![Example Visualized Report](./assets/muse-glimmer-30b-dashboard.png)

## What It Measures

For every `(model, speculator, capability, draft_n_max)` combination:

- **Token acceptance rate**: pooled `sum(draft_n_accepted) / sum(draft_n)` and mean per-sample acceptance rate directly from `llama-server`'s `/v1/chat/completions` `timings`.
- **Decode & prefill throughput**: `avg_predicted_per_second`, `avg_prompt_per_second`, `avg_latency_s`, and **`speedup_vs_baseline`** (when `0` is included in the sweep).
- **Speculator GPU memory cost**: `gpu_memory_peak_mib` and **`speculator_extra_gpu_memory_mib`** (delta vs `draft_n_max = 0`), measured via `nvidia-smi` per process group (works on both discrete NVIDIA GPUs and unified-memory systems like DGX Spark).
- **Effective draft length**: records both requested `draft_n_max` and `effective_draft_n_max` (automatically detects when `llama.cpp` clamps draft length to a speculator's block size, such as DFlash).
- **Quantization metadata**: records `model_quant`, `is_quantized`, `speculator_quant`, and `speculator_is_quantized`.

## Prerequisites

1. **`llama.cpp`** installed with the `llama` CLI (`llama serve`) or `llama-server` on your `PATH`.
   - Keep `llama.cpp` up to date (`llama update`) if benchmarking recently added architectures or speculators (MTP, DFlash, EAGLE-3, etc.).
2. **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).
3. **Hugging Face authentication** (for gated models or pushing benchmark results):
   ```bash
   hf auth login
   ```

## Installation

```bash
git clone https://github.com/merveenoyan/specbench.git
cd specbench
uv sync
```

Verify the install and see built-in suites & draft-token presets:

```bash
uv run specbench list-presets
```

## Quick Start

### 1. Single HF repo (auto-discovered drafter sidecar: DFlash, MTP, EAGLE-3, DSpark)

Modern `llama.cpp` automatically discovers `dflash-*`, `mtp-*`, `eagle3-*`, and `dspark-*` sidecar GGUFs from the same HF repo based on `--spec-type`.

For example, benchmarking [**`meta-models/Muse-Glimmer-30B-GGUF`**](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) (which ships `Q4_K_M` and `Q4_K_XL` text builds alongside a shared `dflash-Muse-Glimmer-30B-Q4_K_M.gguf` drafter and `mmproj` perception encoder):

```bash
# 1) Benchmark Q4_K_M with its matched Q4_K_M DFlash drafter
uv run specbench run \
  -m meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M \
  --spec-type draft-dflash \
  --suite coding,multimodal,knowledge_work \
  --ctx-size 32768 \
  --max-tokens 2048 \
  --hf-dataset merve/drafter-bench

# 2) Benchmark Q4_K_XL reusing the same Q4_K_M DFlash drafter from the repo
uv run specbench run \
  -m meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL \
  --spec-type draft-dflash \
  --suite coding,multimodal,knowledge_work \
  --ctx-size 32768 \
  --max-tokens 2048 \
  --hf-dataset merve/drafter-bench
```

*(Pass `--no-mmproj` if you only run text suites like `coding` or `knowledge_work` and want to skip loading the vision projector. `specbench` automatically detects the sidecar drafter file and quant loaded by `llama.cpp` for `--spec-type`; pass `--speculator-file <draft.gguf>` or `--speculator-quant <quant>` only if you want to override it explicitly.)*

### 2. Separate HF repos (target model + standalone draft/EAGLE-3/DFlash repo)

```bash
uv run specbench run \
  -m unsloth/Qwen3-32B-GGUF:Q4_K_M \
  -s unsloth/Qwen3-0.6B-GGUF:Q8_0 \
  --spec-type draft-simple \
  --suite coding,multimodal \
  --hf-dataset <your-username/your-bench-dataset>
```

### 3. Local-only dry run (no Hub push)

Add `--dry-run` to write Parquet and JSON results only under `results/<run_id>/`:

```bash
uv run specbench run \
  -m org/model-GGUF:Q4_K_M \
  --spec-type draft-mtp \
  --suite coding=suites/coding_smoke.jsonl \
  --dry-run
```

### 4. YAML config workflow

Copy [`config.example.yaml`](config.example.yaml), edit it for your model/suites, and run:

```bash
uv run specbench run --config config.example.yaml
```

## Built-in Prompt Suites & Custom Curation

Use `--suite` to select one or more capabilities (comma-separated or repeated):

- `--suite coding` → [`ArtificialAnalysis/SWE-Atlas-QnA-AA`](https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA) (124 software engineering questions across Go/Python/C/TS)
- `--suite multimodal` → [`MMMU/MMMU_Pro`](https://huggingface.co/datasets/MMMU/MMMU_Pro) (`standard (4 options)`, image + question)
- `--suite knowledge_work` → [`ArtificialAnalysis/AA-Briefcase-Lite`](https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite) (4 commercial due-diligence tasks with inlined scenario/week/task briefs)
- `--suite coding=preset:livecodebench` → [`livecodebench/code_generation_lite`](https://huggingface.co/datasets/livecodebench/code_generation_lite) (self-contained competitive coding problems, release v6)
- `--suite coding=suites/coding_smoke.jsonl` or `--suite multimodal=suites/multimodal_smoke.jsonl` → fast offline smoke suites

You can point `--suite` at **any local `.jsonl`/`.json` file** or **any Hugging Face dataset** (splits, prompt/image columns, and `messages`/`conversations` turn lists are auto-detected, and `llama-server` applies the model's own GGUF chat template):

```bash
# Zero-config Hugging Face dataset (auto-picks split: test -> validation -> train, and prompt/image columns)
uv run specbench run -m <repo:quant> --suite math=hf:org/my-math-prompts

# Optional query overrides for multi-config datasets or custom column names
uv run specbench run -m <repo:quant> \
  --suite math="hf:openai/gsm8k?config=main&split=test&prompt_column=question"

# Custom local JSONL (supports optional "images": ["relative/path.png"])
uv run specbench run -m <repo:quant> --suite coding=./my_prompts.jsonl
```

Preview any suite before launching a server:

```bash
uv run specbench inspect-suite preset:coding --capability coding --limit 5
uv run specbench inspect-suite preset:aa-briefcase-lite --capability knowledge_work --limit 4
```

By default, each suite evaluates up to **20 samples** (`--limit 20`).

## Draft Token Presets & Speculator Block Sizes

By default, `specbench` sweeps `--draft-tokens default` = **`[0, 4, 8, 12]`**:

- `default`: `[0, 4, 8, 12]` — includes baseline `0` so `speedup_vs_baseline` and `speculator_extra_gpu_memory_mib` are computed automatically
- `spec-only`: `[4, 8, 12]` — skip the baseline run
- `fine`: `[0, 1, 2, 4, 8, 12, 16]` — finer sweep curve
- Custom: `--draft-tokens 0,2,6,10,15`

### Note on Block-Size Clamping

Some speculators in `llama.cpp` constrain the maximum draft length based on model metadata:

- **DFlash (`draft-dflash`)**: Drafts a block in one forward pass and clamps `--spec-draft-n-max` to `dflash.block_size - 1` (for example, `block_size=16` caps at `15`; `block_size=8` caps at `7`).
- **Multi-head chained MTP (`draft-mtp`)**: Clamps to the number of chained MTP layers (`n_mtp_layers`). Single-head autoregressive MTP accepts arbitrary draft lengths.
- **Standalone draft (`draft-simple`) & EAGLE-3 (`draft-eagle3`)**: Autoregressive — accept arbitrary draft lengths.
- **`ngram-cache`**: Fixed to `8` draft tokens in `llama.cpp`.

Whenever `llama serve` clamps a requested `draft_n_max`, `specbench` prints a warning and logs both `draft_n_max` (requested) and `effective_draft_n_max` (actual) in the output dataset.

## Output Dataset Format

Every run saves local checkpoints + Parquet files to `results/<run_id>/` and (unless `--dry-run`) appends to the target Hugging Face dataset repo (default `merve/drafter-bench`; override with `--hf-dataset <user/repo>`) across two configs:

- **`summary`** *(one row per run, capability, and draft token count)*:
  `run_id`, `timestamp_utc`, `backend`, `llama_version`, `hardware`, `model_repo`, `model_file`, `model_quant`, `is_quantized`, `speculator_repo`, `speculator_file`, `speculator_quant`, `speculator_is_quantized`, `speculator_mode`, `spec_type`, `draft_n_max`, `effective_draft_n_max`, `capability`, `source_datasets`, `samples_total`, `samples_ok`, `samples_failed`, `total_prompt_tokens`, `total_predicted_tokens`, `total_draft_n`, `total_draft_n_accepted`, `acceptance_rate`, `mean_sample_acceptance_rate`, `avg_prompt_per_second`, `avg_predicted_per_second`, `avg_latency_s`, `speedup_vs_baseline`, `gpu_memory_peak_mib`, `speculator_extra_gpu_memory_mib`, `max_tokens`, `temperature`.
- **`samples`** *(one row per prompt)*:
  Per-prompt `draft_n`, `draft_n_accepted`, `acceptance_rate`, `prompt_tokens`, `predicted_tokens`, `prompt_per_second`, `predicted_per_second`, `latency_s`, `finish_reason`, `ok`, `error`, plus the same model/speculator/quant metadata.

Load published results with `datasets`:

```python
from datasets import load_dataset

summary = load_dataset("merve/drafter-bench", "summary", split="train")
samples = load_dataset("merve/drafter-bench", "samples", split="train")
```

## Visualizing Benchmark Results

Generate a 2×2 performance dashboard (`dashboard.png`) plus standalone charts (`acceptance_rate.png`, `throughput_speedup.png`, `memory_overhead.png`) from a local run directory, Parquet/JSON file, or directly from a Hugging Face dataset:

![Muse-Glimmer-30B Q4_K_M vs Q4_K_XL Speculative Decoding Benchmark Dashboard](assets/muse-glimmer-30b-dashboard.png)

```bash
# Plot the full dark-theme dashboard directly from HF Hub (default: merve/drafter-bench)
uv run specbench plot merve/drafter-bench --output-dir ./charts

# Compare Muse-Glimmer Q4_K_M vs Q4_K_XL across capabilities
uv run specbench plot merve/drafter-bench --model Muse-Glimmer --output-dir ./charts

# Plot a local run in light mode or vector SVG format
uv run specbench plot results/<run_id> --theme light --format svg
```

## Running on Hugging Face Jobs (Cloud GPUs)

Don't have a local GPU handy — or want to benchmark on an L40S, A100, or H200? `specbench hf-job` submits the exact same benchmark directly to [Hugging Face Jobs](https://huggingface.co/docs/hub/en/jobs) using the `hf jobs` CLI and the official `ghcr.io/ggml-org/llama.cpp:server-cuda` image, pushing results straight to your HF dataset:

```bash
# List available cloud GPU flavors and pricing
hf jobs hardware

# Preview the exact `hf jobs run` command without launching
uv run specbench hf-job \
  --flavor l40sx1 \
  --timeout 2h \
  --print-command \
  -m meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M \
  --spec-type draft-dflash \
  --suite coding,multimodal,knowledge_work \
  --limit 15 \
  --ctx-size 32768 \
  --hf-dataset merve/drafter-bench

# Launch in the background (--detach) on an L40S (48 GB VRAM)
uv run specbench hf-job \
  --flavor l40sx1 \
  --timeout 2h \
  --detach \
  -m meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M \
  --spec-type draft-dflash \
  --suite coding,multimodal,knowledge_work \
  --limit 15 \
  --ctx-size 32768 \
  --hf-dataset merve/drafter-bench
```

By default, `specbench hf-job` auto-bundles your local `specbench` package into the Job (no PyPI release needed) and forwards your logged-in `HF_TOKEN` via `--secrets HF_TOKEN`. You can also pass `--package-source git+https://github.com/merveenoyan/specbench.git` to install from Git, or mount a bucket (`--volume hf://buckets/<user>/<bucket>:/artifacts --plot-dir /artifacts/charts`) to also persist generated charts.

Monitor or manage running cloud jobs with the `hf jobs` CLI:

```bash
hf jobs ps
hf jobs logs <job_id> --follow
hf jobs cancel <job_id>
```

## Using a Custom `llama-server` Binary

By default `specbench` invokes `llama serve`. Point to a locally compiled `llama-server` binary with `--llama-cmd`:

```bash
uv run specbench run \
  --llama-cmd /path/to/llama.cpp/build/bin/llama-server \
  -m <repo:quant> \
  --spec-type draft-dflash \
  --suite coding
```

## Running Tests

```bash
uv run pytest -v
```
