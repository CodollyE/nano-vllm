<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Local Optimizations

This fork adds several scheduling-oriented inference optimizations while keeping the original project structure:

* **Mixed prefill/decode batching** - prefill and decode requests can be executed in the same model step.
* **Configurable scheduling policy** - `schedule_policy` supports:
  * `decode_first`: vLLM-style default. Schedule running decode requests first, then use the remaining token budget for prefill.
  * `prefill_first`: prioritize waiting prefill requests to reduce first-token latency.
  * `legacy`: original behavior. If any prefill is scheduled, decode waits for a later batch.
* **Prefill budget reservation** - `min_prefill_token_fraction` reserves a minimum fraction of the decode-first token budget for prefill when waiting requests exist.
* **Continuous batching arrival benchmark** - `bench_arrival.py` compares traditional static batching under request arrivals with continuous batching.
* **Scheduling policy benchmark** - `bench_schedule_policy.py` compares `decode_first`, `prefill_first`, and `legacy` on the same workload.

Example:

```python
from nanovllm import LLM

llm = LLM(
    "/YOUR/MODEL/PATH",
    schedule_policy="decode_first",
    min_prefill_token_fraction=0.2,
)
```

### Continuous Batching Benchmark

Command:

```bash
python bench_arrival.py \
  --model ~/huggingface/Qwen3-0.6B/ \
  --num-seqs 32 \
  --max-input-len 512 \
  --max-ouput-len 128 \
  --arrival fixed \
  --qps 8 \
  --schedule-policy decode_first \
  --min-prefill-token-fraction 0.2
```

**Test Configuration:**
- Hardware: local CUDA environment
- Model: Qwen3-0.6B
- Total Requests: 32 sequences
- Arrival Pattern: fixed QPS, 8 requests/s
- Input Length: randomly sampled between 100–512 tokens
- Output Length: randomly sampled between 100–128 tokens
- Scheduling: `decode_first` with `min_prefill_token_fraction=0.2`

**Performance Results:**
| Batching Mode | Time (s) | Steps | Decode Throughput (tokens/s) | All-token Throughput (tokens/s) | TTFT p50 (s) | TTFT p90 (s) | E2E p50 (s) | E2E p90 (s) |
|--------------|---------:|------:|------------------------------:|--------------------------------:|-------------:|-------------:|------------:|------------:|
| Static batching under arrivals | 5.53 | 625 | 657.87 | 2391.25 | 0.090 | 0.331 | 1.032 | 1.271 |
| Continuous batching | 5.07 | 287 | 717.20 | 2606.94 | 0.081 | 0.086 | 2.272 | 2.805 |

In this request-arrival benchmark, continuous batching improves decode throughput by about **9.0%** and reduces TTFT p90 from **0.331s** to **0.086s**. E2E latency is higher in this specific configuration because continuous batching admits new arrivals immediately instead of draining each static batch to completion.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
