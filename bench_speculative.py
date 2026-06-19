import argparse
import gc
import os
import time
from random import randint, seed

import torch

from nanovllm import LLM, SamplingParams


def build_workload(args):
    seed(args.seed)
    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]
    sampling_params = [
        SamplingParams(
            temperature=args.temperature,
            ignore_eos=True,
            max_tokens=randint(100, args.max_ouput_len),
        )
        for _ in range(args.num_seqs)
    ]
    return prompt_token_ids, sampling_params


def run_once(name, model_path, prompt_token_ids, sampling_params, args, speculative=False):
    llm = None
    try:
        kwargs = {}
        if speculative:
            kwargs = {
                "speculative_model": args.speculative_model,
                "num_speculative_tokens": args.num_speculative_tokens,
            }
        llm = LLM(
            model_path,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            **kwargs,
        )
        if args.warmup:
            llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
        start = time.time()
        llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
        elapsed = time.time() - start
        total_tokens = sum(sp.max_tokens for sp in sampling_params)
        return {
            "name": name,
            "total_tokens": total_tokens,
            "elapsed": elapsed,
            "throughput": total_tokens / elapsed,
        }
    finally:
        if llm is not None:
            llm.exit()
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def print_results(results):
    baseline = results[0]["throughput"]
    header = f"{'mode':<14} {'output tokens':>13} {'time(s)':>9} {'tok/s':>12} {'speedup':>9}"
    print(header)
    print("-" * len(header))
    for result in results:
        speedup = result["throughput"] / baseline
        print(
            f"{result['name']:<14} "
            f"{result['total_tokens']:>13} "
            f"{result['elapsed']:>9.2f} "
            f"{result['throughput']:>12.2f} "
            f"{speedup:>9.2f}x"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Compare normal decoding and speculative decoding throughput.")
    parser.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-0.6B/"))
    parser.add_argument("--speculative-model", default=None)
    parser.add_argument("--num-speculative-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-ouput-len", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.set_defaults(warmup=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.speculative_model is None:
        args.speculative_model = args.model
    prompt_token_ids, sampling_params = build_workload(args)
    results = [
        run_once("normal", args.model, prompt_token_ids, sampling_params, args, speculative=False),
        run_once("speculative", args.model, prompt_token_ids, sampling_params, args, speculative=True),
    ]
    print_results(results)


if __name__ == "__main__":
    main()
