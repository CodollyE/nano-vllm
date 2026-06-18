import argparse
import gc
import os
import time
from random import Random
from statistics import mean, median

from nanovllm import LLM, SamplingParams
import torch


POLICIES = ("decode_first", "prefill_first", "legacy")


def build_workload(args):
    rng = Random(args.seed)
    prompt_token_ids = [
        [rng.randint(0, 10000) for _ in range(rng.randint(100, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]
    sampling_params = [
        SamplingParams(
            temperature=args.temperature,
            ignore_eos=True,
            max_tokens=rng.randint(100, args.max_ouput_len),
        )
        for _ in range(args.num_seqs)
    ]
    return prompt_token_ids, sampling_params


def percentile(values, pct):
    if not values:
        return 0.0
    values = sorted(values)
    index = min(len(values) - 1, round((len(values) - 1) * pct / 100))
    return values[index]


def run_one(policy, model_path, prompt_token_ids, sampling_params, args):
    llm = None
    try:
        llm = LLM(
            model_path,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            tensor_parallel_size=args.tensor_parallel_size,
            schedule_policy=policy,
            min_prefill_token_fraction=args.min_prefill_token_fraction,
        )

        if args.warmup:
            llm.generate([[1, 2, 3, 4]], SamplingParams(ignore_eos=True, max_tokens=1), use_tqdm=False)

        for prompt, sp in zip(prompt_token_ids, sampling_params):
            llm.add_request(prompt, sp)
        seqs = list(llm.scheduler.waiting)

        first_token_times = {}
        total_prefill_tokens = sum(len(prompt) for prompt in prompt_token_ids)
        total_decode_tokens = sum(sp.max_tokens for sp in sampling_params)

        start = time.perf_counter()
        steps = 0
        while not llm.is_finished():
            llm.step()
            steps += 1
            now = time.perf_counter()
            for seq in seqs:
                if seq.seq_id not in first_token_times and seq.num_completion_tokens > 0:
                    first_token_times[seq.seq_id] = now - start
        elapsed = time.perf_counter() - start

        ftts = list(first_token_times.values())
        return {
            "policy": policy,
            "steps": steps,
            "elapsed": elapsed,
            "decode_tps": total_decode_tokens / elapsed,
            "total_tps": (total_prefill_tokens + total_decode_tokens) / elapsed,
            "ftt_avg": mean(ftts),
            "ftt_p50": median(ftts),
            "ftt_p90": percentile(ftts, 90),
            "ftt_p99": percentile(ftts, 99),
        }
    finally:
        if llm is not None:
            llm.exit()
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def print_results(results):
    header = (
        f"{'policy':<14} {'time(s)':>9} {'steps':>7} "
        f"{'decode tok/s':>13} {'all tok/s':>11} "
        f"{'FTT avg':>9} {'p50':>9} {'p90':>9} {'p99':>9}"
    )
    print(header)
    print("-" * len(header))
    for item in results:
        print(
            f"{item['policy']:<14} "
            f"{item['elapsed']:>9.2f} "
            f"{item['steps']:>7} "
            f"{item['decode_tps']:>13.2f} "
            f"{item['total_tps']:>11.2f} "
            f"{item['ftt_avg']:>9.3f} "
            f"{item['ftt_p50']:>9.3f} "
            f"{item['ftt_p90']:>9.3f} "
            f"{item['ftt_p99']:>9.3f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Compare nano-vllm schedule policies.")
    parser.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-0.6B/"))
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-ouput-len", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--min-prefill-token-fraction", type=float, default=0.0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.set_defaults(warmup=True)
    return parser.parse_args()


def main():
    args = parse_args()
    prompt_token_ids, sampling_params = build_workload(args)
    results = []
    for policy in args.policies:
        print(f"Running {policy}...")
        results.append(run_one(policy, args.model, prompt_token_ids, sampling_params, args))
    print()
    print_results(results)


if __name__ == "__main__":
    main()
