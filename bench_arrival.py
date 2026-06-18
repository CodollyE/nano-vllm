import argparse
import gc
import math
import os
import time
from random import Random
from statistics import mean, median

import torch

from nanovllm import LLM, SamplingParams


def percentile(values, pct):
    if not values:
        return 0.0
    values = sorted(values)
    index = min(len(values) - 1, round((len(values) - 1) * pct / 100))
    return values[index]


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


def build_arrivals(args):
    if args.arrival == "burst":
        return [0.0] * args.num_seqs

    if args.qps <= 0:
        raise ValueError("--qps must be positive for fixed and poisson arrivals")

    if args.arrival == "fixed":
        return [i / args.qps for i in range(args.num_seqs)]

    rng = Random(args.seed + 1)
    arrivals = []
    t = 0.0
    for _ in range(args.num_seqs):
        arrivals.append(t)
        t += -math.log(1.0 - rng.random()) / args.qps
    return arrivals


def run_benchmark(args, prompt_token_ids, sampling_params, arrivals, name):
    llm = None
    try:
        llm = LLM(
            args.model,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            tensor_parallel_size=args.tensor_parallel_size,
            schedule_policy=args.schedule_policy,
            min_prefill_token_fraction=args.min_prefill_token_fraction,
        )

        if args.warmup:
            llm.generate([[1, 2, 3, 4]], SamplingParams(ignore_eos=True, max_tokens=1), use_tqdm=False)

        total_prefill_tokens = sum(len(prompt) for prompt in prompt_token_ids)
        total_decode_tokens = sum(sp.max_tokens for sp in sampling_params)
        seq_to_req = {}
        submitted = {}
        first_token_time = {}
        last_token_time = {}
        last_seen_completion_tokens = {}
        inter_token_latencies = []

        start = time.perf_counter()
        next_req = 0
        completed = 0
        steps = 0

        while completed < args.num_seqs:
            now = time.perf_counter() - start
            while next_req < args.num_seqs and arrivals[next_req] <= now:
                seq = llm.add_request(prompt_token_ids[next_req], sampling_params[next_req])
                seq_to_req[seq.seq_id] = next_req
                submitted[next_req] = now
                last_seen_completion_tokens[next_req] = 0
                next_req += 1

            if llm.is_finished():
                if next_req < args.num_seqs:
                    sleep_time = max(0.0, arrivals[next_req] - (time.perf_counter() - start))
                    time.sleep(min(sleep_time, args.max_idle_sleep))
                    continue
                break

            outputs, _ = llm.step()
            steps += 1
            now = time.perf_counter() - start

            active = list(llm.scheduler.waiting) + list(llm.scheduler.running)
            for seq in active:
                req_id = seq_to_req[seq.seq_id]
                seen = last_seen_completion_tokens[req_id]
                current = seq.num_completion_tokens
                if current <= seen:
                    continue
                if seen == 0:
                    first_token_time[req_id] = now
                else:
                    inter_token_latencies.append(now - last_token_time[req_id])
                last_token_time[req_id] = now
                last_seen_completion_tokens[req_id] = current

            for seq_id, _ in outputs:
                req_id = seq_to_req[seq_id]
                completed += 1
                if req_id not in first_token_time:
                    first_token_time[req_id] = now
                last_token_time[req_id] = now

        elapsed = time.perf_counter() - start
        ttfts = [first_token_time[i] - submitted[i] for i in range(args.num_seqs)]
        e2es = [last_token_time[i] - submitted[i] for i in range(args.num_seqs)]

        return {
            "name": name,
            "elapsed": elapsed,
            "steps": steps,
            "decode_tps": total_decode_tokens / elapsed,
            "total_tps": (total_prefill_tokens + total_decode_tokens) / elapsed,
            "ttft_avg": mean(ttfts),
            "ttft_p50": median(ttfts),
            "ttft_p90": percentile(ttfts, 90),
            "ttft_p99": percentile(ttfts, 99),
            "itl_avg": mean(inter_token_latencies) if inter_token_latencies else 0.0,
            "itl_p50": median(inter_token_latencies) if inter_token_latencies else 0.0,
            "itl_p90": percentile(inter_token_latencies, 90),
            "itl_p99": percentile(inter_token_latencies, 99),
            "e2e_avg": mean(e2es),
            "e2e_p50": median(e2es),
            "e2e_p90": percentile(e2es, 90),
            "e2e_p99": percentile(e2es, 99),
        }
    finally:
        if llm is not None:
            llm.exit()
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_static_batching(args, prompt_token_ids, sampling_params, arrivals):
    llm = None
    try:
        llm = LLM(
            args.model,
            enforce_eager=args.enforce_eager,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            tensor_parallel_size=args.tensor_parallel_size,
            schedule_policy=args.schedule_policy,
            min_prefill_token_fraction=args.min_prefill_token_fraction,
        )

        if args.warmup:
            llm.generate([[1, 2, 3, 4]], SamplingParams(ignore_eos=True, max_tokens=1), use_tqdm=False)

        total_prefill_tokens = sum(len(prompt) for prompt in prompt_token_ids)
        total_decode_tokens = sum(sp.max_tokens for sp in sampling_params)
        seq_to_req = {}
        submitted = {}
        first_token_time = {}
        last_token_time = {}
        last_seen_completion_tokens = {}
        inter_token_latencies = []

        start = time.perf_counter()
        next_req = 0
        completed = 0
        steps = 0

        while completed < args.num_seqs:
            now = time.perf_counter() - start
            if next_req < args.num_seqs and arrivals[next_req] > now:
                time.sleep(min(arrivals[next_req] - now, args.max_idle_sleep))
                continue

            while next_req < args.num_seqs and arrivals[next_req] <= now:
                seq = llm.add_request(prompt_token_ids[next_req], sampling_params[next_req])
                seq_to_req[seq.seq_id] = next_req
                submitted[next_req] = now
                last_seen_completion_tokens[next_req] = 0
                next_req += 1

            while not llm.is_finished():
                outputs, _ = llm.step()
                steps += 1
                now = time.perf_counter() - start

                active = list(llm.scheduler.waiting) + list(llm.scheduler.running)
                for seq in active:
                    req_id = seq_to_req[seq.seq_id]
                    seen = last_seen_completion_tokens[req_id]
                    current = seq.num_completion_tokens
                    if current <= seen:
                        continue
                    if seen == 0:
                        first_token_time[req_id] = now
                    else:
                        inter_token_latencies.append(now - last_token_time[req_id])
                    last_token_time[req_id] = now
                    last_seen_completion_tokens[req_id] = current

                for seq_id, _ in outputs:
                    req_id = seq_to_req[seq_id]
                    completed += 1
                    if req_id not in first_token_time:
                        first_token_time[req_id] = now
                    last_token_time[req_id] = now

        elapsed = time.perf_counter() - start
        ttfts = [first_token_time[i] - submitted[i] for i in range(args.num_seqs)]
        e2es = [last_token_time[i] - submitted[i] for i in range(args.num_seqs)]

        return {
            "name": "static_batch",
            "elapsed": elapsed,
            "steps": steps,
            "decode_tps": total_decode_tokens / elapsed,
            "total_tps": (total_prefill_tokens + total_decode_tokens) / elapsed,
            "ttft_avg": mean(ttfts),
            "ttft_p50": median(ttfts),
            "ttft_p90": percentile(ttfts, 90),
            "ttft_p99": percentile(ttfts, 99),
            "itl_avg": mean(inter_token_latencies) if inter_token_latencies else 0.0,
            "itl_p50": median(inter_token_latencies) if inter_token_latencies else 0.0,
            "itl_p90": percentile(inter_token_latencies, 90),
            "itl_p99": percentile(inter_token_latencies, 99),
            "e2e_avg": mean(e2es),
            "e2e_p50": median(e2es),
            "e2e_p90": percentile(e2es, 90),
            "e2e_p99": percentile(e2es, 99),
        }
    finally:
        if llm is not None:
            llm.exit()
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def print_results(args, results):
    print(
        f"policy={args.schedule_policy} arrival={args.arrival} qps={args.qps} "
        f"min_prefill={args.min_prefill_token_fraction}"
    )
    header = (
        f"{'case':<10} {'time(s)':>9} {'steps':>7} "
        f"{'decode tok/s':>13} {'all tok/s':>11} "
        f"{'TTFT p50':>9} {'TTFT p90':>9} {'ITL p50':>9} "
        f"{'ITL p90':>9} {'E2E p50':>9} {'E2E p90':>9}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        print(
            f"{result['name']:<10} "
            f"{result['elapsed']:>9.2f} "
            f"{result['steps']:>7} "
            f"{result['decode_tps']:>13.2f} "
            f"{result['total_tps']:>11.2f} "
            f"{result['ttft_p50']:>9.3f} "
            f"{result['ttft_p90']:>9.3f} "
            f"{result['itl_p50']:>9.3f} "
            f"{result['itl_p90']:>9.3f} "
            f"{result['e2e_p50']:>9.3f} "
            f"{result['e2e_p90']:>9.3f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark continuous batching with request arrivals.")
    parser.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-0.6B/"))
    parser.add_argument("--schedule-policy", choices=("decode_first", "prefill_first", "legacy"), default="decode_first")
    parser.add_argument("--min-prefill-token-fraction", type=float, default=0.0)
    parser.add_argument("--arrival", choices=("burst", "fixed", "poisson"), default="fixed")
    parser.add_argument("--qps", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-ouput-len", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-idle-sleep", type=float, default=0.001)
    parser.add_argument("--no-static-baseline", dest="static_baseline", action="store_false")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.set_defaults(static_baseline=True, warmup=True)
    return parser.parse_args()


def main():
    args = parse_args()
    prompt_token_ids, sampling_params = build_workload(args)
    arrivals = build_arrivals(args)
    results = []
    if args.static_baseline:
        print("Running static batching baseline...")
        results.append(run_static_batching(args, prompt_token_ids, sampling_params, arrivals))
    print("Running continuous batching workload...")
    results.append(run_benchmark(args, prompt_token_ids, sampling_params, arrivals, "continuous"))
    print()
    print_results(args, results)


if __name__ == "__main__":
    main()
