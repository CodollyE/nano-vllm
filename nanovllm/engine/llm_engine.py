import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


# 封装一个LLM引擎， 负责：
# 根据config 启动并管理跨设备\进程的ModelRunner (tensor parallel张量并行)
# 接收生成请求 （prompt + 采样参数）， 调度执行并汇总结果
# 对外提供 step, generate, add_request等方法供上层调用
class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        # sequence: 表示一次生成任务的序列，包含输入token， 状态与调度的相关字段
        self.exited = False
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        # ctx是一个multiprocessing的上下文对象，提供了创建进程和事件的方法
        # spawn是multiprocessing的一种启动方式，会创建一个全新的python解释器
        # 并在子进程中重新导入父进程模块（不会继承父进程内存、线程或cuda上下文）
        for i in range(1, config.tensor_parallel_size): # 从1开始，因为rank 0留在主进程
            event = ctx.Event() # 创建一个跨进程的event，用于主进程与该子进程的同步
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            # 创建一个子进程，子进程启动时会在自己interpretor内调用ModelRunner(config, i, event)
            # 其中i是该子进程的tensor parallel rank，event用于与主进程同步
            process.start()
            self.ps.append(process) # 保留process对象以便日后管理
            self.events.append(event) # 保留event对象以便主进程与子进程同步
            # self.events 最终会传给主进程的rank 0 runner，用于协调所有ranks
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config) # Scheduler把外部的生成请求按策略给ModelRunner执行
        atexit.register(self.exit) # “正常退出”时注册一个回调函数 self.exit()，
        # 保证进程结束前会调用该方法做清理（如通知子进程退出并 join）

    def exit(self):
        if self.exited:
            return
        self.exited = True
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt) # 若为字符串，编码为token id列表
        seq = Sequence(prompt, sampling_params) # 创建一个sequence对象，包含输入token和采样参数
        self.scheduler.add(seq)
        # 把这个 Sequence 加入 Scheduler 管理的等待队列，
        # 后续通过 schedule()/postprocess() 被调度到 ModelRunner 执行
        return seq

    def step(self):
        # 从scheduler请求一次调度，返回要本次执行的一组sequence和是否prefill阶段
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill) if is_prefill else -len(seqs) # 负值用于区分纯decode
        token_ids = self.model_runner.call("run", seqs, is_prefill) 
        # 返回每个seq的输出token id列表（可能是新生成的token，也可能是prefill阶段的输入token）
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        # 后处理：token写回对应seq，KV cache更新，seq状态更新（如是否完成）
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        # 输出为（seq_id, completion_token_ids）列表，completion_token_ids是该seq的生成结果
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 生成流程：
        # 1. 用self.add_request将每个prompt和对应的采样参数封装为Sequence，交给Scheduler管理
        # 2. rank 0的主进程循环调用self.step()，每次step中Scheduler会调度一批sequence执行，然后rank 0的ModelRunner通过事先构建的同步机制（event)去让子进程做张量并行并返回它们的生成结果
        # 3. 收集每次step的输出，直到所有sequence都完成生成
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts) # 广播
        # 将每一个prompt用add_request封装为Seq并交给scheduler
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step() # output是本次step完成的seq的生成结果，num_tokens区分了prefill和decode阶段
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
