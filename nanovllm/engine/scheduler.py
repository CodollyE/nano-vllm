from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs # 最大并行调度的序列数（一次Schedule中最多选多少个seq)
        self.max_num_batched_tokens = config.max_num_batched_tokens # prefill阶段最大批处理token数（一次Schedule中prefill阶段最多选多少个token)
        self.eos = config.eos # 结束token id
        self.block_size = config.kvcache_block_size # kv cache块大小（每个块包含多少token）
        self.schedule_policy = config.schedule_policy
        self.min_prefill_token_fraction = config.min_prefill_token_fraction
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque() # seq等待队列：等待prefill把prompt填入kv cache
        self.running: deque[Sequence] = deque() # seq运行队列: 已完成prefill的seq, 等着被取出做decode

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule_prefill(self, scheduled_seqs: list[Sequence], num_batched_tokens: int) -> tuple[int, list[Sequence]]:
        new_running = []
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0] # 拿出队首的seq
            remaining = self.max_num_batched_tokens - num_batched_tokens 
            # 这个chunk(batch)还剩多少个token位置可用
            if remaining == 0:
                break # 满了
            if not seq.block_table: # 页表为空，说明还没有分配过kvcache块
                num_cached_blocks = self.block_manager.can_allocate(seq) 
                # 返回该序列已有的可复用的prefix cache，若没有命中就返回0
                # 若即使考虑复用后剩余block也不够，则返回-1
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size 
                # num_tokens = seq.num_tokens - 已缓存的 token 数（或减去新分配的 blocks 对应的 token）
                # num_tokens表示这个seq还有多少token需要填
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens 
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                # 若剩下token数不足以满足这个seq的全部预填需求，且已经有其他seq被调度了，则不调度这个seq了
                # （本轮先把其他seq调度了，等下一轮再来调度这个seq剩下的token）
                # 只允许第一个seq被chunked prefill，后续的seq必须等这个seq的预填完成才能调度，
                # 避免过多seq同时进行chunked prefill导致资源碎片化和调度复杂度增加
                # remaining < num_tokens表示这个batch剩余的token不够这个seq剩下的token，表示需要chunked prefill
                # 而scheduled_seqs又表示只调度一个scheduled_seqs
                # 比如： batch容量=4096 waiting： A(8000), B(3000), C(2000)
                # 则第一轮只会 A(4096) 去chunked prefill
                # 第二轮3904 < 4096不可以 chunked prefill了，所以只 B(3000), 而C加上去又不够了，C必须等着第三轮
                # 如果第二轮是B+C < 4096, 那么就可以一起做
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks) # 分配
            seq.num_scheduled_tokens = min(num_tokens, remaining) # 这个seq这次安排要做多少个token
            seq.is_prefill = True
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # 做完了 prefill
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                new_running.append(seq)
            scheduled_seqs.append(seq)
            # 每一次while只选一个seq出来
        return num_batched_tokens, new_running

    def schedule_decode(self, scheduled_seqs: list[Sequence], num_batched_tokens: int, token_limit: int | None = None) -> int:
        if token_limit is None:
            token_limit = self.max_num_batched_tokens
        while (self.running and len(scheduled_seqs) < self.max_num_seqs
               and num_batched_tokens < token_limit):
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                # 检查是否可以append（即是否有足够的kvcache资源）来继续decode这个seq了
                # 若不能append
                if self.running:
                    # 若还有其他running seq,则pop最后一个并把他弄成waitting态，腾出资源来append当前seq
                    self.preempt(self.running.pop())
                else:
                    # 否则当前的seq不让他做了
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq) # 判断加一个token后会不会超出当前的block，如果超了就在页表里多分配一个block
                scheduled_seqs.append(seq)
                num_batched_tokens += 1
        return num_batched_tokens

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0
        new_running = []

        if self.schedule_policy == "decode_first":
            token_limit = self.max_num_batched_tokens
            if self.waiting and self.min_prefill_token_fraction > 0:
                reserved = int(self.max_num_batched_tokens * self.min_prefill_token_fraction)
                token_limit = max(0, self.max_num_batched_tokens - reserved)
            num_batched_tokens = self.schedule_decode(scheduled_seqs, num_batched_tokens, token_limit)
            num_batched_tokens, new_running = self.schedule_prefill(scheduled_seqs, num_batched_tokens)
        elif self.schedule_policy == "prefill_first":
            num_batched_tokens, new_running = self.schedule_prefill(scheduled_seqs, num_batched_tokens)
            num_batched_tokens = self.schedule_decode(scheduled_seqs, num_batched_tokens)
        else:
            num_batched_tokens, new_running = self.schedule_prefill(scheduled_seqs, num_batched_tokens)
            if not scheduled_seqs:
                num_batched_tokens = self.schedule_decode(scheduled_seqs, num_batched_tokens)
        assert scheduled_seqs
        decode_seqs = [seq for seq in scheduled_seqs if not seq.is_prefill]
        self.running.extendleft(reversed(decode_seqs)) 
        # extendleft会逐个进行appendleft，所以要逆序一下，
        # 这样本次被调度的seq就会回到队首，等待下一轮继续decode
        self.running.extend(new_running)
        return scheduled_seqs, any(seq.is_prefill for seq in scheduled_seqs)

    def preempt(self, seq: Sequence):
        # 把一个正在运行（已完成 prefill、在 decode 阶段）的 Sequence 抢占回到 waiting 列表
        # 释放它占用的 kvcache 资源，以便腾出空间给其他序列继续执行
        # 场景：当 decode 阶段的序列过多，超过 max_num_seqs 或 kvcache 资源不足时，
        # 需要抢占一些正在 decode 的序列回到 waiting 列表，等待下一轮调度
        # 从而保证能继续调度其他更紧急的seq
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids): # 每个seq对应他自己被调度返回的token_id
            self.block_manager.hash_blocks(seq)
            # 把本次写入kvcache的块进行hash，并在block_mannager中登记，后续可以按哈希复用这些block
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.is_prefill and seq.num_cached_tokens < seq.num_tokens:
                # prefill还没完
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq) # 回收kv cache资源
                self.running.remove(seq)
