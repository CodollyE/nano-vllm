import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager 
        # 用来控制是否强制使用“eager（即时）执行”路径，还是允许捕获/重放 CUDA Graph 以加速推理
        # True（enforce eager）：禁用 CUDA Graph 捕获，所有前向都走普通即时执行（更灵活，调试友好，支持更多动态情况）
        # False（允许图）：在初始化时会调用 capture_cudagraph() 捕获多个 batch-size 的 CUDA Graph，并在 run_model 中对某些情况重放图以提高吞吐（当 is_prefill 为 False 且 batch 不大时会使用 graph replay 路径）。能显著提升小批次推理性能，但对动态输入要求更高且捕获逻辑更复杂
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # 初始化分布式与设备
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        # 用nccl + tcp初始化进程组
        default_dtype = torch.get_default_dtype()
        try:
            torch.cuda.set_device(rank)
            torch.set_default_dtype(hf_config.dtype)
            torch.set_default_device("cuda")
            self.model = Qwen3ForCausalLM(hf_config)
            load_model(self.model, config.model)
            self.sampler = Sampler()
            self.warmup_model()
            self.allocate_kv_cache()
            if not self.enforce_eager:
                self.capture_cudagraph()
            # 确保初始化的时候张量在gpu上，并进行图捕获，完成后设置回cpu
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)

            if self.world_size > 1: # 若张量并行
                # shm是进程间的共享内存区
                if rank == 0:
                    self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                    dist.barrier() # 使用分布式屏障确保所有进程都在这里等待，直到rank 0创建好共享内存并准备就绪
                else:
                    dist.barrier() # 非 0 rank先在此等待，保证rank 0创建好共享内存后再继续执行
                    self.shm = SharedMemory(name="nanovllm")
                    self.loop() # 子进程进入阻塞的事件循环，等待主进程发送命令
        except Exception:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)
            for name in ("model", "sampler", "kv_cache", "graphs", "graph_pool"):
                if hasattr(self, name):
                    delattr(self, name)
            torch.cuda.empty_cache()
            if dist.is_initialized():
                dist.destroy_process_group()
            raise

    def exit(self):
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "sampler"):
            del self.sampler
        if hasattr(self, "kv_cache"):
            del self.kv_cache
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait() # 阻塞直到主进程发送event.set()
        n = int.from_bytes(self.shm.buf[0:4], "little") # 从共享内存前4字节读取写入数据的长度(小端序)
        method_name, *args = pickle.loads(self.shm.buf[4:n+4]) # 从共享内存中得到方法名和参数， 共享内存中结构形如【method, arg1, arg2...】
        self.event.clear() # 清除事件，准备下一次等待
        return method_name, args

    def write_shm(self, method_name, *args):
        # 这个只有主进程能write，其他rank的进程只能read
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args]) # 序列化位字节流，后续用pickle.loads反序列化还原
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little") # 小端存储
        self.shm.buf[4:n+4] = data
        # 唤醒所有子进程的事件
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            # 只有主进程能write
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # 清空缓存并重置峰值内存统计，确保后续的内存使用测量更准确
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len) # 预热时的序列长度
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs) # 并行的序列数量
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info() # free: 可用显存，total: 总显存
        used = total - free # 已用显存
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size # 每个并行子进程的kv头数
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        # 每个块的字节数 = 2（k和v） * 层数 * 块大小（token数） * 每个头的kv数量 * 每个头的维度 * 每个元素的字节数
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        # config.gpu_memory_utilization 是希望使用的显存占总显存的比例。
        # 通过这个计算，得到在满足内存利用率限制的前提下，最多能分配多少块kv cache
        # 之所以用 -used - peak + current，是要同时考虑当前已占用的内存和曾经出现过的峰值临时开销，避免后续 OOM
        # - peak + current 等价于 - (peak - current)，即从剩余可用内存中再减去可能的峰值临时开销，确保即使在最坏情况下也不会超出显存限制
        # used = total - free：当前 GPU 上已被占用的显存（包括本进程和其他进程）。
        # current = torch.cuda.memory_stats()["allocated_bytes.all.current"]：当前由本 PyTorch 进程实际分配的显存（进程内的“当前占用”）。
        # peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]：本进程历史上出现过的显存峰值（曾经短暂分配过但后来可能已释放的临时峰值）
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            # 每一个module是一个例如embedding层、一个transformer层等，遍历模型的所有模块
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # 把每个序列的 block_table 右侧用 -1 填充到相同长度，-1 作为“空槽/未分配”的哨兵值
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 普通内存：可分页，OS可能会将这块内存从物理RAM移动到硬盘上的虚拟内存（交换空间），反之亦然。它的物理位置是不固定的
        # pinned memory（锁页内存）：不可分页，分配后直接映射到物理内存，不会被移动，适合频繁的CPU-GPU数据传输，能提高性能
        # 因为cuda通过dma访存， DMA需要直到数据的物理内存（因为DMA cpu不参与，不知道虚拟地址）
        # 这个表示在内存里开一个tensor并给到CUDA显存里。原先内存里的在pytorch机制下不会被回收
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        # 长度为 batch_size+1 的整型向量，首元素为 0，后面每个元素是到当前序列为止的累计 query 数量
        # 用来实现输入扁平化，能够区分下面的slot_mapping中每个位置对应哪个序列的token
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            if seq.is_prefill:
                start = seq.num_cached_tokens
                seqlen_q = seq.num_scheduled_tokens
                end = start + seqlen_q
                seqlen_k = end
                input_ids.extend(seq[start:end])
                positions.extend(range(start, end))
            else:
                start = len(seq) - 1
                seqlen_q = 1
                end = len(seq)
                seqlen_k = end
                input_ids.append(seq.last_token)
                positions.append(start)
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q) # 记录最大的长度，后续要统一这个长度
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # 如果为空就是warmup阶段，不做
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size # 该块在全局kv cache中的起始位置
                if i == start_block:
                    slot_start += start % self.block_size # 首块需要跳过前面已经缓存的token
                if i != end_block - 1: # 不是尾块则全部用
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
                # slot_mapping是一个一维list，每个元素是某个token在全局kv_cache中对应的位置编号
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            # 这些都是单个数，所以只需要append，不是extend
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode() # 推理模式
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # 若是 prefill 阶段，或者强制使用即时模式，或者输入批次过大（超过捕获的图的最大批次），则直接走普通前向计算路径，不使用 CUDA Graph 重放
            return self.model.compute_logits(self.model(input_ids, positions))
            # prefill不用cuda graph是因为prefill阶段的输入长度和块表都比较动态，难以捕获一个通用的图
            # cuda graph要求捕获时用到的输入张量形状缓冲地址和索引啥的保持不变
        else:
            bs = input_ids.size(0) # 当前batch_size
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)] 
            # 选择一个捕获时批次大于等于当前批次的图来重放，保证输入输出张量的形状和索引都在捕获时的范围内
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
