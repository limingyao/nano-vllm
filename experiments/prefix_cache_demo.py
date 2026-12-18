import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.sampling_params import SamplingParams

BS = 4
Sequence.block_size = BS
cfg = SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=12, eos=-1,
                      kvcache_block_size=BS, num_kvcache_blocks=8)
sch = Scheduler(cfg)
bm = sch.block_manager
sp = SamplingParams(max_tokens=3)

a = Sequence(list(range(100, 110)), sp)            # 10 个 token
b = Sequence(list(range(100, 108)) + [7, 8], sp)   # 前 8 个和 a 一样
sch.add(a); sch.add(b)

fake = 900
for step in range(1, 9):
    if sch.is_finished(): break
    seqs, is_prefill = sch.schedule()
    print(f"\n第{step}轮 {'prefill' if is_prefill else 'decode'}:")
    for s in seqs:
        print(f"  seq{s.seq_id}: 本轮算 {s.num_scheduled_tokens} 个, 已缓存 {s.num_cached_tokens}, block_table={s.block_table}")
    toks = []
    for _ in seqs:
        fake += 1; toks.append(fake)
    sch.postprocess(seqs, toks, is_prefill)
    print(f"  空闲块={list(bm.free_block_ids)}  waiting={[s.seq_id for s in sch.waiting]} running={[s.seq_id for s in sch.running]}")
print("\na 的输出:", a.completion_token_ids, " b 的输出:", b.completion_token_ids)
