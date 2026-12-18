import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.sampling_params import SamplingParams

BS = 4
Sequence.block_size = BS
cfg = SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=64, eos=-1,
                      kvcache_block_size=BS, num_kvcache_blocks=3)
sch = Scheduler(cfg)
bm = sch.block_manager
sp = SamplingParams(max_tokens=6)
a = Sequence([1, 2, 3, 4], sp)
b = Sequence([5, 6, 7, 8], sp)
sch.add(a); sch.add(b)

fake = 900
for step in range(1, 30):
    if sch.is_finished(): break
    seqs, is_prefill = sch.schedule()
    desc = ", ".join(f"seq{s.seq_id}(长度{len(s)}, 块{s.block_table})" for s in seqs)
    toks = []
    for _ in seqs:
        fake += 1; toks.append(fake)
    sch.postprocess(seqs, toks, is_prefill)
    print(f"第{step:2}轮 {'prefill' if is_prefill else 'decode '}: {desc}  -> 空闲块{list(bm.free_block_ids)} waiting={[s.seq_id for s in sch.waiting]}")
print("a 输出:", a.completion_token_ids, " b 输出:", b.completion_token_ids)
