"""Generate Qwen3Attention test cases with a paged KV cache and store them in SQLite: the cases and the HF reference of
generate_kv_attention_test.py (tests/kv_attention_inputs.py, same seed, so the same inputs and outputs) plus the
PAGED_CASES (decode across a block boundary, prefills with left padding in the queries) and the DECODE_CASES (decodes at
8193-10000 tokens over several KV splits), with the cached K/V moved into a block pool. Per case a random block table
(fixed seed): every row gets ceil(valid tokens / KV_BLOCK) physical blocks in a random order out of a pool with UNUSED_BLOCKS more blocks than needed; every pool slot that holds no
cached token (unused blocks, the rest of a row's last block) is filled with large random values, so reading a wrong slot
shows. Only valid tokens are stored (logical slot s of a row = position id s).
Stored inputs: hidden_states, position_ids, q_mask (the new tokens' attention_mask: 0 for the left padding of a prefill)
(batch, q_len); block_table (batch,
max_blocks) int32 (-1 past a row's blocks); seq_lens (batch,) int32, valid tokens per row including the new ones;
k_pool, v_pool (num_blocks, kv_heads, KV_BLOCK, head_dim). Stored outputs: "0", "key", "value" as in
generate_kv_attention_test.py.

Usage (from final/): python -m tests.generate_paged_attention_test build/paged_attention_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session

from schema import db
from tests.attention_inputs import PAD_SCALE
from tests.kv_attention_inputs import decode_cases, kv_modules, paged_cases

KV_BLOCK = 64  # kernels/attention.cuh KV_BLOCK
UNUSED_BLOCKS = 5

torch.manual_seed(0)
tables = torch.Generator().manual_seed(1)
# The PAGED_CASES draw their block tables and pool fill from their own generator, so the shared cases stay as they were.
paged_tables = torch.Generator().manual_seed(3)
# The DECODE_CASES (long decodes for the split-KV kernels) likewise.
decode_tables = torch.Generator().manual_seed(5)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    modules = kv_modules()
    for args, config, attention, cases in modules:
        cases = ([(case, tables) for case in cases] + [(case, paged_tables) for case in paged_cases(args, config, attention)]
                 + [(case, decode_tables) for case in decode_cases(args, config, attention)])
        module = db.Module(class_name="Qwen3Attention+paged", weights=save(attention.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))
        for case, generator in cases:
            batch, kv_heads, cached_len, head_dim = case["past_key"].shape
            q_len = case["hidden_states"].shape[1]
            seq_lens = case["attention_mask"].sum(-1)
            row_blocks = [(int(n) + KV_BLOCK - 1) // KV_BLOCK for n in seq_lens]
            num_blocks = sum(row_blocks) + UNUSED_BLOCKS
            order = torch.randperm(num_blocks, generator=generator).tolist()
            block_table = torch.full((batch, max(row_blocks)), -1, dtype=torch.int32)
            for row, n in enumerate(row_blocks):
                block_table[row, :n] = torch.tensor(order[:n], dtype=torch.int32)
                order = order[n:]
            pools = {}
            for name in ("key", "value"):
                pool = (PAD_SCALE * torch.randn(num_blocks, kv_heads, KV_BLOCK, head_dim, generator=generator)).to(torch.bfloat16)
                past = case[f"past_{name}"]
                for row in range(batch):
                    pad = cached_len + q_len - int(seq_lens[row])
                    for slot in range(cached_len - pad):
                        pool[block_table[row, slot // KV_BLOCK], :, slot % KV_BLOCK] = past[row, :, pad + slot]
                pools[name] = pool
            inputs = {"hidden_states": case["hidden_states"], "position_ids": case["position_ids"],
                      "q_mask": case["attention_mask"][:, cached_len:].contiguous(), "block_table": block_table,
                      "seq_lens": seq_lens.to(torch.int32), "k_pool": pools["key"], "v_pool": pools["value"]}
            outputs = {"0": case["out"], "key": case["key"], "value": case["value"]}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save(outputs)))
            num_cases += 1
        session.add(module)
    session.commit()

print(f"wrote {len(modules)} modules, {num_cases} cases to {sys.argv[1]}")
