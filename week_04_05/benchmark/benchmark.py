"""Benchmark this implementation (server.py) against HF transformers on Qwen/Qwen3-4B, bf16, random token ids without
padding. Only measurement; nothing is optimized.
1. One forward: this implementation's Server.forward (the same call every generation step makes) against HF model(input_ids).
2. Generation of 32 new tokens from a 128-token prompt, eos stopping disabled on both sides: Server.generate_ids (no KV
   cache, full sequence every step) against HF generate(do_sample=False, use_cache=False).
Every configuration is run once to warm up and then timed REPEATS times with a device synchronization before and after;
the median is reported. Weight loading is not timed. This implementation runs first; its GPU memory is freed before HF
(default attention implementation) is loaded. Prints the result tables in Markdown.

Usage (from week7_qwen3_4B_cuTile/): python -m benchmark.benchmark build/libqwen3_model.so
"""
import gc
import json
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM

from server.server import Server, checkpoint_dir
from tests.attention_inputs import position_ids_for

MODEL = "Qwen/Qwen3-4B"
FORWARD_SHAPES = [(batch, seq_len) for batch in (1, 4, 16) for seq_len in (128, 512, 2048)]
GENERATE_BATCHES = [1, 4, 16]
PROMPT_LEN = 128
NEW_TOKENS = 32
REPEATS = 3


def median_time(run):
    """Median wall time in seconds of run() over REPEATS runs after one warm-up run; also returns the last result."""
    run()
    times = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = run()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


torch.manual_seed(0)
vocab = json.loads((checkpoint_dir(MODEL) / "config.json").read_text())["vocab_size"]
forward_inputs = {shape: torch.randint(vocab, shape) for shape in FORWARD_SHAPES}
prompts = {batch: torch.randint(vocab, (batch, PROMPT_LEN)) for batch in GENERATE_BATCHES}

ours_forward = {}
ours_generate = {}
server = Server(sys.argv[1], MODEL)
for shape, input_ids in forward_inputs.items():
    attention_mask = torch.ones_like(input_ids)
    position_ids = position_ids_for(attention_mask)
    ours_forward[shape], _ = median_time(lambda: server.forward(input_ids, attention_mask, position_ids))
    print(f"ours forward {shape}: {ours_forward[shape]:.4f} s", flush=True)
for batch, input_ids in prompts.items():
    attention_mask = torch.ones_like(input_ids)
    ours_generate[batch], new_tokens = median_time(lambda: server.generate_ids(input_ids, attention_mask, NEW_TOKENS, []))
    print(f"ours generate batch {batch}: {ours_generate[batch]:.4f} s, {new_tokens.shape[1]} new tokens", flush=True)
del server
gc.collect()
torch.cuda.empty_cache()

hf_forward = {}
hf_generate = {}
model = AutoModelForCausalLM.from_pretrained(checkpoint_dir(MODEL), dtype=torch.bfloat16).cuda()
# No eos: generation always runs NEW_TOKENS steps, like generate_ids with no eos ids.
model.generation_config.eos_token_id = None
pad_token_id = model.generation_config.pad_token_id
attn_implementation = model.config._attn_implementation
with torch.no_grad():
    for shape, input_ids in forward_inputs.items():
        input_ids = input_ids.cuda()
        hf_forward[shape], _ = median_time(lambda: model(input_ids))
        print(f"HF forward {shape}: {hf_forward[shape]:.4f} s", flush=True)
    for batch, input_ids in prompts.items():
        input_ids = input_ids.cuda()
        attention_mask = torch.ones_like(input_ids)
        hf_generate[batch], sequences = median_time(lambda: model.generate(
            input_ids=input_ids, attention_mask=attention_mask, do_sample=False, use_cache=False,
            max_new_tokens=NEW_TOKENS, pad_token_id=pad_token_id))
        print(f"HF generate batch {batch}: {hf_generate[batch]:.4f} s, {sequences.shape[1] - PROMPT_LEN} new tokens", flush=True)

print()
print(f"GPU: {torch.cuda.get_device_name()}; model {MODEL}, bf16; HF attn_implementation {attn_implementation!r}; "
      f"median of {REPEATS} runs after 1 warm-up")
print()
print("| batch | seq_len | 本实现 (ms) | HF (ms) | 本实现 / HF |")
print("|---|---|---|---|---|")
for shape in FORWARD_SHAPES:
    ours = ours_forward[shape] * 1000
    hf = hf_forward[shape] * 1000
    print(f"| {shape[0]} | {shape[1]} | {ours:.1f} | {hf:.1f} | {ours / hf:.2f} |")
print()
print(f"| batch | 本实现总耗时 (s) | 本实现 tokens/s | HF 总耗时 (s) | HF tokens/s | 本实现 / HF（耗时） |")
print("|---|---|---|---|---|---|")
for batch in GENERATE_BATCHES:
    ours = ours_generate[batch]
    hf = hf_generate[batch]
    tokens = batch * NEW_TOKENS
    print(f"| {batch} | {ours:.2f} | {tokens / ours:.1f} | {hf:.2f} | {tokens / hf:.1f} | {ours / hf:.2f} |")
