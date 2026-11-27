"""Long-context correctness beyond 32768 positions (final Stage 2; CLAUDE.md "Long-context correctness"): Qwen3-4B with
YaRN (the --rope-scaling JSON), our server in full mode, batch 1, no padding, on a needle prompt (test_inputs.needle_prompt)
of PROMPT_TOKENS tokens, NEW_TOKENS greedy tokens (ignore_eos, so that every step exists).
References: HF with attn_implementation="sdpa" and the same rope override, in fp32 and in bf16, batch 1 without an attention
mask (sdpa's causal path), one forward over the prompt and our generated tokens (logits_to_keep: the last prompt position
and every decode step), and HF bf16 greedy generation.
- L: at the last prompt position and at every decode step, max|ours - HF fp32| <= 2 x max|HF bf16 - HF fp32|.
- E: our tokens against HF bf16 greedy output, both up to and including the first eos (test_inputs.compare_generation,
  near-tie rule).
Prints the peak GPU memory of every phase.

Usage (from final/): python -m server.test_long_context build/libqwen3_model.so Qwen/Qwen3-4B '<rope scaling JSON>' [prompt tokens]
"""
import gc
import json
import sys

import torch
from transformers import AutoTokenizer

from server.server import Scheduler, Sequence, Server, checkpoint_dir, until_eos
from server.test_inputs import NEAR_TIE, NEEDLE_WORD, compare_generation, hf_model, needle_prompt

# 17 tokens: the token of the last prompt position and 16 decode steps.
NEW_TOKENS = 17


def free_gpu(name):
    """Release the GPU memory of the deleted objects and print the peak allocated by phase name."""
    gc.collect()
    torch.cuda.empty_cache()
    print(f"{name}: peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()


lib_path = sys.argv[1]
model_name = sys.argv[2]
rope_scaling = json.loads(sys.argv[3])
prompt_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 40960
directory = checkpoint_dir(model_name)
tokenizer = AutoTokenizer.from_pretrained(directory)
prompt = needle_prompt(tokenizer, prompt_tokens)
prompt_ids = tokenizer.encode(prompt)
print(f"{model_name}: prompt {len(prompt_ids)} tokens, {NEW_TOKENS} new tokens, rope scaling {rope_scaling}", flush=True)

# Ours: full mode, one sequence; the scheduler records the logits of every step (prefill last position, then decode).
blocks = (len(prompt_ids) + NEW_TOKENS + 63) // 64
server = Server(lib_path, model_name, log_steps=True, num_kv_blocks=blocks, rope_scaling=rope_scaling)
seq = Sequence(prompt_ids, NEW_TOKENS, True, lambda token, reason: None)
scheduler = Scheduler(server, 1, record_logits=True)
scheduler.add(seq)
while not scheduler.idle():
    scheduler.step()
server.end_iterations()
ours = torch.stack(seq.logits)
print(f"ours: {tokenizer.decode(seq.tokens)!r}", flush=True)
del server, scheduler
free_gpu("this implementation")

full_ids = torch.tensor([prompt_ids + seq.tokens[:-1]]).cuda()
ref = {}
for dtype in (torch.float32, torch.bfloat16):
    model = hf_model(directory, dtype, rope_scaling, attn_implementation="sdpa")
    rotary = model.model.rotary_emb
    print(f"HF {dtype}: rope_type {rotary.rope_type}, attention_scaling {rotary.attention_scaling}", flush=True)
    with torch.no_grad():
        ref[dtype] = model(input_ids=full_ids, use_cache=False, logits_to_keep=NEW_TOKENS).logits[0].float().cpu()
    if dtype == torch.bfloat16:
        ids = torch.tensor([prompt_ids]).cuda()
        eos_token_ids = model.generation_config.eos_token_id
        with torch.no_grad():
            output = model.generate(input_ids=ids, do_sample=False, max_new_tokens=NEW_TOKENS,
                                    pad_token_id=model.generation_config.pad_token_id, eos_token_id=eos_token_ids,
                                    return_dict_in_generate=True, output_logits=True)
        hf_tokens = until_eos(output.sequences[0, len(prompt_ids):].tolist(), eos_token_ids)
        hf_step_logits = torch.stack(output.logits, dim=1)[0].cpu()
        print(f"HF bf16: {tokenizer.decode(hf_tokens)!r}", flush=True)
        del output
    del model
    free_gpu(f"HF {dtype} sdpa")

l_ok = True
worst = (0.0, None)
for step in range(NEW_TOKENS):
    ours_err = (ours[step] - ref[torch.float32][step]).abs().max().item()
    bf16_err = (ref[torch.bfloat16][step] - ref[torch.float32][step]).abs().max().item()
    ratio = ours_err / bf16_err
    l_ok = l_ok and ratio <= 2
    worst = max(worst, (ratio, step))
    where = "last prompt position" if step == 0 else f"decode step {step}"
    print(f"L {where}: max|ours - fp32| {ours_err:.4f}, max|HF bf16 - fp32| {bf16_err:.4f}, ratio {ratio:.3f}  "
          f"{'PASS' if ratio <= 2 else 'FAIL'}")
print(f"L worst step {worst[1]}: ratio {worst[0]:.3f} (limit 2)")
# Up to and including the first eos (ours ran with ignore_eos so that L has every step).
status, step, gap = compare_generation(hf_tokens, until_eos(seq.tokens, eos_token_ids), hf_step_logits)
e_ok = status != "differs"
print(f"E: {'PASS' if e_ok else 'FAIL'} ({status})")
if step is not None:
    print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
print(f"  HF ids:   {hf_tokens}")
print(f"  ours ids: {until_eos(seq.tokens, eos_token_ids)}")
print(f"needle word {NEEDLE_WORD!r} in ours: {NEEDLE_WORD in tokenizer.decode(seq.tokens)}, in HF: {NEEDLE_WORD in tokenizer.decode(hf_tokens)}")
print(f"{model_name} long context {len(prompt_ids)}: L {'PASS' if l_ok else 'FAIL'}, E {'PASS' if e_ok else 'FAIL'}")
sys.exit(0 if l_ok and e_ok else 1)
