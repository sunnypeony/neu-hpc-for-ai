"""End-to-end tests of server.py with a real checkpoint, against HF (eager attention) on the same left-padded batch:
D. one forward: logits of this implementation and of HF bf16, each against HF fp32, over valid rows. Passes when
   worst_ratio(ours, fp32) <= 2 * worst_ratio(HF bf16, fp32) (runner.worst_ratio).
E. generation: server.generate against HF generate(do_sample=False, use_cache=False, max_new_tokens=32) with HF bf16.
   Passes when every sequence has the same token ids up to and including its first eos, or first diverges at a step where
   HF's top1 - top2 logit gap is below test_inputs.NEAR_TIE (compared only up to that step).
L. logits of every generation step: with our generated tokens appended to the prompts, HF fp32 and HF bf16 give the logits
   of every step in one forward each. Passes when at every step, over the rows still generating,
   max|ours - HF fp32| <= 2 * max|HF bf16 - HF fp32|.
The generation (E, L) uses the loop of mode (baseline, kv or paged with a pool of TEST_KV_BLOCKS blocks,
Server.generate_fn); D is always one baseline forward.
HF fp32, HF bf16 and this implementation run one after another; each frees the GPU before the next; for L, HF fp32 and
HF bf16 are loaded again after this implementation.

Usage (from week_07/): python -m server.test_server build/libqwen3_model.so Qwen/Qwen3-0.6B [baseline|kv|paged]
"""
import gc
import sys

import torch
from transformers import AutoTokenizer

from server import model_lib
from server.server import Server, checkpoint_dir, until_eos
from server.test_inputs import MAX_NEW_TOKENS, NEAR_TIE, compare_generation, hf_model, test_prompts
from tests.attention_inputs import position_ids_for
from tests.runner import worst_ratio

TEST_KV_BLOCKS = 64


def free_gpu(name):
    """Release the GPU memory of the deleted model and print the peak allocated by phase name."""
    gc.collect()
    torch.cuda.empty_cache()
    print(f"{name}: peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    torch.cuda.reset_peak_memory_stats()


lib_path = sys.argv[1]
model_name = sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "baseline"
directory = checkpoint_dir(model_name)
tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left")
prompts = test_prompts(tokenizer)
encoded = tokenizer(prompts, return_tensors="pt", padding=True)
input_ids = encoded["input_ids"]
attention_mask = encoded["attention_mask"]
position_ids = position_ids_for(attention_mask)
prompt_len = input_ids.shape[1]
print(f"{model_name}: prompt lengths {attention_mask.sum(-1).tolist()}, padded to {prompt_len}")

model = hf_model(directory, torch.float32)
with torch.no_grad():
    fp32_logits = model(input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda(), position_ids=position_ids.cuda(),
                        use_cache=False).logits.cpu()
del model
free_gpu("HF fp32")

model = hf_model(directory, torch.bfloat16)
eos_token_ids = model.generation_config.eos_token_id
pad_token_id = model.generation_config.pad_token_id
with torch.no_grad():
    bf16_logits = model(input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda(), position_ids=position_ids.cuda(),
                        use_cache=False).logits.float().cpu()
    output = model.generate(input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda(), do_sample=False, use_cache=False,
                            max_new_tokens=MAX_NEW_TOKENS, pad_token_id=pad_token_id, eos_token_id=eos_token_ids,
                            return_dict_in_generate=True, output_logits=True)
hf_tokens = output.sequences[:, prompt_len:].cpu()
hf_step_logits = torch.stack(output.logits, dim=1).cpu()
del model
del output
free_gpu("HF bf16")

server = Server(lib_path, model_name, num_kv_blocks=TEST_KV_BLOCKS if mode == "paged" else 0)
our_logits = server.forward(input_ids, attention_mask, position_ids).float().cpu()
# Record the logits of every step (the last position of every row) as the generation loop of mode computes them.
step_logits = []
# kv and paged return the (rows, vocab) logits of the step; paged runs only the rows still generating, in row order.
if mode in ("kv", "paged"):
    name = f"forward_{mode}"
    forward_step = getattr(model_lib, name)
    setattr(model_lib, name, lambda *args: (lambda out: step_logits.append(out.float().cpu()) or out)(forward_step(*args)))
else:
    forward = server.forward
    server.forward = lambda *args: (lambda out: step_logits.append(out[:, -1].float().cpu()) or out)(forward(*args))
our_tokens, our_texts = server.generate(prompts, MAX_NEW_TOKENS, mode)
del server
free_gpu("this implementation")

# D: logits of one forward, valid rows only.
valid = attention_mask != 0
ours_vs_fp32 = worst_ratio(our_logits[valid], fp32_logits[valid]).item()
bf16_vs_fp32 = worst_ratio(bf16_logits[valid], fp32_logits[valid]).item()
d_ok = ours_vs_fp32 <= 2 * bf16_vs_fp32
print(f"D logits: worst ratio ours vs fp32 {ours_vs_fp32:.4e}, HF bf16 vs fp32 {bf16_vs_fp32:.4e}, "
      f"ours / HF bf16 = {ours_vs_fp32 / bf16_vs_fp32:.3f}  {'PASS' if d_ok else 'FAIL'} (limit 2)")

# E: generated token ids up to and including the first eos.
e_ok = True
for row in range(len(prompts)):
    hf = until_eos(hf_tokens[row].tolist(), eos_token_ids)
    ours = until_eos(our_tokens[row].tolist(), eos_token_ids)
    hf_text = tokenizer.decode(hf, skip_special_tokens=True)
    status, step, gap = compare_generation(hf, ours, hf_step_logits[row])
    e_ok = e_ok and status != "differs"
    eos_note = f"eos at step {len(ours)}" if ours[-1] in eos_token_ids else "no eos"
    print(f"E prompt {row}: {'FAIL' if status == 'differs' else 'PASS'} ({status})  {len(ours)} tokens, {eos_note}")
    print(f"  prompt: {prompts[row]!r}")
    print(f"  HF:     {hf_text!r}")
    print(f"  ours:   {our_texts[row]!r}")
    if step is not None:
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie below {NEAR_TIE})")
print(f"generation steps: HF {hf_tokens.shape[1]}, ours {our_tokens.shape[1]}")

# L: HF logits of every step given our tokens; a row is compared at the steps up to and including its first eos.
steps = our_tokens.shape[1]
lengths = [len(until_eos(row, eos_token_ids)) for row in our_tokens.tolist()]
sequences = torch.cat([input_ids, our_tokens], dim=-1)
sequence_mask = torch.cat([attention_mask, torch.ones_like(our_tokens)], dim=-1)
sequence_positions = position_ids_for(sequence_mask)
hf_step_logits_by_dtype = {}
for dtype in (torch.float32, torch.bfloat16):
    model = hf_model(directory, dtype)
    with torch.no_grad():
        logits = model(input_ids=sequences.cuda(), attention_mask=sequence_mask.cuda(), position_ids=sequence_positions.cuda(),
                       use_cache=False).logits
    hf_step_logits_by_dtype[dtype] = logits[:, prompt_len - 1:prompt_len - 1 + steps].float().cpu()
    del model, logits
    free_gpu(f"HF {dtype} steps")
l_ok = True
worst = (0.0, None)
for step in range(steps):
    rows = [row for row in range(len(prompts)) if step < lengths[row]]
    fp32 = hf_step_logits_by_dtype[torch.float32][rows, step]
    ours = step_logits[step] if mode == "paged" else step_logits[step][rows]
    ours_err = (ours - fp32).abs().max().item()
    bf16_err = (hf_step_logits_by_dtype[torch.bfloat16][rows, step] - fp32).abs().max().item()
    ratio = ours_err / bf16_err
    l_ok = l_ok and ratio <= 2
    worst = max(worst, (ratio, step))
    print(f"L step {step:2d}: rows {len(rows)}, max|ours - fp32| {ours_err:.4f}, max|HF bf16 - fp32| {bf16_err:.4f}, "
          f"ratio {ratio:.3f}  {'PASS' if ratio <= 2 else 'FAIL'}")
print(f"L worst step {worst[1]}: ratio {worst[0]:.3f} (limit 2)")

print(f"{model_name} ({mode}): D {'PASS' if d_ok else 'FAIL'}, E {'PASS' if e_ok else 'FAIL'}, L {'PASS' if l_ok else 'FAIL'}")
sys.exit(0 if d_ok and e_ok and l_ok else 1)
