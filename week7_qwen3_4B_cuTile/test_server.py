"""End-to-end tests of server.py with a real checkpoint, against HF (eager attention) on the same left-padded batch:
D. one forward: logits of this implementation and of HF bf16, each against HF fp32, over valid rows. Passes when
   worst_ratio(ours, fp32) <= 2 * worst_ratio(HF bf16, fp32) (runner.worst_ratio).
E. generation: server.generate against HF generate(do_sample=False, use_cache=False, max_new_tokens=32) with HF bf16.
   Passes when every sequence has the same token ids up to and including its first eos.
HF fp32, HF bf16 and this implementation run one after another; each frees the GPU before the next.

Usage: python test_server.py libqwen3_model.so Qwen/Qwen3-0.6B
"""
import gc
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from attention_inputs import position_ids_for
from runner import worst_ratio
from server import Server, checkpoint_dir, until_eos

MAX_NEW_TOKENS = 32
# Chinese and English, all of different lengths. The chat prompt asks for a one-word answer, so that sequence reaches
# eos within a few steps while the others keep generating.
RAW_PROMPTS = [
    "The quick brown fox jumps over the lazy dog. This sentence is famous because",
    "北京是中国的",
    "Once upon a time, in a small village at the foot of the mountains, there lived an old clockmaker who",
]
CHAT_QUESTION = "中国的首都是哪个城市？只用一个词回答。"


def free_gpu(name):
    """Release the GPU memory of the deleted model and print the peak allocated by phase name."""
    gc.collect()
    torch.cuda.empty_cache()
    print(f"{name}: peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    torch.cuda.reset_peak_memory_stats()


def hf_model(directory, dtype):
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, attn_implementation="eager")
    return model.cuda()


lib_path = sys.argv[1]
model_name = sys.argv[2]
directory = checkpoint_dir(model_name)
tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left")
chat = tokenizer.apply_chat_template([{"role": "user", "content": CHAT_QUESTION}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
prompts = [RAW_PROMPTS[0], RAW_PROMPTS[1], chat, RAW_PROMPTS[2]]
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

server = Server(lib_path, model_name)
our_logits = server.forward(input_ids, attention_mask, position_ids).float().cpu()
our_tokens, our_texts = server.generate(prompts, MAX_NEW_TOKENS)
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
    eos_note = f"eos at step {len(ours)}" if ours[-1] in eos_token_ids else "no eos"
    print(f"E prompt {row}: {'PASS' if hf == ours else 'FAIL'}  {len(ours)} tokens, {eos_note}")
    print(f"  prompt: {prompts[row]!r}")
    print(f"  HF:     {hf_text!r}")
    print(f"  ours:   {our_texts[row]!r}")
    if hf != ours:
        e_ok = False
        step = 0
        while step < min(len(hf), len(ours)) and hf[step] == ours[step]:
            step += 1
        top2 = hf_step_logits[row, step].topk(2).values
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {(top2[0] - top2[1]).item():.4f}")
print(f"generation steps: HF {hf_tokens.shape[1]}, ours {our_tokens.shape[1]}")

print(f"{model_name}: D {'PASS' if d_ok else 'FAIL'}, E {'PASS' if e_ok else 'FAIL'}")
sys.exit(0 if d_ok and e_ok else 1)
