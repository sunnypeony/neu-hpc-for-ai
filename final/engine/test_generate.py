"""Tests of the self-contained C++ programs against HF (transformers is only the reference here):
F. tokenizer: for every text, qwen3_tokenize's encode must give the HF tokenizer's ids, and its decode of the HF ids
   (special tokens kept) must give HF's decode.
G. generation: qwen3_generate on the 4 test prompts in one batched run, against HF generate(do_sample=False,
   use_cache=False, max_new_tokens=32) with HF bf16 and eager attention. Passes when every sequence has the same prompt
   ids and either the same new token ids up to and including its first eos and the same text, or new token ids that first
   diverge at a step where HF's top1 - top2 logit gap is below test_inputs.NEAR_TIE (compared only up to that step).

Usage (from final/): python -m engine.test_generate build/qwen3_generate build/qwen3_tokenize Qwen/Qwen3-0.6B
"""
import json
import subprocess
import sys
import tempfile

import torch
from transformers import AutoTokenizer

from server.server import checkpoint_dir, until_eos
from server.test_inputs import MAX_NEW_TOKENS, NEAR_TIE, compare_generation, hf_model, test_prompts

generate_path = sys.argv[1]
tokenize_path = sys.argv[2]
model_name = sys.argv[3]
directory = checkpoint_dir(model_name)
tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left")

# F: English, Chinese, mixed, digit strings, runs of spaces / newlines / tabs, emoji, punctuation, special tokens in the
# text, a full chat text, a decomposed accent (the NFC normalizer), the empty string.
chat = tokenizer.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."},
                                      {"role": "user", "content": "你好，Qwen！What's 12 + 30?"}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
texts = [
    "Hello, world! It's a test of the tokenizer.",
    "北京是中国的首都，人口众多。",
    "Qwen3 模型支持中英混合 text 输入。",
    "1234567",
    "3.14159 and 2026-10-19, 1,000,000",
    "a  b   c\n\nd\t\te \r\n  end   ",
    "    ",
    "😀👍🏽 emoji 🇨🇳 ",
    "“引号”、《书名》！？…—— ,.;:!?()[]{}<>@#$%^&*",
    "<|im_start|>user\nhi<|im_end|>\n<|endoftext|><think>\n\n</think>",
    chat,
    "café",
    "",
]
cases = [{"text": text, "hf_ids": tokenizer.encode(text)} for text in texts]
with tempfile.NamedTemporaryFile("w", suffix=".json") as cases_file:
    json.dump(cases, cases_file)
    cases_file.flush()
    tokenized = subprocess.run([tokenize_path, str(directory / "tokenizer.json"), cases_file.name],
                               capture_output=True, text=True, check=True)
results = json.loads(tokenized.stdout)
f_ok = True
for case, result in zip(cases, results):
    encode_ok = result["ids"] == case["hf_ids"]
    decode_ok = result["text"] == tokenizer.decode(case["hf_ids"])
    f_ok = f_ok and encode_ok and decode_ok
    print(f"F {'PASS' if encode_ok and decode_ok else 'FAIL'}  encode {'ok' if encode_ok else 'differs'}, "
          f"decode {'ok' if decode_ok else 'differs'}, {len(case['hf_ids'])} tokens  {case['text']!r}")
    if not encode_ok:
        print(f"  HF:  {case['hf_ids']}")
        print(f"  C++: {result['ids']}")

# G: the C++ program first (its own process), then HF bf16.
prompts = test_prompts(tokenizer)
generated = subprocess.run([generate_path, str(directory), str(MAX_NEW_TOKENS)] + prompts,
                           capture_output=True, text=True, check=True)
outputs = [json.loads(line) for line in generated.stdout.splitlines()]

encoded = tokenizer(prompts, return_tensors="pt", padding=True)
input_ids = encoded["input_ids"]
attention_mask = encoded["attention_mask"]
prompt_len = input_ids.shape[1]
model = hf_model(directory, torch.bfloat16)
eos_token_ids = model.generation_config.eos_token_id
pad_token_id = model.generation_config.pad_token_id
with torch.no_grad():
    output = model.generate(input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda(), do_sample=False,
                            use_cache=False, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=pad_token_id,
                            eos_token_id=eos_token_ids, return_dict_in_generate=True, output_logits=True)
hf_tokens = output.sequences[:, prompt_len:].cpu()
hf_step_logits = torch.stack(output.logits, dim=1).cpu()

g_ok = True
for row in range(len(prompts)):
    hf_prompt = input_ids[row][attention_mask[row] != 0].tolist()
    hf = until_eos(hf_tokens[row].tolist(), eos_token_ids)
    hf_text = tokenizer.decode(hf, skip_special_tokens=True)
    ours = outputs[row]
    status, step, gap = compare_generation(hf, ours["ids"], hf_step_logits[row])
    ok = ours["prompt_ids"] == hf_prompt and (status == "near tie" or (status == "same" and ours["text"] == hf_text))
    g_ok = g_ok and ok
    eos_note = f"eos at step {len(ours['ids'])}" if ours["ids"][-1] in eos_token_ids else "no eos"
    print(f"G prompt {row}: {'PASS' if ok else 'FAIL'} ({status})  {len(ours['prompt_ids'])} prompt tokens, "
          f"{len(ours['ids'])} new tokens, {eos_note}")
    print(f"  prompt: {prompts[row]!r}")
    print(f"  HF:     {hf_text!r}")
    print(f"  C++:    {ours['text']!r}")
    if step is not None:
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
    if not ok:
        print(f"  HF ids:  {hf_prompt} | {hf}")
        print(f"  C++ ids: {ours['prompt_ids']} | {ours['ids']}")

print(f"{model_name}: F {'PASS' if f_ok else 'FAIL'}, G {'PASS' if g_ok else 'FAIL'}")
sys.exit(0 if f_ok and g_ok else 1)
