"""End-to-end test of server/http_server.py (running on localhost:PORT) against HF, with a real checkpoint:
H. every test prompt is sent once streaming and once not, plus one ignore_eos request, all at the same time
   (max_tokens = MAX_NEW_TOKENS, return_token_ids = true). Passes when
   1. the token ids of every request match HF generate(do_sample=False, use_cache=False) on that prompt alone
      (test_inputs.compare_generation);
   2. the text of every request (the concatenated chunks when streaming) equals decode(its token ids);
   3. the ignore_eos request produces exactly max_tokens tokens.
   Then a batch with different max_tokens: one blocking request first, and while it runs the 4 prompts with max_tokens
   MIXED_MAX_TOKENS at the same time, so that in the static modes they wait together and form the next batch (with
   --max-batch-size 4; the server's --log-steps shows it; in full mode they join the running batch). Passes when every request produces max_tokens tokens (fewer only when it ends at an
   eos) and its ids match HF's first max_tokens ids (compare_generation).
   Then the block-boundary prompts (test_inputs.boundary_prompts, 60, 64 and 110 tokens) at the same time with max_tokens
   MAX_NEW_TOKENS: passes when every prompt has its intended length, every request crosses a KV block boundary during
   decode (blocks_for(prompt + new tokens - 1 stored slots) > blocks_for(prompt)), its ids match HF on that prompt alone
   (compare_generation) and its text equals decode(ids). Each needs at least 2 blocks, so with a small pool
   (--num-kv-blocks 4 in paged mode) some of them wait for free blocks (the server's --log-steps shows it).
   Then staggered arrivals: the 4 test prompts and the 3 block-boundary prompts, one every STAGGER seconds (the later ones
   arrive while the earlier ones decode; in full mode they join the running batch, which the server's step log shows as
   a prefill line with running > 0). Passes when every request matches HF on its prompt alone and its text equals
   decode(ids).
   The checks never rely on which requests ran in the same batch (in full mode there are no fixed batches), only on each
   request's own result.
   With a pool size given (the server's --num-kv-blocks), a request that needs more blocks than the whole pool
   (blocks_for(prompt tokens + max_tokens) > pool) must get HTTP 400 (CLAUDE.md "Admission in paged mode") and passes
   when it does; the other requests are checked as above. With pool 0 (the server's default pool) no request is expected
   to be rejected.

Usage (from final/, with the server running): python -m server.test_http Qwen/Qwen3-0.6B [pool size]
"""
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoTokenizer

from modal_jobs.aiperf_common import PORT
from server.server import blocks_for, checkpoint_dir, until_eos
from server.test_inputs import (BOUNDARY_PROMPT_TOKENS, MAX_NEW_TOKENS, NEAR_TIE, boundary_prompts, compare_generation,
                                hf_model, test_prompts)


def complete(body):
    """POST /v1/completions; returns (text, token_ids, number of text chunks), or (None, None, 400) when the server answers
    HTTP 400. A stream is read event by event."""
    request = urllib.request.Request(f"http://localhost:{PORT}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        if error.code == 400:
            return None, None, 400
        raise
    with response:
        if not body["stream"]:
            choice = json.loads(response.read())["choices"][0]
            return choice["text"], choice["token_ids"], 1
        pieces = []
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            choices = json.loads(line[len("data: "):])["choices"]
            if choices:
                pieces.append(choices[0]["text"])
                token_ids = choices[0].get("token_ids", None)
        return "".join(pieces), token_ids, len(pieces)


model_name = sys.argv[1]
pool_blocks = int(sys.argv[2]) if len(sys.argv) > 2 else 0
directory = checkpoint_dir(model_name)
tokenizer = AutoTokenizer.from_pretrained(directory)


def rejected(body):
    """True when the request needs more KV blocks than the whole pool, so the server must answer HTTP 400."""
    return pool_blocks > 0 and blocks_for(len(tokenizer.encode(body["prompt"])) + body["max_tokens"]) > pool_blocks


def check_rejected(label, body, result):
    """The check of a request that needs more blocks than the pool: passes when it got HTTP 400."""
    ok = result[2] == 400
    needs = blocks_for(len(tokenizer.encode(body["prompt"])) + body["max_tokens"])
    print(f"H {label}: {'PASS' if ok else 'FAIL'} (needs {needs} blocks, pool {pool_blocks}: "
          f"{'HTTP 400 as expected' if ok else 'expected HTTP 400'})")
    return ok

prompts = test_prompts(tokenizer)
long_prompts = boundary_prompts(tokenizer)

# HF reference: every prompt alone (no padding).
model = hf_model(directory, torch.bfloat16)
eos_token_ids = model.generation_config.eos_token_id
hf_ids = []
hf_step_logits = []
for prompt in prompts + long_prompts:
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].cuda()
    with torch.no_grad():
        output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), do_sample=False,
                                use_cache=False, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=model.generation_config.pad_token_id,
                                eos_token_id=eos_token_ids, return_dict_in_generate=True, output_logits=True)
    hf_ids.append(until_eos(output.sequences[0, input_ids.shape[1]:].tolist(), eos_token_ids))
    hf_step_logits.append(torch.stack(output.logits, dim=1)[0].cpu())
del model
torch.cuda.empty_cache()

# The chat prompt reaches eos after 2 tokens; with ignore_eos it must still produce MAX_NEW_TOKENS.
IGNORE_EOS_PROMPT = 2
bodies = [{"prompt": p, "max_tokens": MAX_NEW_TOKENS, "stream": stream, "return_token_ids": True, "temperature": 0.7}
          for stream in (True, False) for p in prompts]
bodies.append({"prompt": prompts[IGNORE_EOS_PROMPT], "max_tokens": MAX_NEW_TOKENS, "stream": True, "ignore_eos": True,
               "return_token_ids": True})
with ThreadPoolExecutor(len(bodies)) as pool:
    results = list(pool.map(complete, bodies))

h_ok = True
for i, (body, (text, ids, chunks)) in enumerate(zip(bodies, results)):
    row = prompts.index(body["prompt"]) if i < 2 * len(prompts) else IGNORE_EOS_PROMPT
    if rejected(body):
        h_ok = check_rejected(f"request {i} (prompt {row})", body, (text, ids, chunks)) and h_ok
        continue
    text_ok = text == tokenizer.decode(ids, skip_special_tokens=True)
    if body.get("ignore_eos"):
        status, step, gap = "ignore_eos", None, None
        ids_ok = len(ids) == MAX_NEW_TOKENS
    else:
        status, step, gap = compare_generation(hf_ids[row], ids, hf_step_logits[row])
        ids_ok = status != "differs"
    ok = ids_ok and text_ok
    h_ok = h_ok and ok
    kind = "stream" if body["stream"] else "no stream"
    print(f"H request {i} (prompt {row}, {kind}): {'PASS' if ok else 'FAIL'} ({status})  {len(ids)} tokens, {chunks} chunks, "
          f"text {'= decode(ids)' if text_ok else 'DIFFERS from decode(ids)'}")
    print(f"  text: {text!r}")
    if step is not None:
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
    if not ok:
        print(f"  HF ids:   {hf_ids[row]}")
        print(f"  ours ids: {ids}")

# A batch with different max_tokens; the chat prompt (2) would end at its eos after 2 tokens.
MIXED_MAX_TOKENS = [5, 12, 20, 1]
blocker = {"prompt": prompts[0], "max_tokens": MAX_NEW_TOKENS, "stream": False, "return_token_ids": True}
mixed = [{"prompt": p, "max_tokens": m, "stream": True, "return_token_ids": True} for p, m in zip(prompts, MIXED_MAX_TOKENS)]
with ThreadPoolExecutor(1 + len(mixed)) as pool:
    blocking = pool.submit(complete, blocker)
    time.sleep(0.5)
    results = list(pool.map(complete, mixed))
    blocking.result()
for row, (body, (text, ids, chunks)) in enumerate(zip(mixed, results)):
    max_tokens = body["max_tokens"]
    if rejected(body):
        h_ok = check_rejected(f"mixed max_tokens {max_tokens} (prompt {row})", body, (text, ids, chunks)) and h_ok
        continue
    count_ok = len(ids) == max_tokens or (len(ids) < max_tokens and ids[-1] in eos_token_ids)
    status, step, gap = compare_generation(hf_ids[row][:max_tokens], ids, hf_step_logits[row])
    ok = count_ok and status != "differs" and text == tokenizer.decode(ids, skip_special_tokens=True)
    h_ok = h_ok and ok
    print(f"H mixed max_tokens {max_tokens} (prompt {row}): {'PASS' if ok else 'FAIL'} ({status})  {len(ids)} tokens")
    if step is not None:
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
    if not ok:
        print(f"  HF ids:   {hf_ids[row][:max_tokens]}")
        print(f"  ours ids: {ids}")

# Block boundaries: every request crosses at least one KV block boundary during decode.
bodies = [{"prompt": p, "max_tokens": MAX_NEW_TOKENS, "stream": True, "return_token_ids": True} for p in long_prompts]
with ThreadPoolExecutor(len(bodies)) as pool:
    results = list(pool.map(complete, bodies))
for i, (body, (text, ids, chunks)) in enumerate(zip(bodies, results)):
    row = len(prompts) + i
    prompt_tokens = len(tokenizer.encode(body["prompt"]))
    if rejected(body):
        h_ok = check_rejected(f"boundary prompt {prompt_tokens} tokens", body, (text, ids, chunks)) and h_ok
        continue
    crossed = blocks_for(prompt_tokens + len(ids) - 1) > blocks_for(prompt_tokens)
    status, step, gap = compare_generation(hf_ids[row], ids, hf_step_logits[row])
    ok = (prompt_tokens == BOUNDARY_PROMPT_TOKENS[i] and crossed and status != "differs"
          and text == tokenizer.decode(ids, skip_special_tokens=True))
    h_ok = h_ok and ok
    print(f"H boundary prompt {prompt_tokens} tokens: {'PASS' if ok else 'FAIL'} ({status})  {len(ids)} tokens, blocks "
          f"{blocks_for(prompt_tokens)} after the prefill -> {blocks_for(prompt_tokens + len(ids) - 1)}, "
          f"needs {blocks_for(prompt_tokens + MAX_NEW_TOKENS)} at admission")
    if step is not None:
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
    if not ok:
        print(f"  HF ids:   {hf_ids[row]}")
        print(f"  ours ids: {ids}")

# Staggered arrivals: request i is sent STAGGER * i seconds after the first.
STAGGER = 0.4


def delayed(i, body):
    time.sleep(STAGGER * i)
    return complete(body)


staggered = [{"prompt": p, "max_tokens": MAX_NEW_TOKENS, "stream": True, "return_token_ids": True} for p in prompts + long_prompts]
with ThreadPoolExecutor(len(staggered)) as pool:
    results = list(pool.map(delayed, range(len(staggered)), staggered))
for row, (text, ids, chunks) in enumerate(results):
    if rejected(staggered[row]):
        h_ok = check_rejected(f"staggered request {row}", staggered[row], (text, ids, chunks)) and h_ok
        continue
    status, step, gap = compare_generation(hf_ids[row], ids, hf_step_logits[row])
    ok = status != "differs" and text == tokenizer.decode(ids, skip_special_tokens=True)
    h_ok = h_ok and ok
    print(f"H staggered request {row} (sent at {STAGGER * row:.1f} s): {'PASS' if ok else 'FAIL'} ({status})  {len(ids)} tokens")
    if step is not None:
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
    if not ok:
        print(f"  HF ids:   {hf_ids[row]}")
        print(f"  ours ids: {ids}")

print(f"{model_name}: H {'PASS' if h_ok else 'FAIL'}")
sys.exit(0 if h_ok else 1)
