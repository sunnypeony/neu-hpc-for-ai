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
Mode full: E and L run on staggered arrivals instead of one batch. FULL_REQUESTS (the 4 test prompts with different
max_tokens, then the 3 block-boundary prompts with MAX_NEW_TOKENS) go to a Scheduler (--max-batch-size FULL_BATCH, pool
TEST_KV_BLOCKS, step log on); request k joins before iteration FULL_JOIN_EVERY * k, so sequences join while others
decode and the result does not depend on timing. Every request is compared with HF on its prompt alone: E with
generate(max_new_tokens = its max_tokens) (compare_generation; ending at max_tokens or eos), L with one HF fp32 and one
HF bf16 forward over prompt + our tokens (every step: max|ours - fp32| <= 2 * max|HF bf16 - fp32|).
Mode full in phases (final Stage 6; Qwen3-30B-A3B: HF fp32, about 122 GB, and our model do not fit on one GPU together):
phase ours, hf_bf16, hf_fp32 each compute their part and save it to <store>/<phase>.pt (the HF phases read our tokens
from ours.pt), phase compare loads the three and prints D, E, L; phase all (the default) runs the four in one process.

Usage (from final/): python -m server.test_server build/libqwen3_model.so Qwen/Qwen3-0.6B [baseline|kv|paged|full] ['<rope scaling JSON>']
    [all|ours|hf_bf16|hf_fp32|compare <store directory>]   (mode full; '' as the JSON for plain RoPE)
With the rope scaling JSON (YaRN), our server and every HF reference use it.
"""
import gc
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, GenerationConfig

from server import model_lib
from server.server import Scheduler, Sequence, Server, checkpoint_dir, until_eos
from server.test_inputs import MAX_NEW_TOKENS, NEAR_TIE, boundary_prompts, compare_generation, hf_model, test_prompts
from tests.attention_inputs import position_ids_for
from tests.moe_inputs import near_ties
from tests.runner import worst_ratio

TEST_KV_BLOCKS = 64
# Mode full: max_tokens of the 4 test prompts (the chat prompt ends at eos after 2 tokens), batch size, join interval.
FULL_MAX_TOKENS = [32, 12, 32, 20]
FULL_BATCH = 4
FULL_JOIN_EVERY = 3


def free_gpu(name):
    """Release the GPU memory of the deleted model and print the peak allocated by phase name."""
    gc.collect()
    torch.cuda.empty_cache()
    print(f"{name}: peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    torch.cuda.reset_peak_memory_stats()


lib_path = sys.argv[1]
model_name = sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "baseline"
# Optional 4th argument: the --rope-scaling JSON (YaRN), applied to our server and to every HF reference ('': plain RoPE).
rope_scaling = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
# Mode full: the phase and the directory of the phase results.
phase = sys.argv[5] if len(sys.argv) > 5 else "all"
store = Path(sys.argv[6]) if len(sys.argv) > 6 else None
directory = checkpoint_dir(model_name)
tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left")
prompts = test_prompts(tokenizer)
encoded = tokenizer(prompts, return_tensors="pt", padding=True)
input_ids = encoded["input_ids"]
attention_mask = encoded["attention_mask"]
position_ids = position_ids_for(attention_mask)
prompt_len = input_ids.shape[1]
print(f"{model_name}: prompt lengths {attention_mask.sum(-1).tolist()}, padded to {prompt_len}")


def batch_logits(model):
    """D: the model's logits of one forward over the test batch (float, CPU)."""
    with torch.no_grad():
        return model(input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda(), position_ids=position_ids.cuda(),
                     use_cache=False).logits.float().cpu()


def full_ours():
    """Mode full, our server: the D forward, then FULL_REQUESTS on staggered arrivals; every request's tokens and the
    logits of every generated token."""
    server = Server(lib_path, model_name, log_steps=True, num_kv_blocks=TEST_KV_BLOCKS, rope_scaling=rope_scaling)
    logits = server.forward(input_ids, attention_mask, position_ids).float().cpu()
    sequences = [Sequence(tokenizer.encode(p), m, False, lambda token, reason: None) for p, m in full_requests]
    scheduler = Scheduler(server, FULL_BATCH, record_logits=True)
    iteration = 0
    while iteration <= FULL_JOIN_EVERY * (len(sequences) - 1) or not scheduler.idle():
        if iteration % FULL_JOIN_EVERY == 0 and iteration // FULL_JOIN_EVERY < len(sequences):
            print(f"iteration {iteration}: request {iteration // FULL_JOIN_EVERY} arrives", flush=True)
            scheduler.add(sequences[iteration // FULL_JOIN_EVERY])
        scheduler.step()
        iteration += 1
    server.end_iterations()
    del server
    free_gpu("this implementation")
    return {"logits": logits, "prompt_ids": [seq.prompt_ids for seq in sequences], "tokens": [seq.tokens for seq in sequences],
            "step_logits": [seq.logits for seq in sequences]}


def full_hf(dtype, ours):
    """Mode full, HF in dtype: the D forward; for every request the logits of every step over prompt + our tokens, and
    (bf16) generate on its prompt alone."""
    model = hf_model(directory, dtype, rope_scaling)
    result = {"logits": batch_logits(model), "steps": [], "generate": []}
    for (prompt, max_tokens), prompt_ids, tokens in zip(full_requests, ours["prompt_ids"], ours["tokens"]):
        with torch.no_grad():
            full_ids = torch.tensor([prompt_ids + tokens]).cuda()
            result["steps"].append(model(input_ids=full_ids, use_cache=False).logits[0, len(prompt_ids) - 1:-1].float().cpu())
            if dtype == torch.bfloat16:
                ids = torch.tensor([prompt_ids]).cuda()
                output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, use_cache=False,
                                        max_new_tokens=max_tokens, pad_token_id=model.generation_config.pad_token_id,
                                        eos_token_id=model.generation_config.eos_token_id, return_dict_in_generate=True,
                                        output_logits=True)
                result["generate"].append((until_eos(output.sequences[0, ids.shape[1]:].tolist(), eos_token_ids),
                                           torch.stack(output.logits, dim=1)[0].cpu()))
    del model
    free_gpu(f"HF {dtype}")
    return result


def router_sets(logits, top_k):
    """The top_k experts of every row of router logits (rows, experts), lowest expert first among equal logits (as
    moe_topk_kernel: softmax is monotonic, max_element takes the lowest index)."""
    order = torch.sort(-logits.float(), dim=-1, stable=True).indices
    return [sorted(row[:top_k].tolist()) for row in order]


def router_logits(over, ours):
    """Router logits of every MoE layer at the positions of the L steps over the limit (over: {request: [steps]}), for
    ours (one baseline forward over prompt + our tokens, model_lib.forward router_record), HF fp32 and HF bf16 (hooks on
    every layer's router); the three models run one after another. Returns {name: {request: (layers, tokens, experts)}}."""
    config = json.loads((directory / "config.json").read_text())
    result = {"ours": {}, "fp32": {}, "bf16": {}}
    server = Server(lib_path, model_name, rope_scaling=rope_scaling)
    for k in over:
        ids = torch.tensor([ours["prompt_ids"][k] + ours["tokens"][k]])
        record = torch.empty(config["num_hidden_layers"], ids.shape[1], config["num_experts"], dtype=torch.bfloat16,
                             device="cuda")
        model_lib.forward(server.lib, server.config, server.weights, ids.cuda(), torch.arange(ids.shape[1])[None].cuda(),
                          torch.ones_like(ids).cuda(), record)
        result["ours"][k] = record.float().cpu()
    del server
    free_gpu("this implementation (router logits)")
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        model = hf_model(directory, dtype, rope_scaling)
        for k in over:
            logits = []
            hooks = [layer.mlp.gate.register_forward_hook(lambda m, a, o: logits.append(o[0].float().cpu()))
                     for layer in model.model.layers if hasattr(layer.mlp, "gate")]
            with torch.no_grad():
                model(input_ids=torch.tensor([ours["prompt_ids"][k] + ours["tokens"][k]]).cuda(), use_cache=False)
            for hook in hooks:
                hook.remove()
            result[name][k] = torch.stack(logits)
        del model
        free_gpu(f"HF {dtype} (router logits)")
    return result


def flipped_layers(logits, k, position, top_k):
    """Layers where, at position of request k, our router logits have a near tie and our expert set differs from HF
    fp32's."""
    layers = []
    for layer in range(logits["ours"][k].shape[0]):
        ours_row = logits["ours"][k][layer, position][None]
        if near_ties(ours_row, top_k)[0] and router_sets(ours_row, top_k) != router_sets(logits["fp32"][k][layer, position][None], top_k):
            layers.append(layer)
    return layers


def moe_accepted(over, ours):
    """MoE models (final Stage 6 decisions): an L step over the limit is accepted when, at its position or at an earlier
    position of the same request (prompt or earlier step; their expert choices reach the step through the KV cache), some
    layer has a router near tie in our logits (top_k-th and (top_k + 1)-th within tests/moe_inputs.py's 2-ulp margin) and
    our selected experts there differ from HF fp32's. Prints, per step, every layer with a near tie or a difference between
    the three expert sets at its position (the top_k-th / (top_k + 1)-th logits and the sets of ours, HF bf16, HF fp32),
    and for a step accepted by an earlier position the number of such earlier positions and the first one. Returns
    {(request, step): accepted}."""
    top_k = json.loads((directory / "config.json").read_text())["num_experts_per_tok"]
    logits = router_logits(over, ours)
    accepted = {}
    for k, steps in over.items():
        for t in steps:
            position = len(ours["prompt_ids"][k]) - 1 + t
            print(f"L request {k} step {t} (position {position}): router per layer")
            layers = []
            for layer in range(logits["ours"][k].shape[0]):
                rows = {name: logits[name][k][layer, position][None] for name in ("ours", "bf16", "fp32")}
                sets = {name: router_sets(row, top_k)[0] for name, row in rows.items()}
                tie = bool(near_ties(rows["ours"], top_k)[0])
                if tie and sets["ours"] != sets["fp32"]:
                    layers.append(layer)
                if tie or len({tuple(s) for s in sets.values()}) > 1:
                    edges = {name: row[0].sort(descending=True).values[top_k - 1:top_k + 1].tolist()
                             for name, row in rows.items()}
                    print(f"  layer {layer}: near tie (ours) {tie}; " + "; ".join(
                        f"{name} {top_k}th / {top_k + 1}th {edges[name][0]:.4f} / {edges[name][1]:.4f} experts {sets[name]}"
                        for name in ("ours", "bf16", "fp32")))
            earlier = [(p, flipped_layers(logits, k, p, top_k)) for p in range(position)]
            earlier = [(p, l) for p, l in earlier if l]
            accepted[(k, t)] = bool(layers or earlier)
            print(f"  layers with a near tie and ours != HF fp32 at this position: {layers}; earlier positions with such "
                  f"layers: {len(earlier)} of {position}" + (f", first position {earlier[0][0]} (layers {earlier[0][1]})"
                                                             if earlier else ""))
            print(f"  {'accepted' if accepted[(k, t)] else 'not accepted'}"
                  + ("" if layers or not earlier else " (by an earlier position)"))
    return accepted


def full_compare(ours, bf16, fp32):
    """Mode full: D, E and L from the three phase results; exits with the test result. MoE models: L steps over the limit
    go through moe_accepted."""
    valid = attention_mask != 0
    ours_vs_fp32 = worst_ratio(ours["logits"][valid], fp32["logits"][valid]).item()
    bf16_vs_fp32 = worst_ratio(bf16["logits"][valid], fp32["logits"][valid]).item()
    d_ok = ours_vs_fp32 <= 2 * bf16_vs_fp32
    print(f"D logits: worst ratio ours vs fp32 {ours_vs_fp32:.4e}, HF bf16 vs fp32 {bf16_vs_fp32:.4e}, "
          f"ours / HF bf16 = {ours_vs_fp32 / bf16_vs_fp32:.3f}  {'PASS' if d_ok else 'FAIL'} (limit 2)")
    e_ok = True
    worst = (0.0, None, None)
    over = {}
    for k, (max_tokens, prompt_ids, tokens, step_logits, (hf, hf_logits), bf16_steps, fp32_steps) in enumerate(zip(
            [m for _, m in full_requests], ours["prompt_ids"], ours["tokens"], ours["step_logits"], bf16["generate"],
            bf16["steps"], fp32["steps"])):
        status, step, gap = compare_generation(hf, tokens, hf_logits)
        ended = len(tokens) == max_tokens or tokens[-1] in eos_token_ids
        e_ok = e_ok and status != "differs" and ended
        print(f"E request {k} ({len(prompt_ids)} prompt tokens, max_tokens {max_tokens}, joins at iteration "
              f"{FULL_JOIN_EVERY * k}): {'PASS' if status != 'differs' and ended else 'FAIL'} ({status})  {len(tokens)} tokens")
        if step is not None:
            print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
        for t, logits in enumerate(step_logits):
            ratio = (logits - fp32_steps[t]).abs().max().item() / (bf16_steps[t] - fp32_steps[t]).abs().max().item()
            if ratio > 2:
                over.setdefault(k, []).append(t)
                print(f"L request {k} step {t}: ratio {ratio:.3f} over the limit 2")
            worst = max(worst, (ratio, k, t))
    moe = json.loads((directory / "config.json").read_text()).get("num_experts")
    accepted = moe_accepted(over, ours) if over and moe else {}
    l_ok = all(accepted.get((k, t), False) for k, steps in over.items() for t in steps)
    print(f"L worst: request {worst[1]} step {worst[2]}: ratio {worst[0]:.3f} (limit 2); steps over the limit "
          f"{sum(len(s) for s in over.values())}, accepted by the MoE router rule {sum(accepted.values())}  "
          f"{'PASS' if l_ok else 'FAIL'}")
    print(f"{model_name} ({mode}): D {'PASS' if d_ok else 'FAIL'}, E {'PASS' if e_ok else 'FAIL'}, L {'PASS' if l_ok else 'FAIL'}")
    sys.exit(0 if d_ok and e_ok and l_ok else 1)


if mode == "full":
    eos_token_ids = GenerationConfig.from_pretrained(directory).eos_token_id
    full_requests = list(zip(prompts, FULL_MAX_TOKENS)) + [(p, MAX_NEW_TOKENS) for p in boundary_prompts(tokenizer)]
    results = {}
    for name in ("ours", "hf_bf16", "hf_fp32"):
        if phase == name:
            store.mkdir(parents=True, exist_ok=True)
            ours = torch.load(store / "ours.pt") if name != "ours" else None
            result = full_ours() if name == "ours" else full_hf(torch.bfloat16 if name == "hf_bf16" else torch.float32, ours)
            torch.save(result, store / f"{name}.pt")
            print(f"phase {name}: saved {store / name}.pt")
            sys.exit(0)
        if phase == "all":
            results[name] = full_ours() if name == "ours" else full_hf(
                torch.bfloat16 if name == "hf_bf16" else torch.float32, results["ours"])
    if phase == "compare":
        results = {name: torch.load(store / f"{name}.pt") for name in ("ours", "hf_bf16", "hf_fp32")}
    full_compare(results["ours"], results["hf_bf16"], results["hf_fp32"])

model = hf_model(directory, torch.float32, rope_scaling)
with torch.no_grad():
    fp32_logits = model(input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda(), position_ids=position_ids.cuda(),
                        use_cache=False).logits.cpu()
del model
free_gpu("HF fp32")

model = hf_model(directory, torch.bfloat16, rope_scaling)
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

server = Server(lib_path, model_name, num_kv_blocks=TEST_KV_BLOCKS if mode == "paged" else 0, rope_scaling=rope_scaling)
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
        print(f"  first divergence at step {step}: HF top1 - top2 logit = {gap:.4f} (near tie at most {NEAR_TIE})")
print(f"generation steps: HF {hf_tokens.shape[1]}, ours {our_tokens.shape[1]}")

# L: HF logits of every step given our tokens; a row is compared at the steps up to and including its first eos.
steps = our_tokens.shape[1]
lengths = [len(until_eos(row, eos_token_ids)) for row in our_tokens.tolist()]
sequences = torch.cat([input_ids, our_tokens], dim=-1)
sequence_mask = torch.cat([attention_mask, torch.ones_like(our_tokens)], dim=-1)
sequence_positions = position_ids_for(sequence_mask)
hf_step_logits_by_dtype = {}
for dtype in (torch.float32, torch.bfloat16):
    model = hf_model(directory, dtype, rope_scaling)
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
