"""Minimal inference server around the CUDA Tile Qwen3ForCausalLM forward (qwen3_model.cu): load a real checkpoint and its
tokenizer, generate greedily, decode to text. Two generation loops over the same static batch:
  baseline (generate_ids): no KV cache, the full sequence is recomputed for every new token;
  kv (generate_ids_kv): a prefill over the padded prompts fills a KV cache, then every decode step runs only the new tokens;
  paged (generate_ids_paged): the same with the KV cache in blocks of a pool allocated once (KVBlocks).

Usage (from week_07/): python -m server.server build/libqwen3_model.so Qwen/Qwen3-0.6B "prompt" ["prompt" ...]
"""
import json
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, GenerationConfig

from server import model_lib
from tests.attention_inputs import position_ids_for

# Checkpoints are pinned to a commit.
REVISIONS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}


def checkpoint_dir(model_name):
    """Download (or find in the HF cache) the pinned checkpoint; returns its local directory."""
    return Path(snapshot_download(model_name, revision=REVISIONS[model_name]))


# Tokens per KV block (kernels/attention.cuh KV_BLOCK).
KV_BLOCK = 64


def blocks_for(tokens):
    """KV blocks that hold tokens tokens."""
    return (tokens + KV_BLOCK - 1) // KV_BLOCK


class KVBlocks:
    """The paged KV cache: the block pools of every layer (model_lib.kv_pool), allocated once, and the free physical blocks."""

    def __init__(self, args, num_blocks):
        self.k_pools, self.v_pools = model_lib.kv_pool(args, num_blocks, KV_BLOCK)
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks))

    def used(self):
        return self.num_blocks - len(self.free)

    def allocate(self):
        return self.free.pop()

    def release(self, blocks):
        self.free.extend(blocks)
        blocks.clear()


def until_eos(tokens, eos_token_ids):
    """The tokens up to and including the first eos."""
    for i, token in enumerate(tokens):
        if token in eos_token_ids:
            return tokens[:i + 1]
    return tokens


class Server:
    def __init__(self, lib_path, model_name, log_steps=False, num_kv_blocks=0):
        # log_steps: print one line per generation step (prefill or decode, sequences still running, time of the step,
        # KV blocks in use in the paged mode). num_kv_blocks: size of the block pool of the paged mode (0: no pool).
        self.log_steps = log_steps
        directory = checkpoint_dir(model_name)
        self.lib = model_lib.load(lib_path)
        self.config = json.loads((directory / "config.json").read_text())
        generation_config = GenerationConfig.from_pretrained(directory)
        self.eos_token_ids = generation_config.eos_token_id
        self.pad_token_id = generation_config.pad_token_id
        self.tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left")
        # Weights go to the GPU under their state_dict names; torch only allocates and copies.
        self.weights = {}
        for path in sorted(directory.glob("*.safetensors")):
            self.weights.update(load_file(path, device="cuda"))
        self.kv_blocks = KVBlocks(self.config, num_kv_blocks) if num_kv_blocks else None

    def encode(self, prompts):
        """Left-padded input_ids and attention_mask (batch, seq_len) int64."""
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True)
        return encoded["input_ids"], encoded["attention_mask"]

    def forward(self, input_ids, attention_mask, position_ids):
        """Logits (batch, seq_len, vocab) bf16 on the GPU for every position."""
        return model_lib.forward(self.lib, self.config, self.weights, input_ids.cuda(), position_ids.cuda(), attention_mask.cuda())

    def generate(self, prompts, max_new_tokens, mode="baseline"):
        """Encode the prompts, generate with the loop of mode, decode. Returns the new token ids (batch, steps) and the texts
        (each cut after its first eos)."""
        input_ids, attention_mask = self.encode(prompts)
        new_tokens = self.generate_fn(mode)(input_ids, attention_mask, max_new_tokens, self.eos_token_ids)
        texts = [self.tokenizer.decode(until_eos(row, self.eos_token_ids), skip_special_tokens=True) for row in new_tokens.tolist()]
        return new_tokens, texts

    def generate_fn(self, mode):
        """The generation loop of a server mode."""
        return {"baseline": self.generate_ids, "kv": self.generate_ids_kv, "paged": self.generate_ids_paged}[mode]

    def log_step(self, step, active, began, kv_blocks=None):
        """One line of the per-step log; the step's tokens are already on the host, so the GPU work is done."""
        if self.log_steps:
            kind = "prefill" if step == 0 else "decode"
            blocks = f" kv_blocks {kv_blocks}" if kv_blocks is not None else ""
            print(f"step {kind} seqs {int(active.sum())} time {(time.perf_counter() - began) * 1e3:.2f} ms{blocks}", flush=True)

    def generate_ids(self, input_ids, attention_mask, max_new_tokens, eos_token_ids, ignore_eos=None, on_step=None):
        """Greedy generation as HF generate(do_sample=False) does it: position ids from the left-padded attention_mask;
        every step appends one token, a 1 to the mask and last position + 1. A sequence finishes at its first token in
        eos_token_ids (none: never), unless its entry of ignore_eos (one bool per row) is set, or after max_new_tokens (an
        int, or one per row); a finished sequence gets pad tokens; stop when every sequence has finished.
        on_step(tokens, active, finished), if given, is called after every step with the new tokens (batch,), the rows
        whose token is real (not pad) and the rows that have finished. Returns the new token ids (batch, steps)."""
        position_ids = position_ids_for(attention_mask)
        batch, prompt_len = input_ids.shape
        limits = torch.tensor(max_new_tokens) if isinstance(max_new_tokens, list) else torch.full((batch,), max_new_tokens)
        stops_at_eos = ~torch.tensor(ignore_eos) if ignore_eos else torch.ones(batch, dtype=torch.bool)
        eos = torch.tensor(eos_token_ids, dtype=torch.long)
        finished = torch.zeros(batch, dtype=torch.bool)
        for step in range(int(limits.max())):
            began = time.perf_counter()
            logits = self.forward(input_ids, attention_mask, position_ids)
            next_tokens = logits[:, -1].argmax(-1).cpu()
            active = ~finished
            self.log_step(step, active, began)
            next_tokens = torch.where(finished, self.pad_token_id, next_tokens)
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_tokens[:, None])], dim=-1)
            position_ids = torch.cat([position_ids, position_ids[:, -1:] + 1], dim=-1)
            finished = finished | (torch.isin(next_tokens, eos) & stops_at_eos) | (step + 1 >= limits)
            if on_step:
                on_step(next_tokens, active, finished)
            if finished.all():
                break
        return input_ids[:, prompt_len:]

    def generate_ids_kv(self, input_ids, attention_mask, max_new_tokens, eos_token_ids, ignore_eos=None, on_step=None):
        """generate_ids with a KV cache, same arguments, stopping rules and result. The cache has prompt_len + the largest
        max_new_tokens slots (left-padded layout: pad slots are masked); step 0 is the prefill over the padded prompts
        (positions as in generate_ids), decode step t runs the new token of every row at slot prompt_len + t - 1 with the
        last position + 1. A finished row keeps getting pad tokens, as in generate_ids."""
        batch, prompt_len = input_ids.shape
        limits = torch.tensor(max_new_tokens) if isinstance(max_new_tokens, list) else torch.full((batch,), max_new_tokens)
        stops_at_eos = ~torch.tensor(ignore_eos) if ignore_eos else torch.ones(batch, dtype=torch.bool)
        eos = torch.tensor(eos_token_ids, dtype=torch.long)
        finished = torch.zeros(batch, dtype=torch.bool)
        max_len = prompt_len + int(limits.max())
        k_caches, v_caches = model_lib.kv_cache(self.config, batch, max_len)
        mask = torch.zeros(batch, max_len, dtype=torch.long, device="cuda")
        mask[:, :prompt_len] = attention_mask.cuda()
        step_ids = input_ids.cuda()
        step_positions = position_ids_for(attention_mask).cuda()
        start = 0
        new_tokens = []
        for step in range(int(limits.max())):
            began = time.perf_counter()
            if step > 0:
                mask[:, start] = 1
            logits = model_lib.forward_kv(self.lib, self.config, self.weights, k_caches, v_caches, step_ids, step_positions,
                                          mask, start)
            next_tokens = logits.argmax(-1).cpu()
            active = ~finished
            self.log_step(step, active, began)
            next_tokens = torch.where(finished, self.pad_token_id, next_tokens)
            new_tokens.append(next_tokens)
            start += step_ids.shape[1]
            step_ids = next_tokens[:, None].cuda()
            step_positions = step_positions[:, -1:] + 1
            finished = finished | (torch.isin(next_tokens, eos) & stops_at_eos) | (step + 1 >= limits)
            if on_step:
                on_step(next_tokens, active, finished)
            if finished.all():
                break
        return torch.stack(new_tokens, dim=1)

    def generate_ids_paged(self, input_ids, attention_mask, max_new_tokens, eos_token_ids, ignore_eos=None, on_step=None):
        """generate_ids with the paged KV cache (self.kv_blocks), same arguments, stopping rules and result; the caller has
        checked that the free blocks cover every row's prompt + max_new_tokens. Step 0 is the prefill over the padded
        prompts (positions as in generate_ids; only the valid tokens are stored, in blocks_for(prompt length) blocks per
        row); every decode step runs only the rows still generating, one token each at logical slot = position = the
        row's stored tokens, with a new block when the slot crosses a block boundary. A row's blocks are released as soon
        as it finishes."""
        batch, prompt_len = input_ids.shape
        limits = torch.tensor(max_new_tokens) if isinstance(max_new_tokens, list) else torch.full((batch,), max_new_tokens)
        stops_at_eos = ~torch.tensor(ignore_eos) if ignore_eos else torch.ones(batch, dtype=torch.bool)
        eos = torch.tensor(eos_token_ids, dtype=torch.long)
        finished = torch.zeros(batch, dtype=torch.bool)
        blocks = self.kv_blocks
        context = attention_mask.sum(-1).tolist()
        tables = [[blocks.allocate() for _ in range(blocks_for(n))] for n in context]
        rows = list(range(batch))
        step_ids = input_ids
        step_positions = position_ids_for(attention_mask)
        q_mask = attention_mask
        new_tokens = []
        for step in range(int(limits.max())):
            began = time.perf_counter()
            width = max(len(tables[row]) for row in rows)
            block_table = torch.tensor([tables[row] + [-1] * (width - len(tables[row])) for row in rows], dtype=torch.int32)
            seq_lens = torch.tensor([context[row] for row in rows], dtype=torch.int32)
            logits = model_lib.forward_paged(self.lib, self.config, self.weights, blocks.k_pools, blocks.v_pools,
                                             step_ids.cuda(), step_positions.cuda(), q_mask.cuda(), block_table.cuda(),
                                             seq_lens.cuda())
            next_tokens = torch.full((batch,), self.pad_token_id)
            next_tokens[rows] = logits.argmax(-1).cpu()
            active = ~finished
            new_tokens.append(next_tokens)
            done = finished | (torch.isin(next_tokens, eos) & stops_at_eos) | (step + 1 >= limits)
            for row in rows:
                if done[row]:
                    blocks.release(tables[row])
            finished = done
            self.log_step(step, active, began, blocks.used())
            if on_step:
                on_step(next_tokens, active, finished)
            if finished.all():
                break
            rows = [row for row in range(batch) if not finished[row]]
            for row in rows:
                if context[row] == len(tables[row]) * KV_BLOCK:
                    tables[row].append(blocks.allocate())
            step_ids = next_tokens[rows][:, None]
            step_positions = torch.tensor([[context[row]] for row in rows])
            q_mask = torch.ones_like(step_ids)
            for row in rows:
                context[row] += 1
        return torch.stack(new_tokens, dim=1)

if __name__ == "__main__":
    server = Server(sys.argv[1], sys.argv[2])
    _, texts = server.generate(sys.argv[3:], 32)
    for prompt, text in zip(sys.argv[3:], texts):
        print(f"{prompt!r} -> {text!r}")
