"""Minimal inference server around the CUDA Tile Qwen3ForCausalLM forward (qwen3_model.cu): load a real checkpoint and its
tokenizer, generate greedily, decode to text. Two generation loops over the same static batch:
  baseline (generate_ids): no KV cache, the full sequence is recomputed for every new token;
  kv (generate_ids_kv): a prefill over the padded prompts fills a KV cache, then every decode step runs only the new tokens;
  paged (generate_ids_paged): the same with the KV cache in blocks of a pool allocated once (KVBlocks);
  full (Scheduler): continuous batching on the paged cache, sequences join and leave the running batch at every iteration.

Usage (from final/): python -m server.server build/libqwen3_model.so Qwen/Qwen3-0.6B "prompt" ["prompt" ...]
"""
import collections
import json
import sys
import time
from datetime import datetime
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
    "Qwen/Qwen3-30B-A3B": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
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
    def __init__(self, lib_path, model_name, log_steps=False, num_kv_blocks=0, rope_scaling=None, ep=None):
        # log_steps: print one line per generation step (prefill or decode, sequences still running, time of the step,
        # total time of the iteration, KV blocks and tokens / slots in use). num_kv_blocks: size of the block pool of the
        # paged and full modes (0: no pool). rope_scaling: the YaRN parameters (dict, the --rope-scaling JSON) or None for
        # plain RoPE; applied in every mode through model_lib.rope_args. ep: model_lib.Ep of an expert-parallel rank (final
        # Stage 9, Qwen3-30B-A3B over K GPUs; only the full mode's Scheduler uses it), None on one GPU.
        self.log_steps = log_steps
        self.pending_lines = []
        self.iteration_began = 0.0
        directory = checkpoint_dir(model_name)
        self.lib = model_lib.load(lib_path)
        self.config = json.loads((directory / "config.json").read_text())
        if rope_scaling:
            self.config["rope"] = model_lib.yarn(self.config["head_dim"], rope_scaling)
        generation_config = GenerationConfig.from_pretrained(directory)
        self.eos_token_ids = generation_config.eos_token_id
        self.pad_token_id = generation_config.pad_token_id
        self.tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left")
        # Weights go to the GPU under their state_dict names; torch only allocates and copies.
        self.weights = {}
        for path in sorted(directory.glob("*.safetensors")):
            self.weights.update(load_file(path, device="cuda"))
        # Qwen3-30B-A3B (final Stage 6): the experts of every MoE layer stacked once (model_lib.stack_experts); the model
        # kind comes from the checkpoint's config.json (num_experts), the rest of the server is the same.
        model_lib.stack_experts(self.weights, self.config, ep)
        # Return the per-expert tensors (and an EP rank's dropped experts) to the device, not torch's cache.
        torch.cuda.empty_cache()
        self.ep = ep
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

    def log_step(self, step, active, began, extra=""):
        """One line of the per-step log of a static batch: step 0 is the prefill."""
        self.log_line("prefill" if step == 0 else "decode", int(active.sum()), began, extra)

    def log_line(self, kind, seqs, began, extra=""):
        """One line of the per-step log: time = from began (inputs built, forward, logits on the host) to now. The line is
        printed at the start of the next iteration, with that iteration's total time (begin_iteration)."""
        if self.log_steps:
            self.pending_lines.append(f"step {kind} seqs {seqs} time {(time.perf_counter() - began) * 1e3:.2f} ms{extra}")

    def log_now(self, text):
        """A step-log line printed at once with the wall-clock time (the start and end of a prefill forward, which can
        take minutes on a long prompt)."""
        if self.log_steps:
            print(f"{datetime.now().strftime('%H:%M:%S.%f')[:-3]} {text}", flush=True)

    def begin_iteration(self):
        """Start of an iteration (a step of a static batch, one Scheduler.step): print the previous iteration's lines with
        its total time, from its start to now (`iter`; iter - time is the time spent outside the steps)."""
        if self.log_steps:
            now = time.perf_counter()
            self.end_iterations(now)
            self.iteration_began = now

    def end_iterations(self, now=None):
        """Print the pending lines (the last iteration before the engine waits), its total time ending at now."""
        if self.log_steps and self.pending_lines:
            now = time.perf_counter() if now is None else now
            for line in self.pending_lines:
                print(f"{line} iter {(now - self.iteration_began) * 1e3:.2f} ms", flush=True)
            self.pending_lines = []

    def kv_log(self, blocks, tokens, slots):
        """Log fields of the KV cache: blocks in use (paged, full; None for kv), tokens of running sequences stored, slots
        allocated (their ratio is the KV memory utilization)."""
        used = f" kv_blocks {blocks}" if blocks is not None else ""
        return f"{used} kv_tokens {tokens} kv_slots {slots}"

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
            self.begin_iteration()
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
        self.end_iterations()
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
        valid = attention_mask.sum(-1)
        k_caches, v_caches = model_lib.kv_cache(self.config, batch, max_len)
        mask = torch.zeros(batch, max_len, dtype=torch.long, device="cuda")
        mask[:, :prompt_len] = attention_mask.cuda()
        step_ids = input_ids.cuda()
        step_positions = position_ids_for(attention_mask).cuda()
        start = 0
        new_tokens = []
        for step in range(int(limits.max())):
            self.begin_iteration()
            began = time.perf_counter()
            if step > 0:
                mask[:, start] = 1
            logits = model_lib.forward_kv(self.lib, self.config, self.weights, k_caches, v_caches, step_ids, step_positions,
                                          mask, start)
            next_tokens = logits.argmax(-1).cpu()
            active = ~finished
            # Tokens of the running rows stored in the cache (prompt + step), out of batch * max_len allocated slots.
            self.log_step(step, active, began, self.kv_log(None, int((valid + step)[active].sum()), batch * max_len))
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
        self.end_iterations()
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
            self.begin_iteration()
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
            stored = sum(context[row] for row in rows if not finished[row])
            self.log_step(step, active, began, self.kv_log(blocks.used(), stored, blocks.used() * KV_BLOCK))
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
        self.end_iterations()
        return torch.stack(new_tokens, dim=1)

if __name__ == "__main__":
    server = Server(sys.argv[1], sys.argv[2])
    _, texts = server.generate(sys.argv[3:], 32)
    for prompt, text in zip(sys.argv[3:], texts):
        print(f"{prompt!r} -> {text!r}")


class Sequence:
    """One request of the full mode: prompt token ids, max_tokens, ignore_eos, and emit(token, finish_reason) called for
    every generated token (finish_reason None until the last one: "stop" at eos, "length" at max_tokens). While it runs:
    the generated tokens, its block table, the number of tokens stored in its blocks (context) and the blocks reserved
    for it at admission. With Scheduler(record_logits=True), logits holds the (vocab,) logits of every generated token."""

    def __init__(self, prompt_ids, max_tokens, ignore_eos, emit):
        self.prompt_ids = prompt_ids
        self.max_tokens = max_tokens
        self.ignore_eos = ignore_eos
        self.emit = emit
        self.tokens = []
        self.table = []
        self.context = 0
        self.reserved = blocks_for(len(prompt_ids) + max_tokens)
        self.logits = []


class Scheduler:
    """Continuous batching (iteration-level scheduling) on the paged KV cache of server (server.kv_blocks). One call of
    step() is one iteration:
      1. admission: waiting sequences in arrival order (FCFS) join while fewer than max_batch_size are running and the
         blocks not yet reserved by running sequences cover the next one's reservation (blocks_for(prompt + max_tokens));
         the first one that does not fit stops the admission (no preemption, no skipping);
      2. prefill: the newly admitted sequences in one left-padded batch (as in the paged mode), giving their first token;
      3. decode: every running sequence (including the ones just prefilled) one token, each at its own position and
         context through the block tables and seq_lens; a sequence takes a new block when it crosses a block boundary;
      4. a sequence that reached eos (unless ignore_eos) or max_tokens leaves after the step that produced the token,
         and its blocks are released at once.
    Every token is passed to its sequence's emit as soon as the step that computed it is done."""

    def __init__(self, server, max_batch_size, record_logits=False):
        self.server = server
        self.max_batch_size = max_batch_size
        self.record_logits = record_logits
        self.waiting = collections.deque()
        self.running = []

    def add(self, sequence):
        self.waiting.append(sequence)

    def idle(self):
        return not self.waiting and not self.running

    def step(self):
        self.server.begin_iteration()
        admitted = self.admit()
        if admitted:
            self.prefill(admitted)
        if self.running:
            self.decode()

    def admit(self):
        """Step 1 of an iteration (admission); returns the admitted sequences (taken from waiting)."""
        server = self.server
        blocks = server.kv_blocks
        admitted = []
        reserved = sum(seq.reserved for seq in self.running)
        while self.waiting and len(self.running) + len(admitted) < self.max_batch_size:
            if reserved + self.waiting[0].reserved > blocks.num_blocks:
                if server.log_steps:
                    print(f"admission: {len(admitted)} admitted; next request waits for KV blocks (needs "
                          f"{self.waiting[0].reserved}, {blocks.num_blocks - reserved} not reserved); "
                          f"{len(self.waiting)} waiting", flush=True)
                break
            reserved += self.waiting[0].reserved
            admitted.append(self.waiting.popleft())
        return admitted

    def prefill(self, admitted):
        """Prefill of the newly admitted sequences in one left-padded batch; they join the running batch unless their
        first token already ends them."""
        server = self.server
        blocks = server.kv_blocks
        began = time.perf_counter()
        width = max(len(seq.prompt_ids) for seq in admitted)
        input_ids = torch.tensor([[server.pad_token_id] * (width - len(seq.prompt_ids)) + seq.prompt_ids for seq in admitted])
        attention_mask = torch.tensor([[0] * (width - len(seq.prompt_ids)) + [1] * len(seq.prompt_ids) for seq in admitted])
        for seq in admitted:
            seq.table = [blocks.allocate() for _ in range(blocks_for(len(seq.prompt_ids)))]
            seq.context = len(seq.prompt_ids)
        server.log_now(f"prefill start seqs {len(admitted)} tokens {width}")
        logits = self.forward(admitted, input_ids, position_ids_for(attention_mask), attention_mask)
        server.log_now(f"prefill end seqs {len(admitted)} tokens {width} forward {(time.perf_counter() - began) * 1e3:.2f} ms")
        running_before = len(self.running)
        self.running += [seq for seq, finished in zip(admitted, self.emit(admitted, logits)) if not finished]
        server.log_line("prefill", len(admitted), began, self.kv_log() + f" running {running_before}")

    def decode(self):
        """One decode step of every running sequence."""
        server = self.server
        blocks = server.kv_blocks
        began = time.perf_counter()
        for seq in self.running:
            if seq.context == len(seq.table) * KV_BLOCK:
                seq.table.append(blocks.allocate())
        input_ids = torch.tensor([[seq.tokens[-1]] for seq in self.running])
        positions = torch.tensor([[seq.context] for seq in self.running])
        for seq in self.running:
            seq.context += 1
        logits = self.forward(self.running, input_ids, positions, torch.ones_like(input_ids))
        seqs = len(self.running)
        self.running = [seq for seq, finished in zip(self.running, self.emit(self.running, logits)) if not finished]
        server.log_line("decode", seqs, began, self.kv_log())

    def kv_log(self):
        """KV log fields after a step: blocks in use, tokens of the running sequences stored, slots of the used blocks."""
        used = self.server.kv_blocks.used()
        return self.server.kv_log(used, sum(seq.context for seq in self.running), used * KV_BLOCK)

    def forward(self, seqs, input_ids, positions, q_mask):
        """forward_paged over seqs (their block tables and contexts); returns the logits (len(seqs), vocab) on the GPU."""
        server = self.server
        width = max(len(seq.table) for seq in seqs)
        block_table = torch.tensor([seq.table + [-1] * (width - len(seq.table)) for seq in seqs], dtype=torch.int32)
        seq_lens = torch.tensor([seq.context for seq in seqs], dtype=torch.int32)
        logits = model_lib.forward_paged(server.lib, server.config, server.weights, server.kv_blocks.k_pools,
                                         server.kv_blocks.v_pools, input_ids.cuda(), positions.cuda(), q_mask.cuda(),
                                         block_table.cuda(), seq_lens.cuda(), server.ep)
        return logits

    def emit(self, seqs, logits):
        """Pass every sequence its next token (argmax of its row of logits); returns for each whether it is finished
        (its blocks are then released)."""
        tokens = logits.argmax(-1).tolist()
        finished = []
        for row, (seq, token) in enumerate(zip(seqs, tokens)):
            if self.record_logits:
                seq.logits.append(logits[row].float().cpu())
            seq.tokens.append(token)
            stopped = token in self.server.eos_token_ids and not seq.ignore_eos
            done = stopped or len(seq.tokens) == seq.max_tokens
            seq.emit(token, ("stop" if stopped else "length") if done else None)
            if done:
                self.server.kv_blocks.release(seq.table)
            finished.append(done)
        return finished
