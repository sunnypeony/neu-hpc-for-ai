"""Minimal inference server around the CUDA Tile Qwen3ForCausalLM forward (qwen3_model.cu): load a real checkpoint and its
tokenizer, generate greedily without a KV cache (the full sequence is recomputed for every new token), decode to text.

Usage (from week7_qwen3_4B_cuTile/): python -m server.server build/libqwen3_model.so Qwen/Qwen3-0.6B "prompt" ["prompt" ...]
"""
import json
import sys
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


def until_eos(tokens, eos_token_ids):
    """The tokens up to and including the first eos."""
    for i, token in enumerate(tokens):
        if token in eos_token_ids:
            return tokens[:i + 1]
    return tokens


class Server:
    def __init__(self, lib_path, model_name):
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

    def encode(self, prompts):
        """Left-padded input_ids and attention_mask (batch, seq_len) int64."""
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True)
        return encoded["input_ids"], encoded["attention_mask"]

    def forward(self, input_ids, attention_mask, position_ids):
        """Logits (batch, seq_len, vocab) bf16 on the GPU for every position."""
        return model_lib.forward(self.lib, self.config, self.weights, input_ids.cuda(), position_ids.cuda(), attention_mask.cuda())

    def generate(self, prompts, max_new_tokens):
        """Encode the prompts, generate, decode. Returns the new token ids (batch, steps) and the texts (each cut after its
        first eos)."""
        input_ids, attention_mask = self.encode(prompts)
        new_tokens = self.generate_ids(input_ids, attention_mask, max_new_tokens, self.eos_token_ids)
        texts = [self.tokenizer.decode(until_eos(row, self.eos_token_ids), skip_special_tokens=True) for row in new_tokens.tolist()]
        return new_tokens, texts

    def generate_ids(self, input_ids, attention_mask, max_new_tokens, eos_token_ids):
        """Greedy generation as HF generate(do_sample=False) does it: position ids from the left-padded attention_mask;
        every step appends one token, a 1 to the mask and last position + 1; a finished sequence gets pad tokens; stop when
        every sequence has produced one of eos_token_ids (none: never) or after max_new_tokens. Returns the new token ids
        (batch, steps)."""
        position_ids = position_ids_for(attention_mask)
        prompt_len = input_ids.shape[1]
        eos = torch.tensor(eos_token_ids, dtype=torch.long)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool)
        for _ in range(max_new_tokens):
            logits = self.forward(input_ids, attention_mask, position_ids)
            next_tokens = logits[:, -1].argmax(-1).cpu()
            next_tokens = torch.where(finished, self.pad_token_id, next_tokens)
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_tokens[:, None])], dim=-1)
            position_ids = torch.cat([position_ids, position_ids[:, -1:] + 1], dim=-1)
            finished = finished | torch.isin(next_tokens, eos)
            if finished.all():
                break
        return input_ids[:, prompt_len:]


if __name__ == "__main__":
    server = Server(sys.argv[1], sys.argv[2])
    _, texts = server.generate(sys.argv[3:], 32)
    for prompt, text in zip(sys.argv[3:], texts):
        print(f"{prompt!r} -> {text!r}")
