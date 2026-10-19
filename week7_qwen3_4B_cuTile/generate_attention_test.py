"""Generate attention test cases at two levels and store them in SQLite:
  eager_attention_forward: the fused attention alone (inputs query, key, value, attention_mask);
  Qwen3Attention: the whole module (inputs hidden_states, position_ids, attention_mask), random bf16 weights.

Usage: python generate_attention_test.py attention_test.db
"""
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RotaryEmbedding, eager_attention_forward

import db

# eager_attention_forward: (q heads, kv heads, head_dim) of Qwen3-4B, Qwen3-0.6B, and a groups=1 configuration.
CORE_SIZES = [(32, 8, 128), (16, 8, 128), (4, 4, 64)]
# Qwen3Attention: Qwen3-4B, and a small configuration with hidden_size != q heads * head_dim and groups = 2.
MODULE_ARGS = [
    {"hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rope_theta": 1e6},
    {"hidden_size": 200, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "rope_theta": 1e4},
]
# Every scalar the module computation uses besides the sizes above (all layers global attention, default RoPE).
COMMON_MODULE_ARGS = {"rms_norm_eps": 1e-6, "attention_bias": False, "use_sliding_window": False, "layer_idx": 0}
# (seq_len, valid length of each row) for every module; rows are left padded up to seq_len.
# A single token; no padding; different valid lengths including 1; seq_len 300 > 4 KV tiles of 64 and not a multiple of 64;
# 140 pad tokens, so the first two KV tiles of the short row are all padding (online softmax starts on fully masked tiles).
MASKS = [(1, [1]), (37, [37, 37]), (19, [19, 7, 1]), (300, [300, 251]), (200, [200, 60])]
# Pad positions of k and v (of hidden_states for Qwen3Attention) are scaled up, so a missing padding mask shows clearly.
PAD_SCALE = 100.0


def padding_mask(seq_len, lengths):
    """2-d attention_mask (batch, seq_len), 1 for valid tokens and 0 for left padding."""
    mask = torch.zeros(len(lengths), seq_len, dtype=torch.int64)
    for row, length in enumerate(lengths):
        mask[row, seq_len - length:] = 1
    return mask


def additive_mask(attention_mask):
    """4-d mask (batch, 1, seq_len, seq_len) passed to HF: 0 where key j <= query i and key j is valid, else the bf16
    minimum (as transformers.masking_utils.eager_mask builds it)."""
    seq_len = attention_mask.shape[1]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool).tril()
    allowed = causal[None, None, :, :] & attention_mask.bool()[:, None, None, :]
    zero = torch.tensor(0.0, dtype=torch.bfloat16)
    minimum = torch.tensor(torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
    return torch.where(allowed, zero, minimum)


def scale_pad(x, attention_mask, seq_dim):
    """Multiply the pad positions of x by PAD_SCALE; seq_dim is the sequence dimension of x."""
    shape = [1] * x.dim()
    shape[0] = attention_mask.shape[0]
    shape[seq_dim] = attention_mask.shape[1]
    factor = torch.where(attention_mask == 0, PAD_SCALE, 1.0).reshape(shape)
    return (x.float() * factor).to(torch.bfloat16)


def position_ids_for(attention_mask):
    """Left-padding position ids as in transformers GenerationMixin._prepare_position_ids_for_generation."""
    position_ids = attention_mask.long().cumsum(-1) - 1
    return position_ids.masked_fill(attention_mask == 0, 0)


torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for num_heads, num_kv_heads, head_dim in CORE_SIZES:
        # dropout is fixed to 0 by the runner, so it is not stored.
        args = {"num_key_value_groups": num_heads // num_kv_heads, "scaling": head_dim ** -0.5}
        fake_module = SimpleNamespace(num_key_value_groups=args["num_key_value_groups"], training=False)

        module = db.Module(class_name="eager_attention_forward", weights=save({}))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for seq_len, lengths in MASKS:
            batch = len(lengths)
            attention_mask = padding_mask(seq_len, lengths)
            query = torch.randn(batch, num_heads, seq_len, head_dim).to(torch.bfloat16)
            key = scale_pad(torch.randn(batch, num_kv_heads, seq_len, head_dim), attention_mask, 2)
            value = scale_pad(torch.randn(batch, num_kv_heads, seq_len, head_dim), attention_mask, 2)
            attn_output, attn_weights = eager_attention_forward(fake_module, query, key, value, additive_mask(attention_mask),
                                                                scaling=args["scaling"], dropout=0.0)
            inputs = {"query": query, "key": key, "value": value, "attention_mask": attention_mask}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"0": attn_output})))
            num_cases += 1

        session.add(module)

    for sizes in MODULE_ARGS:
        args = sizes | COMMON_MODULE_ARGS
        config_args = {name: value for name, value in args.items() if name != "layer_idx"}
        config = Qwen3Config(**config_args, attn_implementation="eager")
        attention = Qwen3Attention(config, layer_idx=args["layer_idx"])
        # Random norm weights instead of the default all-ones, so that multiplying by them is tested.
        attention.q_norm.weight.data = torch.randn(args["head_dim"])
        attention.k_norm.weight.data = torch.randn(args["head_dim"])
        attention = attention.to(torch.bfloat16)
        rope = Qwen3RotaryEmbedding(config)

        module = db.Module(class_name="Qwen3Attention", weights=save(attention.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for seq_len, lengths in MASKS:
            batch = len(lengths)
            attention_mask = padding_mask(seq_len, lengths)
            position_ids = position_ids_for(attention_mask)
            hidden_states = scale_pad(torch.randn(batch, seq_len, args["hidden_size"]), attention_mask, 1)
            with torch.no_grad():
                position_embeddings = rope(hidden_states, position_ids)
                attn_output, attn_weights = attention(hidden_states, position_embeddings, additive_mask(attention_mask))
            inputs = {"hidden_states": hidden_states, "position_ids": position_ids, "attention_mask": attention_mask}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"0": attn_output})))
            num_cases += 1

        session.add(module)
    session.commit()

print(f"wrote {len(CORE_SIZES) + len(MODULE_ARGS)} modules, {num_cases} cases to {sys.argv[1]}")
