"""Shared by generate_kv_attention_test.py and generate_paged_attention_test.py: the Qwen3Attention configurations, the
(cached_len, q_len, row lengths) cases and the HF reference with a KV cache (HF DynamicCache, two forwards per case)."""
import torch
from transformers import DynamicCache, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RotaryEmbedding

from tests.attention_inputs import additive_mask, cached_additive_mask, padding_mask, position_ids_for, scale_pad

# The two Qwen3Attention configurations of generate_attention_test.py: Qwen3-4B, and a small configuration with
# hidden_size != q heads * head_dim and groups = 2.
MODULE_ARGS = [
    {"hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rope_theta": 1e6},
    {"hidden_size": 200, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "rope_theta": 1e4},
]
COMMON_MODULE_ARGS = {"rms_norm_eps": 1e-6, "attention_bias": False, "use_sliding_window": False, "layer_idx": 0}
# (cached_len, q_len, valid length of each row over kv_len = cached_len + q_len); rows are left padded, the padding is in
# the cached part. Decode (q_len 1) after short, padded and > 3 KV tiles caches, including a row whose cached part is all
# padding (valid length 1); q_len > 1 after exactly one KV tile; a row with an all-padding cache and q_len 37;
# q_len 70 > one query tile after 250 cached; q_len = cached_len with three different paddings.
KV_CASES = [(7, 1, [8]), (36, 1, [37, 20]), (199, 1, [200, 60, 1]), (64, 5, [69, 30]), (150, 37, [187, 37]),
            (250, 70, [320, 100]), (19, 19, [38, 25, 19])]
# Extra cases of the paged test only (paged_cases, own random generator, so the KV_CASES draws stay as they are):
# decode whose new token is the first slot of a new 64-token block (contexts 64 and 128); prefills (cached_len 0, the
# padding is in the queries) of 100 tokens, of 130 / 20 (row 1: query block 0 is left padding only), 64 / 63, and
# 193 / 129 / 5 (q_len 193 is 3 blocks + 1 row; row 2: blocks 0-2 are padding only).
PAGED_CASES = [(64, 1, [65, 33]), (128, 1, [129]), (0, 100, [100]), (0, 130, [130, 20]), (0, 64, [64, 63]),
               (0, 193, [193, 129, 5])]


def kv_modules():
    """For every configuration: (module args, Qwen3Config, bf16 Qwen3Attention with random weights, cases). Each case is a dict:
    hidden_states and position_ids of the second forward (batch, q_len, ...), attention_mask (batch, kv_len), past_key /
    past_value (batch, kv_heads, cached_len, head_dim, HF's cache after the first forward: K after k_norm and RoPE),
    and HF's outputs: out (batch, q_len, hidden), key / value (batch, kv_heads, q_len, head_dim, the new cache entries).
    The random draws are in a fixed order, so the same torch seed gives the same modules and cases."""
    modules = []
    for sizes in MODULE_ARGS:
        args = sizes | COMMON_MODULE_ARGS
        config_args = {name: value for name, value in args.items() if name != "layer_idx"}
        config = Qwen3Config(**config_args, attn_implementation="eager")
        attention = Qwen3Attention(config, layer_idx=args["layer_idx"])
        attention.q_norm.weight.data = torch.randn(args["head_dim"])
        attention.k_norm.weight.data = torch.randn(args["head_dim"])
        attention = attention.to(torch.bfloat16)
        cases = [kv_case(args, config, attention, *case) for case in KV_CASES]
        modules.append((args, config, attention, cases))
    return modules


def paged_cases(args, config, attention):
    """The PAGED_CASES of one configuration of kv_modules, drawn from their own generator."""
    generator = torch.Generator().manual_seed(2)
    return [kv_case(args, config, attention, *case, generator=generator) for case in PAGED_CASES]


def kv_case(args, config, attention, cached_len, q_len, lengths, generator=None):
    """One case (see kv_modules): HF forwards over the cached part (if any) and the q_len new tokens."""
    rope = Qwen3RotaryEmbedding(config)
    batch = len(lengths)
    attention_mask = padding_mask(cached_len + q_len, lengths)
    position_ids = position_ids_for(attention_mask)
    hidden_states = scale_pad(torch.randn(batch, cached_len + q_len, args["hidden_size"], generator=generator), attention_mask, 1)
    cache = DynamicCache(config=config)
    with torch.no_grad():
        if cached_len:
            first = hidden_states[:, :cached_len]
            attention(first, rope(first, position_ids[:, :cached_len]), additive_mask(attention_mask[:, :cached_len]),
                      past_key_values=cache)
            past_key = cache.layers[args["layer_idx"]].keys.clone()
            past_value = cache.layers[args["layer_idx"]].values.clone()
        else:
            past_key = torch.zeros(batch, args["num_key_value_heads"], 0, args["head_dim"], dtype=torch.bfloat16)
            past_value = past_key.clone()
        second = hidden_states[:, cached_len:]
        out, _ = attention(second, rope(second, position_ids[:, cached_len:]),
                           cached_additive_mask(attention_mask, q_len), past_key_values=cache)
    return {"hidden_states": second.contiguous(), "position_ids": position_ids[:, cached_len:].contiguous(),
            "attention_mask": attention_mask, "past_key": past_key, "past_value": past_value, "out": out,
            "key": cache.layers[args["layer_idx"]].keys[:, :, cached_len:].contiguous(),
            "value": cache.layers[args["layer_idx"]].values[:, :, cached_len:].contiguous()}
