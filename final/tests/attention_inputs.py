"""Padded attention inputs shared by generate_attention_test.py and generate_decoder_layer_test.py: the (seq_len, lengths)
cases, the 2-d padding mask that is stored, and the 4-d mask and position ids built from it to call HF."""
import torch

# (seq_len, valid length of each row) for every module; rows are left padded up to seq_len.
# A single token; no padding; different valid lengths including 1; seq_len 300 > 4 KV tiles of 64 and not a multiple of 64;
# 140 pad tokens, so the first two KV tiles of the short row are all padding (online softmax starts on fully masked tiles).
MASKS = [(1, [1]), (37, [37, 37]), (19, [19, 7, 1]), (300, [300, 251]), (200, [200, 60])]
# Pad positions of k and v (of hidden_states for Qwen3Attention and Qwen3DecoderLayer) are scaled up, so a missing padding mask shows clearly.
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


def cached_additive_mask(attention_mask, q_len):
    """4-d mask (batch, 1, q_len, kv_len) passed to HF for q_len new queries after kv_len - q_len cached tokens: query i
    (slot kv_len - q_len + i) may see key slot j when j <= kv_len - q_len + i and slot j is valid."""
    kv_len = attention_mask.shape[1]
    causal = torch.ones(kv_len, kv_len, dtype=torch.bool).tril()[kv_len - q_len:]
    allowed = causal[None, None, :, :] & attention_mask.bool()[:, None, None, :]
    zero = torch.tensor(0.0, dtype=torch.bfloat16)
    minimum = torch.tensor(torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
    return torch.where(allowed, zero, minimum)
