"""Shared by generate_moe_test.py, generate_decoder_layer_test.py and generate_model_test.py: Qwen3MoeSparseMoeBlock
weight initialization and the router near-tie check."""
import torch

# Router near ties. Our router logits (linear_kernel) and HF's (bf16 F.linear on the CPU) round fp32 sums of the same
# products; the two sums differ by about 1e-6 relative (summation order), far below half a bf16 ulp (2^-9 relative), so
# each rounded logit is within 1 bf16 ulp of the other implementation's. Softmax is monotonic, so the chosen experts can
# differ only where HF's top_k-th and (top_k + 1)-th logits are within 2 ulps; a token whose gap is at most
# ROUTER_MARGIN_ULPS = 2 ulps (of the larger magnitude) is a near tie and is not stored.
ROUTER_MARGIN_ULPS = 2


def bf16_ulp(x):
    """The bf16 ulp of every element of x (8 significant bits): 2^(e - 8) for x = m 2^e, 0.5 <= |m| < 1."""
    _, exponent = torch.frexp(x.float())
    return torch.ldexp(torch.ones_like(x, dtype=torch.float32), exponent - 8)


def near_ties(router_logits, top_k):
    """(tokens,) bool: the top_k-th and (top_k + 1)-th router logits of the token are within ROUTER_MARGIN_ULPS ulps."""
    top = router_logits.float().topk(top_k + 1, dim=-1).values
    kth = top[:, top_k - 1]
    next_ = top[:, top_k]
    return kth - next_ <= ROUTER_MARGIN_ULPS * bf16_ulp(torch.maximum(kth.abs(), next_.abs()))


def init_moe(block):
    """Random router and expert weights (Qwen3MoeExperts allocates them uninitialized and the router as zeros): router and
    gate_up with std 1 / sqrt(hidden) (router logits and gate / up outputs about N(0, 1) for N(0, 1) inputs), down with
    std 1 / sqrt(inter)."""
    num_experts, two_inter, hidden = block.experts.gate_up_proj.shape
    block.gate.weight.data = torch.randn(num_experts, hidden) * hidden ** -0.5
    block.experts.gate_up_proj.data = torch.randn(num_experts, two_inter, hidden) * hidden ** -0.5
    block.experts.down_proj.data = torch.randn(num_experts, hidden, two_inter // 2) * (two_inter // 2) ** -0.5


def router_logits_hook(block, store):
    """Register a forward hook on block.gate that appends its router logits to store."""
    return block.gate.register_forward_hook(lambda module, args, output: store.append(output[0].detach()))


# The MoE configuration of the decoder layer and model tests (small, Qwen3-30B-A3B's structure): head_dim 64, groups 2,
# 8 experts / top 2 with renormalization; hidden and moe_intermediate_size multiples of 16 (kernels/moe.cuh).
MOE_LAYER_ARGS = {"hidden_size": 192, "intermediate_size": 320, "moe_intermediate_size": 48, "num_experts": 8,
                  "num_experts_per_tok": 2, "norm_topk_prob": True, "num_attention_heads": 4, "num_key_value_heads": 2,
                  "head_dim": 64, "rope_theta": 1e4}
# (seq_len, valid lengths): shorter than attention_inputs.MASKS, so that a case without router near ties is drawn in a
# few tries (each valid token of each MoE layer is a near tie with probability about 0.02 at 8 experts / top 2).
MOE_MASKS = [(1, [1]), (19, [19, 7, 1]), (37, [37, 37]), (40, [40, 25])]
MAX_DRAWS = 200


def draw_without_near_ties(blocks, top_k, valid, draw):
    """Call draw() (it draws a case and runs the HF module, returning its output) until no valid token (valid: (batch,
    seq_len) bool) of any MoE block of blocks is a router near tie; returns (output, number of draws)."""
    for draws in range(1, MAX_DRAWS + 1):
        logits = []
        hooks = [router_logits_hook(block, logits) for block in blocks]
        output = draw()
        for hook in hooks:
            hook.remove()
        if not any(near_ties(l, top_k)[valid.reshape(-1)].any() for l in logits):
            return output, draws
    raise RuntimeError(f"no case without router near ties in {MAX_DRAWS} draws")
