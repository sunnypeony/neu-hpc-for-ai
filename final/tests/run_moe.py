"""Run the CUDA Tile Qwen3MoeSparseMoeBlock on every test case in the database and compare with the stored outputs.

Usage (from final/): python -m tests.run_moe build/moe_test.db build/libqwen3_moe.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)).
TOL = 2.0 ** -4

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_moe.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6
lib.qwen3_moe.restype = ctypes.c_int
lib.qwen3_moe_ws_i32.argtypes = [ctypes.c_int] * 3
lib.qwen3_moe_ws_i32.restype = ctypes.c_longlong
lib.qwen3_moe_ws_bf16.argtypes = [ctypes.c_int] * 5
lib.qwen3_moe_ws_bf16.restype = ctypes.c_longlong


def run_case(module_args, weights, inputs):
    """Every token of x through the block (the block has no mask; pad tokens are computed like the others)."""
    hidden = module_args["hidden_size"]
    inter = module_args["moe_intermediate_size"]
    experts = module_args["num_experts"]
    top_k = module_args["num_experts_per_tok"]
    w = {name: t.cuda() for name, t in weights.items()}
    x = inputs["x"].cuda()
    tokens = x.numel() // hidden
    ws_i32 = torch.empty(lib.qwen3_moe_ws_i32(tokens, experts, top_k), dtype=torch.int32, device="cuda")
    ws_bf16 = torch.empty(lib.qwen3_moe_ws_bf16(tokens, experts, top_k, hidden, inter), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    err = lib.qwen3_moe(x.data_ptr(), w["gate.weight"].data_ptr(), w["experts.gate_up_proj"].data_ptr(),
                        w["experts.down_proj"].data_ptr(), out.data_ptr(), ws_i32.data_ptr(), ws_bf16.data_ptr(),
                        tokens, hidden, inter, experts, top_k, int(module_args["norm_topk_prob"]))
    assert err == 0, f"CUDA error {err}"
    return {"0": out.cpu()}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3MoeSparseMoeBlock", run_case, TOL) else 1)
