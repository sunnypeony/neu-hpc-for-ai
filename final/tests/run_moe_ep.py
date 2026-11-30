"""Run the expert-parallel Qwen3MoeSparseMoeBlock (kernels/moe_ep.cuh, final Stage 9) on every Qwen3MoeSparseMoeBlock test
case of the MoE database (tests/generate_moe_test.py) with K ranks, one process per GPU: the tokens of each case are split
over the ranks unevenly (split below; every other case gives the last rank no tokens), each rank holds its slice of the
experts (rank r: experts [model_lib.ep_first_expert(r), ep_first_expert(r + 1)), ranges differing by at most one) and computes the outputs of its own tokens with the NCCL exchanges;
rank 0 gathers the outputs (through files in the exchange directory) and compares them with HF's expected outputs with
tests/run_moe.py's TOL. Rank 0 creates the NCCL id and writes it to the exchange directory.

Usage (from final/, one process per rank, CUDA_VISIBLE_DEVICES=<rank>):
    python -m tests.run_moe_ep build/moe_test.db build/libqwen3_moe_ep.so <K> <rank> <exchange directory>
The exit status of rank 0 is the result.
"""
import ctypes
import sys
import time
from pathlib import Path

import torch
from sqlalchemy import select
from sqlalchemy.orm import Session

from schema import db
from server.model_lib import ep_first_expert
from tests.runner import load_sorted, run_tests

TOL = 2.0 ** -3  # tests/run_moe.py TOL (the same comparison, derivation there)

ranks = int(sys.argv[3])
rank = int(sys.argv[4])
exchange = Path(sys.argv[5])
lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_moe_ep.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int, ctypes.c_longlong] + [ctypes.c_int] * 7
lib.qwen3_moe_ep.restype = ctypes.c_int
lib.qwen3_ep_unique_id.argtypes = [ctypes.c_void_p]
lib.qwen3_ep_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
lib.qwen3_ep_init.restype = ctypes.c_int
for name, count in (("qwen3_moe_ws_i32", 3), ("qwen3_moe_ws_bf16", 5)):
    getattr(lib, name).argtypes = [ctypes.c_int] * count
    getattr(lib, name).restype = ctypes.c_longlong
lib.qwen3_moe_ep_i32.argtypes = [ctypes.c_longlong, ctypes.c_int]
lib.qwen3_moe_ep_i32.restype = ctypes.c_longlong
lib.qwen3_moe_ep_bf16.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int]
lib.qwen3_moe_ep_bf16.restype = ctypes.c_longlong

id_file = exchange / "nccl_id"
unique_id = ctypes.create_string_buffer(128)
if rank == 0:
    lib.qwen3_ep_unique_id(unique_id)
    (exchange / "nccl_id.tmp").write_bytes(unique_id.raw)
    (exchange / "nccl_id.tmp").rename(id_file)
else:
    while not id_file.exists():
        time.sleep(0.1)
    unique_id = ctypes.create_string_buffer(id_file.read_bytes(), 128)
comm = ctypes.c_void_p()
assert lib.qwen3_ep_init(unique_id, ranks, rank, ctypes.byref(comm)) == 0


def split(tokens, case_id):
    """Token counts per rank: weights 1, 2, .., K for even case ids; K - 1, .., 1, 0 for odd ones (the last rank gets no
    tokens); the remainder goes to rank 0."""
    weights = list(range(1, ranks + 1)) if case_id % 2 == 0 else list(range(ranks - 1, 0, -1)) + [0]
    counts = [tokens * w // sum(weights) for w in weights]
    counts[0] += tokens - sum(counts)
    return counts


def run_rank(case_id, module_args, weights, x):
    """This rank's part of a case: its tokens through the expert-parallel block; returns its (tokens, hidden) output."""
    hidden = module_args["hidden_size"]
    inter = module_args["moe_intermediate_size"]
    experts = module_args["num_experts"]
    top_k = module_args["num_experts_per_tok"]
    first = ep_first_expert(experts, ranks, rank)
    x = x.reshape(-1, hidden)
    counts = split(x.shape[0], case_id)
    start = sum(counts[:rank])
    mine = x[start:start + counts[rank]].cuda().contiguous()
    tokens = mine.shape[0]
    slice_ = slice(first, ep_first_expert(experts, ranks, rank + 1))
    router = weights["gate.weight"].cuda()
    gate_up = weights["experts.gate_up_proj"][slice_].contiguous().cuda()
    down = weights["experts.down_proj"][slice_].contiguous().cuda()
    rows = ranks * max(counts) * top_k
    ws_i32 = torch.empty(lib.qwen3_moe_ws_i32(tokens, experts, top_k), dtype=torch.int32, device="cuda")
    ws_bf16 = torch.empty(max(lib.qwen3_moe_ws_bf16(tokens, experts, top_k, hidden, inter), 8), dtype=torch.bfloat16,
                          device="cuda")
    ep_i32 = torch.empty(lib.qwen3_moe_ep_i32(rows, experts), dtype=torch.int32, device="cuda")
    ep_bf16 = torch.empty(lib.qwen3_moe_ep_bf16(rows, hidden, inter), dtype=torch.bfloat16, device="cuda")
    out = torch.empty(max(tokens, 1), hidden, dtype=torch.bfloat16, device="cuda")
    x_ptr = mine.data_ptr() if tokens else out.data_ptr()
    err = lib.qwen3_moe_ep(x_ptr, router.data_ptr(), gate_up.data_ptr(), down.data_ptr(), out.data_ptr(),
                           ws_i32.data_ptr(), ws_bf16.data_ptr(), ep_i32.data_ptr(), ep_bf16.data_ptr(), comm, tokens, rows,
                           hidden, inter, experts, top_k, int(module_args["norm_topk_prob"]), ranks, rank)
    assert err == 0, f"CUDA error {err}"
    return out[:tokens].cpu()


cases = []
with Session(db.connect(sys.argv[1])) as session:
    for case in session.scalars(select(db.TestCase).join(db.Module).where(db.Module.class_name == "Qwen3MoeSparseMoeBlock")
                                .order_by(db.TestCase.id)):
        cases.append(case.id)

if rank != 0:
    with Session(db.connect(sys.argv[1])) as session:
        for case_id in cases:
            case = session.get(db.TestCase, case_id)
            module_args = {arg.name: arg.value for arg in case.module.args}
            out = run_rank(case_id, module_args, load_sorted(case.module.weights), load_sorted(case.inputs)["x"])
            torch.save(out, exchange / f"out_{case_id}_{rank}.pt")
    sys.exit(0)

order = iter(cases)


def run_case(module_args, weights, inputs):
    """Rank 0: its own part, then the other ranks' outputs (files), in token order."""
    case_id = next(order)
    parts = [run_rank(case_id, module_args, weights, inputs["x"])]
    for r in range(1, ranks):
        path = exchange / f"out_{case_id}_{r}.pt"
        while not path.exists():
            time.sleep(0.05)
        time.sleep(0.2)
        parts.append(torch.load(path))
    print(f"  case {case_id}: tokens per rank {[p.shape[0] for p in parts]}")
    return {"0": torch.cat(parts).reshape(inputs["x"].shape)}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3MoeSparseMoeBlock", run_case, TOL) else 1)
