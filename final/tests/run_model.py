"""Run the CUDA Tile Qwen3ForCausalLM forward on every Qwen3ForCausalLM test case in the database and compare the logits
with the stored ones.

Usage (from final/): python -m tests.run_model build/model_test.db build/libqwen3_model.so
"""
import sys

from server import model_lib
from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)) over valid rows; pad rows are not
# compared but must be finite (runner.py).
# Three decoder layers, the final norm and lm_head, with the bf16 roundings between kernels. CPU replay of the CUDA
# numerics over all cases, worst ratios: replay vs HF 2^-3.10 (small configuration, 2x200 case); HF vs unrounded fp32
# 2^-3.33 and replay vs fp32 2^-3.82, so the replay is no further from fp32 than HF is. 2^-3 would leave only 1.08x
# margin; TOL = 2^-2 leaves about 2.2x. The wrong-implementation checks (every layer with layer 0's weights, no final
# norm) give a smallest ratio of 11.9x TOL.
TOL = 2.0 ** -2
# Qwen3MoeForCausalLM (final Stage 6): TOL_MOE, derivation in PROGRESS.md (Stage 6 output).
TOL_MOE = 2.0 ** -2

lib = model_lib.load(sys.argv[2])


def run_case(module_args, weights, inputs):
    """Move tensors to the GPU and call the CUDA implementation."""
    w = {name: t.cuda() for name, t in weights.items()}
    # Qwen3MoeForCausalLM: mlp_only_layers is stored as text ("1,3"; generate_model_test.py).
    if "mlp_only_layers" in module_args:
        text = str(module_args["mlp_only_layers"])
        module_args = module_args | {"mlp_only_layers": [int(i) for i in text.split(",") if i]}
    input_ids = inputs["input_ids"].cuda()
    positions = inputs["position_ids"].cuda()
    mask = inputs["attention_mask"].cuda()
    logits = model_lib.forward(lib, module_args, w, input_ids, positions, mask)
    return {"logits": logits.cpu()}


dense_ok = run_tests(sys.argv[1], "Qwen3ForCausalLM", run_case, TOL)
moe_ok = run_tests(sys.argv[1], "Qwen3MoeForCausalLM", run_case, TOL_MOE)
sys.exit(0 if dense_ok and moe_ok else 1)
