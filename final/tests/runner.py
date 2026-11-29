"""Shared part of every run_<module>.py: read a module's test cases from the database, run them, compare, report."""
import torch
from safetensors.torch import load
from sqlalchemy import select
from sqlalchemy.orm import Session

from schema import db


def load_sorted(data):
    """safetensors.torch.load returns tensors in hash order, which changes from run to run; sort them by name."""
    return dict(sorted(load(data).items()))


def worst_ratio(actual, expected):
    """Largest |actual - expected| / (|expected| + mean|expected|), the error measure the tolerance applies to."""
    err = (actual - expected).abs()
    return (err / (expected.abs() + expected.abs().mean())).max()


def run_tests(db_path, class_name, run_case, tol):
    """Call run_case(module_args, weights, inputs) on every test case of class_name and compare each output with
    |actual - expected| <= tol * (|expected| + mean|expected|). An output whose shape differs from the expected one fails
    (broadcasting would otherwise compare it). Prints one line per case and a summary; returns True iff all pass.
    Pad-row policy, when the case has a 2-d attention_mask (pad positions have mask 0):
    - attention classes: expected pad rows are taken as 0. Under left padding a pad query has no valid key, so HF's
      output there is meaningless; requiring 0 keeps NaN/Inf out of later modules, where 0 * NaN would still be NaN.
    - Qwen3DecoderLayer, Qwen3ForCausalLM and their MoE versions Qwen3MoeDecoderLayer, Qwen3MoeForCausalLM: pad rows
      are not compared (after the residual and the MLP they are no longer 0,
      and HF's values there are meaningless), but the whole output, pad rows included, must be finite: in the next layer's
      attention a masked key has p = 0, and 0 * NaN in its v would still be NaN. A case that fails for a non-finite pad
      row is marked "non-finite in pad rows".
    - Qwen3Attention+cache: no pad-row policy. Its attention_mask covers the kv_len cache slots, not the output rows, and
      the padding is in the cached part, so every new token (output row, new K/V slot) is valid and compared.
    - Qwen3Attention+paged: q_mask marks the valid new tokens (0 for the left padding of a prefill). Output "0": expected
      pad rows are taken as 0 (a pad query sees no key); "key" / "value" (batch, kv_heads, q_len, head_dim): pad tokens
      are not stored in the pool, so only the valid tokens are compared."""
    engine = db.connect(db_path)
    passed = 0
    total = 0
    # torch.maximum propagates NaN; Python's max(0.0, nan) returns 0.0 and would hide it.
    overall_max_err = torch.tensor(0.0)
    with Session(engine) as session:
        cases = session.scalars(select(db.TestCase).join(db.Module).where(db.Module.class_name == class_name).order_by(db.TestCase.id))
        for case in cases:
            module_args = {arg.name: arg.value for arg in case.module.args}
            inputs = load_sorted(case.inputs)
            expected = load_sorted(case.outputs)
            actual = run_case(module_args, load_sorted(case.module.weights), inputs)
            ok = True
            note = ""
            max_err = torch.tensor(0.0)
            for key in expected:
                e = expected[key].float()
                a = actual[key].float()
                if a.shape != e.shape:
                    print(f"case {case.id:3d}  output {key} has shape {tuple(a.shape)}, expected {tuple(e.shape)}")
                    ok = False
                    continue
                if class_name == "Qwen3Attention+paged":
                    valid = inputs["q_mask"] != 0
                    if key == "0":
                        e[~valid] = 0.0
                    else:
                        a = a.transpose(1, 2)[valid]
                        e = e.transpose(1, 2)[valid]
                elif "attention_mask" in inputs and class_name != "Qwen3Attention+cache":
                    valid = inputs["attention_mask"] != 0
                    if class_name in ("Qwen3DecoderLayer", "Qwen3ForCausalLM", "Qwen3MoeDecoderLayer",
                                      "Qwen3MoeForCausalLM"):
                        # A NaN or Inf in a valid row fails the comparison below and shows in max_abs_err.
                        if not a[~valid].isfinite().all():
                            ok = False
                            note = "  non-finite in pad rows"
                        a = a[valid]
                        e = e[valid]
                    else:
                        e[~valid] = 0.0
                err = (a - e).abs()
                ok = ok and bool(worst_ratio(a, e) <= tol)
                max_err = torch.maximum(max_err, err.max())
            passed += ok
            total += 1
            overall_max_err = torch.maximum(overall_max_err, max_err)
            shapes = {name: tuple(t.shape) for name, t in inputs.items()}
            print(f"case {case.id:3d}  module {case.module_id}  args {module_args}  inputs {shapes}  "
                  f"{'PASS' if ok else 'FAIL'}  max_abs_err {max_err.item():.3e}{note}")

    print(f"{class_name}: passed {passed} / {total}, max_abs_err {overall_max_err.item():.3e}, tolerance {tol} * (|expected| + mean|expected|)")
    return passed == total
