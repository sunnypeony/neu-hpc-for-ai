"""Shared part of every run_<module>.py: read a module's test cases from the database, run them, compare, report."""
import torch
from safetensors.torch import load
from sqlalchemy import select
from sqlalchemy.orm import Session

import db


def load_sorted(data):
    """safetensors.torch.load returns tensors in hash order, which changes from run to run; sort them by name."""
    return dict(sorted(load(data).items()))


def run_tests(db_path, class_name, run_case, tol):
    """Call run_case(module_args, weights, inputs) on every test case of class_name and compare each output with
    |actual - expected| <= tol * (|expected| + mean|expected|). An output whose shape differs from the expected one fails
    (broadcasting would otherwise compare it). Prints one line per case and a summary; returns True iff all pass.
    Pad-row policy: when the case has a 2-d attention_mask, expected rows at pad positions (mask 0) are taken as 0.
    Under left padding a pad query has no valid key, so HF's output there is meaningless; requiring 0 rather than
    skipping those rows keeps NaN/Inf out of later modules, where 0 * NaN would still be NaN."""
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
            max_err = torch.tensor(0.0)
            for key in expected:
                e = expected[key].float()
                if "attention_mask" in inputs:
                    e[inputs["attention_mask"] == 0] = 0.0
                a = actual[key].float()
                if a.shape != e.shape:
                    print(f"case {case.id:3d}  output {key} has shape {tuple(a.shape)}, expected {tuple(e.shape)}")
                    ok = False
                    continue
                err = (a - e).abs()
                ok = ok and bool((err <= tol * (e.abs() + e.abs().mean())).all())
                max_err = torch.maximum(max_err, err.max())
            passed += ok
            total += 1
            overall_max_err = torch.maximum(overall_max_err, max_err)
            shapes = {name: tuple(t.shape) for name, t in inputs.items()}
            print(f"case {case.id:3d}  module {case.module_id}  args {module_args}  inputs {shapes}  "
                  f"{'PASS' if ok else 'FAIL'}  max_abs_err {max_err.item():.3e}")

    print(f"{class_name}: passed {passed} / {total}, max_abs_err {overall_max_err.item():.3e}, tolerance {tol} * (|expected| + mean|expected|)")
    return passed == total
