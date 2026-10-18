"""Shared part of every run_<module>.py: read a module's test cases from the database, run them, compare, report."""
import sys

from safetensors.torch import load
from sqlalchemy import select
from sqlalchemy.orm import Session

import db


def run_tests(db_path, class_name, run_case, tol):
    """Call run_case(module_args, weights, inputs) on every test case of class_name and compare each output with
    |actual - expected| <= tol * (|expected| + mean|expected|). Prints one line per case and a summary; exits 0 iff all pass."""
    engine = db.connect(db_path)
    passed = 0
    total = 0
    overall_max_err = 0.0
    with Session(engine) as session:
        cases = session.scalars(select(db.TestCase).join(db.Module).where(db.Module.class_name == class_name).order_by(db.TestCase.id))
        for case in cases:
            module_args = {arg.name: arg.value for arg in case.module.args}
            inputs = load(case.inputs)
            expected = load(case.outputs)
            actual = run_case(module_args, load(case.module.weights), inputs)
            ok = True
            max_err = 0.0
            for key in expected:
                e = expected[key].float()
                a = actual[key].float()
                err = (a - e).abs()
                ok = ok and bool((err <= tol * (e.abs() + e.abs().mean())).all())
                max_err = max(max_err, err.max().item())
            passed += ok
            total += 1
            overall_max_err = max(overall_max_err, max_err)
            shapes = {name: tuple(t.shape) for name, t in inputs.items()}
            print(f"case {case.id:3d}  module {case.module_id}  args {module_args}  inputs {shapes}  "
                  f"{'PASS' if ok else 'FAIL'}  max_abs_err {max_err:.3e}")

    print(f"passed {passed} / {total}, max_abs_err {overall_max_err:.3e}, tolerance {tol} * (|expected| + mean|expected|)")
    sys.exit(0 if passed == total else 1)
