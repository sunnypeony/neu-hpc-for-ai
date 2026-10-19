"""Minimal check that schema.sql and the models in db.py work together."""
import os
import tempfile

from safetensors.torch import load, save
import torch
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from schema import db

fd, path = tempfile.mkstemp(suffix=".db")
os.close(fd)
engine = db.connect(path)

for table in db.Base.metadata.sorted_tables:
    db_columns = [c["name"] for c in inspect(engine).get_columns(table.name)]
    assert db_columns == [c.name for c in table.columns], (table.name, db_columns)

args = {"hidden_size": 8, "rms_norm_eps": 1e-6, "attention_bias": False, "hidden_act": "silu"}
x = torch.randn(2, 3, 8)
with Session(engine) as s:
    module = db.Module(class_name="Qwen3MLP", weights=save({"w": torch.ones(8)}),
                       args=[db.ModuleArg(name=k, value=v) for k, v in args.items()])
    module.cases.append(db.TestCase(inputs=save({"x": x}), outputs=save({"0": x})))
    s.add(module)
    s.commit()

with Session(engine) as s:
    case = s.query(db.TestCase).one()
    read_args = {a.name: a.value for a in case.module.args}
    assert {k: (type(v), v) for k, v in read_args.items()} == {k: (type(v), v) for k, v in args.items()}
    assert torch.equal(load(case.inputs)["x"], x) and torch.equal(load(case.outputs)["0"], x)
    assert torch.equal(load(case.module.weights)["w"], torch.ones(8))

with Session(engine) as s:
    s.add(db.TestCase(module_id=999, inputs=b"", outputs=b""))
    try:
        s.commit()
        raise AssertionError("missing module_id was accepted")
    except IntegrityError:
        pass

engine.dispose()
os.remove(path)
print("ok")
