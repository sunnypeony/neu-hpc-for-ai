"""SQLite schema and SQLAlchemy models for module test cases, shared by all modules."""
from sqlalchemy import ForeignKey, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

SCHEMA = """
-- One initialized module: a class from transformers.models.qwen3.modeling_qwen3
-- plus its saved random weights. Several test cases can share one module.
CREATE TABLE IF NOT EXISTS module (
    id         INTEGER PRIMARY KEY,
    class_name TEXT NOT NULL,  -- e.g. 'Qwen3MLP', 'Qwen3Attention'
    weights    BLOB NOT NULL   -- safetensors of state_dict(); empty bundle if no weights
);

-- Scalar arguments used to build the module: Qwen3Config fields and other __init__
-- arguments in one namespace (a name in the __init__ signature is passed directly,
-- any other name goes to Qwen3Config). Unlisted arguments keep their HF defaults.
-- Exactly one value column is set (Qwen3Config rejects 0/1 for bool fields, hence bool_value).
CREATE TABLE IF NOT EXISTS module_arg (
    module_id  INTEGER NOT NULL REFERENCES module(id),
    name       TEXT NOT NULL,  -- e.g. 'hidden_size', 'eps', 'layer_idx'
    bool_value INTEGER CHECK (bool_value IN (0, 1)),
    int_value  INTEGER,
    real_value REAL,
    text_value TEXT,
    PRIMARY KEY (module_id, name),
    CHECK ((bool_value IS NOT NULL) + (int_value IS NOT NULL) + (real_value IS NOT NULL) + (text_value IS NOT NULL) = 1)
);

-- One forward call of a module and its expected result.
-- inputs:  safetensors keyed by forward() argument name; tuple elements as 'name.0', 'name.1'.
--          An argument absent from the bundle is passed as None.
-- outputs: safetensors of the return value; tuple elements as '0', '1' (a bare tensor
--          is stored as '0'), ModelOutput fields by field name. None entries are omitted.
CREATE TABLE IF NOT EXISTS test_case (
    id        INTEGER PRIMARY KEY,
    module_id INTEGER NOT NULL REFERENCES module(id),
    inputs    BLOB NOT NULL,
    outputs   BLOB NOT NULL
);
"""


class Base(DeclarativeBase):
    pass


class Module(Base):
    __tablename__ = "module"
    id: Mapped[int] = mapped_column(primary_key=True)
    class_name: Mapped[str]
    weights: Mapped[bytes]
    args: Mapped[list["ModuleArg"]] = relationship()
    cases: Mapped[list["TestCase"]] = relationship(back_populates="module")


class ModuleArg(Base):
    __tablename__ = "module_arg"
    module_id: Mapped[int] = mapped_column(ForeignKey("module.id"), primary_key=True)
    name: Mapped[str] = mapped_column(primary_key=True)
    bool_value: Mapped[bool | None]
    int_value: Mapped[int | None]
    real_value: Mapped[float | None]
    text_value: Mapped[str | None]

    @property
    def value(self):
        return next(v for v in (self.bool_value, self.int_value, self.real_value, self.text_value) if v is not None)

    @value.setter
    def value(self, v):
        if isinstance(v, bool):
            self.bool_value = v
        elif isinstance(v, str):
            self.text_value = v
        elif isinstance(v, float):
            self.real_value = v
        else:
            self.int_value = v


class TestCase(Base):
    __tablename__ = "test_case"
    id: Mapped[int] = mapped_column(primary_key=True)
    module_id: Mapped[int] = mapped_column(ForeignKey("module.id"))
    inputs: Mapped[bytes]
    outputs: Mapped[bytes]
    module: Mapped[Module] = relationship(back_populates="cases")


def connect(path):
    engine = create_engine(f"sqlite:///{path}")
    raw = engine.raw_connection()
    raw.executescript(SCHEMA)
    raw.close()
    return engine
