"""SQLAlchemy models for module test cases, shared by all modules. Tables are defined in schema.sql."""
from pathlib import Path

from sqlalchemy import ForeignKey, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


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


def _enable_foreign_keys(dbapi_conn, record):
    dbapi_conn.execute("PRAGMA foreign_keys = ON")


def connect(path):
    engine = create_engine(f"sqlite:///{path}")
    event.listen(engine, "connect", _enable_foreign_keys)
    raw = engine.raw_connection()
    raw.executescript(SCHEMA_PATH.read_text())
    raw.close()
    return engine
