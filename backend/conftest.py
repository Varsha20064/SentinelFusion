"""Root conftest.py for pytest.

Mocks heavy dependencies (fastapi, sqlalchemy, pydantic, pgvector, etc.)
that are not available in the test sandbox environment. This allows
unit tests to run by providing mock implementations of the framework
imports while testing business logic in isolation.
"""

import sys
import types
from unittest.mock import MagicMock


class _PermissiveMock(MagicMock):
    """A MagicMock that also works as a class base and callable."""

    def __init_subclass__(cls, **kwargs):
        pass

    def __class_getitem__(cls, item):
        return MagicMock()


class _MockModule(types.ModuleType):
    """A mock module that returns MagicMock for any attribute access."""

    def __init__(self, name, doc=None):
        super().__init__(name, doc)
        self.__package__ = name
        self.__path__ = []
        self.__spec__ = None
        self.__all__ = []

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        mock = _PermissiveMock()
        setattr(self, name, mock)
        return mock


# List of all modules that need to be mocked
_MOCK_MODULES = [
    # SQLAlchemy
    "sqlalchemy",
    "sqlalchemy.orm",
    "sqlalchemy.ext",
    "sqlalchemy.ext.asyncio",
    "sqlalchemy.ext.declarative",
    "sqlalchemy.dialects",
    "sqlalchemy.dialects.postgresql",
    "sqlalchemy.sql",
    "sqlalchemy.types",
    "sqlalchemy.engine",
    "sqlalchemy.pool",
    "sqlalchemy.event",
    "sqlalchemy.exc",
    # pgvector
    "pgvector",
    "pgvector.sqlalchemy",
    # Pydantic
    "pydantic",
    "pydantic.fields",
    "pydantic.types",
    "pydantic_settings",
    # FastAPI
    "fastapi",
    "fastapi.requests",
    "fastapi.responses",
    "fastapi.routing",
    "fastapi.middleware",
    "fastapi.middleware.cors",
    "fastapi.security",
    "fastapi.encoders",
    # Other heavy deps
    "asyncpg",
    "redis",
    "redis.asyncio",
    "celery",
    "celery.app",
    "celery.result",
    "jose",
    "jose.jwt",
    "jose.exceptions",
    "python_jose",
    "passlib",
    "passlib.context",
    "passlib.hash",
    "httpx",
    "neo4j",
    "spacy",
    "sentence_transformers",
    "openai",
    "langchain",
    "langgraph",
    "alembic",
    "uvicorn",
    "multipart",
    "python_multipart",
    "starlette",
    "starlette.requests",
    "starlette.responses",
    "starlette.middleware",
]

# Install all mocks
for mod_name in _MOCK_MODULES:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = _MockModule(mod_name)

# ---- Special overrides for modules that need specific behavior ----

# sqlalchemy.text needs to be a passthrough function (used in queries)
sys.modules["sqlalchemy"].text = lambda x: x

# sqlalchemy.orm needs to provide class-compatible bases
_sa_orm = sys.modules["sqlalchemy.orm"]


class _MockDeclarativeBase:
    """Mock DeclarativeBase for SQLAlchemy ORM models."""
    metadata = MagicMock()
    registry = MagicMock()
    __tablename__ = ""
    __table_args__ = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class _MockMapped:
    """Mock for Mapped[] type hint."""
    def __class_getitem__(cls, item):
        return item


_sa_orm.DeclarativeBase = _MockDeclarativeBase
_sa_orm.Mapped = _MockMapped
_sa_orm.mapped_column = lambda *a, **kw: None
_sa_orm.relationship = lambda *a, **kw: None
_sa_orm.sessionmaker = MagicMock()
_sa_orm.Session = MagicMock()

# pydantic_settings needs BaseSettings that works as a base class
_pydantic_settings = sys.modules["pydantic_settings"]


class _MockBaseSettings:
    """Mock BaseSettings for pydantic-settings."""
    model_config = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

    def __init__(self, **kwargs):
        pass


_pydantic_settings.BaseSettings = _MockBaseSettings
_pydantic_settings.SettingsConfigDict = lambda **kwargs: {}

# pydantic needs BaseModel that works as base class
_pydantic = sys.modules["pydantic"]


class _MockBaseModel:
    """Mock BaseModel for pydantic."""
    model_config = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


_pydantic.BaseModel = _MockBaseModel
_pydantic.Field = lambda *a, **kw: kw.get("default", kw.get("default_factory", lambda: None)())
_pydantic.field_validator = lambda *a, **kw: lambda fn: classmethod(fn)
_pydantic.model_validator = lambda *a, **kw: lambda fn: classmethod(fn)

# FastAPI HTTPException needs to be a real exception class
_fastapi = sys.modules["fastapi"]


class _MockHTTPException(Exception):
    def __init__(self, status_code=None, detail=None, **kwargs):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


_fastapi.HTTPException = _MockHTTPException
_fastapi.Depends = lambda x: x
_fastapi.Request = MagicMock()

