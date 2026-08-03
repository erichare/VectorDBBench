import re

from pydantic import BaseModel, Field, SecretStr, field_validator

from ..api import DBCaseConfig, DBConfig, MetricType

_COLLECTION_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,47}$")
_METRIC_MAP = {
    MetricType.COSINE: "cosine",
    MetricType.L2: "euclidean",
    MetricType.IP: "dot_product",
    MetricType.DP: "dot_product",
}


class AstraDBConfig(DBConfig):
    api_endpoint: str
    token: SecretStr
    keyspace: str = "default_keyspace"
    collection_name: str = "vdbbench_test"
    insert_concurrency: int = Field(default=20, ge=1)
    request_timeout_ms: int = Field(default=30_000, ge=1)
    insert_timeout_ms: int = Field(default=300_000, ge=1)

    @field_validator("collection_name")
    @classmethod
    def validate_collection_name(cls, value: str) -> str:
        if not _COLLECTION_NAME_PATTERN.fullmatch(value):
            msg = (
                "Astra DB collection names must be 1-48 characters, start with a letter, "
                "and contain only letters, numbers, or underscores"
            )
            raise ValueError(msg)
        return value

    def to_dict(self) -> dict:
        return {
            "api_endpoint": self.api_endpoint,
            "token": self.token.get_secret_value(),
            "keyspace": self.keyspace,
            "collection_name": self.collection_name,
            "insert_concurrency": self.insert_concurrency,
            "request_timeout_ms": self.request_timeout_ms,
            "insert_timeout_ms": self.insert_timeout_ms,
        }


class AstraDBIndexConfig(BaseModel, DBCaseConfig):
    metric_type: MetricType | None = None

    @property
    def astra_metric(self) -> str:
        try:
            return _METRIC_MAP[self.metric_type]
        except KeyError as e:
            supported = ", ".join(metric.value for metric in _METRIC_MAP)
            msg = f"Astra DB does not support benchmark metric {self.metric_type!s}; supported metrics: {supported}"
            raise ValueError(msg) from e

    def index_param(self) -> dict:
        return {"metric": self.astra_metric}

    def search_param(self) -> dict:
        return {}
