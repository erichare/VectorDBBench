import pathlib
import re

from pydantic import BaseModel, Field, SecretStr, field_serializer, field_validator

from ..api import DBCaseConfig, DBConfig, MetricType

_CQL_IDENTIFIER_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
_CQL_METRIC_MAP = {
    MetricType.COSINE: "COSINE",
    MetricType.L2: "EUCLIDEAN",
    MetricType.IP: "DOT_PRODUCT",
    MetricType.DP: "DOT_PRODUCT",
}


class AstraDBCQLConfig(DBConfig):
    token: SecretStr
    secure_connect_bundle: pathlib.Path
    keyspace: str = "default_keyspace"
    table_name: str = "vdbbench_test"
    insert_concurrency: int = Field(default=20, ge=1)
    connect_timeout_ms: int = Field(default=30_000, ge=1)
    request_timeout_ms: int = Field(default=30_000, ge=1)

    @field_validator("keyspace", "table_name")
    @classmethod
    def validate_cql_identifier(cls, value: str) -> str:
        if not _CQL_IDENTIFIER_PATTERN.fullmatch(value):
            msg = (
                "Astra DB CQL keyspace and table names must be 1-48 characters, "
                "start with a lowercase letter, and contain only lowercase letters, "
                "numbers, or underscores"
            )
            raise ValueError(msg)
        return value

    @field_validator("secure_connect_bundle")
    @classmethod
    def validate_secure_connect_bundle_name(cls, value: pathlib.Path) -> pathlib.Path:
        if value.suffix.lower() != ".zip":
            msg = "Astra DB secure connect bundle must be a .zip archive"
            raise ValueError(msg)
        return value

    @field_serializer("secure_connect_bundle", when_used="json")
    def redact_secure_connect_bundle(self, _value: pathlib.Path) -> str:
        return "**********"

    def to_dict(self) -> dict:
        return {
            "token": self.token.get_secret_value(),
            "secure_connect_bundle": str(self.secure_connect_bundle),
            "keyspace": self.keyspace,
            "table_name": self.table_name,
            "insert_concurrency": self.insert_concurrency,
            "connect_timeout_ms": self.connect_timeout_ms,
            "request_timeout_ms": self.request_timeout_ms,
        }


class AstraDBCQLIndexConfig(BaseModel, DBCaseConfig):
    metric_type: MetricType | None = None
    ann_overfetch_multiplier: int = Field(default=1, ge=1)

    @property
    def cql_metric(self) -> str:
        try:
            return _CQL_METRIC_MAP[self.metric_type]
        except KeyError as exc:
            supported = ", ".join(metric.value for metric in _CQL_METRIC_MAP)
            msg = f"Astra DB CQL does not support benchmark metric {self.metric_type!s}; supported metrics: {supported}"
            raise ValueError(msg) from exc

    def index_param(self) -> dict:
        return {"similarity_function": self.cql_metric}

    def search_param(self) -> dict:
        return {"ann_overfetch_multiplier": self.ann_overfetch_multiplier}
