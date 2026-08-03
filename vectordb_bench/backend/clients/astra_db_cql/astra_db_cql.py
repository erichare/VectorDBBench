"""Astra DB Serverless adapter using native CQL and Storage-Attached Indexing."""

from __future__ import annotations

import hashlib
import logging
import pathlib
import threading
import time
from contextlib import contextmanager
from typing import Any

from vectordb_bench.backend.filter import Filter, FilterOp
from vectordb_bench.backend.payload import PayloadProfile

from ..api import DBCaseConfig, PartialInsertError, VectorDB
from .config import AstraDBCQLIndexConfig

log = logging.getLogger(__name__)

ASTRA_CQL_READINESS_POLL_SECONDS = 1.0
ASTRA_CQL_REQUIRED_INDEXED_COLUMNS = frozenset({"embedding", "meta", "label", "tenant"})
_SYSTEM_COLUMNS_QUERY = " ".join(
    (
        "SELECT column_name, type FROM system_schema.columns",
        "WHERE keyspace_name = %s AND table_name = %s",
    )
)
_SYSTEM_INDEXES_QUERY = " ".join(
    (
        "SELECT index_name, kind, options FROM system_schema.indexes",
        "WHERE keyspace_name = %s AND table_name = %s",
    )
)


class AstraDBCQL(VectorDB):
    """VectorDBBench client for Astra DB Serverless CQL vector tables."""

    name = "AstraDB-CQL-SAI"
    supported_filter_types = [FilterOp.NonFilter, FilterOp.NumGE, FilterOp.StrEqual]

    _id_field = "id"
    _meta_field = "meta"
    _label_field = "label"
    _tenant_field = "tenant"
    _vector_field = "embedding"

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: DBCaseConfig | None,
        collection_name: str = "vdbbench_test",
        drop_old: bool = False,
        with_scalar_labels: bool = False,
        **kwargs,
    ) -> None:
        self.dim = dim
        self.token = db_config["token"]
        self.secure_connect_bundle = str(db_config["secure_connect_bundle"])
        self.keyspace = db_config.get("keyspace", "default_keyspace")
        self.table_name = db_config.get("table_name", collection_name)
        self.insert_concurrency = int(db_config.get("insert_concurrency", 20))
        self.connect_timeout_ms = int(db_config.get("connect_timeout_ms", 30_000))
        self.request_timeout_ms = int(db_config.get("request_timeout_ms", 30_000))
        self.case_config = db_case_config or AstraDBCQLIndexConfig()
        if not isinstance(self.case_config, AstraDBCQLIndexConfig):
            msg = f"Astra DB CQL requires AstraDBCQLIndexConfig, got {type(self.case_config).__name__}"
            raise TypeError(msg)
        self.metric = self.case_config.cql_metric
        self.ann_overfetch_multiplier = self.case_config.ann_overfetch_multiplier
        self.with_scalar_labels = with_scalar_labels
        self.multitenant_tenant_labels: list[str] = kwargs.get("multitenant_tenant_labels", [])

        self.cluster = None
        self.session = None
        self._insert_statement = None
        self._search_statements: dict[tuple[PayloadProfile, FilterOp, bool], Any] = {}
        self._filter_type = FilterOp.NonFilter
        self._filter_value: int | str | None = None
        self._inserted_count = 0
        self._completed_insert_count = 0
        self._readiness_probes: dict[int, dict[str, Any]] = {}
        self._readiness_lock = threading.Lock()
        self._prepared_lock = threading.Lock()

        self._validate_bundle_path()
        cluster, session = self._open_connection()
        try:
            self._prepare_table(session, drop_old=drop_old)
        finally:
            cluster.shutdown()

    @property
    def _qualified_table(self) -> str:
        return f"{self.keyspace}.{self.table_name}"

    @property
    def _request_timeout_seconds(self) -> float:
        return self.request_timeout_ms / 1000

    def _validate_bundle_path(self) -> None:
        path = pathlib.Path(self.secure_connect_bundle)
        if not path.is_file():
            msg = f"Astra DB secure connect bundle does not exist: {path}"
            raise ValueError(msg)

    def _new_cluster(self):
        from cassandra.auth import PlainTextAuthProvider
        from cassandra.cluster import EXEC_PROFILE_DEFAULT, Cluster, ExecutionProfile, ProtocolVersion

        cloud_config = {
            "secure_connect_bundle": self.secure_connect_bundle,
            "connect_timeout": self.connect_timeout_ms / 1000,
        }
        auth_provider = PlainTextAuthProvider("token", self.token)
        profile = ExecutionProfile(request_timeout=self._request_timeout_seconds)
        return Cluster(
            cloud=cloud_config,
            auth_provider=auth_provider,
            execution_profiles={EXEC_PROFILE_DEFAULT: profile},
            protocol_version=ProtocolVersion.V4,
        )

    def _open_connection(self):
        cluster = self._new_cluster()
        try:
            session = cluster.connect(self.keyspace)
        except Exception:
            cluster.shutdown()
            raise
        return cluster, session

    def _prepare_table(self, session: Any, *, drop_old: bool) -> None:
        columns = self._table_columns(session)
        if drop_old:
            if columns:
                log.info(f"Astra DB CQL drop_old table: {self._qualified_table}")
            session.execute(
                f"DROP TABLE IF EXISTS {self._qualified_table}",
                timeout=self._request_timeout_seconds,
            )
            self._create_table_and_indexes(session)
            return

        if not columns:
            msg = (
                f"Astra DB CQL table {self._qualified_table!r} does not exist. "
                "Use --drop-old to create it or choose a different --table-name."
            )
            raise ValueError(msg)
        self._validate_existing_table(session, columns)

    def _create_table_and_indexes(self, session: Any) -> None:
        log.info(f"Astra DB CQL create table: {self._qualified_table}")
        session.execute(
            (
                f"CREATE TABLE {self._qualified_table} ("
                f"{self._id_field} bigint PRIMARY KEY, "
                f"{self._meta_field} bigint, "
                f"{self._label_field} text, "
                f"{self._tenant_field} text, "
                f"{self._vector_field} vector<float, {self.dim}>)"
            ),
            timeout=self._request_timeout_seconds,
        )
        vector_index = self._index_name("vector")
        session.execute(
            (
                f"CREATE CUSTOM INDEX {vector_index} ON {self._qualified_table} ({self._vector_field}) "
                "USING 'StorageAttachedIndex' "
                f"WITH OPTIONS = {{'similarity_function': '{self.metric}', 'source_model': 'other'}}"
            ),
            timeout=self._request_timeout_seconds,
        )
        for column in (self._meta_field, self._label_field, self._tenant_field):
            session.execute(
                (
                    f"CREATE CUSTOM INDEX {self._index_name(column)} "
                    f"ON {self._qualified_table} ({column}) USING 'StorageAttachedIndex'"
                ),
                timeout=self._request_timeout_seconds,
            )

    def _index_name(self, purpose: str) -> str:
        digest = hashlib.sha256(self.table_name.encode()).hexdigest()[:8]
        return f"{self.table_name[:27]}_{purpose[:6]}_{digest}"

    def _table_columns(self, session: Any) -> dict[str, str]:
        rows = session.execute(
            _SYSTEM_COLUMNS_QUERY,
            (self.keyspace, self.table_name),
            timeout=self._request_timeout_seconds,
        )
        return {self._row_value(row, "column_name"): self._row_value(row, "type") for row in rows}

    def _validate_existing_table(self, session: Any, columns: dict[str, str]) -> None:
        expected = {
            self._id_field: "bigint",
            self._meta_field: "bigint",
            self._label_field: "text",
            self._tenant_field: "text",
            self._vector_field: f"vector<float,{self.dim}>",
        }
        incompatibilities = []
        normalized_columns = {name: self._normalize_cql_type(type_name) for name, type_name in columns.items()}
        for name, expected_type in expected.items():
            actual = normalized_columns.get(name)
            if actual != expected_type:
                incompatibilities.append(f"column {name} is {actual!r}, expected {expected_type!r}")

        indexed_columns: set[str] = set()
        vector_metric = None
        for row in session.execute(
            _SYSTEM_INDEXES_QUERY,
            (self.keyspace, self.table_name),
            timeout=self._request_timeout_seconds,
        ):
            options = dict(self._row_value(row, "options", {}) or {})
            target = str(options.get("target", "")).strip('"')
            if target:
                indexed_columns.add(target)
            if target == self._vector_field:
                vector_metric = str(options.get("similarity_function", "COSINE")).upper()

        missing_indexes = sorted(ASTRA_CQL_REQUIRED_INDEXED_COLUMNS - indexed_columns)
        if missing_indexes:
            incompatibilities.append(f"required SAI indexes are missing: {', '.join(missing_indexes)}")
        if vector_metric != self.metric:
            incompatibilities.append(f"vector metric is {vector_metric!r}, expected {self.metric!r}")

        if incompatibilities:
            details = "; ".join(incompatibilities)
            msg = (
                f"Astra DB CQL table {self._qualified_table!r} is incompatible: {details}. "
                "Use --drop-old to recreate it or choose a different --table-name."
            )
            raise ValueError(msg)

    @staticmethod
    def _normalize_cql_type(value: Any) -> str:
        return "".join(str(value).lower().split())

    @staticmethod
    def _row_value(row: Any, key: str, default: Any = None) -> Any:
        if isinstance(row, dict):
            return row.get(key, default)
        return getattr(row, key, default)

    @contextmanager
    def init(self):
        self.cluster, self.session = self._open_connection()
        try:
            self._insert_statement = self.session.prepare(
                (
                    f"INSERT INTO {self._qualified_table} "
                    f"({self._id_field}, {self._meta_field}, {self._label_field}, "
                    f"{self._tenant_field}, {self._vector_field}) VALUES (?, ?, ?, ?, ?)"
                ),
            )
            yield
        finally:
            if self.cluster is not None:
                self.cluster.shutdown()
            self.cluster = None
            self.session = None
            self._insert_statement = None
            self._search_statements = {}

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["cluster"] = None
        state["session"] = None
        state["_insert_statement"] = None
        state["_search_statements"] = {}
        state.pop("_readiness_lock", None)
        state.pop("_prepared_lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._readiness_lock = threading.Lock()
        self._prepared_lock = threading.Lock()

    def supports_payload_profile(self, payload_profile: PayloadProfile) -> bool:
        return payload_profile in {
            PayloadProfile.IDS_ONLY,
            PayloadProfile.SCALAR_LABEL,
            PayloadProfile.VECTOR,
        }

    def supports_multitenant(self) -> bool:
        return True

    @staticmethod
    def _plain_vector(vector: Any) -> list:
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)

    @staticmethod
    def _validate_insert_lengths(
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None,
        tenant_labels_data: list[str] | None,
    ) -> None:
        expected = len(embeddings)
        lengths = {"metadata": len(metadata)}
        if labels_data is not None:
            lengths["labels_data"] = len(labels_data)
        if tenant_labels_data is not None:
            lengths["tenant_labels_data"] = len(tenant_labels_data)
        mismatched = [f"{name}={length}" for name, length in lengths.items() if length != expected]
        if mismatched:
            msg = f"Astra DB CQL insert inputs must align with embeddings={expected}; {', '.join(mismatched)}"
            raise ValueError(msg)

    @staticmethod
    def _execute_concurrent(session: Any, statement: Any, parameters: list[tuple], concurrency: int):
        from cassandra.concurrent import execute_concurrent_with_args

        return execute_concurrent_with_args(
            session,
            statement,
            parameters,
            concurrency=concurrency,
            raise_on_first_error=False,
        )

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        tenant_labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        self._validate_insert_lengths(embeddings, metadata, labels_data, tenant_labels_data)
        if not embeddings:
            return 0, None
        session = self._require_session()
        if self._insert_statement is None:
            msg = "Astra DB CQL insert statement is unavailable outside the init() context"
            raise RuntimeError(msg)

        parameters = [
            (
                int(metadata[index]),
                int(metadata[index]),
                None if labels_data is None else labels_data[index],
                None if tenant_labels_data is None else tenant_labels_data[index],
                self._plain_vector(vector),
            )
            for index, vector in enumerate(embeddings)
        ]
        try:
            results = list(
                self._execute_concurrent(
                    session,
                    self._insert_statement,
                    parameters,
                    self.insert_concurrency,
                ),
            )
        except Exception as exc:
            return 0, exc

        successful_parameters = [
            parameters[index] for index, (success, _result) in enumerate(results) if success and index < len(parameters)
        ]
        self._record_successful_parameters(successful_parameters)
        inserted_count = len(successful_parameters)
        failures = [result for success, result in results if not success]
        if inserted_count != len(parameters):
            if inserted_count == 0 and failures:
                failure = failures[0]
                return 0, failure if isinstance(failure, Exception) else RuntimeError(str(failure))
            successful_tenants = self._successful_tenant_counts(successful_parameters)
            msg = (
                f"Astra DB CQL partially inserted {inserted_count} of {len(parameters)} rows; "
                "the batch will not be retried to avoid duplicate writes"
            )
            return inserted_count, PartialInsertError(
                msg,
                inserted_count=inserted_count,
                successful_tenants=successful_tenants,
                cause=next((item for item in failures if isinstance(item, Exception)), None),
            )
        return inserted_count, None

    def _record_successful_parameters(self, parameters: list[tuple]) -> None:
        if not parameters:
            return
        worker_id = threading.get_ident()
        row = parameters[-1]
        probe = {
            self._id_field: row[0],
            self._vector_field: row[4],
        }
        if row[3] is not None:
            probe[self._tenant_field] = row[3]
        with self._readiness_lock:
            self._inserted_count += len(parameters)
            self._readiness_probes[worker_id] = probe

    @staticmethod
    def _successful_tenant_counts(parameters: list[tuple]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in parameters:
            tenant = row[3]
            if tenant is not None:
                counts[tenant] = counts.get(tenant, 0) + 1
        return counts

    def prepare_filter(self, filters: Filter):
        self._filter_type = filters.type
        if filters.type == FilterOp.NonFilter:
            self._filter_value = None
        elif filters.type == FilterOp.NumGE:
            self._filter_value = filters.int_value
        elif filters.type == FilterOp.StrEqual:
            self._filter_value = filters.label_value
        else:
            msg = f"Unsupported Astra DB CQL filter: {filters}"
            raise ValueError(msg)

    def _search_statement(self, payload_profile: PayloadProfile, *, with_tenant: bool):
        key = (payload_profile, self._filter_type, with_tenant)
        with self._prepared_lock:
            if key in self._search_statements:
                return self._search_statements[key]
            columns = self._projection(payload_profile)
            conditions = []
            if self._filter_type == FilterOp.NumGE:
                conditions.append(f"{self._meta_field} >= ?")
            elif self._filter_type == FilterOp.StrEqual:
                conditions.append(f"{self._label_field} = ?")
            if with_tenant:
                conditions.append(f"{self._tenant_field} = ?")
            where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
            query = (
                f"SELECT {columns} FROM {self._qualified_table}{where_clause} "
                f"ORDER BY {self._vector_field} ANN OF ? LIMIT ?"
            )
            statement = self._require_session().prepare(query)
            self._search_statements[key] = statement
            return statement

    def _projection(self, payload_profile: PayloadProfile) -> str:
        if payload_profile == PayloadProfile.IDS_ONLY:
            return self._id_field
        if payload_profile == PayloadProfile.SCALAR_LABEL:
            return f"{self._id_field}, {self._label_field}"
        if payload_profile == PayloadProfile.VECTOR:
            return f"{self._id_field}, {self._vector_field}"
        msg = f"Astra DB CQL does not support payload profile {payload_profile}"
        raise ValueError(msg)

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        timeout: int | None = None,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
    ) -> list[int]:
        requested_k = int(k)
        if not 1 <= requested_k <= 1_000:
            msg = "Astra DB CQL search k must be between 1 and 1000"
            raise ValueError(msg)
        parameters: list[Any] = []
        if self._filter_type != FilterOp.NonFilter:
            parameters.append(self._filter_value)
        if tenant is not None:
            parameters.append(tenant)
        server_limit = min(requested_k * self.ann_overfetch_multiplier, 1_000)
        parameters.extend([self._plain_vector(query), server_limit])
        request_timeout = (
            self._request_timeout_seconds if timeout is None else min(self._request_timeout_seconds, timeout)
        )
        rows = self._require_session().execute(
            self._search_statement(payload_profile, with_tenant=tenant is not None),
            tuple(parameters),
            timeout=request_timeout,
        )
        return [int(self._row_value(row, self._id_field)) for row in rows][:requested_k]

    def record_completed_insert_count(self, count: int) -> None:
        self._completed_insert_count = int(count)

    def poll_insert_readiness(self, expected_count: int) -> dict:
        with self._readiness_lock:
            local_inserted_count = self._inserted_count
            completed_insert_count = self._completed_insert_count
            probes = list(self._readiness_probes.values())
        observed_count = max(local_inserted_count, completed_insert_count)
        if not probes and observed_count >= expected_count and expected_count > 0:
            probes = self._discover_probes()
        probes_ready = bool(probes) if expected_count > 0 else True
        if probes:
            probes_ready = all(self._probe_is_searchable(probe) for probe in probes)
        ready = observed_count >= expected_count and probes_ready
        return {
            "fully_searchable": ready,
            "fully_indexed": ready,
            "additional_parameters": {
                "readiness_basis": "completed_insert_count_and_bounded_pk_cql_vector_probes",
                "probe_count": len(probes),
                "estimated_document_count": None,
                "observed_inserted_count": observed_count,
                "indexed_status_inferred": True,
            },
        }

    def _discover_probes(self) -> list[dict]:
        try:
            rows = self._require_session().execute(
                (
                    f"SELECT {self._id_field}, {self._vector_field}, {self._tenant_field} "
                    f"FROM {self._qualified_table} LIMIT 3"
                ),
                timeout=self._request_timeout_seconds,
            )
        except Exception as exc:
            log.debug(f"Astra DB CQL readiness probe discovery failed: {exc}")
            return []
        return [
            {
                self._id_field: self._row_value(row, self._id_field),
                self._vector_field: self._plain_vector(self._row_value(row, self._vector_field)),
                self._tenant_field: self._row_value(row, self._tenant_field),
            }
            for row in rows
        ]

    def _probe_is_searchable(self, probe: dict) -> bool:
        expected_id = int(probe[self._id_field])
        try:
            rows = self._require_session().execute(
                (
                    f"SELECT {self._id_field} FROM {self._qualified_table} "
                    f"WHERE {self._id_field} = %s "
                    f"ORDER BY {self._vector_field} ANN OF %s LIMIT 1"
                ),
                (expected_id, probe[self._vector_field]),
                timeout=self._request_timeout_seconds,
            )
        except Exception as exc:
            log.debug(f"Astra DB CQL readiness vector probe failed: {exc}")
            return False
        return any(int(self._row_value(row, self._id_field)) == expected_id for row in rows)

    def optimize(self, data_size: int | None = None):
        expected_count = int(data_size or 0)
        self.record_completed_insert_count(expected_count)
        while not self.poll_insert_readiness(expected_count)["fully_searchable"]:
            time.sleep(ASTRA_CQL_READINESS_POLL_SECONDS)

    def _require_session(self):
        if self.session is None:
            msg = "Astra DB CQL session is unavailable outside the init() context"
            raise RuntimeError(msg)
        return self.session
