# ruff: noqa: ANN001, PT017, S105

import os
import pathlib
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from pydantic import SecretStr, ValidationError

from vectordb_bench.backend.assembler import Assembler
from vectordb_bench.backend.cases import CaseType
from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import MetricType, PartialInsertError
from vectordb_bench.backend.clients.astra_db_cql import cli as astra_cql_cli
from vectordb_bench.backend.clients.astra_db_cql.astra_db_cql import (
    ASTRA_CQL_REQUIRED_INDEXED_COLUMNS,
    AstraDBCQL,
)
from vectordb_bench.backend.clients.astra_db_cql.config import (
    AstraDBCQLConfig,
    AstraDBCQLIndexConfig,
)
from vectordb_bench.backend.data_source import DatasetSource
from vectordb_bench.backend.filter import LabelFilter, NewIntFilter, NonFilter
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.cli.vectordbbench import cli
from vectordb_bench.frontend.config.dbCaseConfigs import DB_LIST, FTS_SUPPORTED_DBS
from vectordb_bench.frontend.config.styles import COLOR_MAP, DB_TO_ICON
from vectordb_bench.models import CaseConfig, TaskConfig
from vectordb_bench.models import TestResult as BenchmarkTestResult


class FakePrepared:
    def __init__(self, query):
        self.query_string = query


class FakeSession:
    def __init__(self, *, columns=None, indexes=None):
        self.columns = dict(columns or {})
        self.indexes = list(indexes or [])
        self.execute_calls = []
        self.prepare_calls = []
        self.search_rows = []
        self.execute_handler = None

    def prepare(self, query):
        self.prepare_calls.append(query)
        return FakePrepared(query)

    def execute(self, statement, parameters=None, timeout=None):
        self.execute_calls.append((statement, parameters, timeout))
        query = statement.query_string if isinstance(statement, FakePrepared) else statement
        if "FROM system_schema.columns" in query:
            return [SimpleNamespace(column_name=name, type=type_name) for name, type_name in self.columns.items()]
        if "FROM system_schema.indexes" in query:
            return self.indexes
        if self.execute_handler is not None:
            handled = self.execute_handler(query, parameters)
            if handled is not None:
                return handled
        if isinstance(statement, FakePrepared):
            return list(self.search_rows)
        return []


class FakeCluster:
    def __init__(self, session):
        self.session = session
        self.connected_keyspaces = []
        self.shutdown_count = 0

    def connect(self, keyspace):
        self.connected_keyspaces.append(keyspace)
        return self.session

    def shutdown(self):
        self.shutdown_count += 1


def compatible_columns(*, dimension=3):
    return {
        "id": "bigint",
        "meta": "bigint",
        "label": "text",
        "tenant": "text",
        "embedding": f"vector<float, {dimension}>",
    }


def compatible_indexes(*, metric="COSINE", missing=None):
    missing = set(missing or [])
    rows = []
    for column in ASTRA_CQL_REQUIRED_INDEXED_COLUMNS - missing:
        options = {"target": column}
        if column == "embedding":
            options["similarity_function"] = metric
        rows.append(SimpleNamespace(index_name=f"{column}_idx", kind="CUSTOM", options=options))
    return rows


def make_cql(
    monkeypatch,
    tmp_path,
    *,
    session=None,
    drop_old=True,
    metric_type=MetricType.COSINE,
    dimension=3,
    ann_overfetch_multiplier=1,
):
    bundle = tmp_path / "secure-connect-test.zip"
    bundle.write_bytes(b"test")
    if session is None:
        session = FakeSession()
    clusters = []

    def new_cluster(_self):
        cluster = FakeCluster(session)
        clusters.append(cluster)
        return cluster

    monkeypatch.setattr(AstraDBCQL, "_new_cluster", new_cluster)
    db = AstraDBCQL(
        dim=dimension,
        db_config={
            "token": "secret",
            "secure_connect_bundle": str(bundle),
            "keyspace": "default_keyspace",
            "table_name": "vdbbench_test",
            "insert_concurrency": 7,
            "connect_timeout_ms": 1234,
            "request_timeout_ms": 5678,
        },
        db_case_config=AstraDBCQLIndexConfig(
            metric_type=metric_type,
            ann_overfetch_multiplier=ann_overfetch_multiplier,
        ),
        collection_name="ignored_collection_name",
        drop_old=drop_old,
    )
    return db, session, clusters


@pytest.mark.parametrize(
    ("metric_type", "cql_metric"),
    [
        (MetricType.COSINE, "COSINE"),
        (MetricType.L2, "EUCLIDEAN"),
        (MetricType.IP, "DOT_PRODUCT"),
        (MetricType.DP, "DOT_PRODUCT"),
    ],
)
def test_cql_metric_mapping(metric_type, cql_metric):
    config = AstraDBCQLIndexConfig(metric_type=metric_type)

    assert config.cql_metric == cql_metric
    assert config.index_param() == {"similarity_function": cql_metric}


@pytest.mark.parametrize("metric_type", [None, MetricType.BM25, MetricType.HAMMING, MetricType.JACCARD])
def test_cql_metric_mapping_rejects_unsupported_metrics(metric_type):
    with pytest.raises(ValueError, match="does not support benchmark metric"):
        _ = AstraDBCQLIndexConfig(metric_type=metric_type).cql_metric


def test_cql_connection_config_serializes_secret_and_bundle_path(tmp_path):
    bundle = tmp_path / "secure-connect-test.zip"
    bundle.write_bytes(b"test")
    config = AstraDBCQLConfig(
        token=SecretStr("top-secret"),
        secure_connect_bundle=bundle,
    )

    assert config.to_dict()["token"] == "top-secret"
    assert config.to_dict()["secure_connect_bundle"] == str(bundle)
    assert config.model_dump(mode="json")["token"] == "**********"
    assert config.model_dump(mode="json")["secure_connect_bundle"] == "**********"
    assert BenchmarkTestResult._redact_sensitive_fields({"token": "top-secret"}) == {"token": "**********"}


@pytest.mark.parametrize("value", [0, -1, 1.5])
def test_cql_index_config_rejects_invalid_ann_overfetch_multiplier(value):
    with pytest.raises(ValidationError):
        AstraDBCQLIndexConfig(
            metric_type=MetricType.COSINE,
            ann_overfetch_multiplier=value,
        )


def test_cql_index_config_records_ann_overfetch_multiplier():
    config = AstraDBCQLIndexConfig(
        metric_type=MetricType.COSINE,
        ann_overfetch_multiplier=4,
    )

    assert config.search_param() == {"ann_overfetch_multiplier": 4}
    assert config.model_dump(mode="json")["ann_overfetch_multiplier"] == 4


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("keyspace", "not-valid"),
        ("table_name", "MixedCase"),
        ("table_name", "1starts_with_number"),
        ("table_name", "a" * 49),
    ],
)
def test_cql_connection_config_validates_identifiers(tmp_path, field, value):
    bundle = tmp_path / "secure-connect-test.zip"
    bundle.write_bytes(b"test")
    kwargs = {"token": SecretStr("secret"), "secure_connect_bundle": bundle, field: value}

    with pytest.raises(ValidationError, match="keyspace and table names"):
        AstraDBCQLConfig(**kwargs)


def test_cql_connection_config_requires_zip_bundle_name(tmp_path):
    with pytest.raises(ValidationError, match=r"\.zip"):
        AstraDBCQLConfig(
            token=SecretStr("secret"),
            secure_connect_bundle=tmp_path / "bundle.txt",
        )


def test_cql_drop_old_drops_and_recreates_table_and_sai(monkeypatch, tmp_path):
    session = FakeSession(columns=compatible_columns(), indexes=compatible_indexes())

    db, _session, clusters = make_cql(monkeypatch, tmp_path, session=session, drop_old=True)

    queries = [call[0] for call in session.execute_calls if isinstance(call[0], str)]
    assert any(query == "DROP TABLE IF EXISTS default_keyspace.vdbbench_test" for query in queries)
    assert any("CREATE TABLE default_keyspace.vdbbench_test" in query for query in queries)
    vector_indexes = [query for query in queries if "ON default_keyspace.vdbbench_test (embedding)" in query]
    assert len(vector_indexes) == 1
    assert "'similarity_function': 'COSINE'" in vector_indexes[0]
    assert "'source_model': 'other'" in vector_indexes[0]
    assert sum("USING 'StorageAttachedIndex'" in query for query in queries) == 4
    assert db.session is None
    assert clusters[0].shutdown_count == 1


def test_cql_init_cleans_up_when_prepare_fails(monkeypatch, tmp_path):
    db, session, clusters = make_cql(monkeypatch, tmp_path)

    def fail_prepare(_query):
        raise RuntimeError("prepare failed")

    monkeypatch.setattr(session, "prepare", fail_prepare)

    with pytest.raises(RuntimeError, match="prepare failed"), db.init():
        pass

    assert clusters[-1].shutdown_count == 1
    assert db.cluster is None
    assert db.session is None
    assert db._insert_statement is None
    assert db._search_statements == {}


def test_cql_reuse_validates_compatible_table(monkeypatch, tmp_path):
    session = FakeSession(columns=compatible_columns(), indexes=compatible_indexes())

    make_cql(monkeypatch, tmp_path, session=session, drop_old=False)

    ddl_queries = [
        call[0]
        for call in session.execute_calls
        if isinstance(call[0], str) and (call[0].startswith("CREATE") or call[0].startswith("DROP"))
    ]
    assert ddl_queries == []


@pytest.mark.parametrize(
    ("columns", "indexes", "error"),
    [
        (compatible_columns(dimension=4), compatible_indexes(), "column embedding"),
        (compatible_columns(), compatible_indexes(metric="EUCLIDEAN"), "vector metric"),
        (compatible_columns(), compatible_indexes(missing={"tenant"}), "required SAI indexes"),
    ],
)
def test_cql_reuse_rejects_incompatible_table(monkeypatch, tmp_path, columns, indexes, error):
    session = FakeSession(columns=columns, indexes=indexes)

    with pytest.raises(ValueError, match=error):
        make_cql(monkeypatch, tmp_path, session=session, drop_old=False)


def test_cql_reuse_requires_existing_table(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r"does not exist.*--drop-old"):
        make_cql(monkeypatch, tmp_path, session=FakeSession(), drop_old=False)


def test_cql_insert_uses_prepared_concurrent_rows_and_numpy_vectors(monkeypatch, tmp_path):
    db, session, _clusters = make_cql(monkeypatch, tmp_path)
    db.session = session
    db._insert_statement = FakePrepared("INSERT")
    captured = {}

    def execute_concurrent(_session, statement, parameters, concurrency):
        captured.update(statement=statement, parameters=parameters, concurrency=concurrency)
        return [(True, None) for _ in parameters]

    monkeypatch.setattr(AstraDBCQL, "_execute_concurrent", staticmethod(execute_concurrent))

    inserted_count, error = db.insert_embeddings(
        embeddings=[np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])],
        metadata=[10, 11],
        labels_data=["a", "b"],
        tenant_labels_data=["tenant_a", "tenant_b"],
    )

    assert error is None
    assert inserted_count == 2
    assert captured["parameters"] == [
        (10, 10, "a", "tenant_a", [1.0, 2.0, 3.0]),
        (11, 11, "b", "tenant_b", [4.0, 5.0, 6.0]),
    ]
    assert captured["concurrency"] == 7
    assert db._inserted_count == 2


def test_cql_empty_insert_is_a_noop(monkeypatch, tmp_path):
    db, _session, _clusters = make_cql(monkeypatch, tmp_path)

    assert db.insert_embeddings(embeddings=[], metadata=[]) == (0, None)


def test_cql_partial_insert_is_non_retryable_and_preserves_count(monkeypatch, tmp_path):
    db, session, _clusters = make_cql(monkeypatch, tmp_path)
    db.session = session
    db._insert_statement = FakePrepared("INSERT")
    failure = RuntimeError("failed row")
    monkeypatch.setattr(
        AstraDBCQL,
        "_execute_concurrent",
        staticmethod(lambda *_args: [(True, None), (False, failure), (True, None)]),
    )

    inserted_count, error = db.insert_embeddings(
        embeddings=[[1.0, 0.0, 0.0]] * 3,
        metadata=[1, 2, 3],
        tenant_labels_data=["a", "b", "a"],
    )

    assert inserted_count == 2
    assert isinstance(error, PartialInsertError)
    assert error.non_retryable is True
    assert error.inserted_count == 2
    assert error.successful_tenants == {"a": 2}
    assert error.__cause__ is failure


def test_cql_filters_tenant_projections_and_ranked_ids(monkeypatch, tmp_path):
    db, session, _clusters = make_cql(monkeypatch, tmp_path)
    db.session = session
    session.search_rows = [SimpleNamespace(id="9", label="a"), SimpleNamespace(id=3, label="b")]

    db.prepare_filter(NewIntFilter(filter_rate=0.5, int_value=50))
    assert db.search_embedding(
        [1.0, 0.0, 0.0],
        k=3,
        payload_profile=PayloadProfile.SCALAR_LABEL,
        tenant="tenant_1",
    ) == [9, 3]
    assert session.prepare_calls[-1] == (
        "SELECT id, label FROM default_keyspace.vdbbench_test "
        "WHERE meta >= ? AND tenant = ? ORDER BY embedding ANN OF ? LIMIT ?"
    )
    assert session.execute_calls[-1][1] == (50, "tenant_1", [1.0, 0.0, 0.0], 3)

    db.prepare_filter(LabelFilter(label_percentage=0.01))
    db.search_embedding([1.0, 0.0, 0.0], payload_profile=PayloadProfile.VECTOR)
    assert session.prepare_calls[-1] == (
        "SELECT id, embedding FROM default_keyspace.vdbbench_test "
        "WHERE label = ? ORDER BY embedding ANN OF ? LIMIT ?"
    )
    assert session.execute_calls[-1][1] == ("label_1p", [1.0, 0.0, 0.0], 100)

    db.prepare_filter(NonFilter())
    db.search_embedding([1.0, 0.0, 0.0])
    assert session.prepare_calls[-1] == (
        "SELECT id FROM default_keyspace.vdbbench_test ORDER BY embedding ANN OF ? LIMIT ?"
    )


@pytest.mark.parametrize(("k", "expected_limit"), [(3, 12), (300, 1000)])
def test_cql_ann_overfetch_is_bounded_and_results_are_truncated(
    monkeypatch,
    tmp_path,
    k,
    expected_limit,
):
    db, session, _clusters = make_cql(
        monkeypatch,
        tmp_path,
        ann_overfetch_multiplier=4,
    )
    db.session = session
    session.search_rows = [SimpleNamespace(id=i) for i in range(1200)]

    ids = db.search_embedding([1.0, 0.0, 0.0], k=k)

    assert session.execute_calls[-1][1][-1] == expected_limit
    assert ids == list(range(k))


@pytest.mark.parametrize("k", [0, -1, 1001])
def test_cql_search_rejects_unsupported_k(monkeypatch, tmp_path, k):
    db, session, _clusters = make_cql(
        monkeypatch,
        tmp_path,
        ann_overfetch_multiplier=4,
    )
    db.session = session

    with pytest.raises(ValueError, match="between 1 and 1000"):
        db.search_embedding([1.0, 0.0, 0.0], k=k)


def test_cql_optimize_seeds_completed_count_for_streaming_copy(monkeypatch, tmp_path):
    db, _session, _clusters = make_cql(monkeypatch, tmp_path)
    observed = []

    def poll_insert_readiness(expected_count):
        observed.append((expected_count, db._completed_insert_count))
        return {"fully_searchable": True}

    monkeypatch.setattr(db, "poll_insert_readiness", poll_insert_readiness)

    db.optimize(321)

    assert observed == [(321, 321)]


def test_cql_readiness_uses_completed_count_and_bounded_vector_probes(monkeypatch, tmp_path):
    db, session, _clusters = make_cql(monkeypatch, tmp_path)
    db.session = session
    db.record_completed_insert_count(3)
    probes = [
        SimpleNamespace(id=1, embedding=[1.0, 0.0, 0.0], tenant=None),
        SimpleNamespace(id=2, embedding=[2.0, 0.0, 0.0], tenant="tenant_a"),
        SimpleNamespace(id=3, embedding=[3.0, 0.0, 0.0], tenant="tenant_b"),
    ]

    def execute_handler(query, parameters):
        if query.endswith("FROM default_keyspace.vdbbench_test LIMIT 3"):
            return probes
        if "WHERE id = %s ORDER BY embedding ANN OF %s LIMIT 1" in query:
            return [SimpleNamespace(id=int(parameters[0]))]
        return None

    session.execute_handler = execute_handler

    status = db.poll_insert_readiness(3)

    assert status["fully_searchable"] is True
    assert status["fully_indexed"] is True
    assert status["additional_parameters"] == {
        "readiness_basis": "completed_insert_count_and_bounded_pk_cql_vector_probes",
        "probe_count": 3,
        "estimated_document_count": None,
        "observed_inserted_count": 3,
        "indexed_status_inferred": True,
    }
    readiness_queries = [
        call for call in session.execute_calls if isinstance(call[0], str) and "ORDER BY embedding ANN OF %s" in call[0]
    ]
    assert len(readiness_queries) == 3
    assert all("WHERE id = %s" in query for query, _parameters, _timeout in readiness_queries)
    assert [parameters[0] for _query, parameters, _timeout in readiness_queries] == [1, 2, 3]


def test_cql_capabilities_registry_and_visual_identity():
    db = object.__new__(AstraDBCQL)

    assert all(
        db.supports_payload_profile(profile)
        for profile in (PayloadProfile.IDS_ONLY, PayloadProfile.SCALAR_LABEL, PayloadProfile.VECTOR)
    )
    assert db.supports_multitenant() is True
    assert DB.AstraDBCQL in DB_LIST
    assert DB.AstraDBCQL not in FTS_SUPPORTED_DBS
    assert DB_TO_ICON[DB.AstraDBCQL] == DB_TO_ICON[DB.AstraDB]
    assert COLOR_MAP[DB.AstraDBCQL.value] == "#6B47DC"
    assert COLOR_MAP[DB.AstraDB.value] == "#9B82E5"


def test_cql_registry_resolves_config_and_reports_optional_dependency():
    assert DB.AstraDBCQL.config_cls is AstraDBCQLConfig
    assert DB.AstraDBCQL.case_config_cls() is AstraDBCQLIndexConfig
    try:
        init_cls = DB.AstraDBCQL.init_cls
    except ModuleNotFoundError as exc:
        assert exc.name == "cassandra"
    else:
        assert init_cls is AstraDBCQL


def test_cql_cli_registration_defaults_and_zero_network_calls(monkeypatch, tmp_path):
    bundle = tmp_path / "secure-connect-test.zip"
    bundle.write_bytes(b"test")
    captured = {}
    monkeypatch.setattr(astra_cql_cli, "run", lambda **kwargs: captured.update(kwargs))

    result = CliRunner().invoke(
        cli,
        [
            "astradb-cql",
            "--ann-overfetch-multiplier",
            "4",
            "--dry-run",
        ],
        env={
            "ASTRA_DB_CQL_SECURE_CONNECT_BUNDLE": str(bundle),
            "ASTRA_DB_APPLICATION_TOKEN": "secret",
        },
    )

    assert result.exit_code == 0, result.output
    assert captured["db"] == DB.AstraDBCQL
    assert captured["db_config"].keyspace == "default_keyspace"
    assert captured["db_config"].secure_connect_bundle == bundle
    assert captured["db_config"].token.get_secret_value() == "secret"
    assert captured["db_config"].table_name == "vdbbench_test"
    assert captured["db_config"].insert_concurrency == 20
    assert captured["db_config"].connect_timeout_ms == 30_000
    assert captured["db_config"].request_timeout_ms == 30_000
    assert captured["db_case_config"].ann_overfetch_multiplier == 4
    assert captured["db_case_config"].metric_type == MetricType.COSINE


def test_cql_assembler_propagates_selected_dataset_metric(tmp_path):
    bundle = tmp_path / "secure-connect-test.zip"
    bundle.write_bytes(b"test")
    task = TaskConfig(
        db=DB.AstraDBCQL,
        db_config=AstraDBCQLConfig(
            token=SecretStr("secret"),
            secure_connect_bundle=bundle,
        ),
        db_case_config=AstraDBCQLIndexConfig(metric_type=MetricType.L2),
        case_config=CaseConfig(case_id=CaseType.Performance1536D50K),
    )

    Assembler.assemble("run-id", task, DatasetSource.S3)

    assert task.db_case_config.metric_type == MetricType.COSINE


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("ASTRA_DB_CQL_SECURE_CONNECT_BUNDLE") or not os.getenv("ASTRA_DB_APPLICATION_TOKEN"),
    reason="ASTRA_DB_CQL_SECURE_CONNECT_BUNDLE and ASTRA_DB_APPLICATION_TOKEN are required",
)
def test_astra_cql_live_smoke():
    pytest.importorskip("cassandra")
    bundle = pathlib.Path(os.environ["ASTRA_DB_CQL_SECURE_CONNECT_BUNDLE"])
    token = os.environ["ASTRA_DB_APPLICATION_TOKEN"]
    keyspace = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")
    table_name = os.getenv("ASTRA_DB_CQL_SMOKE_TABLE") or f"vdbbench_smoke_{uuid.uuid4().hex[:16]}"
    db = None
    cleanup_cluster = None
    try:
        db = AstraDBCQL(
            dim=3,
            db_config={
                "token": token,
                "secure_connect_bundle": str(bundle),
                "keyspace": keyspace,
                "table_name": table_name,
                "insert_concurrency": 2,
                "connect_timeout_ms": 30_000,
                "request_timeout_ms": 30_000,
            },
            db_case_config=AstraDBCQLIndexConfig(metric_type=MetricType.COSINE),
            drop_old=True,
            with_scalar_labels=True,
        )
        with db.init():
            count, error = db.insert_embeddings(
                embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.8, 0.2, 0.0]],
                metadata=[1, 2, 3],
                labels_data=["label_1p", "other", "label_1p"],
                tenant_labels_data=["tenant_a", "tenant_b", "tenant_a"],
            )
            assert error is None
            assert count == 3
            db.record_completed_insert_count(3)

            deadline = time.monotonic() + 60
            while not db.poll_insert_readiness(3)["fully_searchable"]:
                if time.monotonic() >= deadline:
                    pytest.fail("Astra DB CQL table did not become searchable within 60 seconds")
                time.sleep(1)

            db.prepare_filter(LabelFilter(label_percentage=0.01))
            ids = db.search_embedding(
                [1.0, 0.0, 0.0],
                k=3,
                payload_profile=PayloadProfile.SCALAR_LABEL,
                tenant="tenant_a",
            )
            assert ids
            assert set(ids).issubset({1, 3})

            db.prepare_filter(NewIntFilter(filter_rate=0.5, int_value=2))
            ids = db.search_embedding(
                [1.0, 0.0, 0.0],
                k=3,
                payload_profile=PayloadProfile.VECTOR,
            )
            assert set(ids).issubset({2, 3})
    finally:
        if db is not None:
            cleanup_cluster, cleanup_session = db._open_connection()
            cleanup_session.execute(
                f"DROP TABLE IF EXISTS {keyspace}.{table_name}",
                timeout=60,
            )
        if cleanup_cluster is not None:
            cleanup_cluster.shutdown()
