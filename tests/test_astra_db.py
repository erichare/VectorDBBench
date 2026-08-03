# ruff: noqa: ANN001, N818, PLC0415, PT017, S105

import os
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import ujson
from click.testing import CliRunner
from pydantic import SecretStr, ValidationError

from vectordb_bench import config as app_config
from vectordb_bench.backend.assembler import Assembler
from vectordb_bench.backend.cases import CaseType
from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import MetricType, PartialInsertError
from vectordb_bench.backend.clients.astra_db import cli as astra_cli
from vectordb_bench.backend.clients.astra_db.astra_db import (
    ASTRA_REQUIRED_INDEXED_FIELDS,
    AstraDB,
)
from vectordb_bench.backend.clients.astra_db.config import AstraDBConfig, AstraDBIndexConfig
from vectordb_bench.backend.data_source import DatasetSource
from vectordb_bench.backend.filter import LabelFilter, NewIntFilter, NonFilter
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.cli.vectordbbench import cli
from vectordb_bench.frontend.config.dbCaseConfigs import DB_LIST, FTS_SUPPORTED_DBS
from vectordb_bench.frontend.config.styles import COLOR_MAP, DB_TO_ICON
from vectordb_bench.frontend.utils import inputIsPassword
from vectordb_bench.metric import Metric
from vectordb_bench.models import CaseConfig, CaseResult, TaskConfig
from vectordb_bench.models import TestResult as BenchmarkTestResult
from vectordb_bench.results import getLeaderboardDataV2


class FakeCollectionDefinition:
    def __init__(self):
        self.vector = SimpleNamespace(dimension=None, metric=None)
        self.indexing = None

    @classmethod
    def builder(cls):
        return cls()

    def with_vector_dimension(self, dimension):
        self.vector.dimension = dimension
        return self

    def with_vector_metric(self, metric):
        self.vector.metric = metric
        return self

    def with_indexing(self, mode, fields):
        self.indexing = {mode: fields}
        return self

    def build(self):
        return self


class FakeDatabase:
    def __init__(self, descriptors=None, collection=None):
        self.descriptors = list(descriptors or [])
        self.collection = collection
        self.dropped = []
        self.created = []

    def list_collections(self, **kwargs):
        self.list_kwargs = kwargs
        return list(self.descriptors)

    def drop_collection(self, name, **kwargs):
        self.dropped.append((name, kwargs))

    def create_collection(self, name, **kwargs):
        self.created.append((name, kwargs))
        return self.collection

    def get_collection(self, name):
        self.requested_collection_name = name
        return self.collection


class FakeDataAPIClient:
    database = None
    instances = []

    def __init__(self, token):
        self.token = token
        self.__class__.instances.append(self)

    def get_database(self, api_endpoint, *, keyspace):
        self.api_endpoint = api_endpoint
        self.keyspace = keyspace
        return self.__class__.database


class FakeCollection:
    def __init__(self, *, inserted_ids=None, find_results=None, estimated_count=0):
        self.inserted_ids = inserted_ids
        self.find_results = list(find_results or [])
        self.estimated_count = estimated_count
        self.insert_calls = []
        self.find_calls = []

    def insert_many(self, documents, **kwargs):
        self.insert_calls.append((documents, kwargs))
        inserted_ids = self.inserted_ids
        if inserted_ids is None:
            inserted_ids = [document["_id"] for document in documents]
        return SimpleNamespace(inserted_ids=inserted_ids)

    def find(self, **kwargs):
        self.find_calls.append(kwargs)
        return list(self.find_results)

    def estimated_document_count(self, **kwargs):
        self.estimated_count_kwargs = kwargs
        return self.estimated_count


class FakePartialInsert(Exception):
    inserted_ids = []


def compatible_descriptor(*, dimension=3, metric="cosine", indexing=None):
    if indexing is None:
        indexing = {"allow": sorted(ASTRA_REQUIRED_INDEXED_FIELDS)}
    return SimpleNamespace(
        name="vdbbench_test",
        definition=SimpleNamespace(
            vector=SimpleNamespace(dimension=dimension, metric=metric),
            indexing=indexing,
        ),
    )


def make_astra(
    monkeypatch,
    *,
    database=None,
    collection=None,
    drop_old=True,
    metric_type=MetricType.COSINE,
    dimension=3,
):
    if database is None:
        database = FakeDatabase(collection=collection)
    FakeDataAPIClient.database = database
    FakeDataAPIClient.instances = []
    monkeypatch.setattr(AstraDB, "_data_api_client_cls", staticmethod(lambda: FakeDataAPIClient))
    monkeypatch.setattr(AstraDB, "_collection_definition_cls", staticmethod(lambda: FakeCollectionDefinition))
    monkeypatch.setattr(AstraDB, "_partial_insert_exception_cls", staticmethod(lambda: FakePartialInsert))
    return AstraDB(
        dim=dimension,
        db_config={
            "api_endpoint": "https://example.apps.astra.datastax.com",
            "token": "secret",
            "keyspace": "default_keyspace",
            "insert_concurrency": 7,
            "request_timeout_ms": 1234,
            "insert_timeout_ms": 5678,
        },
        db_case_config=AstraDBIndexConfig(metric_type=metric_type),
        collection_name="vdbbench_test",
        drop_old=drop_old,
    )


@pytest.mark.parametrize(
    ("metric_type", "astra_metric"),
    [
        (MetricType.COSINE, "cosine"),
        (MetricType.L2, "euclidean"),
        (MetricType.IP, "dot_product"),
        (MetricType.DP, "dot_product"),
    ],
)
def test_metric_mapping(metric_type, astra_metric):
    config = AstraDBIndexConfig(metric_type=metric_type)

    assert config.astra_metric == astra_metric
    assert config.index_param() == {"metric": astra_metric}


@pytest.mark.parametrize("metric_type", [None, MetricType.BM25, MetricType.HAMMING, MetricType.JACCARD])
def test_metric_mapping_rejects_unsupported_metrics(metric_type):
    with pytest.raises(ValueError, match="does not support benchmark metric"):
        _ = AstraDBIndexConfig(metric_type=metric_type).astra_metric


def test_connection_config_serializes_runtime_secret_and_redacts_output():
    config = AstraDBConfig(
        api_endpoint="https://example.apps.astra.datastax.com",
        token=SecretStr("top-secret"),
    )

    assert config.to_dict()["token"] == "top-secret"
    assert config.model_dump(mode="json")["token"] == "**********"
    assert BenchmarkTestResult._redact_sensitive_fields({"token": "top-secret"}) == {"token": "**********"}
    assert inputIsPassword("token") is True


@pytest.mark.parametrize("collection_name", ["not-valid!", "1starts_with_number", "_starts_with_underscore"])
def test_connection_config_validates_collection_name(collection_name):
    with pytest.raises(ValidationError, match="collection names"):
        AstraDBConfig(
            api_endpoint="https://example.apps.astra.datastax.com",
            token=SecretStr("secret"),
            collection_name=collection_name,
        )


def test_drop_old_drops_and_recreates_collection(monkeypatch):
    database = FakeDatabase(descriptors=[compatible_descriptor()])

    db = make_astra(monkeypatch, database=database, drop_old=True)

    assert database.dropped[0][0] == "vdbbench_test"
    name, create_kwargs = database.created[0]
    assert name == "vdbbench_test"
    definition = create_kwargs["definition"]
    assert definition.vector.dimension == 3
    assert definition.vector.metric == "cosine"
    assert set(definition.indexing["allow"]) == ASTRA_REQUIRED_INDEXED_FIELDS
    assert db.collection is None


def test_reuse_validates_compatible_collection(monkeypatch):
    database = FakeDatabase(descriptors=[compatible_descriptor()])

    make_astra(monkeypatch, database=database, drop_old=False)

    assert database.dropped == []
    assert database.created == []


@pytest.mark.parametrize(
    ("descriptor", "error"),
    [
        (compatible_descriptor(dimension=4), "dimension"),
        (compatible_descriptor(metric="euclidean"), "metric"),
        (compatible_descriptor(indexing={"allow": []}), "required indexed fields"),
        (compatible_descriptor(indexing={"allow": ["meta"]}), "required indexed fields"),
        (compatible_descriptor(indexing={"deny": ["tenant"]}), "required indexed fields"),
    ],
)
def test_reuse_rejects_incompatible_collection(monkeypatch, descriptor, error):
    database = FakeDatabase(descriptors=[descriptor])

    with pytest.raises(ValueError, match=error):
        make_astra(monkeypatch, database=database, drop_old=False)


def test_reuse_requires_existing_collection(monkeypatch):
    with pytest.raises(ValueError, match=r"does not exist.*--drop-old"):
        make_astra(monkeypatch, database=FakeDatabase(), drop_old=False)


def test_insert_converts_numpy_vectors_and_uses_astra_batch_limits(monkeypatch):
    collection = FakeCollection()
    db = make_astra(monkeypatch, collection=collection)
    db.collection = collection

    inserted_count, error = db.insert_embeddings(
        embeddings=[np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])],
        metadata=[10, 11],
        labels_data=["a", "b"],
        tenant_labels_data=["tenant_a", "tenant_b"],
    )

    assert error is None
    assert inserted_count == 2
    documents, kwargs = collection.insert_calls[0]
    assert documents == [
        {"_id": 10, "meta": 10, "$vector": [1.0, 2.0, 3.0], "label": "a", "tenant": "tenant_a"},
        {"_id": 11, "meta": 11, "$vector": [4.0, 5.0, 6.0], "label": "b", "tenant": "tenant_b"},
    ]
    assert kwargs == {
        "ordered": False,
        "chunk_size": 100,
        "concurrency": 7,
        "general_method_timeout_ms": 5678,
        "request_timeout_ms": 1234,
    }


def test_empty_insert_is_a_noop(monkeypatch):
    collection = FakeCollection()
    db = make_astra(monkeypatch, collection=collection)
    db.collection = collection

    assert db.insert_embeddings(embeddings=[], metadata=[]) == (0, None)
    assert collection.insert_calls == []


def test_partial_insert_is_non_retryable_and_preserves_successful_count(monkeypatch):
    class FakePartialInsert(Exception):
        def __init__(self, inserted_ids):
            super().__init__("partial")
            self.inserted_ids = inserted_ids

    class PartialCollection(FakeCollection):
        def insert_many(self, documents, **kwargs):
            self.insert_calls.append((documents, kwargs))
            raise FakePartialInsert([1, 3])

    collection = PartialCollection()
    db = make_astra(monkeypatch, collection=collection)
    db.collection = collection
    monkeypatch.setattr(AstraDB, "_partial_insert_exception_cls", staticmethod(lambda: FakePartialInsert))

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
    assert db._inserted_count == 2


def test_filters_tenant_combination_and_payload_projections(monkeypatch):
    collection = FakeCollection(find_results=[{"_id": "9"}, {"_id": 3}])
    db = make_astra(monkeypatch, collection=collection)
    db.collection = collection

    db.prepare_filter(NewIntFilter(filter_rate=0.5, int_value=50))
    assert db.expr == {"meta": {"$gte": 50}}
    assert db.search_embedding([1.0, 0.0, 0.0], tenant="tenant_1") == [9, 3]
    assert collection.find_calls[-1]["filter"] == {
        "$and": [
            {"meta": {"$gte": 50}},
            {"tenant": {"$eq": "tenant_1"}},
        ],
    }

    db.prepare_filter(LabelFilter(label_percentage=0.01))
    assert db.expr == {"label": {"$eq": "label_1p"}}
    db.search_embedding([1.0, 0.0, 0.0], payload_profile=PayloadProfile.SCALAR_LABEL)
    assert collection.find_calls[-1]["projection"] == {"_id": True, "label": True}

    db.prepare_filter(NonFilter())
    db.search_embedding([1.0, 0.0, 0.0], payload_profile=PayloadProfile.VECTOR)
    assert collection.find_calls[-1]["projection"] == {"_id": True, "$vector": True}
    assert collection.find_calls[-1]["filter"] == {}


@pytest.mark.parametrize("k", [0, -1, 1001])
def test_astra_search_rejects_unsupported_k(monkeypatch, k):
    collection = FakeCollection()
    db = make_astra(monkeypatch, collection=collection)
    db.collection = collection

    with pytest.raises(ValueError, match="between 1 and 1000"):
        db.search_embedding([1.0, 0.0, 0.0], k=k)

    assert collection.find_calls == []


def test_readiness_uses_insert_count_and_latest_worker_probes(monkeypatch):
    class ReadinessCollection(FakeCollection):
        def find(self, **kwargs):
            self.find_calls.append(kwargs)
            probe_filter = kwargs["filter"]
            if "$and" in probe_filter:
                probe_filter = probe_filter["$and"][0]
            return [{"_id": probe_filter["_id"]["$eq"]}]

    collection = ReadinessCollection(estimated_count=2)
    db = make_astra(monkeypatch, collection=collection)
    db.collection = collection
    db._inserted_count = 2
    db._readiness_probes = {
        1: {"_id": 10, "$vector": [1.0, 0.0, 0.0]},
        2: {"_id": 11, "$vector": [0.0, 1.0, 0.0], "tenant": "tenant_1"},
    }

    status = db.poll_insert_readiness(2)

    assert status["fully_searchable"] is True
    assert status["fully_indexed"] is True
    assert status["additional_parameters"] == {
        "readiness_basis": "successful_insert_count_and_latest_worker_vector_probes",
        "probe_count": 2,
        "estimated_document_count": 2,
        "observed_inserted_count": 2,
        "indexed_status_inferred": True,
    }
    assert len(collection.find_calls) == 2


def test_optimize_reuses_readiness_poll_loop(monkeypatch):
    db = object.__new__(AstraDB)
    db._completed_insert_count = 0
    statuses = iter(
        [
            {"fully_searchable": False},
            {"fully_searchable": True},
        ],
    )
    calls = []
    monkeypatch.setattr(
        db,
        "poll_insert_readiness",
        lambda expected: calls.append((expected, db._completed_insert_count)) or next(statuses),
    )
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    db.optimize(data_size=25)

    assert calls == [(25, 25), (25, 25)]


def test_astra_data_api_capabilities_and_leaderboard_display_identity():
    db = object.__new__(AstraDB)

    assert all(
        db.supports_payload_profile(profile)
        for profile in (PayloadProfile.IDS_ONLY, PayloadProfile.SCALAR_LABEL, PayloadProfile.VECTOR)
    )
    assert db.supports_multitenant() is True
    assert DB.AstraDB in DB_LIST
    assert DB.AstraDB not in FTS_SUPPORTED_DBS
    assert DB_TO_ICON[DB.AstraDB].startswith("data:image/svg+xml,")
    assert COLOR_MAP[DB.AstraDB.value] == "#9B82E5"


def test_internal_result_is_exported_to_leaderboard_feed(monkeypatch, tmp_path):
    result = BenchmarkTestResult(
        run_id="astra-internal",
        task_label="standard_2025",
        timestamp=time.time(),
        results=[
            CaseResult(
                metrics=Metric(qps=123.4, serial_latency_p99=12.3, recall=0.95),
                task_config=TaskConfig(
                    db=DB.AstraDB,
                    db_config=AstraDBConfig(
                        api_endpoint="https://example.apps.astra.datastax.com",
                        token=SecretStr("secret"),
                        db_label="internal",
                    ),
                    db_case_config=AstraDBIndexConfig(metric_type=MetricType.COSINE),
                    case_config=CaseConfig(case_id=CaseType.Performance1536D50K),
                ),
            ),
        ],
    )
    monkeypatch.setattr(getLeaderboardDataV2.BenchMarkRunner, "get_results", lambda: [result])
    monkeypatch.setattr(app_config, "RESULTS_LOCAL_DIR", tmp_path)

    getLeaderboardDataV2.main()

    output = ujson.loads((tmp_path / "leaderboard_v2.json").read_text())
    assert output[0]["db"] == "AstraDB-DataAPI-Collections"
    assert output[0]["db_name"] == "AstraDB-DataAPI-Collections-internal"
    assert output[0]["qps"] == 123.4


def test_registry_resolves_config_and_reports_optional_dependency():
    assert DB.AstraDB.config_cls is AstraDBConfig
    assert DB.AstraDB.case_config_cls() is AstraDBIndexConfig
    try:
        init_cls = DB.AstraDB.init_cls
    except ModuleNotFoundError as exc:
        assert exc.name == "astrapy"
    else:
        assert init_cls is AstraDB


def test_astra_cli_registration_defaults_and_zero_network_calls(monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(astra_cli, "run", fake_run)

    result = CliRunner().invoke(
        cli,
        ["astradb", "--dry-run"],
        env={
            "ASTRA_DB_API_ENDPOINT": "https://example.apps.astra.datastax.com",
            "ASTRA_DB_APPLICATION_TOKEN": "secret",
        },
    )

    assert result.exit_code == 0, result.output
    assert captured["db"] == DB.AstraDB
    assert captured["db_config"].keyspace == "default_keyspace"
    assert captured["db_config"].api_endpoint == "https://example.apps.astra.datastax.com"
    assert captured["db_config"].token.get_secret_value() == "secret"
    assert captured["db_config"].collection_name == "vdbbench_test"
    assert captured["db_config"].insert_concurrency == 20
    assert captured["db_config"].request_timeout_ms == 30_000
    assert captured["db_config"].insert_timeout_ms == 300_000
    assert captured["db_case_config"].metric_type == MetricType.COSINE


def test_assembler_propagates_selected_dataset_metric():
    task = TaskConfig(
        db=DB.AstraDB,
        db_config=AstraDBConfig(
            api_endpoint="https://example.apps.astra.datastax.com",
            token=SecretStr("secret"),
        ),
        db_case_config=AstraDBIndexConfig(metric_type=MetricType.L2),
        case_config=CaseConfig(case_id=CaseType.Performance1536D50K),
    )

    Assembler.assemble("run-id", task, DatasetSource.S3)

    assert task.db_case_config.metric_type == MetricType.COSINE


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("ASTRA_DB_API_ENDPOINT") or not os.getenv("ASTRA_DB_APPLICATION_TOKEN"),
    reason="ASTRA_DB_API_ENDPOINT and ASTRA_DB_APPLICATION_TOKEN are required",
)
def test_astra_live_smoke():
    pytest.importorskip("astrapy")
    from astrapy import DataAPIClient

    endpoint = os.environ["ASTRA_DB_API_ENDPOINT"]
    token = os.environ["ASTRA_DB_APPLICATION_TOKEN"]
    keyspace = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")
    collection_name = f"vdbbench_smoke_{uuid.uuid4().hex[:16]}"
    config = {
        "api_endpoint": endpoint,
        "token": token,
        "keyspace": keyspace,
        "request_timeout_ms": 30_000,
        "insert_timeout_ms": 300_000,
        "insert_concurrency": 2,
    }
    database = DataAPIClient(token=token).get_database(endpoint, keyspace=keyspace)
    db = None
    try:
        db = AstraDB(
            dim=3,
            db_config=config,
            db_case_config=AstraDBIndexConfig(metric_type=MetricType.COSINE),
            collection_name=collection_name,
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

            deadline = time.monotonic() + 60
            while not db.poll_insert_readiness(3)["fully_searchable"]:
                if time.monotonic() >= deadline:
                    pytest.fail("Astra DB collection did not become searchable within 60 seconds")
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
        try:
            database.drop_collection(collection_name, collection_admin_timeout_ms=60_000)
        except Exception:
            if db is not None:
                raise
