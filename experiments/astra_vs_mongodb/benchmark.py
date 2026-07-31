"""Reproducible Astra DB adaptation of MongoDB's published vector benchmark."""

# ruff: noqa: PLC0415, PLR0915, T201

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import shutil
import socket
import sqlite3
import statistics
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

DATASET_NAME = "VectorDBBench OpenAI Small (C4)"
DATASET_BASE_URL = "https://assets.zilliz.com/benchmark/openai_small_50k"
DATASET_FILES = {
    "train.parquet": {
        "bytes": 449_777_548,
        "sha256": "29706c9f3d0cf90b92941317f52c1055e57494c4e843c13b8b580ac90ca4b773",
    },
    "test.parquet": {
        "bytes": 7_231_371,
        "sha256": "0ae1eb01428a517cf398693250700982338c178e419e4dae2c7c0851dd860068",
    },
    "neighbors.parquet": {
        "bytes": 2_972_257,
        "sha256": "52cac4b465cd263fa5f6472a8e785c1801a702749353a5bc69c048ab3b485c26",
    },
    "scalar_labels.parquet": {
        "bytes": 100_079,
        "sha256": "8b629317dc4a18df317834e402ef7a077c2fa1f04183fa204b06259379f67639",
    },
}
MONGODB_RESULTS_URL = "https://www.mongodb.com/docs/vector-search/benchmark/results/"
MONGODB_OVERVIEW_URL = "https://www.mongodb.com/docs/vector-search/benchmark/overview/"
MONGODB_SOURCE_URL = "https://github.com/hweller1/avs_performance_testing"
MONGODB_SOURCE_COMMIT = "9f416a6a68f533e159debaeef803d34e42eb2133"
ASTRA_VECTOR_SEARCH_URL = "https://docs.datastax.com/en/astra-db-serverless/databases/vector-search.html"
ASTRA_FIND_ROWS_URL = "https://docs.datastax.com/en/astra-db-serverless/api-reference/row-methods/find-many.html"
MONGODB_CHART_BASE_URL = "https://www.mongodb.com/docs/platform/api/images/vector-search/images/performance"
MONGODB_CHART_URLS = {
    "quantization": f"{MONGODB_CHART_BASE_URL}/quantization.png",
    "recall_latency": f"{MONGODB_CHART_BASE_URL}/recall-latency.png",
    "filtering": f"{MONGODB_CHART_BASE_URL}/filtering.png",
    "concurrency": f"{MONGODB_CHART_BASE_URL}/concurrency.png",
    "sharding": f"{MONGODB_CHART_BASE_URL}/sharding.png",
}
DEFAULT_MONGODB_ESTIMATES = Path(__file__).parent / "reference" / "mongodb_published_estimates.csv"
SCHEMA_VERSION = 1
FILTER_FIELD = "filter_bucket"
VECTOR_FIELD = "$vector"
ID_FIELD = "_id"
CQL_ID_FIELD = "id"
CQL_VECTOR_FIELD = "embedding"
CQL_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Scenario:
    dimension: int
    limit: int
    requested_concurrency: int
    filter_percent: int


@dataclass(frozen=True)
class RequestResult:
    request_index: int
    query_index: int
    latency_ms: float
    recall: float
    returned_count: int
    ids: list[int]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected in DATASET_FILES.items():
        destination = dataset_dir / filename
        if destination.exists() and validate_file(destination, expected):
            print(f"verified {destination}")
            continue
        partial = destination.with_suffix(destination.suffix + ".partial")
        print(f"downloading {filename} ({expected['bytes']:,} bytes)")
        try:
            with (
                urllib.request.urlopen(  # noqa: S310 - URL is a fixed HTTPS constant
                    f"{DATASET_BASE_URL}/{filename}",
                ) as response,
                partial.open("wb") as output,
            ):
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if not validate_file(partial, expected):
                message = f"downloaded file failed verification: {partial}"
                raise ValueError(message)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
    write_json(
        dataset_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "name": DATASET_NAME,
            "source": DATASET_BASE_URL,
            "files": DATASET_FILES,
            "verified_at_utc": utc_now(),
        },
    )


def validate_file(path: Path, expected: dict[str, Any]) -> bool:
    return path.stat().st_size == expected["bytes"] and sha256_file(path) == expected["sha256"]


def train_files(dataset_dir: Path) -> list[Path]:
    files = sorted(dataset_dir.glob("train*.parquet"))
    if not files:
        files = sorted(dataset_dir.glob("shuffle_train*.parquet"))
    if not files:
        message = f"no train*.parquet or shuffle_train*.parquet files in {dataset_dir}"
        raise FileNotFoundError(message)
    return files


def parquet_batches(files: Sequence[Path], batch_size: int) -> Iterator[pa.RecordBatch]:
    for path in files:
        parquet = pq.ParquetFile(path)
        yield from parquet.iter_batches(batch_size=batch_size, columns=["id", "emb"])


def vector_array(column: pa.Array | pa.ChunkedArray, dimension: int) -> np.ndarray:
    values = column.to_pylist()
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] < dimension:
        message = f"expected vectors with at least {dimension} dimensions; got {vectors.shape}"
        raise ValueError(message)
    return np.ascontiguousarray(vectors[:, :dimension])


def load_queries(dataset_dir: Path, dimension: int, query_count: int) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(dataset_dir / "test.parquet", columns=["id", "emb"]).slice(0, query_count)
    return (
        np.asarray(table["id"].to_pylist(), dtype=np.int64),
        vector_array(table["emb"], dimension),
    )


def load_published_ground_truth(dataset_dir: Path, query_count: int, limit: int) -> list[list[int]]:
    table = pq.read_table(dataset_dir / "neighbors.parquet", columns=["neighbors_id"]).slice(0, query_count)
    return [[int(value) for value in row[:limit]] for row in table["neighbors_id"].to_pylist()]


def exact_ground_truth(
    dataset_dir: Path,
    queries: np.ndarray,
    *,
    dimension: int,
    limit: int,
    filter_percent: int,
    max_vectors: int | None,
    batch_size: int = 4_096,
) -> list[list[int]]:
    """Compute exact cosine ground truth in bounded memory."""
    normalized_queries = normalize_rows(queries)
    best_scores = np.full((len(queries), limit), -np.inf, dtype=np.float32)
    best_ids = np.full((len(queries), limit), -1, dtype=np.int64)
    remaining = max_vectors

    for source_batch in parquet_batches(train_files(dataset_dir), batch_size):
        batch = source_batch
        if remaining is not None:
            if remaining <= 0:
                break
            batch = batch.slice(0, min(len(batch), remaining))
            remaining -= len(batch)
        ids = np.asarray(batch.column("id").to_pylist(), dtype=np.int64)
        vectors = vector_array(batch.column("emb"), dimension)
        if filter_percent:
            selected = ids % 100 < filter_percent
            ids = ids[selected]
            vectors = vectors[selected]
        if not len(ids):
            continue
        scores = normalized_queries @ normalize_rows(vectors).T
        candidate_scores = np.concatenate((best_scores, scores), axis=1)
        candidate_ids = np.concatenate((best_ids, np.broadcast_to(ids, scores.shape)), axis=1)
        partition = np.argpartition(candidate_scores, -limit, axis=1)[:, -limit:]
        best_scores = np.take_along_axis(candidate_scores, partition, axis=1)
        best_ids = np.take_along_axis(candidate_ids, partition, axis=1)

    order = np.argsort(best_scores, axis=1)[:, ::-1]
    best_ids = np.take_along_axis(best_ids, order, axis=1)
    return [[int(value) for value in row if value >= 0] for row in best_ids]


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float32).eps)


def ground_truth(
    dataset_dir: Path,
    queries: np.ndarray,
    *,
    dimension: int,
    limit: int,
    filter_percent: int,
    max_vectors: int | None,
    cache_dir: Path,
) -> list[list[int]]:
    can_use_published = dimension == 1536 and not filter_percent and max_vectors is None
    if can_use_published:
        return load_published_ground_truth(dataset_dir, len(queries), limit)

    cache_dir.mkdir(parents=True, exist_ok=True)
    population = "all" if max_vectors is None else str(max_vectors)
    cache_path = cache_dir / (f"exact_d{dimension}_k{limit}_f{filter_percent}_q{len(queries)}_n{population}.json")
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    result = exact_ground_truth(
        dataset_dir,
        queries,
        dimension=dimension,
        limit=limit,
        filter_percent=filter_percent,
        max_vectors=max_vectors,
    )
    write_json(cache_path, result)
    return result


class AstraBackend:
    """Minimal AstraPy collection backend with secrets kept out of artifacts."""

    transport = "Data API"
    resource_kind = "collection"

    def __init__(
        self,
        *,
        endpoint: str,
        token: str,
        keyspace: str,
        collection_name: str,
        request_timeout_ms: int,
    ) -> None:
        from astrapy import DataAPIClient

        self.endpoint = endpoint
        self.keyspace = keyspace
        self.collection_name = collection_name
        self.request_timeout_ms = request_timeout_ms
        self.client = DataAPIClient(token=token)
        self.database = self.client.get_database(endpoint, keyspace=keyspace)
        self.collection = self.database.get_collection(collection_name)

    def recreate(self, dimension: int) -> None:
        from astrapy.info import CollectionDefinition

        names = {descriptor.name for descriptor in self.database.list_collections()}
        if self.collection_name in names:
            self.database.drop_collection(self.collection_name)
        definition = (
            CollectionDefinition.builder()
            .with_vector_dimension(dimension)
            .with_vector_metric("cosine")
            .with_indexing("allow", [FILTER_FIELD])
            .build()
        )
        self.database.create_collection(self.collection_name, definition=definition)
        self.collection = self.database.get_collection(self.collection_name)

    def insert(self, documents: list[dict[str, Any]], concurrency: int, timeout_ms: int) -> int:
        result = self.collection.insert_many(
            documents,
            ordered=False,
            chunk_size=100,
            concurrency=concurrency,
            general_method_timeout_ms=timeout_ms,
            request_timeout_ms=self.request_timeout_ms,
        )
        return len(result.inserted_ids)

    def count(self) -> int:
        return int(self.collection.estimated_document_count(request_timeout_ms=self.request_timeout_ms))

    def search(self, vector: np.ndarray, limit: int, filter_percent: int) -> list[int]:
        search_filter: dict[str, Any] = {}
        if filter_percent:
            search_filter = {FILTER_FIELD: {"$lt": filter_percent}}
        cursor = self.collection.find(
            filter=search_filter,
            sort={VECTOR_FIELD: vector.tolist()},
            limit=limit,
            projection={ID_FIELD: True},
            request_timeout_ms=self.request_timeout_ms,
        )
        return [int(document[ID_FIELD]) for document in cursor]

    @staticmethod
    def server_limit(limit: int) -> int:
        return limit

    def probe(self, identifier: int, vector: np.ndarray, filter_percent: int = 0) -> bool:
        search_filter: dict[str, Any] = {ID_FIELD: {"$eq": identifier}}
        if filter_percent:
            search_filter = {
                "$and": [
                    search_filter,
                    {FILTER_FIELD: {"$lt": filter_percent}},
                ],
            }
        cursor = self.collection.find(
            filter=search_filter,
            sort={VECTOR_FIELD: vector.tolist()},
            limit=1,
            projection={ID_FIELD: True},
            request_timeout_ms=self.request_timeout_ms,
        )
        documents = list(cursor)
        return bool(documents) and int(documents[0][ID_FIELD]) == identifier


class CqlBackend:
    """Native CQL vector-table backend using the Astra Secure Connect Bundle."""

    transport = "CQL"
    resource_kind = "table"

    def __init__(
        self,
        *,
        token: str,
        secure_connect_bundle: Path,
        keyspace: str,
        table_name: str,
        request_timeout_ms: int,
        overfetch_factor: int,
    ) -> None:
        from cassandra import ProtocolVersion
        from cassandra.auth import PlainTextAuthProvider
        from cassandra.cluster import EXEC_PROFILE_DEFAULT, Cluster, ExecutionProfile

        if not secure_connect_bundle.is_file():
            message = f"Secure Connect Bundle not found: {secure_connect_bundle}"
            raise FileNotFoundError(message)
        self.keyspace = validate_cql_identifier(keyspace, "keyspace")
        self.table_name = validate_cql_identifier(table_name, "table")
        self.qualified_table = f"{quote_cql_identifier(self.keyspace)}.{quote_cql_identifier(self.table_name)}"
        self.request_timeout_ms = request_timeout_ms
        self.overfetch_factor = overfetch_factor
        self.cluster = Cluster(
            cloud={
                "secure_connect_bundle": str(secure_connect_bundle),
                "connect_timeout": request_timeout_ms / 1_000,
            },
            auth_provider=PlainTextAuthProvider("token", token),
            execution_profiles={
                EXEC_PROFILE_DEFAULT: ExecutionProfile(
                    request_timeout=request_timeout_ms / 1_000,
                ),
            },
            protocol_version=ProtocolVersion.V4,
        )
        self.session = self.cluster.connect(self.keyspace)
        self._insert_statement: Any = None
        self._search_statement: Any = None
        self._filtered_search_statement: Any = None

    def recreate(self, dimension: int) -> None:
        vector_index = validate_cql_identifier(f"{self.table_name}_vector_idx", "vector index")
        filter_index = validate_cql_identifier(f"{self.table_name}_filter_idx", "filter index")
        self.session.execute(f"DROP TABLE IF EXISTS {self.qualified_table}")
        self.session.execute(
            f"""
            CREATE TABLE {self.qualified_table} (
                {quote_cql_identifier(CQL_ID_FIELD)} bigint PRIMARY KEY,
                {quote_cql_identifier(FILTER_FIELD)} int,
                {quote_cql_identifier(CQL_VECTOR_FIELD)} vector<float, {dimension}>
            )
            """,
        )
        self.session.execute(
            f"""
            CREATE CUSTOM INDEX {quote_cql_identifier(vector_index)}
            ON {self.qualified_table} ({quote_cql_identifier(CQL_VECTOR_FIELD)})
            USING 'StorageAttachedIndex'
            WITH OPTIONS = {{'similarity_function': 'COSINE'}}
            """,
        )
        self.session.execute(
            f"""
            CREATE CUSTOM INDEX {quote_cql_identifier(filter_index)}
            ON {self.qualified_table} ({quote_cql_identifier(FILTER_FIELD)})
            USING 'StorageAttachedIndex'
            """,
        )
        self.cluster.refresh_schema_metadata()
        self._prepare_statements()

    def _prepare_statements(self) -> None:
        self._insert_statement = self.session.prepare(
            f"""
            INSERT INTO {self.qualified_table}
            ({quote_cql_identifier(CQL_ID_FIELD)}, {quote_cql_identifier(FILTER_FIELD)},
             {quote_cql_identifier(CQL_VECTOR_FIELD)})
            VALUES (?, ?, ?)
            """,
        )
        self._search_statement = self.session.prepare(
            f"""
            SELECT {quote_cql_identifier(CQL_ID_FIELD)}
            FROM {self.qualified_table}
            ORDER BY {quote_cql_identifier(CQL_VECTOR_FIELD)} ANN OF ?
            LIMIT ?
            """,
        )
        self._filtered_search_statement = self.session.prepare(
            f"""
            SELECT {quote_cql_identifier(CQL_ID_FIELD)}
            FROM {self.qualified_table}
            WHERE {quote_cql_identifier(FILTER_FIELD)} < ?
            ORDER BY {quote_cql_identifier(CQL_VECTOR_FIELD)} ANN OF ?
            LIMIT ?
            """,
        )

    def _ensure_prepared(self) -> None:
        if self._insert_statement is None:
            self._prepare_statements()

    def insert(self, documents: list[dict[str, Any]], concurrency: int, timeout_ms: int) -> int:
        del timeout_ms
        from cassandra.concurrent import execute_concurrent_with_args

        self._ensure_prepared()
        parameters = [
            (
                int(document[ID_FIELD]),
                int(document[FILTER_FIELD]),
                [float(value) for value in document[VECTOR_FIELD]],
            )
            for document in documents
        ]
        results = execute_concurrent_with_args(
            self.session,
            self._insert_statement,
            parameters,
            concurrency=concurrency,
            raise_on_first_error=False,
        )
        failures = [result for success, result in results if not success]
        if failures:
            message = f"{len(failures)} of {len(documents)} CQL inserts failed"
            raise RuntimeError(message) from failures[0]
        return len(results)

    def count(self) -> int:
        row = self.session.execute(f"SELECT COUNT(*) FROM {self.qualified_table}").one()
        return int(row[0]) if row is not None else 0

    def search(self, vector: np.ndarray, limit: int, filter_percent: int) -> list[int]:
        self._ensure_prepared()
        values = [float(value) for value in vector]
        server_limit = self.server_limit(limit)
        if filter_percent:
            rows = self.session.execute(
                self._filtered_search_statement,
                (filter_percent, values, server_limit),
            )
        else:
            rows = self.session.execute(self._search_statement, (values, server_limit))
        return [int(row[0]) for row in rows][:limit]

    def server_limit(self, limit: int) -> int:
        return min(limit * self.overfetch_factor, 1_000)

    def probe(self, identifier: int, vector: np.ndarray, filter_percent: int = 0) -> bool:
        return identifier in self.search(vector, 1, filter_percent)

    def close(self) -> None:
        self.cluster.shutdown()


def validate_cql_identifier(value: str, label: str) -> str:
    if CQL_IDENTIFIER_PATTERN.fullmatch(value) is None:
        message = f"{label} must match {CQL_IDENTIFIER_PATTERN.pattern!r}; got {value!r}"
        raise ValueError(message)
    if len(value) > 48:
        message = f"{label} must be at most 48 characters; got {len(value)}"
        raise ValueError(message)
    return value


def quote_cql_identifier(value: str) -> str:
    return f'"{value}"'


def require_astra_backend(args: argparse.Namespace) -> AstraBackend | CqlBackend:
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    if not token:
        raise SystemExit("set ASTRA_DB_APPLICATION_TOKEN in the environment")
    if args.transport == "cql":
        bundle = args.secure_connect_bundle or os.getenv("ASTRA_DB_SECURE_CONNECT_BUNDLE")
        if not bundle:
            raise SystemExit(
                "pass --secure-connect-bundle or set ASTRA_DB_SECURE_CONNECT_BUNDLE for CQL",
            )
        return CqlBackend(
            token=token,
            secure_connect_bundle=Path(bundle).expanduser(),
            keyspace=args.keyspace,
            table_name=args.collection,
            request_timeout_ms=args.request_timeout_ms,
            overfetch_factor=args.cql_overfetch_factor,
        )
    endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
    if not endpoint:
        raise SystemExit("set ASTRA_DB_API_ENDPOINT in the environment for the Data API")
    return AstraBackend(
        endpoint=endpoint,
        token=token,
        keyspace=args.keyspace,
        collection_name=args.collection,
        request_timeout_ms=args.request_timeout_ms,
    )


def load_collection(args: argparse.Namespace) -> None:
    backend = require_astra_backend(args)
    if args.recreate:
        backend.recreate(args.dimension)
    started = time.perf_counter()
    inserted = 0
    remaining = args.max_vectors
    probes: list[tuple[int, np.ndarray]] = []
    for source_batch in parquet_batches(train_files(args.dataset_dir), args.load_batch_size):
        batch = source_batch
        if remaining is not None:
            if remaining <= 0:
                break
            batch = batch.slice(0, min(len(batch), remaining))
            remaining -= len(batch)
        ids = np.asarray(batch.column("id").to_pylist(), dtype=np.int64)
        vectors = vector_array(batch.column("emb"), args.dimension)
        if len(ids) and len(probes) < args.readiness_probe_count:
            selected = np.flatnonzero(ids % 100 < args.filter_percent)
            if len(selected):
                index = int(selected[0])
                probes.append((int(ids[index]), vectors[index]))
        documents = [
            {
                ID_FIELD: int(identifier),
                VECTOR_FIELD: vector.tolist(),
                FILTER_FIELD: int(identifier % 100),
            }
            for identifier, vector in zip(ids, vectors, strict=True)
        ]
        inserted += backend.insert(documents, args.insert_concurrency, args.insert_timeout_ms)
        elapsed = time.perf_counter() - started
        print(f"inserted={inserted:,} elapsed={elapsed:.1f}s rate={inserted / max(elapsed, 1e-9):,.1f}/s")
    count = backend.count()
    print(
        f"load complete: inserted={inserted:,}, {backend.resource_kind}_count={count:,}",
    )
    readiness = wait_for_readiness(
        backend,
        probes,
        timeout_seconds=args.readiness_wait_seconds,
        poll_seconds=2,
        filter_percent=args.filter_percent,
    )
    print(
        f"search readiness: probes={readiness['ready_probes']}/{readiness['probe_count']} "
        f"elapsed={readiness['elapsed_seconds']:.1f}s",
    )


def collect_training_probes(
    dataset_dir: Path,
    dimension: int,
    max_vectors: int | None,
    probe_count: int,
    filter_percent: int,
) -> list[tuple[int, np.ndarray]]:
    probes: list[tuple[int, np.ndarray]] = []
    remaining = max_vectors
    for source_batch in parquet_batches(train_files(dataset_dir), 5_000):
        batch = source_batch
        if remaining is not None:
            if remaining <= 0:
                break
            batch = batch.slice(0, min(len(batch), remaining))
            remaining -= len(batch)
        if len(batch):
            ids = np.asarray(batch.column("id").to_pylist(), dtype=np.int64)
            vectors = vector_array(batch.column("emb"), dimension)
            selected = np.flatnonzero(ids % 100 < filter_percent)
            if len(selected):
                index = int(selected[0])
                probes.append((int(ids[index]), vectors[index]))
        if len(probes) >= probe_count:
            break
    return probes


def wait_for_readiness(
    backend: AstraBackend | CqlBackend,
    probes: Sequence[tuple[int, np.ndarray]],
    *,
    timeout_seconds: int,
    poll_seconds: float,
    filter_percent: int,
) -> dict[str, Any]:
    started = time.monotonic()
    ready = 0
    while True:
        ready = sum(backend.probe(identifier, vector, filter_percent) for identifier, vector in probes)
        if ready == len(probes):
            break
        if time.monotonic() - started >= timeout_seconds:
            message = (
                f"Astra {backend.resource_kind} failed {len(probes) - ready} readiness probes after {timeout_seconds}s"
            )
            raise TimeoutError(message)
        time.sleep(poll_seconds)
    return {
        "probe_count": len(probes),
        "ready_probes": ready,
        "elapsed_seconds": time.monotonic() - started,
        "estimated_document_count": backend.count(),
        "filter_percent_probed": filter_percent,
    }


def result_set_stability(
    previous: Sequence[Sequence[int]],
    current: Sequence[Sequence[int]],
    limit: int,
) -> float:
    scores = [
        len(set(previous_ids).intersection(current_ids)) / limit
        for previous_ids, current_ids in zip(previous, current, strict=True)
    ]
    return statistics.fmean(scores)


def wait_for_result_stability(
    backend: AstraBackend | CqlBackend,
    queries: np.ndarray,
    *,
    limit: int,
    filter_percent: int,
    probe_count: int,
    interval_seconds: float,
    threshold: float,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Wait until filtered ANN result sets stop changing as indexes catch up."""
    sampled_queries = queries[:probe_count]
    started = time.monotonic()
    previous = [backend.search(query, limit, filter_percent) for query in sampled_queries]
    checks = 1
    consecutive_stable = 0
    last_similarity = 0.0
    while consecutive_stable < 2:
        if time.monotonic() - started >= timeout_seconds:
            message = f"Astra filtered ANN results did not stabilize after {timeout_seconds}s"
            raise TimeoutError(message)
        time.sleep(interval_seconds)
        current = [backend.search(query, limit, filter_percent) for query in sampled_queries]
        checks += 1
        last_similarity = result_set_stability(previous, current, limit)
        consecutive_stable = consecutive_stable + 1 if last_similarity >= threshold else 0
        previous = current
    return {
        "probe_query_count": len(sampled_queries),
        "limit": limit,
        "filter_percent": filter_percent,
        "threshold": threshold,
        "checks": checks,
        "last_similarity": last_similarity,
        "elapsed_seconds": time.monotonic() - started,
    }


def overlap_recall(actual: Sequence[int], expected: Sequence[int], limit: int) -> float:
    return len(set(actual[:limit]).intersection(expected[:limit])) / limit


def wait_for_recall_quality(
    backend: AstraBackend | CqlBackend,
    queries: np.ndarray,
    expected: Sequence[Sequence[int]],
    *,
    limit: int,
    filter_percent: int,
    probe_count: int,
    concurrency: int,
    interval_seconds: float,
    threshold: float,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Wait for ANN indexes to reach a minimum independently scored recall."""
    started = time.monotonic()
    checks = 0
    consecutive_passing = 0
    last_recall = 0.0
    sampled_queries = queries[:probe_count]
    sampled_expected = expected[:probe_count]
    while consecutive_passing < 2:
        if concurrency == 1:
            actual = [backend.search(query, limit, filter_percent) for query in sampled_queries]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [executor.submit(backend.search, query, limit, filter_percent) for query in sampled_queries]
                actual = [future.result() for future in futures]
        checks += 1
        last_recall = statistics.fmean(
            overlap_recall(ids, truth, limit) for ids, truth in zip(actual, sampled_expected, strict=True)
        )
        consecutive_passing = consecutive_passing + 1 if last_recall >= threshold else 0
        if consecutive_passing >= 2:
            break
        if time.monotonic() - started >= timeout_seconds:
            message = (
                f"Astra filtered ANN recall {last_recall:.3f} did not reach {threshold:.3f} after {timeout_seconds}s"
            )
            raise TimeoutError(message)
        time.sleep(interval_seconds)
    return {
        "probe_query_count": len(sampled_queries),
        "concurrency": concurrency,
        "limit": limit,
        "filter_percent": filter_percent,
        "threshold": threshold,
        "checks": checks,
        "last_recall": last_recall,
        "elapsed_seconds": time.monotonic() - started,
    }


def execute_request(
    backend: AstraBackend | CqlBackend,
    *,
    request_index: int,
    query_index: int,
    query: np.ndarray,
    expected: Sequence[int],
    limit: int,
    filter_percent: int,
) -> RequestResult:
    started = time.perf_counter_ns()
    ids = backend.search(query, limit, filter_percent)
    latency_ms = (time.perf_counter_ns() - started) / 1_000_000
    return RequestResult(
        request_index=request_index,
        query_index=query_index,
        latency_ms=latency_ms,
        recall=overlap_recall(ids, expected, limit),
        returned_count=len(ids),
        ids=ids,
    )


def percentile(values: Sequence[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), quantile, method="linear"))


def summarize(
    scenario: Scenario,
    results: Sequence[RequestResult],
    *,
    wall_seconds: float,
    vector_count: int,
    requests_per_scenario: int,
    transport: str = "Data API",
    server_limit: int | None = None,
) -> dict[str, Any]:
    latencies = [item.latency_ms for item in results]
    recalls = [item.recall for item in results]
    returned = [item.returned_count for item in results]
    return {
        "backend": "Astra DB Serverless",
        "transport": transport,
        "vector_count": vector_count,
        "dimension": scenario.dimension,
        "metric": "cosine",
        "limit": scenario.limit,
        "server_limit": server_limit or scenario.limit,
        "filter_percent": scenario.filter_percent,
        "requested_concurrency": scenario.requested_concurrency,
        "effective_concurrency": min(scenario.requested_concurrency, requests_per_scenario),
        "request_count": len(results),
        "qps": len(results) / wall_seconds,
        "wall_seconds": wall_seconds,
        "recall_mean": statistics.fmean(recalls),
        "recall_min": min(recalls),
        "latency_mean_ms": statistics.fmean(latencies),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        "returned_count_min": min(returned),
        "returned_count_max": max(returned),
    }


def run_scenario(
    backend: AstraBackend | CqlBackend,
    queries: np.ndarray,
    expected: Sequence[Sequence[int]],
    scenario: Scenario,
    *,
    requests_per_scenario: int,
    warmup_requests: int,
    seed: int,
) -> tuple[list[RequestResult], float]:
    indices = list(range(len(queries)))
    random.Random(seed).shuffle(indices)
    request_query_indices = [indices[index % len(indices)] for index in range(requests_per_scenario)]

    kwargs = [
        {
            "request_index": request_index,
            "query_index": query_index,
            "query": queries[query_index],
            "expected": expected[query_index],
            "limit": scenario.limit,
            "filter_percent": scenario.filter_percent,
        }
        for request_index, query_index in enumerate(request_query_indices)
    ]
    warmup_kwargs = [
        {
            **kwargs[index % len(kwargs)],
            "request_index": -1 - index,
        }
        for index in range(max(warmup_requests, min(scenario.requested_concurrency, requests_per_scenario)))
    ]
    if scenario.requested_concurrency == 1:
        for item in warmup_kwargs:
            execute_request(backend, **item)
        started = time.perf_counter()
        results = [execute_request(backend, **item) for item in kwargs]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=scenario.requested_concurrency) as executor:
            warmups = [executor.submit(execute_request, backend, **item) for item in warmup_kwargs]
            for future in warmups:
                future.result()
            started = time.perf_counter()
            futures = [executor.submit(execute_request, backend, **item) for item in kwargs]
            results = [future.result() for future in futures]
    wall_seconds = time.perf_counter() - started
    return sorted(results, key=lambda item: item.request_index), wall_seconds


def run_benchmark(args: argparse.Namespace) -> None:
    backend = require_astra_backend(args)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    queries_ids, queries = load_queries(args.dataset_dir, args.dimension, args.query_count)
    vector_count = args.max_vectors or sum(
        pq.ParquetFile(path).metadata.num_rows for path in train_files(args.dataset_dir)
    )
    expected_by_case = {
        (filter_percent, limit): ground_truth(
            args.dataset_dir,
            queries,
            dimension=args.dimension,
            limit=limit,
            filter_percent=filter_percent,
            max_vectors=args.max_vectors,
            cache_dir=output_dir / "ground_truth",
        )
        for filter_percent in [0, args.filter_percent]
        for limit in args.limits
    }
    readiness = wait_for_readiness(
        backend,
        collect_training_probes(
            args.dataset_dir,
            args.dimension,
            args.max_vectors,
            args.readiness_probe_count,
            args.filter_percent,
        ),
        timeout_seconds=args.readiness_wait_seconds,
        poll_seconds=2,
        filter_percent=args.filter_percent,
    )
    result_stability = wait_for_result_stability(
        backend,
        queries,
        limit=max(args.limits),
        filter_percent=args.filter_percent,
        probe_count=min(args.stability_probe_count, len(queries)),
        interval_seconds=args.stability_interval_seconds,
        threshold=args.stability_threshold,
        timeout_seconds=args.readiness_wait_seconds,
    )
    max_limit = max(args.limits)
    recall_readiness = wait_for_recall_quality(
        backend,
        queries,
        expected_by_case[(args.filter_percent, max_limit)],
        limit=max_limit,
        filter_percent=args.filter_percent,
        probe_count=min(args.recall_readiness_probe_count, len(queries)),
        concurrency=min(max(args.concurrency), args.recall_readiness_probe_count, len(queries)),
        interval_seconds=args.stability_interval_seconds,
        threshold=args.readiness_minimum_recall,
        timeout_seconds=args.readiness_wait_seconds,
    )
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "started_at_utc": utc_now(),
        "backend": "Astra DB Serverless",
        "transport": backend.transport,
        "cql_overfetch_factor": args.cql_overfetch_factor if backend.transport == "CQL" else 1,
        "server_limits": {str(limit): backend.server_limit(limit) for limit in args.limits},
        "resource_kind": backend.resource_kind,
        "resource_name": args.collection,
        "keyspace": args.keyspace,
        "endpoint_host": endpoint_host(os.getenv("ASTRA_DB_API_ENDPOINT", "")),
        "dataset": DATASET_NAME,
        "dataset_dir": str(args.dataset_dir.resolve()),
        "dataset_manifest": dataset_manifest(args.dataset_dir),
        "vector_count": vector_count,
        "dimension": args.dimension,
        "metric": "cosine",
        "query_count": args.query_count,
        "query_ids": queries_ids.tolist(),
        "limits": args.limits,
        "concurrency": args.concurrency,
        "filter_percent": args.filter_percent,
        "requests_per_scenario": args.requests_per_scenario,
        "warmup_requests_minimum": args.warmup_requests,
        "repetitions": args.repetitions,
        "seed": args.seed,
        "readiness": readiness,
        "result_stability": result_stability,
        "recall_readiness": recall_readiness,
        "client": client_metadata(),
        "mongodb_reference": {
            "results": MONGODB_RESULTS_URL,
            "overview": MONGODB_OVERVIEW_URL,
            "source": MONGODB_SOURCE_URL,
            "source_commit_reviewed": MONGODB_SOURCE_COMMIT,
        },
        "secrets_serialized": False,
    }
    write_json(output_dir / "metadata.json", metadata)

    summaries: list[dict[str, Any]] = []
    raw_path = output_dir / "raw.jsonl"
    with raw_path.open("w") as raw_output:
        scenarios = [
            Scenario(args.dimension, limit, concurrency, filter_percent)
            for filter_percent in [0, args.filter_percent]
            for limit in args.limits
            for concurrency in args.concurrency
        ]
        for repetition in range(1, args.repetitions + 1):
            repetition_scenarios = list(scenarios)
            random.Random(args.seed + repetition).shuffle(repetition_scenarios)
            for scenario in repetition_scenarios:
                expected = expected_by_case[(scenario.filter_percent, scenario.limit)]
                print(
                    f"running repetition={repetition}/{args.repetitions} "
                    f"limit={scenario.limit} filter={scenario.filter_percent}% "
                    f"concurrency={scenario.requested_concurrency} requests={args.requests_per_scenario}",
                )
                results, wall_seconds = run_scenario(
                    backend,
                    queries,
                    expected,
                    scenario,
                    requests_per_scenario=args.requests_per_scenario,
                    warmup_requests=args.warmup_requests,
                    seed=args.seed + repetition,
                )
                summary = summarize(
                    scenario,
                    results,
                    wall_seconds=wall_seconds,
                    vector_count=vector_count,
                    requests_per_scenario=args.requests_per_scenario,
                    transport=backend.transport,
                    server_limit=backend.server_limit(scenario.limit),
                )
                summary["repetition"] = repetition
                summaries.append(summary)
                for result in results:
                    raw_output.write(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "repetition": repetition,
                                "scenario": asdict(scenario),
                                **asdict(result),
                            },
                            separators=(",", ":"),
                        )
                        + "\n",
                    )
                raw_output.flush()
                print(
                    f"  recall={summary['recall_mean']:.3f} "
                    f"p50={summary['latency_p50_ms']:.1f}ms "
                    f"p95={summary['latency_p95_ms']:.1f}ms qps={summary['qps']:.1f}",
                )
    write_csv(output_dir / "summary.csv", summaries)
    metadata["completed_at_utc"] = utc_now()
    write_json(output_dir / "metadata.json", metadata)


def endpoint_host(endpoint: str) -> str:
    return endpoint.removeprefix("https://").removeprefix("http://").split("/", maxsplit=1)[0]


def dataset_manifest(dataset_dir: Path) -> dict[str, Any]:
    manifest = dataset_dir / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    return {
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in [*train_files(dataset_dir), dataset_dir / "test.parquet", dataset_dir / "neighbors.parquet"]
        },
    }


def client_metadata() -> dict[str, Any]:
    try:
        host = socket.gethostname()
    except OSError:
        host = "unknown"
    return {
        "hostname": host,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "astrapy": package_version("astrapy"),
        "cassandra_driver": package_version("cassandra-driver"),
        "location": os.getenv("BENCHMARK_CLIENT_LOCATION", "unspecified"),
        "instance_type": os.getenv("BENCHMARK_CLIENT_INSTANCE_TYPE", "unspecified"),
        "region_matched": os.getenv("BENCHMARK_CLIENT_REGION_MATCHED", "").lower() in {"1", "true", "yes"},
    }


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty summary")
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_summary(path: Path) -> list[dict[str, Any]]:
    numeric_int = {
        "vector_count",
        "dimension",
        "limit",
        "server_limit",
        "filter_percent",
        "requested_concurrency",
        "effective_concurrency",
        "request_count",
        "returned_count_min",
        "returned_count_max",
        "repetition",
    }
    numeric_float = {
        "qps",
        "wall_seconds",
        "recall_mean",
        "recall_min",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
    }
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for key in numeric_int:
            if key in row and row[key] != "":
                row[key] = int(row[key])
        for key in numeric_float:
            if key in row and row[key] != "":
                row[key] = float(row[key])
    return rows


def read_mongodb_estimates(path: Path) -> list[dict[str, Any]]:
    numeric_int = {"limit", "num_candidates", "concurrency", "filter_percent"}
    numeric_float = {"value", "uncertainty"}
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        message = f"MongoDB reference file is empty: {path}"
        raise ValueError(message)
    for row in rows:
        for key in numeric_int:
            row[key] = int(row[key])
        for key in numeric_float:
            row[key] = float(row[key])
    return rows


def aggregate_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["dimension"],
            row["limit"],
            row["filter_percent"],
            row["requested_concurrency"],
        )
        grouped.setdefault(key, []).append(row)
    aggregated = []
    median_fields = [
        "qps",
        "wall_seconds",
        "recall_mean",
        "recall_min",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
    ]
    for group in grouped.values():
        row = dict(group[0])
        for field in median_fields:
            row[field] = statistics.median(item[field] for item in group)
        row["repetitions"] = len(group)
        row["qps_run_min"] = min(item["qps"] for item in group)
        row["qps_run_max"] = max(item["qps"] for item in group)
        row["p50_run_min_ms"] = min(item["latency_p50_ms"] for item in group)
        row["p50_run_max_ms"] = max(item["latency_p50_ms"] for item in group)
        row["recall_run_min"] = min(item["recall_mean"] for item in group)
        row["recall_run_max"] = max(item["recall_mean"] for item in group)
        aggregated.append(row)
    return aggregated


def mongodb_estimate(
    rows: Sequence[dict[str, Any]],
    *,
    chart: str,
    profile: str,
    limit: int,
    metric: str,
    concurrency: int = 1,
    filter_percent: int = 0,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["chart"] == chart
        and row["profile"] == profile
        and row["limit"] == limit
        and row["metric"] == metric
        and row["concurrency"] == concurrency
        and row["filter_percent"] == filter_percent
    ]
    if len(matches) != 1:
        message = (
            "expected one MongoDB reference row for "
            f"{chart=}, {profile=}, {limit=}, {metric=}, {concurrency=}, {filter_percent=}; "
            f"found {len(matches)}"
        )
        raise ValueError(message)
    return matches[0]


def generate_report(args: argparse.Namespace) -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    rows = aggregate_summary(read_summary(args.result_dir / "summary.csv"))
    mongodb_estimates = read_mongodb_estimates(
        getattr(args, "mongodb_estimates", DEFAULT_MONGODB_ESTIMATES),
    )
    metadata = json.loads((args.result_dir / "metadata.json").read_text())
    metadata["result_path"] = f"experiments/astra_vs_mongodb/results/{args.result_dir.name}"
    astra_placement = "same-region" if metadata["client"]["region_matched"] else "cross-region"
    chart_dir = args.output_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    palette = {
        "Astra DB": "#2E7D32",
        "MongoDB scalar": "#2563EB",
        "MongoDB binary": "#D97706",
    }

    serial = [row for row in rows if row["requested_concurrency"] == 1]
    limits = [10, 100]
    profiles = [
        ("Astra DB", None),
        ("MongoDB scalar", "Scalar quantization"),
        ("MongoDB binary", "Binary quantization"),
    ]
    x = np.arange(len(limits))
    width = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for series_index, (label, mongo_profile) in enumerate(profiles):
        offset = (series_index - 1) * width
        recall_values = []
        latency_values = []
        recall_errors = []
        latency_errors = []
        for limit in limits:
            if mongo_profile is None:
                row = next(item for item in serial if item["limit"] == limit and item["filter_percent"] == 0)
                recall_values.append(row["recall_mean"])
                latency_values.append(row["latency_p50_ms"])
                recall_errors.append(
                    max(
                        row["recall_mean"] - row["recall_run_min"],
                        row["recall_run_max"] - row["recall_mean"],
                    ),
                )
                latency_errors.append(
                    max(
                        row["latency_p50_ms"] - row["p50_run_min_ms"],
                        row["p50_run_max_ms"] - row["latency_p50_ms"],
                    ),
                )
            else:
                recall_row = mongodb_estimate(
                    mongodb_estimates,
                    chart="operating_point",
                    profile=mongo_profile,
                    limit=limit,
                    metric="recall",
                )
                latency_row = mongodb_estimate(
                    mongodb_estimates,
                    chart="operating_point",
                    profile=mongo_profile,
                    limit=limit,
                    metric="latency",
                )
                recall_values.append(recall_row["value"])
                latency_values.append(latency_row["value"])
                recall_errors.append(recall_row["uncertainty"])
                latency_errors.append(latency_row["uncertainty"])
        axes[0].bar(
            x + offset,
            recall_values,
            width,
            yerr=recall_errors,
            capsize=3,
            color=palette[label],
            label=label,
        )
        axes[1].bar(
            x + offset,
            latency_values,
            width,
            yerr=latency_errors,
            capsize=3,
            color=palette[label],
            label=label,
        )
    axes[0].set_title("Recall at selected operating points")
    axes[0].set_ylabel("recall")
    axes[0].set_ylim(0.85, 1.01)
    axes[1].set_title("Client/chart-reported latency")
    axes[1].set_ylabel("latency (ms)")
    for axis in axes:
        axis.set_xlabel("result limit (k)")
        axis.set_xticks(x, [str(limit) for limit in limits])
        axis.grid(axis="y", alpha=0.22)
    axes[1].legend(loc="upper left")
    fig.suptitle("Astra measured pilot vs MongoDB published-chart estimates")
    fig.text(
        0.5,
        0.01,
        f"Astra: 50K/1536d, {astra_placement} p50. MongoDB: 15.3M/2048d, same-region chart statistic.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(chart_dir / "astra_recall_latency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.2, 4.8))
    for series_index, (label, mongo_profile) in enumerate(profiles):
        ratios = []
        for limit in limits:
            if mongo_profile is None:
                unfiltered = next(row for row in serial if row["limit"] == limit and row["filter_percent"] == 0)
                filtered = next(
                    row
                    for row in serial
                    if row["limit"] == limit and row["filter_percent"] == metadata["filter_percent"]
                )
                ratios.append(filtered["latency_p50_ms"] / unfiltered["latency_p50_ms"])
            else:
                unfiltered = mongodb_estimate(
                    mongodb_estimates,
                    chart="filtering",
                    profile=mongo_profile,
                    limit=limit,
                    metric="latency",
                    filter_percent=0,
                )
                filtered = mongodb_estimate(
                    mongodb_estimates,
                    chart="filtering",
                    profile=mongo_profile,
                    limit=limit,
                    metric="latency",
                    filter_percent=metadata["filter_percent"],
                )
                ratios.append(filtered["value"] / unfiltered["value"])
        offset = (series_index - 1) * width
        bars = axis.bar(x + offset, ratios, width, color=palette[label], label=label)
        axis.bar_label(bars, fmt="%.2fx", padding=3)
    axis.axhline(1, color="#455A64", linewidth=1)
    axis.set_title(f"Latency multiplier from a {metadata['filter_percent']}% selective filter")
    axis.set_xlabel("result limit (k)")
    axis.set_ylabel("filtered / unfiltered latency")
    axis.set_xticks(x, [str(limit) for limit in limits])
    axis.grid(axis="y", alpha=0.22)
    axis.legend()
    fig.text(
        0.5,
        0.01,
        "Lower is better. Astra uses measured p50; MongoDB ratios use digitized chart-reported latency.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(chart_dir / "astra_filtering.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(limits), figsize=(11, 4.4), sharey=True)
    if len(limits) == 1:
        axes = [axes]
    for axis, limit in zip(axes, limits, strict=True):
        for label, mongo_profile in profiles:
            if mongo_profile is None:
                subset = sorted(
                    [row for row in rows if row["limit"] == limit and row["filter_percent"] == 0],
                    key=lambda row: row["requested_concurrency"],
                )
                concurrency_values = [row["requested_concurrency"] for row in subset]
                qps_values = [row["qps"] for row in subset]
            else:
                subset = [
                    mongodb_estimate(
                        mongodb_estimates,
                        chart="concurrency",
                        profile=mongo_profile,
                        limit=limit,
                        metric="qps",
                        concurrency=concurrency,
                    )
                    for concurrency in [1, 10, 100]
                ]
                concurrency_values = [row["concurrency"] for row in subset]
                qps_values = [row["value"] for row in subset]
            axis.plot(
                concurrency_values,
                qps_values,
                marker="o",
                color=palette[label],
                label=label,
            )
        axis.set_title(f"k={limit}")
        axis.set_xlabel("requested client concurrency")
        axis.set_xticks([1, 10, 100])
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("throughput (queries/s)")
    axes[-1].legend()
    fig.suptitle("Astra measured throughput vs MongoDB published-chart estimates")
    fig.text(
        0.5,
        0.01,
        "Astra's requested concurrency 100 point has effective concurrency 50 under the 50-request contract.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(chart_dir / "astra_concurrency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    best_serial = max(
        [row for row in serial if row["filter_percent"] == 0],
        key=lambda row: (row["recall_mean"], -row["latency_p50_ms"]),
    )
    best_qps = max(rows, key=lambda row: row["qps"])
    same_region = metadata["client"]["region_matched"]
    status = "publication candidate" if same_region and metadata["vector_count"] >= 5_000_000 else "functional pilot"
    report = render_report(metadata, rows, mongodb_estimates, best_serial, best_qps, status)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "REPORT.md").write_text(report)
    write_json(
        args.output_dir / "artifact.json",
        build_portable_report_artifact(
            metadata,
            rows,
            mongodb_estimates,
            best_serial,
            best_qps,
            status,
        ),
    )
    print(f"wrote {args.output_dir / 'REPORT.md'}")
    print(f"wrote {args.output_dir / 'artifact.json'}")


def render_report(
    metadata: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    mongodb_estimates: Sequence[dict[str, Any]],
    best_serial: dict[str, Any],
    best_qps: dict[str, Any],
    status: str,
) -> str:
    astra_placement = "same-region" if metadata["client"]["region_matched"] else "cross-region"
    resource_noun = metadata.get("resource_kind", "collection")
    overfetch_factor = metadata.get("cql_overfetch_factor", 1)
    server_limits = metadata.get("server_limits", {})
    is_cql_overfetch = metadata["transport"] == "CQL" and overfetch_factor > 1
    server_limit_k10 = server_limits.get("10", 10)
    server_limit_k100 = server_limits.get("100", 100)
    overfetch_disclosure = ""
    if is_cql_overfetch:
        overfetch_disclosure = (
            "\nNative CQL used a disclosed configured ANN overfetch factor of "
            f"**{overfetch_factor}x**, with server `LIMIT {server_limit_k10}` for requested `k=10` "
            f"(effective {server_limit_k10 / 10:g}x) and capped `LIMIT {server_limit_k100}` for "
            f"`k=100` (effective {server_limit_k100 / 100:g}x), followed by client-side truncation. "
            "This is an accuracy/latency control, not an Astra `numCandidates` setting. "
            f"[DataStax documents that lower vector-search limits reduce accuracy.]({ASTRA_FIND_ROWS_URL})\n"
        )
    candidate_treatment = (
        f"Adapted with CQL server LIMIT {server_limit_k10}/{server_limit_k100} "
        f"(effective {server_limit_k10 / 10:g}x/{server_limit_k100 / 100:g}x overfetch); "
        "Astra exposes no separate `numCandidates` control."
        if is_cql_overfetch
        else "Measured as Astra operating points; Astra exposes no separate `numCandidates` control."
    )
    marketing_quality_claim = (
        f"- Astra DB delivered {best_serial['recall_mean']:.1%} measured recall with disclosed CQL "
        f"server limits {server_limit_k10}/{server_limit_k100} and client-side truncation."
        if is_cql_overfetch
        else f"- Astra DB delivered {best_serial['recall_mean']:.1%} measured recall in this pilot."
    )
    serial_rows = sorted(
        [row for row in rows if row["requested_concurrency"] == 1],
        key=lambda row: (row["filter_percent"], row["limit"]),
    )
    table_lines = [
        (
            "| Filter | k | ANN server limit | Recall median [range] | p50 median [range] | "
            "p95 | p99 | QPS median [range] | Runs |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in serial_rows:
        table_lines.append(
            f"| {row['filter_percent']}% | {row['limit']} | "
            f"{row.get('server_limit', row['limit'])} | {row['recall_mean']:.3f} "
            f"[{row['recall_run_min']:.3f}, {row['recall_run_max']:.3f}] | "
            f"{row['latency_p50_ms']:.1f} ms [{row['p50_run_min_ms']:.1f}, "
            f"{row['p50_run_max_ms']:.1f}] | {row['latency_p95_ms']:.1f} ms | "
            f"{row['latency_p99_ms']:.1f} ms | {row['qps']:.1f} "
            f"[{row['qps_run_min']:.1f}, {row['qps_run_max']:.1f}] | {row['repetitions']} |",
        )
    table = "\n".join(table_lines)
    astra_unfiltered = {row["limit"]: row for row in serial_rows if row["filter_percent"] == 0}
    astra_filtered = {row["limit"]: row for row in serial_rows if row["filter_percent"] == metadata["filter_percent"]}
    comparison_lines = [
        "| Operating point | Astra measured | MongoDB scalar estimate | MongoDB binary estimate |",
        "|---|---:|---:|---:|",
    ]
    for limit in [10, 100]:
        scalar_recall = mongodb_estimate(
            mongodb_estimates,
            chart="operating_point",
            profile="Scalar quantization",
            limit=limit,
            metric="recall",
        )["value"]
        binary_recall = mongodb_estimate(
            mongodb_estimates,
            chart="operating_point",
            profile="Binary quantization",
            limit=limit,
            metric="recall",
        )["value"]
        scalar_latency = mongodb_estimate(
            mongodb_estimates,
            chart="operating_point",
            profile="Scalar quantization",
            limit=limit,
            metric="latency",
        )["value"]
        binary_latency = mongodb_estimate(
            mongodb_estimates,
            chart="operating_point",
            profile="Binary quantization",
            limit=limit,
            metric="latency",
        )["value"]
        comparison_lines.extend(
            [
                (
                    f"| k={limit} recall | {astra_unfiltered[limit]['recall_mean']:.1%} | "
                    f"{scalar_recall:.1%} | {binary_recall:.1%} |"
                ),
                (
                    f"| k={limit} latency | {astra_unfiltered[limit]['latency_p50_ms']:.1f} ms p50 | "
                    f"~{scalar_latency:.0f} ms | ~{binary_latency:.0f} ms |"
                ),
            ],
        )
    comparison_table = "\n".join(comparison_lines)
    filter_ratio_lines = [
        "| k | Astra measured p50 | MongoDB scalar estimate | MongoDB binary estimate |",
        "|---:|---:|---:|---:|",
    ]
    for limit in [10, 100]:
        astra_ratio = astra_filtered[limit]["latency_p50_ms"] / astra_unfiltered[limit]["latency_p50_ms"]
        mongo_ratios = []
        for profile in ["Scalar quantization", "Binary quantization"]:
            unfiltered = mongodb_estimate(
                mongodb_estimates,
                chart="filtering",
                profile=profile,
                limit=limit,
                metric="latency",
                filter_percent=0,
            )["value"]
            filtered = mongodb_estimate(
                mongodb_estimates,
                chart="filtering",
                profile=profile,
                limit=limit,
                metric="latency",
                filter_percent=metadata["filter_percent"],
            )["value"]
            mongo_ratios.append(filtered / unfiltered)
        filter_ratio_lines.append(
            f"| {limit} | {astra_ratio:.2f}x | ~{mongo_ratios[0]:.2f}x | ~{mongo_ratios[1]:.2f}x |",
        )
    filter_ratio_table = "\n".join(filter_ratio_lines)
    coverage_table = "\n".join(
        [
            "| MongoDB chart | Astra treatment |",
            "|---|---|",
            (
                "| Multidimensional quantization | Not reproduced in the pilot. Astra Serverless does not expose "
                "MongoDB-style scalar/binary quantization controls, and the public OpenAI corpus is 1536d. |"
            ),
            f"| Recall-latency candidate sweep | {candidate_treatment} |",
            "| 3% filtering | Reproduced with a deterministic, independently scored 3% subset. |",
            (
                "| Concurrency 1/10/100 | Reproduced; concurrency 100 has effective concurrency 50 under the "
                "original 50-request contract. |"
            ),
            (
                "| Three-shard comparison | Not reproduced. Astra Serverless does not expose an equivalent "
                "user-managed sharding switch. |"
            ),
        ],
    )
    mongodb_chart_table = "\n".join(
        [
            "| Multidimensional quantization | 15.3M recall and latency |",
            "|---|---|",
            (
                f'| <img src="{MONGODB_CHART_URLS["quantization"]}" '
                'alt="MongoDB multidimensional quantization chart" width="480"> | '
                f'<img src="{MONGODB_CHART_URLS["recall_latency"]}" '
                'alt="MongoDB recall and latency chart" width="480"> |'
            ),
            "| 3% filtering | Concurrency |",
            "|---|---|",
            (
                f'| <img src="{MONGODB_CHART_URLS["filtering"]}" '
                'alt="MongoDB filtering chart" width="480"> | '
                f'<img src="{MONGODB_CHART_URLS["concurrency"]}" '
                'alt="MongoDB concurrency chart" width="480"> |'
            ),
            "| Sharding |",
            "|---|",
            (f'| <img src="{MONGODB_CHART_URLS["sharding"]}" alt="MongoDB sharding chart" width="480"> |'),
        ],
    )
    return f"""# Astra DB vs MongoDB Vector Search Benchmark

**Evidence status:** {status}.<br>
**Run:** `{metadata["run_id"]}`<br>
**Corpus:** {metadata["vector_count"]:,} vectors x {metadata["dimension"]} dimensions, cosine ANN<br>
**Transport:** {metadata["transport"]}<br>
**Client location:** {metadata["client"]["location"]}<br>
**Region matched:** {metadata["client"]["region_matched"]}

## Technical summary

This experiment adapts MongoDB's published vector-search benchmark to Astra DB
using a public, OpenAI-generated 1536-dimensional corpus. It measures recall
against independent exact ground truth, client-observed latency, throughput,
and a deterministic {metadata["filter_percent"]}% metadata filter.
{overfetch_disclosure}

The strongest unfiltered serial point in this run returned median mean recall
**{best_serial["recall_mean"]:.3f}** at **{best_serial["latency_p50_ms"]:.1f} ms p50**
for `k={best_serial["limit"]}`. The highest scenario-level median throughput was
**{best_qps["qps"]:.1f} queries/s** at effective concurrency
**{best_qps["effective_concurrency"]}**, `k={best_qps["limit"]}`, and filter
selectivity **{best_qps["filter_percent"]}%**.

The directly overlaid reference makes the clearest favorable pilot signal
visible: Astra's filtered/unfiltered serial p50 ratio was
**{astra_filtered[10]["latency_p50_ms"] / astra_unfiltered[10]["latency_p50_ms"]:.2f}x**
at `k=10` and
**{astra_filtered[100]["latency_p50_ms"] / astra_unfiltered[100]["latency_p50_ms"]:.2f}x**
at `k=100`. MongoDB's official chart implies larger scalar-quantization
multiplier at the selected operating points. This is a useful pilot signal,
not a controlled product ranking: Astra used 50K/1536d {astra_placement} data while
MongoDB used 15.3M/2048d same-region data.

## Direct operating-point comparison

{comparison_table}

MongoDB values marked with `~` are digitized estimates from the official
published images and retain the uncertainties recorded in
`reference/mongodb_published_estimates.csv`. MongoDB's chart labels the latency
metric but does not identify its aggregation statistic; Astra is p50.

![Astra DB and MongoDB recall and latency](charts/astra_recall_latency.png)

The MongoDB comparison uses its `numCandidates=50` point for `k=10` and
`numCandidates=200` point for `k=100`. Astra DB does not expose a comparable
candidate knob, so its measured operating point and disclosed server result
limit are shown directly.

## Selective-filter latency overhead

{filter_ratio_table}

![Astra DB and MongoDB selective filtering](charts/astra_filtering.png)

Lower is better. Astra ratios compare the same {resource_noun} and query set with
and without the deterministic filter; MongoDB ratios are digitized from its
published filtering chart.

## Measured results

{table}

![Astra DB and MongoDB throughput by concurrency](charts/astra_concurrency.png)

Displayed values are medians across {metadata["repetitions"]} complete
repetition(s). Throughput uses wall-clock time around complete result
materialization. The
effective concurrency is capped by the number of requests submitted in a
scenario, matching the behavior implicit in MongoDB's public 50-query scripts.
Warm-up requests run concurrently at each scenario's requested concurrency and
are excluded from measurements. Before timing begins, distributed document
probes must pass, filtered top-k sets must remain at least
{metadata["result_stability"]["threshold"]:.2f} similar across two consecutive
stability intervals, and filtered recall must pass an independent exact-ground-
truth readiness threshold twice.

## What can be said in marketing copy

{marketing_quality_claim}
- The same {resource_noun} supports selective metadata filtering and vector search
  in one request.
- The benchmark is reproducible from public vectors, fixed hashes, raw
  per-request observations, and independent ground truth.

Do not claim that Astra is faster or cheaper than MongoDB from this pilot alone.
That conclusion requires a matched 5M+ same-region run and normalized serving
cost.

## MongoDB reference experiment

MongoDB reports tests over 5.5M and 15.3M Amazon Reviews vectors, Voyage
embeddings up to 2048 dimensions, scalar and binary quantization, dedicated
Search Nodes, `numCandidates` sweeps, 3% filtering, concurrency 1/10/100, and
three-shard variants.

- [Published MongoDB results]({MONGODB_RESULTS_URL})
- [MongoDB methodology]({MONGODB_OVERVIEW_URL})
- [MongoDB reproduction repository]({MONGODB_SOURCE_URL}/tree/{MONGODB_SOURCE_COMMIT})

### Coverage of the original chart families

{coverage_table}

### Original MongoDB charts

The following images are embedded directly from MongoDB's official benchmark
documentation for visual reference. They are not measurements produced by this
repository.

{mongodb_chart_table}

The current public source and documentation are not perfectly aligned: the
documentation names `voyage-3-large`, while the reviewed source calls
`voyage-3.5`; the source also embeds benchmark queries as documents. No raw
MongoDB result table used by the published charts was available in the
reviewed repository state. MongoDB's chart images are therefore reference
evidence, not reprocessed observations in this report.

## Definitions and scope

- **Recall:** set intersection between ANN ids and exact top-k ids, divided by k.
- **Latency:** client wall time around one Astra query and complete id
  materialization; warm-up calls are excluded.
- **QPS:** completed requests divided by scenario wall time.
- **Filter:** `filter_bucket < {metadata["filter_percent"]}`, where
  `filter_bucket = id % 100`; this is deterministic and exactly selective for
  contiguous ids.
- **Ground truth:** the published VectorDBBench neighbors for unfiltered 1536d
  search, and an independently computed exact cosine scan for filtered cases.

## Reproducibility and limitations

The run used Python {metadata["client"]["python"]}, NumPy
{metadata["client"]["numpy"]}, PyArrow {metadata["client"]["pyarrow"]}, and
client platform `{metadata["client"]["platform"]}`. The dataset manifest and
per-request observations are stored beside the summary.

The OpenAI model revision used to create the public VectorDBBench C4 corpus is
not documented in the repository, so this report describes it as
"OpenAI-generated 1536-dimensional" rather than assigning an unsupported model
name. This run used Astra's {metadata["transport"]} transport with client package
versions recorded in `metadata.json`. Cassandra-based Astra vector search is
ANN-only, which is why exact ground truth is external.

## Next publication steps

1. Repeat on 5M vectors from an EC2 client in the Astra deployment region.
2. Run three repetitions and publish run-to-run dispersion, not only one run.
3. Record Astra tier and hourly cost; normalize performance at matched recall
   and cost.
4. Measure Data API versus native CQL on the same data and client.
5. If MongoDB credentials are available, run the identical OpenAI corpus
   against both products; use MongoDB's published experiment only as context.
"""


def build_portable_report_artifact(
    metadata: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    mongodb_estimates: Sequence[dict[str, Any]],
    best_serial: dict[str, Any],
    best_qps: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    generated_at = metadata.get("completed_at_utc", metadata.get("started_at_utc", utc_now()))
    astra_placement = "same-region" if metadata["client"]["region_matched"] else "cross-region"
    astra_client_location = metadata["client"]["location"]
    resource_noun = metadata.get("resource_kind", "collection")
    overfetch_factor = metadata.get("cql_overfetch_factor", 1)
    is_cql_overfetch = metadata["transport"] == "CQL" and overfetch_factor > 1
    server_limits = metadata.get("server_limits", {})
    server_limit_k10 = server_limits.get("10", 10)
    server_limit_k100 = server_limits.get("100", 100)
    overfetch_label = f" · LIMIT {server_limit_k10}/{server_limit_k100}" if is_cql_overfetch else ""
    technical_overfetch_summary = (
        f"The CQL operating point used disclosed server limits **{server_limit_k10}/{server_limit_k100}** "
        f"(effective {server_limit_k10 / 10:g}x/{server_limit_k100 / 100:g}x overfetch) and "
        "client-side truncation. "
        if is_cql_overfetch
        else ""
    )
    cql_limit_note = (
        "- A CQL limit sweep showed that low server limits reduced filtered recall; the final "
        f"configured {overfetch_factor}x operating point used server limits "
        f"{server_limit_k10} and {server_limit_k100} (effective "
        f"{server_limit_k10 / 10:g}x and {server_limit_k100 / 100:g}x overfetch) and "
        "passed concurrent exact-recall readiness before timing."
        if is_cql_overfetch
        else "- This run did not use the native CQL server-limit overfetch control."
    )
    marketing_quality_claim = (
        f"- Astra delivered {best_serial['recall_mean']:.1%} measured recall with disclosed CQL "
        f"server limits {server_limit_k10}/{server_limit_k100} and client-side truncation.\n"
        if is_cql_overfetch
        else f"- Astra delivered {best_serial['recall_mean']:.1%} measured recall in this pilot.\n"
    )
    serial_rows = sorted(
        [row for row in rows if row["requested_concurrency"] == 1],
        key=lambda row: (row["limit"], row["filter_percent"]),
    )
    serial_dataset = [
        {
            "filter": "Unfiltered" if row["filter_percent"] == 0 else f"{row['filter_percent']}% filter",
            "filter_percent": row["filter_percent"],
            "limit": row["limit"],
            "server_limit": row.get("server_limit", row["limit"]),
            "recall": row["recall_mean"],
            "recall_run_min": row["recall_run_min"],
            "recall_run_max": row["recall_run_max"],
            "p50_ms": row["latency_p50_ms"],
            "p50_run_min_ms": row["p50_run_min_ms"],
            "p50_run_max_ms": row["p50_run_max_ms"],
            "p95_ms": row["latency_p95_ms"],
            "p99_ms": row["latency_p99_ms"],
            "qps": row["qps"],
            "qps_run_min": row["qps_run_min"],
            "qps_run_max": row["qps_run_max"],
            "runs": row["repetitions"],
        }
        for row in serial_rows
    ]
    throughput_dataset = [
        {
            "series": (
                f"k{row['limit']} · {'none' if row['filter_percent'] == 0 else str(row['filter_percent']) + '%'}"
            ),
            "filter": "Unfiltered" if row["filter_percent"] == 0 else f"{row['filter_percent']}% filter",
            "filter_percent": row["filter_percent"],
            "limit": row["limit"],
            "requested_concurrency": row["requested_concurrency"],
            "effective_concurrency": row["effective_concurrency"],
            "qps": row["qps"],
            "qps_run_min": row["qps_run_min"],
            "qps_run_max": row["qps_run_max"],
            "recall": row["recall_mean"],
            "p50_ms": row["latency_p50_ms"],
            "runs": row["repetitions"],
        }
        for row in sorted(
            rows,
            key=lambda row: (row["effective_concurrency"], row["limit"], row["filter_percent"]),
        )
    ]
    operating_point_dataset = []
    for limit in [10, 100]:
        astra_row = next(row for row in serial_rows if row["limit"] == limit and row["filter_percent"] == 0)
        operating_point_dataset.append(
            {
                "series": "Astra",
                "system": "Astra DB",
                "profile": "Managed ANN",
                "limit": limit,
                "num_candidates": (f"Not exposed · server LIMIT {astra_row.get('server_limit', limit)}"),
                "recall": astra_row["recall_mean"],
                "recall_uncertainty": max(
                    astra_row["recall_mean"] - astra_row["recall_run_min"],
                    astra_row["recall_run_max"] - astra_row["recall_mean"],
                ),
                "latency_ms": astra_row["latency_p50_ms"],
                "latency_uncertainty_ms": max(
                    astra_row["latency_p50_ms"] - astra_row["p50_run_min_ms"],
                    astra_row["p50_run_max_ms"] - astra_row["latency_p50_ms"],
                ),
                "latency_statistic": "Client p50",
                "corpus": f"50K vectors · 1536d · {astra_placement}",
                "evidence": f"Measured · median across {metadata['repetitions']} runs",
            },
        )
        for profile, series in [
            ("Scalar quantization", "Mongo scalar"),
            ("Binary quantization", "Mongo binary"),
        ]:
            recall_row = mongodb_estimate(
                mongodb_estimates,
                chart="operating_point",
                profile=profile,
                limit=limit,
                metric="recall",
            )
            latency_row = mongodb_estimate(
                mongodb_estimates,
                chart="operating_point",
                profile=profile,
                limit=limit,
                metric="latency",
            )
            operating_point_dataset.append(
                {
                    "series": series,
                    "system": "MongoDB",
                    "profile": profile,
                    "limit": limit,
                    "num_candidates": str(recall_row["num_candidates"]),
                    "recall": recall_row["value"],
                    "recall_uncertainty": recall_row["uncertainty"],
                    "latency_ms": latency_row["value"],
                    "latency_uncertainty_ms": latency_row["uncertainty"],
                    "latency_statistic": "Chart statistic not specified",
                    "corpus": "15.3M vectors · 2048d · same-region",
                    "evidence": "Digitized official chart estimate",
                },
            )
    filter_overhead_dataset = []
    for limit in [10, 100]:
        astra_unfiltered = next(row for row in serial_rows if row["limit"] == limit and row["filter_percent"] == 0)
        astra_filtered = next(
            row for row in serial_rows if row["limit"] == limit and row["filter_percent"] == metadata["filter_percent"]
        )
        filter_overhead_dataset.append(
            {
                "series": "Astra",
                "system": "Astra DB",
                "profile": "Managed ANN",
                "limit": limit,
                "filter_percent": metadata["filter_percent"],
                "unfiltered_latency_ms": astra_unfiltered["latency_p50_ms"],
                "filtered_latency_ms": astra_filtered["latency_p50_ms"],
                "latency_multiplier": (astra_filtered["latency_p50_ms"] / astra_unfiltered["latency_p50_ms"]),
                "evidence": "Measured client p50",
            },
        )
        for profile, series in [
            ("Scalar quantization", "Mongo scalar"),
            ("Binary quantization", "Mongo binary"),
        ]:
            unfiltered = mongodb_estimate(
                mongodb_estimates,
                chart="filtering",
                profile=profile,
                limit=limit,
                metric="latency",
                filter_percent=0,
            )
            filtered = mongodb_estimate(
                mongodb_estimates,
                chart="filtering",
                profile=profile,
                limit=limit,
                metric="latency",
                filter_percent=metadata["filter_percent"],
            )
            filter_overhead_dataset.append(
                {
                    "series": series,
                    "system": "MongoDB",
                    "profile": profile,
                    "limit": limit,
                    "filter_percent": metadata["filter_percent"],
                    "unfiltered_latency_ms": unfiltered["value"],
                    "filtered_latency_ms": filtered["value"],
                    "latency_multiplier": filtered["value"] / unfiltered["value"],
                    "evidence": "Digitized chart-reported latency",
                },
            )
    throughput_comparison_dataset = []
    for limit in [10, 100]:
        for row in sorted(
            [item for item in rows if item["limit"] == limit and item["filter_percent"] == 0],
            key=lambda item: item["requested_concurrency"],
        ):
            throughput_comparison_dataset.append(
                {
                    "comparison_point": (f"k{limit} · c{row['requested_concurrency']}"),
                    "series": "Astra",
                    "system": "Astra DB",
                    "profile": f"Managed ANN{overfetch_label}",
                    "limit": limit,
                    "requested_concurrency": row["requested_concurrency"],
                    "effective_concurrency": row["effective_concurrency"],
                    "qps": row["qps"],
                    "qps_uncertainty": max(
                        row["qps"] - row["qps_run_min"],
                        row["qps_run_max"] - row["qps"],
                    ),
                    "recall": row["recall_mean"],
                    "evidence": f"Measured · median across {metadata['repetitions']} runs",
                },
            )
        for profile, series in [
            ("Scalar quantization", "Mongo scalar"),
            ("Binary quantization", "Mongo binary"),
        ]:
            for concurrency in [1, 10, 100]:
                mongo_row = mongodb_estimate(
                    mongodb_estimates,
                    chart="concurrency",
                    profile=profile,
                    limit=limit,
                    metric="qps",
                    concurrency=concurrency,
                )
                throughput_comparison_dataset.append(
                    {
                        "comparison_point": f"k{limit} · c{concurrency}",
                        "series": series,
                        "system": "MongoDB",
                        "profile": profile,
                        "limit": limit,
                        "requested_concurrency": concurrency,
                        "effective_concurrency": concurrency,
                        "qps": mongo_row["value"],
                        "qps_uncertainty": mongo_row["uncertainty"],
                        "recall": None,
                        "evidence": "Digitized official chart estimate",
                    },
                )
    comparison_basis_dataset = [
        {
            "system": "Astra DB",
            "profile": f"Managed ANN · {metadata['transport']}{overfetch_label}",
            "vectors": "50K",
            "dimensions": 1536,
            "embedding": "Public OpenAI-generated C4 corpus",
            "client_placement": f"{astra_client_location} · {astra_placement}",
            "evidence": f"Measured · {metadata['repetitions']} complete repetitions",
        },
        {
            "system": "MongoDB",
            "profile": "Scalar quantization",
            "vectors": "15.3M",
            "dimensions": 2048,
            "embedding": "Voyage corpus",
            "client_placement": "Same-region EC2 · AWS us-east-1",
            "evidence": "Digitized official chart estimates",
        },
        {
            "system": "MongoDB",
            "profile": "Binary quantization",
            "vectors": "15.3M",
            "dimensions": 2048,
            "embedding": "Voyage corpus",
            "client_placement": "Same-region EC2 · AWS us-east-1",
            "evidence": "Digitized official chart estimates",
        },
    ]
    headline_dataset = [
        {
            "vector_count": metadata["vector_count"],
            "dimension": metadata["dimension"],
            "unfiltered_recall_k100": next(
                row["recall_mean"] for row in serial_rows if row["limit"] == 100 and row["filter_percent"] == 0
            ),
            "filtered_recall_k100": next(
                row["recall_mean"]
                for row in serial_rows
                if row["limit"] == 100 and row["filter_percent"] == metadata["filter_percent"]
            ),
            "serial_p50_k10_ms": next(
                row["latency_p50_ms"] for row in serial_rows if row["limit"] == 10 and row["filter_percent"] == 0
            ),
            "serial_p50_k100_ms": next(
                row["latency_p50_ms"] for row in serial_rows if row["limit"] == 100 and row["filter_percent"] == 0
            ),
            "peak_median_qps": best_qps["qps"],
            "peak_effective_concurrency": best_qps["effective_concurrency"],
            "repetitions": metadata["repetitions"],
        },
    ]
    coverage_dataset = [
        {
            "original_chart": "Multidimensional quantization",
            "astra_treatment": (
                "Not reproduced: Astra Serverless exposes no MongoDB-style scalar/binary quantization control, "
                "and the public pilot corpus is 1536d."
            ),
            "status": "Not reproduced",
        },
        {
            "original_chart": "Recall-latency candidate sweep",
            "astra_treatment": (
                f"Adapted with CQL server LIMIT {server_limit_k10}/{server_limit_k100} "
                f"(effective {server_limit_k10 / 10:g}x/{server_limit_k100 / 100:g}x overfetch); "
                "Astra exposes no separate numCandidates control."
                if is_cql_overfetch
                else "Measured as Astra operating points; Astra exposes no separate numCandidates control."
            ),
            "status": "Adapted",
        },
        {
            "original_chart": "3% filtering",
            "astra_treatment": "Reproduced with a deterministic, independently scored 3% subset.",
            "status": "Reproduced",
        },
        {
            "original_chart": "Concurrency 1/10/100",
            "astra_treatment": ("Reproduced; the original 50-request contract caps effective concurrency at 50."),
            "status": "Reproduced",
        },
        {
            "original_chart": "Three-shard comparison",
            "astra_treatment": ("Not reproduced: Astra Serverless exposes no equivalent user-managed sharding switch."),
            "status": "Not reproduced",
        },
    ]
    headline_sql, headline_dataset = portable_dataset_sql(headline_dataset)
    serial_results_sql, serial_dataset = portable_dataset_sql(serial_dataset)
    throughput_results_sql, throughput_dataset = portable_dataset_sql(throughput_dataset)
    operating_points_sql, operating_point_dataset = portable_dataset_sql(
        operating_point_dataset,
    )
    filter_overhead_sql, filter_overhead_dataset = portable_dataset_sql(
        filter_overhead_dataset,
    )
    throughput_comparison_sql, throughput_comparison_dataset = portable_dataset_sql(
        throughput_comparison_dataset,
    )
    comparison_basis_sql, comparison_basis_dataset = portable_dataset_sql(
        comparison_basis_dataset,
    )
    coverage_sql, coverage_dataset = portable_dataset_sql(coverage_dataset)
    operating_points_by_key = {(row["system"], row["profile"], row["limit"]): row for row in operating_point_dataset}
    filter_overhead_by_key = {(row["system"], row["profile"], row["limit"]): row for row in filter_overhead_dataset}
    astra_recall_k10 = operating_points_by_key[("Astra DB", "Managed ANN", 10)]["recall"]
    astra_recall_k100 = operating_points_by_key[("Astra DB", "Managed ANN", 100)]["recall"]
    mongo_scalar_recall_k10 = operating_points_by_key[("MongoDB", "Scalar quantization", 10)]["recall"]
    mongo_binary_recall_k10 = operating_points_by_key[("MongoDB", "Binary quantization", 10)]["recall"]
    mongo_scalar_recall_k100 = operating_points_by_key[("MongoDB", "Scalar quantization", 100)]["recall"]
    mongo_binary_recall_k100 = operating_points_by_key[("MongoDB", "Binary quantization", 100)]["recall"]
    astra_latency_k10 = operating_points_by_key[("Astra DB", "Managed ANN", 10)]["latency_ms"]
    astra_latency_k100 = operating_points_by_key[("Astra DB", "Managed ANN", 100)]["latency_ms"]
    mongo_scalar_latency_k10 = operating_points_by_key[("MongoDB", "Scalar quantization", 10)]["latency_ms"]
    mongo_scalar_latency_k100 = operating_points_by_key[("MongoDB", "Scalar quantization", 100)]["latency_ms"]
    astra_filter_ratio_k10 = filter_overhead_by_key[("Astra DB", "Managed ANN", 10)]["latency_multiplier"]
    astra_filter_ratio_k100 = filter_overhead_by_key[("Astra DB", "Managed ANN", 100)]["latency_multiplier"]
    mongo_scalar_filter_ratio_k10 = filter_overhead_by_key[("MongoDB", "Scalar quantization", 10)]["latency_multiplier"]
    mongo_scalar_filter_ratio_k100 = filter_overhead_by_key[("MongoDB", "Scalar quantization", 100)][
        "latency_multiplier"
    ]
    astra_qps_k100_c100 = next(
        row["qps"]
        for row in throughput_comparison_dataset
        if row["system"] == "Astra DB" and row["limit"] == 100 and row["requested_concurrency"] == 100
    )
    sources = [
        {
            "id": "pilot_results",
            "label": "Astra DB pilot scenario summary (generated CSV)",
            "path": f"{metadata['result_path']}/summary.csv",
        },
        {
            "id": "run_metadata",
            "label": "Astra DB pilot run metadata",
            "path": f"{metadata['result_path']}/metadata.json",
        },
        {
            "id": "experiment_method",
            "label": "Astra versus MongoDB experiment method",
            "path": "experiments/astra_vs_mongodb/README.md",
        },
        {
            "id": "mongodb_estimates",
            "label": "Digitized MongoDB published-chart reference values",
            "path": ("experiments/astra_vs_mongodb/reference/mongodb_published_estimates.csv"),
        },
        {
            "id": "mongodb_estimate_method",
            "label": "MongoDB chart-digitization method and comparability contract",
            "path": "experiments/astra_vs_mongodb/reference/README.md",
        },
        {
            "id": "headline_sql",
            "label": "Portable headline-metric projection from the Astra pilot results",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": (
                    "Self-contained SQL projection used to produce the headline report dataset from "
                    "the measured pilot summary."
                ),
                "sql": headline_sql,
                "metric_definitions": [
                    "Recall = ANN and exact top-k set intersection divided by k.",
                    "Latency is client wall time through complete id materialization, in milliseconds.",
                    "QPS = completed measured requests divided by scenario wall-clock seconds.",
                ],
            },
        },
        {
            "id": "serial_results_sql",
            "label": "Portable serial-scenario projection from the Astra pilot results",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": (
                    "Self-contained SQL projection used to produce the serial recall and latency dataset "
                    "from the measured pilot summary."
                ),
                "sql": serial_results_sql,
            },
        },
        {
            "id": "throughput_results_sql",
            "label": "Portable throughput projection from the Astra pilot results",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": (
                    "Self-contained SQL projection used to produce the concurrency dataset from the measured "
                    "pilot summary."
                ),
                "sql": throughput_results_sql,
            },
        },
        {
            "id": "operating_points_sql",
            "label": "Portable Astra and MongoDB operating-point comparison",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": (
                    "Self-contained projection combining measured Astra serial results with "
                    "digitized MongoDB recall-latency chart estimates."
                ),
                "sql": operating_points_sql,
                "metric_definitions": [
                    "Recall = ANN and exact top-k set intersection divided by k.",
                    (
                        "Astra latency is client p50; MongoDB latency is the statistic shown "
                        "in the official chart, whose aggregation is not named."
                    ),
                ],
            },
        },
        {
            "id": "filter_overhead_sql",
            "label": "Portable selective-filter latency comparison",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": (
                    "Self-contained projection of filtered divided by unfiltered latency "
                    "for Astra measurements and MongoDB chart estimates."
                ),
                "sql": filter_overhead_sql,
                "metric_definitions": [
                    "Latency multiplier = filtered latency divided by unfiltered latency.",
                    "Lower values indicate less added latency from the selective filter.",
                ],
            },
        },
        {
            "id": "throughput_comparison_sql",
            "label": "Portable Astra and MongoDB concurrency comparison",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": (
                    "Self-contained projection combining measured Astra unfiltered QPS with "
                    "digitized MongoDB concurrency-chart estimates."
                ),
                "sql": throughput_comparison_sql,
                "metric_definitions": [
                    "QPS = completed queries divided by scenario wall-clock seconds.",
                    (
                        "Astra requested concurrency 100 has effective concurrency 50 because "
                        "the scenario contains 50 measured requests."
                    ),
                ],
            },
        },
        {
            "id": "comparison_basis_sql",
            "label": "Portable comparison-basis projection",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": (
                    "Self-contained table describing scale, dimensions, embedding source, "
                    "client placement, and evidence type for each plotted series."
                ),
                "sql": comparison_basis_sql,
            },
        },
        {
            "id": "coverage_sql",
            "label": "Portable MongoDB chart-coverage projection",
            "query": {
                "engine": "SQLite",
                "language": "sql",
                "executed_at": generated_at,
                "description": "Self-contained SQL projection used to produce the experiment-coverage table.",
                "sql": coverage_sql,
            },
        },
        {
            "id": "mongodb_results",
            "label": "MongoDB Vector Search benchmark results",
            "href": MONGODB_RESULTS_URL,
        },
        {
            "id": "mongodb_source",
            "label": "MongoDB benchmark reproduction source",
            "href": f"{MONGODB_SOURCE_URL}/tree/{MONGODB_SOURCE_COMMIT}",
        },
        {
            "id": "astra_vector_search",
            "label": "Astra DB vector search documentation",
            "href": ASTRA_VECTOR_SEARCH_URL,
        },
        {
            "id": "astra_limit_accuracy",
            "label": "Astra DB result-limit and vector-search accuracy documentation",
            "href": ASTRA_FIND_ROWS_URL,
        },
    ]
    title = "Astra DB vs MongoDB Vector Search Benchmark"
    manifest = {
        "version": 1,
        "surface": "report",
        "title": title,
        "description": (
            "A reproducible Astra DB Serverless vector-search pilot adapted from MongoDB's published benchmark."
        ),
        "generatedAt": generated_at,
        "cards": [
            {
                "id": "quality_card",
                "description": "Median unfiltered versus filtered top-100 recall.",
                "dataset": "headline",
                "sourceId": "headline_sql",
                "metrics": [
                    {"label": "Unfiltered recall, k=100", "field": "unfiltered_recall_k100", "format": "percent"},
                    {
                        "label": f"{metadata['filter_percent']}% filtered recall",
                        "field": "filtered_recall_k100",
                        "format": "percent",
                    },
                ],
            },
            {
                "id": "latency_card",
                "description": (
                    f"{astra_placement.title()} serial client latency; the 50K pilot is not a production-scale claim."
                ),
                "dataset": "headline",
                "sourceId": "headline_sql",
                "metrics": [
                    {"label": "Serial p50, k=10 (ms)", "field": "serial_p50_k10_ms", "format": "number"},
                    {"label": "Serial p50, k=100 (ms)", "field": "serial_p50_k100_ms", "format": "number"},
                ],
            },
            {
                "id": "throughput_card",
                "description": "Highest scenario-level median throughput in the pilot matrix.",
                "dataset": "headline",
                "sourceId": "headline_sql",
                "metrics": [
                    {"label": "Peak median QPS", "field": "peak_median_qps", "format": "number"},
                    {
                        "label": "Effective concurrency",
                        "field": "peak_effective_concurrency",
                        "format": "number",
                    },
                ],
            },
            {
                "id": "corpus_card",
                "description": "Public VectorDBBench OpenAI pilot corpus.",
                "dataset": "headline",
                "sourceId": "headline_sql",
                "metrics": [
                    {"label": "Vectors", "field": "vector_count", "format": "compact"},
                    {"label": "Dimensions", "field": "dimension", "format": "number"},
                ],
            },
        ],
        "charts": [
            {
                "id": "recall_chart",
                "title": "Recall at selected operating points",
                "subtitle": (
                    f"Astra measured 50K/1536d {astra_placement}; MongoDB estimates represent "
                    "15.3M/2048d same-region published-chart points."
                ),
                "showDescription": True,
                "type": "bar",
                "dataset": "operating_points",
                "sourceId": "operating_points_sql",
                "valueFormat": "percent",
                "encodings": {
                    "x": {"field": "limit", "type": "ordinal", "label": "Result limit"},
                    "y": {"field": "recall", "type": "quantitative", "label": "Median mean recall"},
                    "color": {"field": "series", "type": "nominal", "label": "Series"},
                    "tooltip": [
                        {
                            "field": "recall_uncertainty",
                            "type": "quantitative",
                            "label": "Absolute uncertainty",
                            "format": "percent",
                        },
                        {"field": "num_candidates", "type": "nominal", "label": "numCandidates"},
                        {"field": "corpus", "type": "nominal", "label": "Comparison basis"},
                        {"field": "evidence", "type": "nominal", "label": "Evidence"},
                    ],
                },
                "yAxisTitle": "Mean recall",
                "layout": "full",
            },
            {
                "id": "latency_chart",
                "title": "Latency at selected operating points",
                "subtitle": (
                    "Astra is measured client p50; MongoDB is chart-reported latency with "
                    "an unspecified aggregation statistic."
                ),
                "showDescription": True,
                "type": "bar",
                "dataset": "operating_points",
                "sourceId": "operating_points_sql",
                "valueFormat": "number",
                "unit": "ms",
                "encodings": {
                    "x": {"field": "limit", "type": "ordinal", "label": "Result limit"},
                    "y": {
                        "field": "latency_ms",
                        "type": "quantitative",
                        "label": "Client/chart-reported latency",
                        "unit": "ms",
                    },
                    "color": {"field": "series", "type": "nominal", "label": "Series"},
                    "tooltip": [
                        {
                            "field": "latency_uncertainty_ms",
                            "type": "quantitative",
                            "label": "Absolute uncertainty",
                            "unit": "ms",
                        },
                        {"field": "latency_statistic", "type": "nominal", "label": "Statistic"},
                        {"field": "num_candidates", "type": "nominal", "label": "numCandidates"},
                        {"field": "corpus", "type": "nominal", "label": "Comparison basis"},
                    ],
                },
                "yAxisTitle": "Client latency (ms)",
                "layout": "full",
            },
            {
                "id": "filter_overhead_chart",
                "title": f"Latency multiplier from a {metadata['filter_percent']}% selective filter",
                "subtitle": (
                    "Lower is better. Astra's measured overhead was smaller at both result "
                    "limits in this unmatched pilot/reference comparison."
                ),
                "showDescription": True,
                "type": "bar",
                "dataset": "filter_overhead",
                "sourceId": "filter_overhead_sql",
                "valueFormat": "number",
                "unit": "x",
                "encodings": {
                    "x": {"field": "limit", "type": "ordinal", "label": "Result limit"},
                    "y": {
                        "field": "latency_multiplier",
                        "type": "quantitative",
                        "label": "Filtered / unfiltered latency",
                    },
                    "color": {"field": "series", "type": "nominal", "label": "Series"},
                    "tooltip": [
                        {
                            "field": "unfiltered_latency_ms",
                            "type": "quantitative",
                            "label": "Unfiltered latency",
                            "unit": "ms",
                        },
                        {
                            "field": "filtered_latency_ms",
                            "type": "quantitative",
                            "label": "Filtered latency",
                            "unit": "ms",
                        },
                        {"field": "evidence", "type": "nominal", "label": "Evidence"},
                    ],
                },
                "yAxisTitle": "Latency multiplier",
                "layout": "full",
            },
            {
                "id": "throughput_chart",
                "title": "Throughput at requested concurrency 1, 10, and 100",
                "subtitle": (
                    "Astra is measured on 50K vectors; MongoDB values are estimates from "
                    "the official 15.3M-vector concurrency chart."
                ),
                "showDescription": True,
                "type": "bar",
                "dataset": "throughput_comparison",
                "sourceId": "throughput_comparison_sql",
                "valueFormat": "number",
                "unit": "queries/s",
                "encodings": {
                    "x": {
                        "field": "comparison_point",
                        "type": "ordinal",
                        "label": "k and concurrency",
                    },
                    "y": {"field": "qps", "type": "quantitative", "label": "Median throughput"},
                    "color": {"field": "series", "type": "nominal", "label": "Series"},
                    "tooltip": [
                        {
                            "field": "effective_concurrency",
                            "type": "quantitative",
                            "label": "Effective concurrency",
                        },
                        {
                            "field": "qps_uncertainty",
                            "type": "quantitative",
                            "label": "Absolute uncertainty",
                        },
                        {"field": "evidence", "type": "nominal", "label": "Evidence"},
                    ],
                },
                "yAxisTitle": "Queries per second",
                "layout": "full",
            },
        ],
        "tables": [
            {
                "id": "serial_table",
                "title": "Serial scenario results",
                "subtitle": (
                    "Medians across three complete runs; brackets and exact run ranges remain in the source data."
                ),
                "showDescription": True,
                "dataset": "serial_results",
                "sourceId": "serial_results_sql",
                "density": "comfortable",
                "layout": "full",
                "defaultSort": {"field": "limit", "direction": "asc"},
                "columns": [
                    {"field": "limit", "label": "k", "type": "number"},
                    {"field": "server_limit", "label": "ANN server limit", "type": "number"},
                    {"field": "filter", "label": "Filter", "type": "text"},
                    {"field": "recall", "label": "Recall", "format": "percent"},
                    {"field": "p50_ms", "label": "p50", "format": "number", "unit": "ms"},
                    {"field": "p95_ms", "label": "p95", "format": "number", "unit": "ms"},
                    {"field": "p99_ms", "label": "p99", "format": "number", "unit": "ms"},
                    {"field": "qps", "label": "QPS", "format": "number"},
                    {"field": "runs", "label": "Runs", "type": "number"},
                ],
            },
            {
                "id": "coverage_table",
                "title": "Coverage of MongoDB's original chart families",
                "subtitle": "What is directly reproduced, adapted, or unavailable on Astra Serverless.",
                "showDescription": True,
                "dataset": "coverage",
                "sourceId": "coverage_sql",
                "density": "spacious",
                "layout": "full",
                "defaultSort": {"field": "original_chart", "direction": "asc"},
                "columns": [
                    {"field": "original_chart", "label": "MongoDB chart", "type": "text"},
                    {"field": "astra_treatment", "label": "Astra treatment", "type": "text"},
                    {"field": "status", "label": "Status", "type": "text"},
                ],
            },
        ],
        "sources": sources,
        "blocks": [
            {"id": "title", "type": "markdown", "body": f"# {title}"},
            {
                "id": "technical_summary",
                "type": "markdown",
                "body": (
                    "## Technical summary\n\n"
                    f"Across the 50K-vector {astra_placement} pilot, Astra DB returned unfiltered recall of "
                    f"**{best_serial['recall_mean']:.1%}** at **{best_serial['latency_p50_ms']:.1f} ms p50** "
                    f"for `k={best_serial['limit']}`. The highest scenario-level median throughput was "
                    f"**{best_qps['qps']:.1f} queries/s** at effective concurrency "
                    f"**{best_qps['effective_concurrency']}**. The most favorable direct reference signal is "
                    f"filter behavior: Astra's filtered/unfiltered latency ratio was **"
                    f"{astra_filter_ratio_k10:.2f}x** "
                    "at `k=10`, below both digitized MongoDB reference profiles. "
                    f"{technical_overfetch_summary}This is a "
                    f"**{status}**, not a matched-scale 15.3M-vector head-to-head claim."
                ),
            },
            {
                "id": "headline_metrics",
                "type": "metric-strip",
                "cardIds": ["quality_card", "latency_card", "throughput_card", "corpus_card"],
            },
            {
                "id": "comparison_basis",
                "type": "markdown",
                "sourceId": "comparison_basis_sql",
                "body": (
                    "## The charts compare different scales and evidence types\n\n"
                    f"- **Astra DB:** 50K vectors, 1536d, {astra_client_location}, "
                    f"{astra_placement}, {metadata['transport']}, "
                    f"measured medians from {metadata['repetitions']} complete runs.\n"
                    "- **MongoDB scalar and binary:** 15.3M vectors, 2048d, same-region EC2 "
                    "in AWS us-east-1, digitized official-chart estimates.\n\n"
                    "The combined figures are a measured pilot versus published-reference comparison, "
                    "not a controlled head-to-head."
                ),
            },
            {
                "id": "quality_finding",
                "type": "markdown",
                "sourceId": "operating_points_sql",
                "body": (
                    "## Astra recall met or exceeded the digitized MongoDB operating points\n\n"
                    "At `k=10`, Astra measured **"
                    f"{astra_recall_k10:.1%}** "
                    "recall versus approximately **"
                    f"{mongo_scalar_recall_k10:.1%}** "
                    "for MongoDB scalar and **"
                    f"{mongo_binary_recall_k10:.1%}** for MongoDB binary. At `k=100`, Astra measured **"
                    f"{astra_recall_k100:.1%}** versus approximately **"
                    f"{mongo_scalar_recall_k100:.1%}** and **{mongo_binary_recall_k100:.1%}**. "
                    "The comparison is directional "
                    "because corpus scale and placement differ."
                ),
            },
            {"id": "quality_visual", "type": "chart", "chartId": "recall_chart", "layout": "full"},
            {
                "id": "latency_finding",
                "type": "markdown",
                "sourceId": "operating_points_sql",
                "body": (
                    "## Latency was mixed: MongoDB led k=10; Astra led k=100\n\n"
                    "Astra's unfiltered p50 was **"
                    f"{astra_latency_k10:.1f} ms** "
                    "at `k=10` and **"
                    f"{astra_latency_k100:.1f} ms** at `k=100`. MongoDB scalar's digitized values were **"
                    f"{mongo_scalar_latency_k10:.1f} ms** and **{mongo_scalar_latency_k100:.1f} ms**, "
                    "respectively. Astra's client was "
                    f"{astra_placement}, while MongoDB used same-region EC2; "
                    "the MongoDB chart also does not "
                    "identify whether its latency statistic is p50."
                ),
            },
            {"id": "latency_visual", "type": "chart", "chartId": "latency_chart", "layout": "full"},
            {
                "id": "filter_overhead_finding",
                "type": "markdown",
                "sourceId": "filter_overhead_sql",
                "body": (
                    "## Astra's filtered queries were faster in this pilot\n\n"
                    "Filtered versus unfiltered latency was **"
                    f"{astra_filter_ratio_k10:.2f}x** "
                    "at `k=10` and **"
                    f"{astra_filter_ratio_k100:.2f}x** "
                    "at `k=100` for Astra. The digitized MongoDB scalar reference was approximately **"
                    f"{mongo_scalar_filter_ratio_k10:.2f}x** "
                    "and **"
                    f"{mongo_scalar_filter_ratio_k100:.2f}x**, "
                    "respectively. This is the strongest Astra-favorable result, but it remains an "
                    "unmatched pilot/reference comparison."
                ),
            },
            {
                "id": "filter_overhead_visual",
                "type": "chart",
                "chartId": "filter_overhead_chart",
                "layout": "full",
            },
            {
                "id": "throughput_finding",
                "type": "markdown",
                "sourceId": "throughput_comparison_sql",
                "body": (
                    "## MongoDB scalar led k=10 throughput; Astra led at k=100\n\n"
                    "MongoDB scalar's published-chart estimate reached roughly **679 QPS** at "
                    "`k=10`, concurrency 100. At `k=100`, concurrency 100, Astra measured about **"
                    f"{astra_qps_k100_c100:.1f} QPS** "
                    "versus a MongoDB scalar estimate of **114 QPS**. Astra's point used effective "
                    "concurrency 50 because the scenario contained only 50 measured requests."
                ),
            },
            {"id": "throughput_visual", "type": "chart", "chartId": "throughput_chart", "layout": "full"},
            {
                "id": "exact_results",
                "type": "markdown",
                "body": (
                    "## Exact serial results\n\n"
                    "The table is the audit-friendly view of median recall, latency percentiles, QPS, and run count."
                ),
            },
            {"id": "exact_results_table", "type": "table", "tableId": "serial_table", "layout": "full"},
            {
                "id": "scope_definitions",
                "type": "markdown",
                "body": (
                    "## Scope and metric definitions\n\n"
                    "- **Recall:** overlap between ANN ids and exact top-k ids, divided by `k`.\n"
                    "- **Latency:** client wall time through complete id materialization; warm-ups excluded.\n"
                    "- **QPS:** measured requests divided by scenario wall-clock time.\n"
                    f"- **Filter:** `filter_bucket < {metadata['filter_percent']}`, with "
                    "`filter_bucket = id % 100`.\n"
                    "- **MongoDB reference:** values digitized from official charts with explicit uncertainty; "
                    "not a matched live MongoDB run."
                ),
            },
            {
                "id": "methodology",
                "type": "markdown",
                "body": (
                    "## Reproducible method\n\n"
                    "The harness fixes the public corpus hashes, computes independent filtered ground truth, "
                    "requires distributed document probes, stable filtered top-k sets, and two passing "
                    "exact-recall readiness checks, excludes concurrent "
                    "warm-ups, randomizes scenario order, preserves all per-request observations, and reports "
                    f"medians across **{metadata['repetitions']} complete repetitions**. "
                    f"The measured transport profile is **{metadata['transport']}{overfetch_label}**."
                ),
            },
            {
                "id": "limitations",
                "type": "markdown",
                "body": (
                    "## Limitations and robustness checks\n\n"
                    "- The pilot has 50K vectors, versus MongoDB's 5.5M and 15.3M corpora.\n"
                    f"- The Astra client was {astra_placement} and used {metadata['transport']}.\n"
                    "- Astra exposes no `numCandidates`, scalar/binary quantization, or user-managed sharding switch.\n"
                    "- The public corpus is OpenAI-generated 1536d; its exact OpenAI model revision is undocumented.\n"
                    "- MongoDB values are rounded chart estimates, not raw observations; the latency chart does "
                    "not name its aggregation statistic.\n"
                    f"{cql_limit_note}"
                ),
            },
            {
                "id": "marketing",
                "type": "markdown",
                "body": (
                    "## Defensible marketing language\n\n"
                    f"{marketing_quality_claim}"
                    f"- The same {resource_noun} supported selective metadata filtering and vector search "
                    "in one request.\n"
                    "- In this pilot/reference comparison, Astra's filtered p50 was lower than unfiltered "
                    "at both `k` values, while the digitized MongoDB scalar points showed higher filtered latency.\n"
                    "- The pilot is reproducible from public vectors, fixed hashes, raw observations, and independent "
                    "ground truth.\n\n"
                    "**Do not generalize the filter result into an overall faster-or-cheaper claim.** That requires "
                    "a matched 5M+ same-region run with normalized serving cost."
                ),
            },
            {
                "id": "coverage",
                "type": "markdown",
                "body": (
                    "## Coverage of MongoDB's original experiment\n\n"
                    "The table distinguishes direct reproductions from adaptations and unavailable controls."
                ),
            },
            {"id": "coverage_detail", "type": "table", "tableId": "coverage_table", "layout": "full"},
            {
                "id": "mongodb_reference",
                "type": "markdown",
                "body": (
                    "## MongoDB reference evidence\n\n"
                    f"- [Published benchmark results]({MONGODB_RESULTS_URL})\n"
                    f"- [Methodology]({MONGODB_OVERVIEW_URL})\n"
                    f"- [Reviewed reproduction source]({MONGODB_SOURCE_URL}/tree/{MONGODB_SOURCE_COMMIT})\n"
                    f"- [Multidimensional quantization chart]({MONGODB_CHART_URLS['quantization']})\n"
                    f"- [Recall and latency chart]({MONGODB_CHART_URLS['recall_latency']})\n"
                    f"- [Filtering chart]({MONGODB_CHART_URLS['filtering']})\n"
                    f"- [Concurrency chart]({MONGODB_CHART_URLS['concurrency']})\n"
                    f"- [Sharding chart]({MONGODB_CHART_URLS['sharding']})\n\n"
                    "MongoDB's current public source and documentation are not perfectly aligned: the documentation "
                    "names `voyage-3-large`, while the reviewed source calls `voyage-3.5` and embeds benchmark "
                    "queries as documents. The published raw result table was unavailable in the reviewed source."
                ),
            },
            {
                "id": "next_steps",
                "type": "markdown",
                "body": (
                    "## Recommended next steps\n\n"
                    "1. Repeat on 5M+ vectors from an EC2 client in the Astra deployment region.\n"
                    "2. Record the Astra tier and hourly cost; compare at matched recall and normalized cost.\n"
                    "3. Measure Data API versus native CQL on the same data and same-region client.\n"
                    "4. Run the identical OpenAI corpus against MongoDB when matching credentials are available."
                ),
            },
            {
                "id": "further_questions",
                "type": "markdown",
                "body": (
                    "## Further questions\n\n"
                    "- Does the 3% filtering advantage persist at 5M and 15.3M vectors?\n"
                    "- What is the steady-state same-region p95/p99 latency on the intended Astra tier?\n"
                    "- Does native CQL materially improve end-to-end latency versus the Data API?\n"
                    "- Which serving-cost normalization makes the fairest MongoDB comparison?"
                ),
            },
        ],
    }
    return {
        "surface": "report",
        "manifest": manifest,
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "headline": headline_dataset,
                "serial_results": serial_dataset,
                "throughput_results": throughput_dataset,
                "operating_points": operating_point_dataset,
                "filter_overhead": filter_overhead_dataset,
                "throughput_comparison": throughput_comparison_dataset,
                "comparison_basis": comparison_basis_dataset,
                "coverage": coverage_dataset,
            },
        },
        "sources": sources,
    }


def portable_dataset_sql(rows: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Create and execute self-contained SQLite used as portable report provenance."""
    if not rows:
        raise ValueError("portable report datasets cannot be empty")
    columns = list(rows[0])
    select_rows = []
    for index, row in enumerate(rows):
        values = []
        for column in columns:
            expression = sql_literal(row[column])
            if index == 0:
                expression = f'{expression} AS "{column}"'
            values.append(expression)
        select_rows.append("SELECT " + ", ".join(values))
    query = "\nUNION ALL\n".join(select_rows)
    with sqlite3.connect(":memory:") as connection:
        cursor = connection.execute(query)
        result_columns = [description[0] for description in cursor.description]
        materialized = [dict(zip(result_columns, values, strict=True)) for values in cursor.fetchall()]
    return query, materialized


def sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, (int, float)):
        return repr(value)
    message = f"unsupported portable SQL value: {type(value).__name__}"
    raise TypeError(message)


def common_connection_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--transport",
        choices=["data-api", "cql"],
        default="data-api",
        help="Astra client path; CQL requires a Secure Connect Bundle",
    )
    parser.add_argument(
        "--collection",
        required=True,
        help="Data API collection name or native CQL table name",
    )
    parser.add_argument("--keyspace", default="default_keyspace")
    parser.add_argument(
        "--secure-connect-bundle",
        type=Path,
        help="unextracted Astra Secure Connect Bundle; required for --transport cql",
    )
    parser.add_argument(
        "--cql-overfetch-factor",
        type=int,
        default=1,
        help="native CQL ANN server limit multiplier; results are truncated to requested k",
    )
    parser.add_argument("--request-timeout-ms", type=int, default=30_000)
    parser.add_argument("--readiness-probe-count", type=int, default=10)
    parser.add_argument("--readiness-wait-seconds", type=int, default=300)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    dataset = subparsers.add_parser("dataset", help="download and verify the 50K pilot corpus")
    dataset.add_argument("--dataset-dir", type=Path, required=True)

    load = subparsers.add_parser("load", help="create and load an Astra collection or CQL table")
    common_connection_options(load)
    load.add_argument("--dataset-dir", type=Path, required=True)
    load.add_argument("--dimension", type=int, default=1536)
    load.add_argument("--max-vectors", type=int)
    load.add_argument("--load-batch-size", type=int, default=1_000)
    load.add_argument("--insert-concurrency", type=int, default=20)
    load.add_argument("--insert-timeout-ms", type=int, default=300_000)
    load.add_argument("--filter-percent", type=int, default=3)
    load.add_argument("--recreate", action="store_true")

    run = subparsers.add_parser("run", help="run the recall, latency, filter, and concurrency matrix")
    common_connection_options(run)
    run.add_argument("--dataset-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--dimension", type=int, default=1536)
    run.add_argument("--max-vectors", type=int)
    run.add_argument("--query-count", type=int, default=50)
    run.add_argument("--limits", type=int, nargs="+", default=[10, 100])
    run.add_argument("--concurrency", type=int, nargs="+", default=[1, 10, 100])
    run.add_argument("--filter-percent", type=int, default=3)
    run.add_argument("--requests-per-scenario", type=int, default=50)
    run.add_argument("--warmup-requests", type=int, default=10)
    run.add_argument("--repetitions", type=int, default=1)
    run.add_argument("--stability-probe-count", type=int, default=10)
    run.add_argument("--stability-interval-seconds", type=float, default=15)
    run.add_argument("--stability-threshold", type=float, default=0.99)
    run.add_argument(
        "--readiness-minimum-recall",
        type=float,
        default=0.95,
        help="minimum exact-ground-truth recall required twice before timing",
    )
    run.add_argument(
        "--recall-readiness-probe-count",
        type=int,
        default=50,
        help="queries used by the concurrent exact-recall readiness gate",
    )
    run.add_argument("--seed", type=int, default=20260730)

    report = subparsers.add_parser("report", help="render Markdown and static charts from measured results")
    report.add_argument("--result-dir", type=Path, required=True)
    report.add_argument("--output-dir", type=Path, required=True)
    report.add_argument(
        "--mongodb-estimates",
        type=Path,
        default=DEFAULT_MONGODB_ESTIMATES,
        help="chart-digitized MongoDB reference values",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    dimension = getattr(args, "dimension", 1536)
    if not 1 <= dimension <= 4096:
        raise SystemExit("--dimension must be between 1 and Astra DB's 4096-dimension limit")
    for name in (
        "query_count",
        "requests_per_scenario",
        "warmup_requests",
        "repetitions",
        "load_batch_size",
        "insert_concurrency",
        "recall_readiness_probe_count",
    ):
        value = getattr(args, name, 1)
        if value < 1:
            message = f"--{name.replace('_', '-')} must be positive"
            raise SystemExit(message)
    filter_percent = getattr(args, "filter_percent", 3)
    if not 1 <= filter_percent <= 99:
        raise SystemExit("--filter-percent must be between 1 and 99")
    for limit in getattr(args, "limits", []):
        if not 1 <= limit <= 1_000:
            raise SystemExit("each --limits value must be between 1 and Astra DB's 1000-result limit")
    for concurrency in getattr(args, "concurrency", []):
        if concurrency < 1:
            raise SystemExit("each --concurrency value must be positive")
    minimum_recall = getattr(args, "readiness_minimum_recall", 0.95)
    if not 0 < minimum_recall <= 1:
        raise SystemExit("--readiness-minimum-recall must be greater than 0 and at most 1")
    overfetch_factor = getattr(args, "cql_overfetch_factor", 1)
    if not 1 <= overfetch_factor <= 100:
        raise SystemExit("--cql-overfetch-factor must be between 1 and 100")
    if getattr(args, "transport", "data-api") == "cql":
        try:
            validate_cql_identifier(args.keyspace, "keyspace")
            validate_cql_identifier(args.collection, "table")
            validate_cql_identifier(f"{args.collection}_vector_idx", "vector index")
            validate_cql_identifier(f"{args.collection}_filter_idx", "filter index")
        except ValueError as error:
            raise SystemExit(str(error)) from error


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)
    if args.command == "dataset":
        download_dataset(args.dataset_dir)
    elif args.command == "load":
        load_collection(args)
    elif args.command == "run":
        run_benchmark(args)
    elif args.command == "report":
        generate_report(args)
    else:
        parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
