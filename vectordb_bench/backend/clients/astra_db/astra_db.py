"""Astra DB Serverless adapter using the AstraPy Data API client."""

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any

from vectordb_bench.backend.filter import Filter, FilterOp
from vectordb_bench.backend.payload import PayloadProfile

from ..api import DBCaseConfig, PartialInsertError, VectorDB
from .config import AstraDBIndexConfig

log = logging.getLogger(__name__)

ASTRA_INSERT_CHUNK_SIZE = 100
ASTRA_REQUIRED_INDEXED_FIELDS = frozenset({"meta", "label", "tenant"})
ASTRA_READINESS_POLL_SECONDS = 1.0


class AstraDB(VectorDB):
    """VectorDBBench client for Astra DB Serverless vector collections."""

    name = "AstraDB-DataAPI-Collections"
    supported_filter_types = [FilterOp.NonFilter, FilterOp.NumGE, FilterOp.StrEqual]

    _id_field = "_id"
    _meta_field = "meta"
    _label_field = "label"
    _tenant_field = "tenant"
    _vector_field = "$vector"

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
        self.api_endpoint = db_config["api_endpoint"]
        self.token = db_config["token"]
        self.keyspace = db_config.get("keyspace", "default_keyspace")
        self.collection_name = collection_name
        self.insert_concurrency = int(db_config.get("insert_concurrency", 20))
        self.request_timeout_ms = int(db_config.get("request_timeout_ms", 30_000))
        self.insert_timeout_ms = int(db_config.get("insert_timeout_ms", 300_000))
        self.case_config = db_case_config or AstraDBIndexConfig()
        if not isinstance(self.case_config, AstraDBIndexConfig):
            msg = f"Astra DB requires AstraDBIndexConfig, got {type(self.case_config).__name__}"
            raise TypeError(msg)
        self.metric = self.case_config.astra_metric
        self.with_scalar_labels = with_scalar_labels
        self.multitenant_tenant_labels: list[str] = kwargs.get("multitenant_tenant_labels", [])
        self.expr: dict = {}
        self.client = None
        self.database = None
        self.collection = None
        self._inserted_count = 0
        self._completed_insert_count = 0
        self._readiness_probes: dict[int, dict[str, Any]] = {}
        self._readiness_lock = threading.Lock()

        database = self._new_database()
        try:
            self._prepare_collection(database, drop_old=drop_old)
        finally:
            self.client = None

    @staticmethod
    def _data_api_client_cls():
        from astrapy import DataAPIClient

        return DataAPIClient

    @staticmethod
    def _collection_definition_cls():
        from astrapy.info import CollectionDefinition

        return CollectionDefinition

    @staticmethod
    def _partial_insert_exception_cls():
        from astrapy.exceptions import CollectionInsertManyException

        return CollectionInsertManyException

    def _new_database(self):
        self.client = self._data_api_client_cls()(token=self.token)
        return self.client.get_database(self.api_endpoint, keyspace=self.keyspace)

    @property
    def _admin_timeout_ms(self) -> int:
        return max(self.request_timeout_ms, 60_000)

    def _prepare_collection(self, database: Any, *, drop_old: bool) -> None:
        descriptors = list(
            database.list_collections(
                collection_admin_timeout_ms=self._admin_timeout_ms,
            ),
        )
        descriptor = next(
            (item for item in descriptors if self._descriptor_value(item, "name") == self.collection_name),
            None,
        )
        if drop_old and descriptor is not None:
            log.info(f"Astra DB drop_old collection: {self.collection_name}")
            database.drop_collection(
                self.collection_name,
                collection_admin_timeout_ms=self._admin_timeout_ms,
            )
            descriptor = None

        if drop_old:
            definition = (
                self._collection_definition_cls()
                .builder()
                .with_vector_dimension(self.dim)
                .with_vector_metric(self.metric)
                .with_indexing("allow", sorted(ASTRA_REQUIRED_INDEXED_FIELDS))
                .build()
            )
            log.info(f"Astra DB create collection: {self.collection_name}")
            database.create_collection(
                self.collection_name,
                definition=definition,
                collection_admin_timeout_ms=self._admin_timeout_ms,
            )
            return

        if descriptor is None:
            msg = (
                f"Astra DB collection {self.collection_name!r} does not exist. "
                "Use --drop-old to create it or choose a different --collection-name."
            )
            raise ValueError(msg)
        self._validate_collection(descriptor)

    @staticmethod
    def _descriptor_value(value: Any, key: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(key, default)
        return getattr(value, key, default)

    def _validate_collection(self, descriptor: Any) -> None:
        definition = self._descriptor_value(descriptor, "definition")
        vector = self._descriptor_value(definition, "vector")
        actual_dim = self._descriptor_value(vector, "dimension")
        actual_metric = self._descriptor_value(vector, "metric")
        incompatibilities = []
        if actual_dim != self.dim:
            incompatibilities.append(f"dimension is {actual_dim}, expected {self.dim}")
        if actual_metric != self.metric:
            incompatibilities.append(f"metric is {actual_metric!r}, expected {self.metric!r}")

        indexing = self._descriptor_value(definition, "indexing")
        if indexing is not None:
            allow_value = self._descriptor_value(indexing, "allow")
            deny_value = self._descriptor_value(indexing, "deny")
            if allow_value is not None:
                allow = set(allow_value)
                if not ASTRA_REQUIRED_INDEXED_FIELDS.issubset(allow):
                    missing = sorted(ASTRA_REQUIRED_INDEXED_FIELDS - allow)
                    incompatibilities.append(f"required indexed fields are missing: {', '.join(missing)}")
            if deny_value is not None:
                deny = set(deny_value)
                denied = sorted(ASTRA_REQUIRED_INDEXED_FIELDS & deny)
                if denied:
                    incompatibilities.append(f"required indexed fields are denied: {', '.join(denied)}")

        if incompatibilities:
            details = "; ".join(incompatibilities)
            msg = (
                f"Astra DB collection {self.collection_name!r} is incompatible: {details}. "
                "Use --drop-old to recreate it or choose a different --collection-name."
            )
            raise ValueError(msg)

    @contextmanager
    def init(self):
        self.database = self._new_database()
        self.collection = self.database.get_collection(self.collection_name)
        try:
            yield
        finally:
            self.collection = None
            self.database = None
            self.client = None

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["client"] = None
        state["database"] = None
        state["collection"] = None
        state.pop("_readiness_lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._readiness_lock = threading.Lock()

    def supports_payload_profile(self, payload_profile: PayloadProfile) -> bool:
        return payload_profile in {
            PayloadProfile.IDS_ONLY,
            PayloadProfile.SCALAR_LABEL,
            PayloadProfile.VECTOR,
        }

    def supports_multitenant(self) -> bool:
        return True

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        tenant_labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        self._validate_insert_lengths(embeddings, metadata, labels_data, tenant_labels_data)
        documents = [
            self._document(
                vector=vector,
                metadata=metadata[index],
                label=None if labels_data is None else labels_data[index],
                tenant=None if tenant_labels_data is None else tenant_labels_data[index],
            )
            for index, vector in enumerate(embeddings)
        ]
        if not documents:
            return 0, None

        partial_exception_cls = self._partial_insert_exception_cls()
        try:
            result = self._require_collection().insert_many(
                documents,
                ordered=False,
                chunk_size=ASTRA_INSERT_CHUNK_SIZE,
                concurrency=self.insert_concurrency,
                general_method_timeout_ms=self.insert_timeout_ms,
                request_timeout_ms=self.request_timeout_ms,
            )
        except partial_exception_cls as exc:
            successful_documents = self._successful_documents(documents, exc.inserted_ids)
            self._record_successful_documents(successful_documents)
            successful_tenants = self._successful_tenant_counts(successful_documents)
            msg = (
                f"Astra DB partially inserted {len(successful_documents)} of {len(documents)} documents; "
                "the batch will not be retried to avoid duplicate writes"
            )
            return len(successful_documents), PartialInsertError(
                msg,
                inserted_count=len(successful_documents),
                successful_tenants=successful_tenants,
                cause=exc,
            )
        except Exception as exc:
            return 0, exc

        successful_documents = self._successful_documents(documents, result.inserted_ids)
        self._record_successful_documents(successful_documents)
        if len(successful_documents) != len(documents):
            successful_tenants = self._successful_tenant_counts(successful_documents)
            msg = (
                f"Astra DB reported only {len(successful_documents)} of {len(documents)} inserted documents; "
                "the batch will not be retried to avoid duplicate writes"
            )
            return len(successful_documents), PartialInsertError(
                msg,
                inserted_count=len(successful_documents),
                successful_tenants=successful_tenants,
            )
        return len(successful_documents), None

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
            msg = f"Astra DB insert inputs must align with embeddings={expected}; {', '.join(mismatched)}"
            raise ValueError(msg)

    def _document(
        self,
        *,
        vector: Any,
        metadata: int,
        label: str | None,
        tenant: str | None,
    ) -> dict:
        document = {
            self._id_field: int(metadata),
            self._meta_field: int(metadata),
            self._vector_field: vector.tolist() if hasattr(vector, "tolist") else list(vector),
        }
        if label is not None:
            document[self._label_field] = label
        if tenant is not None:
            document[self._tenant_field] = tenant
        return document

    def _successful_documents(self, documents: list[dict], inserted_ids: list[Any]) -> list[dict]:
        inserted_id_values = {str(item) for item in inserted_ids}
        return [document for document in documents if str(document[self._id_field]) in inserted_id_values]

    def _record_successful_documents(self, documents: list[dict]) -> None:
        if not documents:
            return
        worker_id = threading.get_ident()
        probe_document = documents[-1]
        probe = {
            self._id_field: probe_document[self._id_field],
            self._vector_field: probe_document[self._vector_field],
        }
        if self._tenant_field in probe_document:
            probe[self._tenant_field] = probe_document[self._tenant_field]
        with self._readiness_lock:
            self._inserted_count += len(documents)
            self._readiness_probes[worker_id] = probe

    def _successful_tenant_counts(self, documents: list[dict]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for document in documents:
            tenant = document.get(self._tenant_field)
            if tenant is not None:
                counts[tenant] = counts.get(tenant, 0) + 1
        return counts

    def prepare_filter(self, filters: Filter):
        if filters.type == FilterOp.NonFilter:
            self.expr = {}
        elif filters.type == FilterOp.NumGE:
            self.expr = {self._meta_field: {"$gte": filters.int_value}}
        elif filters.type == FilterOp.StrEqual:
            self.expr = {self._label_field: {"$eq": filters.label_value}}
        else:
            msg = f"Unsupported Astra DB filter: {filters}"
            raise ValueError(msg)

    def _search_filter(self, tenant: str | None) -> dict:
        if tenant is None:
            return dict(self.expr)
        tenant_filter = {self._tenant_field: {"$eq": tenant}}
        if not self.expr:
            return tenant_filter
        return {"$and": [dict(self.expr), tenant_filter]}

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
            msg = "Astra DB Data API search k must be between 1 and 1000"
            raise ValueError(msg)
        projection = {self._id_field: True}
        if payload_profile == PayloadProfile.SCALAR_LABEL:
            projection[self._label_field] = True
        elif payload_profile == PayloadProfile.VECTOR:
            projection[self._vector_field] = True
        elif payload_profile != PayloadProfile.IDS_ONLY:
            msg = f"Astra DB does not support payload profile {payload_profile}"
            raise ValueError(msg)

        request_timeout_ms = (
            self.request_timeout_ms if timeout is None else min(self.request_timeout_ms, timeout * 1000)
        )
        results = self._require_collection().find(
            filter=self._search_filter(tenant),
            sort={self._vector_field: self._plain_vector(query)},
            limit=requested_k,
            projection=projection,
            request_timeout_ms=request_timeout_ms,
        )
        return [int(document[self._id_field]) for document in results]

    @staticmethod
    def _plain_vector(vector: Any) -> list:
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)

    def poll_insert_readiness(self, expected_count: int) -> dict:
        collection = self._require_collection()
        with self._readiness_lock:
            local_inserted_count = self._inserted_count
            completed_insert_count = self._completed_insert_count
            probes = list(self._readiness_probes.values())

        estimated_count = self._estimated_document_count(collection)
        observed_count = max(local_inserted_count, completed_insert_count, estimated_count or 0)
        if not probes and expected_count > 0:
            discovered_probe = self._discover_probe(collection)
            if discovered_probe is not None:
                probes = [discovered_probe]

        probes_ready = bool(probes) if expected_count > 0 else True
        if probes:
            probes_ready = all(self._probe_is_searchable(collection, probe) for probe in probes)
        ready = observed_count >= expected_count and probes_ready
        return {
            "fully_searchable": ready,
            "fully_indexed": ready,
            "additional_parameters": {
                "readiness_basis": "successful_insert_count_and_latest_worker_vector_probes",
                "probe_count": len(probes),
                "estimated_document_count": estimated_count,
                "observed_inserted_count": observed_count,
                "indexed_status_inferred": True,
            },
        }

    def record_completed_insert_count(self, count: int) -> None:
        self._completed_insert_count = int(count)

    def _estimated_document_count(self, collection: Any) -> int | None:
        try:
            return collection.estimated_document_count(
                request_timeout_ms=self.request_timeout_ms,
            )
        except Exception as exc:
            log.debug(f"Astra DB estimated document count unavailable during readiness polling: {exc}")
            return None

    def _discover_probe(self, collection: Any) -> dict | None:
        try:
            results = list(
                collection.find(
                    filter={},
                    projection={self._id_field: True, self._vector_field: True, self._tenant_field: True},
                    limit=1,
                    request_timeout_ms=self.request_timeout_ms,
                ),
            )
        except Exception as exc:
            log.debug(f"Astra DB readiness probe discovery failed: {exc}")
            return None
        if not results:
            return None
        return results[0]

    def _probe_is_searchable(self, collection: Any, probe: dict) -> bool:
        probe_filter: dict = {self._id_field: {"$eq": probe[self._id_field]}}
        if self._tenant_field in probe:
            probe_filter = {
                "$and": [
                    probe_filter,
                    {self._tenant_field: {"$eq": probe[self._tenant_field]}},
                ],
            }
        try:
            results = list(
                collection.find(
                    filter=probe_filter,
                    sort={self._vector_field: probe[self._vector_field]},
                    limit=1,
                    projection={self._id_field: True},
                    request_timeout_ms=self.request_timeout_ms,
                ),
            )
        except Exception as exc:
            log.debug(f"Astra DB readiness vector probe failed: {exc}")
            return False
        return bool(results) and str(results[0][self._id_field]) == str(probe[self._id_field])

    def optimize(self, data_size: int | None = None):
        expected_count = int(data_size or 0)
        self.record_completed_insert_count(expected_count)
        while not self.poll_insert_readiness(expected_count)["fully_searchable"]:
            time.sleep(ASTRA_READINESS_POLL_SECONDS)

    def _require_collection(self):
        if self.collection is None:
            msg = "Astra DB collection is unavailable outside the init() context"
            raise RuntimeError(msg)
        return self.collection
