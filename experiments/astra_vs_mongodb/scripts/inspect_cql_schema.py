#!/usr/bin/env python3
"""Print non-sensitive CQL schema metadata for an Astra DB keyspace."""

# ruff: noqa: PLC0415, T201

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secure-connect-bundle", type=Path, required=True)
    parser.add_argument("--keyspace", default="default_keyspace")
    parser.add_argument("--request-timeout-seconds", type=float, default=30)
    return parser.parse_args()


def main() -> None:
    from cassandra import ProtocolVersion
    from cassandra.auth import PlainTextAuthProvider
    from cassandra.cluster import EXEC_PROFILE_DEFAULT, Cluster, ExecutionProfile

    args = parse_args()
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    if not token:
        raise SystemExit("set ASTRA_DB_APPLICATION_TOKEN in the environment")
    if not args.secure_connect_bundle.is_file():
        message = f"Secure Connect Bundle not found: {args.secure_connect_bundle}"
        raise SystemExit(message)

    cluster = Cluster(
        cloud={
            "secure_connect_bundle": str(args.secure_connect_bundle),
            "connect_timeout": args.request_timeout_seconds,
        },
        auth_provider=PlainTextAuthProvider("token", token),
        protocol_version=ProtocolVersion.V4,
        execution_profiles={
            EXEC_PROFILE_DEFAULT: ExecutionProfile(
                request_timeout=args.request_timeout_seconds,
            ),
        },
    )
    try:
        cluster.connect(args.keyspace)
        keyspace = cluster.metadata.keyspaces.get(args.keyspace)
        if keyspace is None:
            message = f"keyspace not visible through CQL: {args.keyspace}"
            raise SystemExit(message)
        tables: list[dict[str, Any]] = []
        for table_name, table in sorted(keyspace.tables.items()):
            tables.append(
                {
                    "name": table_name,
                    "columns": {
                        name: str(column.cql_type)
                        for name, column in sorted(table.columns.items())
                    },
                    "indexes": {
                        name: {
                            "kind": str(index.kind),
                            "options": dict(index.index_options),
                        }
                        for name, index in sorted(table.indexes.items())
                    },
                },
            )
        print(json.dumps({"keyspace": args.keyspace, "tables": tables}, indent=2, sort_keys=True))
    finally:
        cluster.shutdown()


if __name__ == "__main__":
    main()
