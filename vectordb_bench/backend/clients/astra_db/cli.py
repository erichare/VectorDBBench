from typing import Annotated, TypedDict, Unpack

import click
from pydantic import SecretStr

from ....cli.cli import CommonTypedDict, cli, click_parameter_decorators_from_typed_dict, run
from .. import DB
from ..api import MetricType


class AstraDBTypedDict(TypedDict):
    api_endpoint: Annotated[
        str,
        click.option(
            "--api-endpoint",
            type=str,
            help="Astra DB Data API endpoint",
            required=True,
            envvar="ASTRA_DB_API_ENDPOINT",
        ),
    ]
    token: Annotated[
        str,
        click.option(
            "--token",
            type=str,
            help="Astra DB application token",
            required=True,
            envvar="ASTRA_DB_APPLICATION_TOKEN",
        ),
    ]
    keyspace: Annotated[
        str,
        click.option("--keyspace", type=str, default="default_keyspace", show_default=True),
    ]
    collection_name: Annotated[
        str,
        click.option("--collection-name", type=str, default="vdbbench_test", show_default=True),
    ]
    insert_concurrency: Annotated[
        int,
        click.option("--insert-concurrency", type=int, default=20, show_default=True),
    ]
    request_timeout_ms: Annotated[
        int,
        click.option("--request-timeout-ms", type=int, default=30_000, show_default=True),
    ]
    insert_timeout_ms: Annotated[
        int,
        click.option("--insert-timeout-ms", type=int, default=300_000, show_default=True),
    ]


class AstraDBCommandTypedDict(CommonTypedDict, AstraDBTypedDict): ...


@cli.command(name="astradb")
@click_parameter_decorators_from_typed_dict(AstraDBCommandTypedDict)
def AstraDB(**parameters: Unpack[AstraDBCommandTypedDict]):
    """Run vector benchmarks against Astra DB Data API collections."""
    from .config import AstraDBConfig, AstraDBIndexConfig

    run(
        db=DB.AstraDB,
        db_config=AstraDBConfig(
            db_label=parameters["db_label"],
            api_endpoint=parameters["api_endpoint"],
            token=SecretStr(parameters["token"]),
            keyspace=parameters["keyspace"],
            collection_name=parameters["collection_name"],
            insert_concurrency=parameters["insert_concurrency"],
            request_timeout_ms=parameters["request_timeout_ms"],
            insert_timeout_ms=parameters["insert_timeout_ms"],
        ),
        db_case_config=AstraDBIndexConfig(metric_type=MetricType.COSINE),
        **parameters,
    )
