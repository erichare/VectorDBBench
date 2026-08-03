from typing import Annotated, TypedDict, Unpack

import click
from pydantic import SecretStr

from ....cli.cli import CommonTypedDict, cli, click_parameter_decorators_from_typed_dict, run
from .. import DB
from ..api import MetricType


class AstraDBCQLTypedDict(TypedDict):
    secure_connect_bundle: Annotated[
        str,
        click.option(
            "--secure-connect-bundle",
            type=click.Path(exists=True, dir_okay=False, readable=True, path_type=str),
            help="Astra DB Secure Connect Bundle zip",
            required=True,
            envvar="ASTRA_DB_CQL_SECURE_CONNECT_BUNDLE",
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
    table_name: Annotated[
        str,
        click.option("--table-name", type=str, default="vdbbench_test", show_default=True),
    ]
    insert_concurrency: Annotated[
        int,
        click.option("--insert-concurrency", type=int, default=20, show_default=True),
    ]
    connect_timeout_ms: Annotated[
        int,
        click.option("--connect-timeout-ms", type=int, default=30_000, show_default=True),
    ]
    request_timeout_ms: Annotated[
        int,
        click.option("--request-timeout-ms", type=int, default=30_000, show_default=True),
    ]
    ann_overfetch_multiplier: Annotated[
        int,
        click.option(
            "--ann-overfetch-multiplier",
            type=click.IntRange(min=1),
            default=1,
            show_default=True,
            help=" ".join(
                (
                    "Multiply the server ANN LIMIT, capped at 1000, then return only",
                    "the requested K IDs",
                )
            ),
        ),
    ]


class AstraDBCQLCommandTypedDict(CommonTypedDict, AstraDBCQLTypedDict): ...


@cli.command(name="astradb-cql")
@click_parameter_decorators_from_typed_dict(AstraDBCQLCommandTypedDict)
def AstraDBCQL(**parameters: Unpack[AstraDBCQLCommandTypedDict]):
    """Run vector benchmarks against Astra DB through native CQL and SAI."""
    from .config import AstraDBCQLConfig, AstraDBCQLIndexConfig

    run(
        db=DB.AstraDBCQL,
        db_config=AstraDBCQLConfig(
            db_label=parameters["db_label"],
            token=SecretStr(parameters["token"]),
            secure_connect_bundle=parameters["secure_connect_bundle"],
            keyspace=parameters["keyspace"],
            table_name=parameters["table_name"],
            insert_concurrency=parameters["insert_concurrency"],
            connect_timeout_ms=parameters["connect_timeout_ms"],
            request_timeout_ms=parameters["request_timeout_ms"],
        ),
        db_case_config=AstraDBCQLIndexConfig(
            metric_type=MetricType.COSINE,
            ann_overfetch_multiplier=parameters["ann_overfetch_multiplier"],
        ),
        **parameters,
    )
