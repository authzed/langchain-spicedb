"""
The examples replace the schema and delete every article relationship, so they stop
before changing a SpiceDB that holds anything else.
"""

import importlib.util
from pathlib import Path

import grpc
import pytest
from authzed.api.v1 import ReadSchemaResponse, WriteRelationshipsResponse, ZedToken

from .conftest import FakeRpcError

# The examples load .env with it; the dev extra installs it, the test extra doesn't
dotenv = pytest.importorskip("dotenv")

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"
EXAMPLES = sorted(EXAMPLES_DIR.glob("*_example.py"))
CHANGES = ["WriteSchema", "DeleteRelationships", "WriteRelationships"]


class FakeClient:
    """An authzed Client that records which calls the example makes."""

    def __init__(self, schema: str | None = None, error: Exception | None = None):
        self.schema, self.error, self.calls = schema, error, []

    async def ReadSchema(self, request):
        self.calls.append("ReadSchema")
        if self.error:
            raise self.error
        return ReadSchemaResponse(schema_text=self.schema)

    async def WriteSchema(self, request):
        self.calls.append("WriteSchema")

    async def DeleteRelationships(self, request):
        self.calls.append("DeleteRelationships")

    async def WriteRelationships(self, request):
        self.calls.append("WriteRelationships")
        return WriteRelationshipsResponse(written_at=ZedToken(token="written-at-token"))


@pytest.fixture(params=EXAMPLES, ids=[path.stem for path in EXAMPLES])
def example(request, monkeypatch):
    """The example module, imported without loading the repo's .env."""
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    # Each example imports common.py from its folder, as `python examples/<script>.py` does
    monkeypatch.syspath_prepend(str(EXAMPLES_DIR))
    spec = importlib.util.spec_from_file_location(request.param.stem, request.param)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as error:
        pytest.skip(f"{request.param.name} needs {error.name}")
    return module


async def set_up(example, monkeypatch, client: FakeClient) -> None:
    # Replace Client in the module that defines setup_spicedb, common.py today
    setup_globals = example.setup_spicedb.__globals__
    monkeypatch.setitem(setup_globals, "Client", lambda endpoint, credentials: client)
    await example.setup_spicedb("localhost:50051", "somerandomkeyhere", example.RELATIONSHIPS)


@pytest.mark.parametrize(
    "schema",
    [
        "definition user {}\n\ndefinition document {\n    relation viewer: user\n}",
        "definition user {}\ndefinition article {}\ndefinition acme/team {}",
        "caveat on_weekdays(day string) {\n  day != 'saturday'\n}\ndefinition user {}",
    ],
    ids=["other definition", "prefixed definition", "caveat"],
)
@pytest.mark.asyncio
async def test_stops_before_changing_a_spicedb_with_other_definitions(example, monkeypatch, schema):
    client = FakeClient(schema=schema)

    with pytest.raises(SystemExit, match=r"(?s)localhost:50051.*SPICEDB_ENDPOINT"):
        await set_up(example, monkeypatch, client)

    assert client.calls == ["ReadSchema"]


@pytest.mark.asyncio
async def test_names_the_definitions_it_found(example, monkeypatch):
    client = FakeClient(schema="definition user {}\ndefinition document {}\ndefinition team {}")

    with pytest.raises(SystemExit, match="defines document, team,"):
        await set_up(example, monkeypatch, client)


@pytest.mark.asyncio
async def test_runs_on_a_spicedb_without_a_schema(example, monkeypatch):
    client = FakeClient(error=FakeRpcError(grpc.StatusCode.NOT_FOUND, "No schema has been defined"))

    await set_up(example, monkeypatch, client)

    assert client.calls == ["ReadSchema", *CHANGES]


@pytest.mark.parametrize(
    "schema",
    ["SCHEMA", "definition user {}\n\ndefinition article {\n    relation viewer: user\n}"],
    ids=["its own schema", "an older example schema"],
)
@pytest.mark.asyncio
async def test_runs_on_a_spicedb_the_examples_set_up(example, monkeypatch, schema):
    own_schema = example.setup_spicedb.__globals__["SCHEMA"]
    client = FakeClient(schema=own_schema if schema == "SCHEMA" else schema)

    await set_up(example, monkeypatch, client)

    assert client.calls == ["ReadSchema", *CHANGES]


@pytest.mark.asyncio
async def test_other_errors_reading_the_schema_are_raised(example, monkeypatch):
    client = FakeClient(error=FakeRpcError(grpc.StatusCode.PERMISSION_DENIED, "invalid key"))

    with pytest.raises(FakeRpcError):
        await set_up(example, monkeypatch, client)

    assert client.calls == ["ReadSchema"]
