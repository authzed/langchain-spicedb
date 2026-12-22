"""
SpiceDB calls retry temporary failures (UNAVAILABLE, RESOURCE_EXHAUSTED) with backoff, up
to max_attempts, through gRPC's own retry policy. The policy lives on the gRPC channel,
which the fake_spicedb fixture replaces, so these tests serve the fake over a real local
gRPC server that fails on demand.
"""

import json
from concurrent import futures

import grpc
import pytest
from authzed.api.v1.permission_service_pb2_grpc import (
    PermissionsServiceServicer,
    add_PermissionsServiceServicer_to_server,
)

from langchain_spicedb import core
from langchain_spicedb.core import SpiceDBAuthorizer

from .conftest import FakeSpiceDB
from .test_core import OPERATIONS, run

TEMPORARY = [grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.RESOURCE_EXHAUSTED]
PERMANENT = [
    grpc.StatusCode.INVALID_ARGUMENT,
    grpc.StatusCode.PERMISSION_DENIED,
    grpc.StatusCode.FAILED_PRECONDITION,
]


class FlakySpiceDB(PermissionsServiceServicer):
    """A gRPC server that fails the next attempts with the codes in `failures`."""

    def __init__(self):
        self.answers = FakeSpiceDB()
        self.failures: list[grpc.StatusCode] = []
        # The authorization header each attempt arrived with
        self.attempts: list[str | None] = []
        # If set, LookupResources streams one result and then fails with this code
        self.fail_mid_stream: grpc.StatusCode | None = None

    def _attempt(self, context):
        self.attempts.append(dict(context.invocation_metadata()).get("authorization"))
        if self.failures:
            context.abort(self.failures.pop(0), "injected failure")

    def CheckPermission(self, request, context):
        self._attempt(context)
        return self.answers.CheckPermission(request)

    def CheckBulkPermissions(self, request, context):
        self._attempt(context)
        return self.answers.CheckBulkPermissions(request)

    def LookupResources(self, request, context):
        self._attempt(context)
        for response in self.answers.LookupResources(request):
            yield response
            if self.fail_mid_stream:
                context.abort(self.fail_mid_stream, "injected failure")


@pytest.fixture
def spicedb(monkeypatch):
    # These tests count attempts, so they wait less than the real backoff between them.
    # Not 1ms: gRPC can round that wait down to 0ms and drop the retry (see core.py)
    monkeypatch.setattr(core, "_RETRY_INITIAL_BACKOFF", "0.01s")
    monkeypatch.setattr(core, "_RETRY_MAX_BACKOFF", "0.04s")
    flaky = FlakySpiceDB()
    flaky.answers.allowed = {"123"}
    flaky.answers.lookup_results = [("123", 2), ("456", 2)]
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    add_PermissionsServiceServicer_to_server(flaky, server)
    flaky.endpoint = f"localhost:{server.add_insecure_port('localhost:0')}"
    server.start()
    yield flaky
    server.stop(grace=None)


def authorizer(spicedb: FlakySpiceDB, **kwargs) -> SpiceDBAuthorizer:
    return SpiceDBAuthorizer(
        spicedb_endpoint=spicedb.endpoint,
        resource_type="article",
        resource_id_key="article_id",
        **kwargs,
    )


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
class TestRetries:
    @pytest.mark.parametrize("code", TEMPORARY, ids=lambda code: code.name)
    @pytest.mark.asyncio
    async def test_temporary_failures_are_retried(self, operation, code, spicedb):
        spicedb.failures = [code, code]

        await run(operation, authorizer(spicedb))

        assert len(spicedb.attempts) == 3

    @pytest.mark.parametrize("code", PERMANENT, ids=lambda code: code.name)
    @pytest.mark.asyncio
    async def test_other_failures_are_not(self, operation, code, spicedb):
        spicedb.failures = [code]

        with pytest.raises(grpc.RpcError) as raised:
            await run(operation, authorizer(spicedb))

        assert raised.value.code() == code
        assert len(spicedb.attempts) == 1

    @pytest.mark.asyncio
    async def test_gives_up_after_four_attempts_by_default(self, operation, spicedb):
        spicedb.failures = [grpc.StatusCode.UNAVAILABLE] * 5

        with pytest.raises(grpc.RpcError) as raised:
            await run(operation, authorizer(spicedb))

        assert raised.value.code() == grpc.StatusCode.UNAVAILABLE
        assert len(spicedb.attempts) == 4

    @pytest.mark.parametrize("max_attempts", [1, 2, 5])
    @pytest.mark.asyncio
    async def test_max_attempts_sets_the_limit(self, operation, max_attempts, spicedb):
        spicedb.failures = [grpc.StatusCode.UNAVAILABLE] * 5

        with pytest.raises(grpc.RpcError):
            await run(operation, authorizer(spicedb, max_attempts=max_attempts))

        assert len(spicedb.attempts) == max_attempts

    @pytest.mark.asyncio
    async def test_every_attempt_sends_the_token(self, operation, spicedb):
        spicedb.failures = [grpc.StatusCode.UNAVAILABLE]

        await run(operation, authorizer(spicedb, spicedb_token="s3cr3t"))

        assert spicedb.attempts == ["Bearer s3cr3t", "Bearer s3cr3t"]


@pytest.mark.parametrize("operation", ["lookup_resources", "lookup_resources_sync"])
@pytest.mark.asyncio
async def test_lookup_that_fails_partway_raises_rather_than_returning_part(operation, spicedb):
    """gRPC can't retry a stream it has started reading, so the caller sees the failure."""
    spicedb.fail_mid_stream = grpc.StatusCode.UNAVAILABLE

    with pytest.raises(grpc.RpcError) as raised:
        await run(OPERATIONS[operation], authorizer(spicedb))

    assert raised.value.code() == grpc.StatusCode.UNAVAILABLE
    assert len(spicedb.attempts) == 1


def test_the_policy_the_docstrings_describe():
    (method,) = json.loads(core._retry_policy(4))["methodConfig"]

    assert method["retryPolicy"] == {
        "maxAttempts": 4,
        "initialBackoff": "0.1s",
        "maxBackoff": "1s",
        "backoffMultiplier": 2,
        "retryableStatusCodes": ["UNAVAILABLE", "RESOURCE_EXHAUSTED"],
    }


@pytest.mark.parametrize("max_attempts", [0, 6, 2.5, "3", True])
def test_max_attempts_outside_one_to_five_is_rejected(max_attempts):
    # gRPC refuses a retry policy of 1 attempt and silently caps it at 5
    with pytest.raises(ValueError, match="max_attempts"):
        SpiceDBAuthorizer(max_attempts=max_attempts)
