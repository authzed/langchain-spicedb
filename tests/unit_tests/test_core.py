"""Unit tests for the core SpiceDBAuthorizer."""

import asyncio
import inspect
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import pytest
from authzed.api.v1 import CheckPermissionResponse, Consistency, ZedToken
from langchain_core.documents import Document

from langchain_spicedb import (
    AuthorizationNode,
    SpiceDBAuthFilter,
    SpiceDBBulkPermissionTool,
    SpiceDBPermissionTool,
    SpiceDBPreFilterRetriever,
    core,
    create_check_permissions_node,
    create_lookup_resources_node,
)
from langchain_spicedb.core import PermissionCheckError, SpiceDBAuthorizer


def chunk(text: str, article_id: str) -> Document:
    return Document(page_content=text, metadata={"article_id": article_id})


@pytest.fixture
def authorizer():
    return SpiceDBAuthorizer(resource_type="article", resource_id_key="article_id")


# Retrieval results in ranked order: article 123 is split into two chunks,
# with a denied article between them.
CHUNKED_RESULTS = [
    chunk("123 part 1", "123"),
    chunk("456 part 1", "456"),
    chunk("123 part 2", "123"),
    chunk("789 part 1", "789"),
]


class TestFilterDocumentsWithChunks:
    """Chunks that share a resource ID are authorized together and all kept."""

    @pytest.mark.asyncio
    async def test_keeps_every_authorized_chunk_in_retrieval_order(self, authorizer, fake_spicedb):
        fake_spicedb.allowed = {"123", "789"}

        result = await authorizer.filter_documents(CHUNKED_RESULTS, subject_id="alice")

        assert [d.page_content for d in result.authorized_documents] == [
            "123 part 1",
            "123 part 2",
            "789 part 1",
        ]

    @pytest.mark.asyncio
    async def test_metrics_count_chunks_and_list_each_denied_id_once(
        self, authorizer, fake_spicedb
    ):
        fake_spicedb.allowed = {"123"}

        result = await authorizer.filter_documents(CHUNKED_RESULTS, subject_id="alice")

        assert result.total_retrieved == 4
        assert result.total_authorized == 2
        assert result.authorization_rate == 0.5
        assert result.denied_resource_ids == ["456", "789"]


# Each SpiceDB read the authorizer makes, sync and async, called with any extra
# keyword arguments
OPERATIONS = {
    "check_permission": lambda authorizer, **kwargs: authorizer.check_permission(
        subject_id="alice", resource_id="123", **kwargs
    ),
    "filter_documents": lambda authorizer, **kwargs: authorizer.filter_documents(
        CHUNKED_RESULTS, subject_id="alice", **kwargs
    ),
    "lookup_resources": lambda authorizer, **kwargs: authorizer.lookup_resources(
        subject_id="alice", **kwargs
    ),
    "check_permission_sync": lambda authorizer, **kwargs: authorizer.check_permission_sync(
        subject_id="alice", resource_id="123", **kwargs
    ),
    "filter_documents_sync": lambda authorizer, **kwargs: authorizer.filter_documents_sync(
        CHUNKED_RESULTS, subject_id="alice", **kwargs
    ),
    "lookup_resources_sync": lambda authorizer, **kwargs: authorizer.lookup_resources_sync(
        subject_id="alice", **kwargs
    ),
}


async def run(operation, authorizer, **kwargs):
    """Run a sync or async operation and return its result."""
    result = operation(authorizer, **kwargs)
    return await result if inspect.isawaitable(result) else result


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
class TestConsistency:
    """Every SpiceDB read carries the consistency the caller asked for."""

    @pytest.mark.asyncio
    async def test_defaults_to_minimize_latency(self, operation, authorizer, fake_spicedb):
        await run(operation, authorizer)

        assert fake_spicedb.requests[-1].consistency == Consistency(minimize_latency=True)

    @pytest.mark.asyncio
    async def test_zedtoken_reads_at_least_as_fresh_as_that_write(
        self, operation, authorizer, fake_spicedb
    ):
        await run(operation, authorizer, zedtoken="written-at-token")

        assert fake_spicedb.requests[-1].consistency == Consistency(
            at_least_as_fresh=ZedToken(token="written-at-token")
        )

    @pytest.mark.asyncio
    async def test_fully_consistent_takes_precedence_over_zedtoken(self, operation, fake_spicedb):
        authorizer = SpiceDBAuthorizer(
            resource_type="article",
            resource_id_key="article_id",
            consistency="fully_consistent",
        )

        await run(operation, authorizer, zedtoken="written-at-token")

        assert fake_spicedb.requests[-1].consistency == Consistency(fully_consistent=True)


def test_unknown_consistency_is_rejected():
    with pytest.raises(ValueError, match="at_exact_snapshot"):
        SpiceDBAuthorizer(consistency="at_exact_snapshot")


@pytest.mark.asyncio
async def test_filter_documents_reports_revision_it_checked_at(authorizer, fake_spicedb):
    fake_spicedb.allowed = {"123"}

    result = await authorizer.filter_documents(CHUNKED_RESULTS, subject_id="alice")

    assert result.checked_at == "fake-revision"
    assert result.to_dict()["checked_at"] == "fake-revision"


FILTERS = {
    "filter_documents": lambda authorizer, documents: authorizer.filter_documents(
        documents, subject_id="alice"
    ),
    "filter_documents_sync": lambda authorizer, documents: authorizer.filter_documents_sync(
        documents, subject_id="alice"
    ),
}


@pytest.mark.parametrize("filter_op", FILTERS.values(), ids=FILTERS.keys())
class TestBulkChecks:
    """Bulk checks surface per-item errors and stay under SpiceDB's item limit."""

    @pytest.mark.asyncio
    async def test_item_error_raises_instead_of_denying(self, filter_op, authorizer, fake_spicedb):
        fake_spicedb.allowed = {"123"}
        fake_spicedb.item_errors = {"456": (9, "permission `view` not found")}

        with pytest.raises(PermissionCheckError, match="article:456.*permission `view` not found"):
            await run(filter_op, authorizer, documents=CHUNKED_RESULTS)

    @pytest.mark.asyncio
    async def test_more_than_10000_resources_are_checked_in_batches(
        self, filter_op, authorizer, fake_spicedb
    ):
        documents = [chunk(f"doc {i}", str(i)) for i in range(10_001)]
        fake_spicedb.allowed = {"0", "10000"}

        result = await run(filter_op, authorizer, documents=documents)

        assert [len(request.items) for request in fake_spicedb.requests] == [10_000, 1]
        assert [d.metadata["article_id"] for d in result.authorized_documents] == ["0", "10000"]

    @pytest.mark.asyncio
    async def test_later_batches_read_the_first_batch_snapshot(
        self, filter_op, authorizer, fake_spicedb
    ):
        documents = [chunk(f"doc {i}", str(i)) for i in range(10_001)]

        result = await run(filter_op, authorizer, documents=documents)

        first, second = fake_spicedb.requests
        assert first.consistency == Consistency(minimize_latency=True)
        assert second.consistency == Consistency(
            at_exact_snapshot=ZedToken(token=fake_spicedb.revision)
        )
        assert result.checked_at == fake_spicedb.revision


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
class TestTimeout:
    """Every SpiceDB call carries the timeout the authorizer was given, if any."""

    @pytest.mark.asyncio
    async def test_no_timeout_by_default(self, operation, authorizer, fake_spicedb):
        await run(operation, authorizer)

        assert fake_spicedb.timeouts == [None]

    @pytest.mark.asyncio
    async def test_timeout_is_sent_with_the_call(self, operation, fake_spicedb):
        authorizer = SpiceDBAuthorizer(
            resource_type="article", resource_id_key="article_id", timeout=2.5
        )

        await run(operation, authorizer)

        assert fake_spicedb.timeouts == [2.5]


ALICE = {"configurable": {"subject_id": "alice"}}

# One SpiceDB call through each component, built with any extra keyword arguments
COMPONENTS = {
    "SpiceDBAuthorizer": lambda **kwargs: SpiceDBAuthorizer(**kwargs).check(
        subject_id="alice", resource_id="123"
    ),
    "SpiceDBAuthFilter": lambda **kwargs: SpiceDBAuthFilter(
        resource_type="article", resource_id_key="article_id", **kwargs
    ).ainvoke(CHUNKED_RESULTS, config=ALICE),
    "SpiceDBPreFilterRetriever": lambda **kwargs: SpiceDBPreFilterRetriever(
        vector_store=AsyncMock(), filter_factory=lambda ids: {}, **kwargs
    ).ainvoke("q", config=ALICE),
    "SpiceDBPermissionTool": lambda **kwargs: SpiceDBPermissionTool(**kwargs).ainvoke(
        {"resource_id": "123"}, config=ALICE
    ),
    "SpiceDBBulkPermissionTool": lambda **kwargs: SpiceDBBulkPermissionTool(**kwargs).ainvoke(
        {"resource_ids": "123"}, config=ALICE
    ),
    "create_check_permissions_node": lambda **kwargs: create_check_permissions_node(
        resource_id_key="article_id", **kwargs
    )({"retrieved_documents": CHUNKED_RESULTS}, config=ALICE),
    "AuthorizationNode": lambda **kwargs: AuthorizationNode(resource_id_key="article_id", **kwargs)(
        {"retrieved_documents": CHUNKED_RESULTS}, config=ALICE
    ),
    "create_lookup_resources_node": lambda **kwargs: create_lookup_resources_node(
        vector_store=AsyncMock(), filter_factory=lambda ids: {}, **kwargs
    )({"question": "q"}, config=ALICE),
}


@pytest.mark.parametrize("call", COMPONENTS.values(), ids=COMPONENTS.keys())
@pytest.mark.asyncio
async def test_components_pass_the_timeout_on(call, fake_spicedb):
    await call(timeout=2.5)

    assert fake_spicedb.timeouts == [2.5]


@pytest.mark.parametrize("call", COMPONENTS.values(), ids=COMPONENTS.keys())
@pytest.mark.asyncio
async def test_components_pass_max_attempts_on(call, fake_spicedb):
    await call(max_attempts=2)

    assert fake_spicedb.max_attempts == [2]


@pytest.mark.parametrize("call", COMPONENTS.values(), ids=COMPONENTS.keys())
@pytest.mark.asyncio
async def test_components_retry_up_to_four_attempts_by_default(call, fake_spicedb):
    await call()

    assert fake_spicedb.max_attempts == [4]


@pytest.mark.parametrize("call", COMPONENTS.values(), ids=COMPONENTS.keys())
@pytest.mark.asyncio
async def test_components_default_to_the_key_the_docs_start_spicedb_with(call, fake_spicedb):
    await call()

    assert fake_spicedb.metadata == [(("authorization", "Bearer somerandomkeyhere"),)]


class LoopBoundStub:
    """Like a stub on a grpc.aio channel, it only works in the event loop it was opened in."""

    def __init__(self):
        self.loop = asyncio.get_running_loop()

    async def CheckPermission(self, request, metadata=None, timeout=None):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("attached to a different loop")
        return CheckPermissionResponse(
            permissionship=CheckPermissionResponse.PERMISSIONSHIP_HAS_PERMISSION
        )


class TestSharedAcrossThreads:
    """One authorizer used by many threads, as a module-level component in a web app is."""

    def test_threads_that_run_their_own_event_loops(self, monkeypatch):
        # Flask or Django views calling asyncio.run(chain.ainvoke(...)) do this
        monkeypatch.setattr(
            core, "_connect", lambda endpoint, use_tls, aio, max_attempts: LoopBoundStub()
        )
        authorizer = SpiceDBAuthorizer()
        errors = []

        def run_checks():
            for _ in range(500):
                try:
                    asyncio.run(authorizer.check_permission("alice", "123"))
                except RuntimeError as error:
                    errors.append(error)

        # Switch threads as often as possible so they interleave inside the authorizer
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with ThreadPoolExecutor(8) as pool:
                for future in [pool.submit(run_checks) for _ in range(8)]:
                    future.result()
        finally:
            sys.setswitchinterval(interval)

        assert errors == []

    def test_threads_keep_the_connection_for_their_event_loop(self, monkeypatch):
        opened = []
        monkeypatch.setattr(
            core,
            "_connect",
            lambda endpoint, use_tls, aio, max_attempts: opened.append(aio) or LoopBoundStub(),
        )
        authorizer = SpiceDBAuthorizer()
        first_checked, other_thread_checked = threading.Event(), threading.Event()

        async def check_twice():
            await authorizer.check_permission("alice", "123")
            first_checked.set()
            await asyncio.to_thread(other_thread_checked.wait)
            await authorizer.check_permission("alice", "123")

        def check_in_between():
            first_checked.wait()
            asyncio.run(authorizer.check_permission("alice", "123"))
            other_thread_checked.set()

        with ThreadPoolExecutor(2) as pool:
            for future in [pool.submit(asyncio.run, check_twice()), pool.submit(check_in_between)]:
                future.result()

        assert len(opened) == 2

    def test_first_sync_calls_open_one_connection(self, fake_spicedb, monkeypatch):
        connect = core._connect

        def slow_connect(*args, **kwargs):
            time.sleep(0.05)
            return connect(*args, **kwargs)

        monkeypatch.setattr(core, "_connect", slow_connect)
        authorizer = SpiceDBAuthorizer()
        start = threading.Barrier(8)

        def check():
            start.wait()
            return authorizer.check_permission_sync("alice", "123")

        with ThreadPoolExecutor(8) as pool:
            for future in [pool.submit(check) for _ in range(8)]:
                future.result()

        assert fake_spicedb.connections == ["sync"]
