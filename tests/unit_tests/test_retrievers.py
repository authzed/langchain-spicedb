"""Unit tests for SpiceDB retrievers.

These tests validate the retriever in isolation using mocks, without requiring
a real SpiceDB instance.
"""

from unittest.mock import AsyncMock, Mock, patch

import pytest
from authzed.api.v1 import Consistency, ZedToken
from authzed.api.v1.permission_service_pb2 import LookupPermissionship
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document

from langchain_spicedb import SpiceDBPreFilterRetriever
from langchain_spicedb.core import SpiceDBAuthorizer


class TestSpiceDBAuthorizerLookupResources:
    """Unit tests for SpiceDBAuthorizer.lookup_resources."""

    @pytest.mark.asyncio
    async def test_lookup_resources_returns_authorized_ids(self, fake_spicedb):
        """lookup_resources streams responses and returns resource IDs."""
        fake_spicedb.lookup_results = [
            (rid, LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
            for rid in ["123", "456"]
        ]
        authorizer = SpiceDBAuthorizer(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            resource_type="article",
            subject_type="user",
            permission="view",
        )

        result = await authorizer.lookup_resources(subject_id="tim")

        assert result == ["123", "456"]
        [request] = fake_spicedb.requests
        assert request.permission == "view"
        assert request.resource_object_type == "article"
        assert request.subject.object.object_type == "user"
        assert request.subject.object.object_id == "tim"

    @pytest.mark.asyncio
    async def test_lookup_resources_returns_empty_when_no_access(self, fake_spicedb):
        """lookup_resources returns [] when the user has no authorized resources."""
        authorizer = SpiceDBAuthorizer(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            resource_type="article",
        )

        result = await authorizer.lookup_resources(subject_id="tim")

        assert result == []
        assert len(fake_spicedb.requests) == 1

    @pytest.mark.asyncio
    async def test_lookup_resources_propagates_error(self, fake_spicedb):
        """lookup_resources raises when SpiceDB call fails."""
        fake_spicedb.error = Exception("SpiceDB timeout")
        authorizer = SpiceDBAuthorizer(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            resource_type="article",
        )

        with pytest.raises(Exception, match="SpiceDB timeout"):
            await authorizer.lookup_resources(subject_id="tim")

    @pytest.mark.asyncio
    async def test_lookup_resources_excludes_conditional_results(self, fake_spicedb):
        """A caveated resource missing its context is CONDITIONAL, not authorized."""
        fake_spicedb.lookup_results = [
            ("123", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION),
            ("456", LookupPermissionship.LOOKUP_PERMISSIONSHIP_CONDITIONAL_PERMISSION),
            ("789", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION),
        ]
        authorizer = SpiceDBAuthorizer(resource_type="article")

        result = await authorizer.lookup_resources(subject_id="tim")

        assert result == ["123", "789"]

    @pytest.mark.asyncio
    async def test_lookup_resources_deduplicates_repeated_results(self, fake_spicedb):
        """SpiceDB may stream the same resource more than once."""
        fake_spicedb.lookup_results = [
            ("123", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION),
            ("456", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION),
            ("123", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION),
        ]
        authorizer = SpiceDBAuthorizer(resource_type="article")

        result = await authorizer.lookup_resources(subject_id="tim")

        assert result == ["123", "456"]


class TestSpiceDBPreFilterRetrieverUnit:
    """Unit tests for SpiceDBPreFilterRetriever."""

    @pytest.fixture
    def mock_vector_store(self):
        """Mock vector store that returns one document."""
        mock = AsyncMock()
        mock.asimilarity_search = AsyncMock(
            return_value=[
                Document(page_content="Doc 1", metadata={"article_id": "123"}),
            ]
        )
        return mock

    @pytest.fixture
    def mock_authorizer(self):
        """Mock authorizer returning two authorized IDs."""
        with patch("langchain_spicedb.retrievers.SpiceDBAuthorizer") as mock:
            mock_instance = AsyncMock()
            mock_instance.lookup_resources = AsyncMock(return_value=["123", "456"])
            mock.return_value = mock_instance
            yield mock

    def test_pre_filter_retriever_initialization(self, mock_vector_store, mock_authorizer):
        """SpiceDBPreFilterRetriever stores all config correctly."""
        retriever = SpiceDBPreFilterRetriever(
            vector_store=mock_vector_store,
            filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
            subject_id="tim",
            resource_type="article",
            permission="view",
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )
        assert retriever.subject_id == "tim"
        assert retriever.resource_type == "article"
        assert retriever.permission == "view"
        assert retriever.k == 4

    def test_pre_filter_retriever_is_base_retriever(self):
        """SpiceDBPreFilterRetriever is a LangChain BaseRetriever."""
        from langchain_core.retrievers import BaseRetriever

        assert issubclass(SpiceDBPreFilterRetriever, BaseRetriever)

    @pytest.mark.asyncio
    async def test_lookup_called_then_vector_store_searched(
        self, mock_vector_store, mock_authorizer
    ):
        """Retriever calls lookup_resources first, then similarity_search with filter."""

        def filter_factory(ids):
            return {"filter": {"article_id": {"$in": ids}}}

        retriever = SpiceDBPreFilterRetriever(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            resource_id_key="article_id",
            subject_id="tim",
            resource_type="article",
            permission="view",
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        docs = await retriever.ainvoke("test query")

        mock_authorizer.return_value.lookup_resources.assert_called_once_with(
            subject_id="tim", zedtoken=None
        )
        mock_vector_store.asimilarity_search.assert_called_once_with(
            "test query",
            k=4,
            filter={"article_id": {"$in": ["123", "456"]}},
        )
        assert len(docs) == 1
        assert docs[0].metadata["article_id"] == "123"

    @pytest.mark.asyncio
    async def test_empty_authorized_ids_skips_vector_store(
        self, mock_vector_store, mock_authorizer
    ):
        """When no resources are authorized, returns [] without querying the vector store."""
        mock_authorizer.return_value.lookup_resources = AsyncMock(return_value=[])
        retriever = SpiceDBPreFilterRetriever(
            vector_store=mock_vector_store,
            filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
            subject_id="tim",
            resource_type="article",
            permission="view",
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        docs = await retriever.ainvoke("test query")

        assert docs == []
        mock_vector_store.asimilarity_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_spicedb_error_propagates(self, mock_vector_store, mock_authorizer):
        """SpiceDB errors are raised to the caller, never swallowed."""
        mock_authorizer.return_value.lookup_resources = AsyncMock(
            side_effect=Exception("SpiceDB unavailable")
        )
        retriever = SpiceDBPreFilterRetriever(
            vector_store=mock_vector_store,
            filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
            subject_id="tim",
            resource_type="article",
            permission="view",
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        with pytest.raises(Exception, match="SpiceDB unavailable"):
            await retriever.ainvoke("test query")

    @pytest.mark.asyncio
    async def test_custom_k_forwarded_to_similarity_search(
        self, mock_vector_store, mock_authorizer
    ):
        """k parameter is forwarded to asimilarity_search."""
        retriever = SpiceDBPreFilterRetriever(
            vector_store=mock_vector_store,
            filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
            subject_id="tim",
            resource_type="article",
            permission="view",
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            k=10,
        )
        assert retriever.k == 10

        await retriever.ainvoke("test query")

        mock_vector_store.asimilarity_search.assert_called_once_with(
            "test query",
            k=10,
            filter={"article_id": {"$in": ["123", "456"]}},
        )


class TestPreFilterRetrieverConsistency:
    """SpiceDBPreFilterRetriever passes consistency settings through to LookupResources."""

    def retriever(self, **kwargs) -> SpiceDBPreFilterRetriever:
        return SpiceDBPreFilterRetriever(
            vector_store=AsyncMock(),
            filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
            subject_id="alice",
            resource_type="article",
            **kwargs,
        )

    @pytest.mark.asyncio
    async def test_zedtoken_reads_at_least_as_fresh(self, fake_spicedb):
        await self.retriever().ainvoke(
            "test query", config={"configurable": {"zedtoken": "written-at-token"}}
        )

        assert fake_spicedb.requests[-1].consistency == Consistency(
            at_least_as_fresh=ZedToken(token="written-at-token")
        )

    @pytest.mark.asyncio
    async def test_constructor_consistency_is_used(self, fake_spicedb):
        await self.retriever(consistency="fully_consistent").ainvoke("test query")

        assert fake_spicedb.requests[-1].consistency == Consistency(fully_consistent=True)


class TestPreFilterRetrieverSyncCalls:
    """Sync retrieval uses a sync connection and the vector store's sync search."""

    @pytest.mark.asyncio
    async def test_sync_invoke_works_inside_running_event_loop(self, fake_spicedb):
        fake_spicedb.lookup_results = [
            ("123", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
        ]
        found = [Document(page_content="Doc 1", metadata={"article_id": "123"})]
        vector_store = Mock()
        vector_store.similarity_search.return_value = found
        retriever = SpiceDBPreFilterRetriever(
            vector_store=vector_store,
            filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
            resource_id_key="article_id",
            subject_id="alice",
            resource_type="article",
        )

        docs = retriever.invoke("test query")

        assert docs == found
        vector_store.similarity_search.assert_called_once_with(
            "test query", k=4, filter={"article_id": {"$in": ["123"]}}
        )


class RetrieverStarts(BaseCallbackHandler):
    """Records the name of every retriever run that starts."""

    def __init__(self):
        self.names = []

    def on_retriever_start(self, serialized, query, **kwargs):
        self.names.append(kwargs.get("name"))


def pre_filter_retriever(**kwargs) -> SpiceDBPreFilterRetriever:
    vector_store = AsyncMock()
    vector_store.similarity_search = Mock(return_value=[])
    return SpiceDBPreFilterRetriever(
        vector_store=vector_store,
        filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
        resource_type="article",
        **kwargs,
    )


async def retrieve(retriever, query, sync: bool, config=None):
    if sync:
        return retriever.invoke(query, config=config)
    return await retriever.ainvoke(query, config=config)


@pytest.mark.parametrize("sync", [True, False], ids=["invoke", "ainvoke"])
class TestPreFilterRetrieverRuntimeConfig:
    """The user and ZedToken can come from runtime config, like the other components."""

    @pytest.mark.asyncio
    async def test_subject_id_in_config_overrides_constructor(self, sync, fake_spicedb):
        retriever = pre_filter_retriever(subject_id="tim")

        await retrieve(retriever, "q", sync, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_zedtoken_in_config_reads_at_least_as_fresh(self, sync, fake_spicedb):
        retriever = pre_filter_retriever(subject_id="alice")

        await retrieve(retriever, "q", sync, config={"configurable": {"zedtoken": "written-at"}})

        assert fake_spicedb.requests[-1].consistency == Consistency(
            at_least_as_fresh=ZedToken(token="written-at")
        )

    @pytest.mark.asyncio
    async def test_missing_subject_id_fails_closed(self, sync, fake_spicedb):
        retriever = pre_filter_retriever()

        with pytest.raises(ValueError, match="subject_id"):
            await retrieve(retriever, "q", sync)

        assert fake_spicedb.requests == []

    @pytest.mark.asyncio
    async def test_with_config_accepts_a_config_dict(self, sync, fake_spicedb):
        retriever = pre_filter_retriever(subject_id="tim")

        bound = retriever.with_config({"configurable": {"subject_id": "alice"}})
        await retrieve(bound, "q", sync)

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_with_config_keeps_run_name_and_callbacks(self, sync, fake_spicedb):
        recorder = RetrieverStarts()
        retriever = pre_filter_retriever(subject_id="alice")

        bound = retriever.with_config(run_name="lookup", callbacks=[recorder])
        await retrieve(bound, "q", sync)

        assert recorder.names == ["lookup"]

    @pytest.mark.asyncio
    async def test_subject_id_keyword_still_works_but_is_deprecated(self, sync, fake_spicedb):
        retriever = pre_filter_retriever(subject_id="tim")

        with pytest.warns(DeprecationWarning, match="configurable"):
            bound = retriever.with_config(subject_id="alice")
        await retrieve(bound, "q", sync)

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_subject_id_as_first_argument_still_works_but_is_deprecated(
        self, sync, fake_spicedb
    ):
        # 0.2 took subject_id as with_config's first positional argument
        retriever = pre_filter_retriever(subject_id="tim")

        with pytest.warns(DeprecationWarning, match="configurable"):
            bound = retriever.with_config("alice")
        await retrieve(bound, "q", sync)

        assert fake_spicedb.subject_ids() == ["alice"]


def store_ignoring_the_filter(*docs):
    """A vector store that ignores search kwargs it doesn't know and returns everything,
    as InMemoryVectorStore, PGVector and FAISS do when filter_factory uses the wrong keyword."""
    store = Mock()
    store.similarity_search = Mock(return_value=list(docs))
    store.asimilarity_search = AsyncMock(return_value=list(docs))
    return store


def chunk(text, **metadata) -> Document:
    return Document(page_content=text, metadata=metadata)


@pytest.mark.parametrize("sync", [True, False], ids=["invoke", "ainvoke"])
class TestPreFilterRetrieverChecksResults:
    """Results are checked against LookupResources, so a filter the store ignores can't leak."""

    @pytest.fixture(autouse=True)
    def bob_can_view_roadmap(self, fake_spicedb):
        fake_spicedb.lookup_results = [
            ("roadmap", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
        ]

    def retriever(self, store, **kwargs) -> SpiceDBPreFilterRetriever:
        return SpiceDBPreFilterRetriever(
            vector_store=store,
            filter_factory=lambda ids: {"where": {"resource_id": {"$in": ids}}},
            subject_id="bob",
            resource_type="article",
            **kwargs,
        )

    @pytest.mark.asyncio
    async def test_documents_spicedb_did_not_authorize_are_dropped(self, sync):
        store = store_ignoring_the_filter(
            chunk("plans", resource_id="roadmap"),
            chunk("pay", resource_id="salaries"),
            chunk("more plans", resource_id="roadmap"),
        )

        docs = await retrieve(self.retriever(store), "q", sync)

        assert [d.page_content for d in docs] == ["plans", "more plans"]

    @pytest.mark.asyncio
    async def test_documents_without_an_id_are_dropped(self, sync):
        store = store_ignoring_the_filter(chunk("no id"), chunk("plans", resource_id="roadmap"))

        docs = await retrieve(self.retriever(store), "q", sync)

        assert [d.page_content for d in docs] == ["plans"]

    @pytest.mark.asyncio
    async def test_resource_id_key_names_the_metadata_key(self, sync):
        store = store_ignoring_the_filter(
            chunk("plans", article_id="roadmap"), chunk("pay", article_id="salaries")
        )

        docs = await retrieve(self.retriever(store, resource_id_key="article_id"), "q", sync)

        assert [d.page_content for d in docs] == ["plans"]

    @pytest.mark.asyncio
    async def test_non_string_ids_match_spicedb_ids(self, sync, fake_spicedb):
        fake_spicedb.lookup_results = [
            ("42", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
        ]
        store = store_ignoring_the_filter(
            chunk("answer", resource_id=42), chunk("pay", resource_id=7)
        )

        docs = await retrieve(self.retriever(store), "q", sync)

        assert [d.page_content for d in docs] == ["answer"]
