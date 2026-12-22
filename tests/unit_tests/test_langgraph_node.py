"""Unit tests for LangGraph authorization nodes."""

from unittest.mock import AsyncMock, patch

import pytest
from authzed.api.v1 import Consistency, ZedToken
from authzed.api.v1.permission_service_pb2 import LookupPermissionship
from langchain_core.documents import Document

from langchain_spicedb import (
    AuthorizationNode,
    create_check_permissions_node,
    create_lookup_resources_node,
)
from langchain_spicedb.core import LookupResult

ALICE = {"configurable": {"subject_id": "alice"}}


class TestCreatePreFilterAuthNode:
    """Unit tests for create_lookup_resources_node."""

    @pytest.fixture
    def mock_vector_store(self):
        mock = AsyncMock()
        mock.asimilarity_search = AsyncMock(
            return_value=[
                Document(page_content="Doc 1", metadata={"article_id": "123"}),
            ]
        )
        return mock

    @pytest.fixture
    def filter_factory(self):
        return lambda ids: {"filter": {"article_id": {"$in": ids}}}

    @pytest.fixture
    def mock_authorizer(self):
        with patch("langchain_spicedb.langgraph_node.SpiceDBAuthorizer") as mock:
            mock_instance = AsyncMock()
            mock_instance.lookup = AsyncMock(
                return_value=LookupResult(resource_ids=["123", "456"], looked_up_at="rev")
            )
            mock.return_value = mock_instance
            yield mock

    def test_returns_callable(self, mock_vector_store, filter_factory, mock_authorizer):
        """create_lookup_resources_node returns a callable node."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )
        assert callable(node)

    @pytest.mark.asyncio
    async def test_node_calls_lookup_with_subject_id_from_config(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """Node reads subject_id from config and passes it to lookup."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        await node({"question": "What is SpiceDB?"}, config=ALICE)

        mock_authorizer.return_value.lookup.assert_called_once_with(
            subject_id="alice", zedtoken=None
        )

    @pytest.mark.asyncio
    async def test_node_calls_vector_store_with_filter_and_question(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """Node passes question + filter_factory output to asimilarity_search."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            k=4,
        )

        await node({"question": "What is SpiceDB?"}, config=ALICE)

        mock_vector_store.asimilarity_search.assert_called_once_with(
            "What is SpiceDB?",
            k=4,
            filter={"article_id": {"$in": ["123", "456"]}},
        )

    @pytest.mark.asyncio
    async def test_node_returns_authorized_documents_in_state(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """Node returns a state update dict with authorized_documents key."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            resource_id_key="article_id",
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        result = await node({"question": "What is SpiceDB?"}, config=ALICE)

        assert "authorized_documents" in result
        assert len(result["authorized_documents"]) == 1
        assert result["authorized_documents"][0].metadata["article_id"] == "123"

    @pytest.mark.asyncio
    async def test_empty_authorized_ids_returns_empty_without_calling_vector_store(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """When lookup finds nothing, node returns [] without querying the vector store."""
        mock_authorizer.return_value.lookup = AsyncMock(
            return_value=LookupResult(resource_ids=[], looked_up_at=None)
        )

        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        result = await node({"question": "What is SpiceDB?"}, config=ALICE)

        assert result["authorized_documents"] == []
        mock_vector_store.asimilarity_search.assert_not_called()

    @pytest.mark.asyncio
    async def test_raises_when_no_subject_id_is_given(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """Node raises ValueError when subject_id is absent from state."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        with pytest.raises(ValueError, match="subject_id"):
            await node({"question": "What is SpiceDB?"})

    @pytest.mark.asyncio
    async def test_raises_when_question_missing_from_state(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """Node raises ValueError when question is absent from state."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        with pytest.raises(ValueError, match="question"):
            await node({}, config=ALICE)

    @pytest.mark.asyncio
    async def test_raises_when_subject_id_is_empty_string(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """Node raises ValueError when subject_id is an empty string."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        with pytest.raises(ValueError, match="subject_id"):
            await node(
                {"question": "What is SpiceDB?"}, config={"configurable": {"subject_id": ""}}
            )

    @pytest.mark.asyncio
    async def test_raises_when_question_is_empty_string(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """Node raises ValueError when question is an empty string."""
        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        with pytest.raises(ValueError, match="question"):
            await node({"question": ""}, config=ALICE)

    @pytest.mark.asyncio
    async def test_spicedb_error_propagates(
        self, mock_vector_store, filter_factory, mock_authorizer
    ):
        """SpiceDB errors from lookup propagate to the caller."""
        mock_authorizer.return_value.lookup = AsyncMock(
            side_effect=Exception("SpiceDB unavailable")
        )

        node = create_lookup_resources_node(
            vector_store=mock_vector_store,
            filter_factory=filter_factory,
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
        )

        with pytest.raises(Exception, match="SpiceDB unavailable"):
            await node({"question": "What is SpiceDB?"}, config=ALICE)


DOCS = [Document(page_content="Doc 1", metadata={"article_id": "123"})]

# Each node, built with any extra keyword arguments
NODES = {
    "create_check_permissions_node": lambda **kwargs: create_check_permissions_node(
        resource_type="article", resource_id_key="article_id", **kwargs
    ),
    "AuthorizationNode": lambda **kwargs: AuthorizationNode(
        resource_type="article", resource_id_key="article_id", **kwargs
    ),
    "create_lookup_resources_node": lambda **kwargs: create_lookup_resources_node(
        vector_store=AsyncMock(),
        filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
        resource_type="article",
        **kwargs,
    ),
}

STATE = {"question": "What is SpiceDB?", "retrieved_documents": DOCS}


@pytest.mark.parametrize("make_node", NODES.values(), ids=NODES.keys())
class TestNodeConsistency:
    """Nodes read the ZedToken from state."""

    @pytest.mark.asyncio
    async def test_zedtoken_in_state_reads_at_least_as_fresh(self, make_node, fake_spicedb):
        await make_node()({**STATE, "zedtoken": "written-at-token"}, config=ALICE)

        assert fake_spicedb.requests[-1].consistency == Consistency(
            at_least_as_fresh=ZedToken(token="written-at-token")
        )

    @pytest.mark.asyncio
    async def test_constructor_consistency_is_used(self, make_node, fake_spicedb):
        await make_node(consistency="fully_consistent")(STATE, config=ALICE)

        assert fake_spicedb.requests[-1].consistency == Consistency(fully_consistent=True)


@pytest.mark.asyncio
async def test_authorization_node_reads_zedtoken_from_custom_state_key(fake_spicedb):
    node = AuthorizationNode(
        resource_type="article",
        resource_id_key="article_id",
        state_keys={"zedtoken": "authz_token"},
    )

    await node({**STATE, "authz_token": "written-at-token"}, config=ALICE)

    assert fake_spicedb.requests[-1].consistency == Consistency(
        at_least_as_fresh=ZedToken(token="written-at-token")
    )


class TestLookupResourcesNodeChecksResults:
    """The pre-filter node checks results against LookupResources, like the retriever."""

    @pytest.fixture(autouse=True)
    def bob_can_view_roadmap(self, fake_spicedb):
        fake_spicedb.lookup_results = [
            ("roadmap", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
        ]

    def node(self, *docs, **kwargs):
        # Ignores the filter and returns everything, as some stores do with an unknown keyword
        store = AsyncMock()
        store.asimilarity_search = AsyncMock(return_value=list(docs))
        return create_lookup_resources_node(
            vector_store=store,
            filter_factory=lambda ids: {"where": {"resource_id": {"$in": ids}}},
            resource_type="article",
            **kwargs,
        )

    @pytest.mark.asyncio
    async def test_documents_spicedb_did_not_authorize_are_dropped(self):
        node = self.node(
            Document(page_content="plans", metadata={"resource_id": "roadmap"}),
            Document(page_content="pay", metadata={"resource_id": "salaries"}),
            Document(page_content="no id"),
        )

        result = await node({"question": "q"}, config={"configurable": {"subject_id": "bob"}})

        assert [d.page_content for d in result["authorized_documents"]] == ["plans"]

    @pytest.mark.asyncio
    async def test_resource_id_key_names_the_metadata_key(self):
        node = self.node(
            Document(page_content="plans", metadata={"article_id": "roadmap"}),
            Document(page_content="pay", metadata={"article_id": "salaries"}),
            resource_id_key="article_id",
        )

        result = await node({"question": "q"}, config={"configurable": {"subject_id": "bob"}})

        assert [d.page_content for d in result["authorized_documents"]] == ["plans"]
