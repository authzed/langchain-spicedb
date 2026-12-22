"""
Every component takes the user from a source the application controls: the user LangGraph
Server authenticated, the run's context, config["configurable"], or a constructor default.
Graph state is never one of them, because nodes and API callers can write it.
"""

from dataclasses import dataclass
from typing import Any, TypedDict
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from langchain_spicedb import (
    AuthorizationNode,
    RAGAuthState,
    SpiceDBAuthFilter,
    SpiceDBBulkPermissionTool,
    SpiceDBPermissionTool,
    SpiceDBPreFilterRetriever,
    create_check_permissions_node,
    create_lookup_resources_node,
)

DOCS = [Document(page_content="plans", metadata={"article_id": "roadmap"})]


class AuthenticatedUser:
    """The user LangGraph Server puts in configurable["langgraph_auth_user"] after custom auth."""

    def __init__(self, identity: str, is_authenticated: bool = True):
        self.identity = identity
        self.is_authenticated = is_authenticated


def authenticated(identity: str) -> dict[str, Any]:
    return {"langgraph_auth_user": AuthenticatedUser(identity)}


def store():
    store = AsyncMock()
    store.asimilarity_search = AsyncMock(return_value=[])
    return store


# Each component, built with any extra keyword arguments
COMPONENTS = {
    "SpiceDBAuthFilter": lambda **kwargs: SpiceDBAuthFilter(
        resource_type="article", resource_id_key="article_id", **kwargs
    ),
    "SpiceDBPreFilterRetriever": lambda **kwargs: SpiceDBPreFilterRetriever(
        vector_store=store(), filter_factory=lambda ids: {}, resource_type="article", **kwargs
    ),
    "SpiceDBPermissionTool": lambda **kwargs: SpiceDBPermissionTool(
        resource_type="article", **kwargs
    ),
    "SpiceDBBulkPermissionTool": lambda **kwargs: SpiceDBBulkPermissionTool(
        resource_type="article", **kwargs
    ),
    "create_check_permissions_node": lambda **kwargs: create_check_permissions_node(
        resource_type="article", resource_id_key="article_id", **kwargs
    ),
    "AuthorizationNode": lambda **kwargs: AuthorizationNode(
        resource_type="article", resource_id_key="article_id", **kwargs
    ),
    "create_lookup_resources_node": lambda **kwargs: create_lookup_resources_node(
        vector_store=store(), filter_factory=lambda ids: {}, resource_type="article", **kwargs
    ),
}

NODES = ["create_check_permissions_node", "AuthorizationNode", "create_lookup_resources_node"]

# What each component is called with: a node's state, a runnable's input
INPUTS = {
    "SpiceDBAuthFilter": DOCS,
    "SpiceDBPreFilterRetriever": "q",
    "SpiceDBPermissionTool": {"resource_id": "roadmap"},
    "SpiceDBBulkPermissionTool": {"resource_ids": "roadmap"},
    "create_check_permissions_node": {"retrieved_documents": DOCS},
    "AuthorizationNode": {"retrieved_documents": DOCS},
    "create_lookup_resources_node": {"question": "q"},
}


async def call(name: str, component, config: dict, state: dict | None = None):
    """Call a component directly, the way its framework would, with this config."""
    if name in NODES:
        return await component({**INPUTS[name], **(state or {})}, config=config)
    return await component.ainvoke(INPUTS[name], config=config)


@pytest.mark.parametrize("name", COMPONENTS)
class TestSubjectSources:
    @pytest.mark.asyncio
    async def test_configurable_subject_is_checked(self, name, fake_spicedb):
        await call(name, COMPONENTS[name](), {"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_authenticated_user_wins_over_configurable(self, name, fake_spicedb):
        config = {"configurable": {"subject_id": "mallory", **authenticated("bob")}}

        await call(name, COMPONENTS[name](), config)

        assert fake_spicedb.subject_ids() == ["bob"]

    @pytest.mark.parametrize(
        "user",
        [
            {"identity": "bob"},
            AuthenticatedUser("bob", is_authenticated=False),
            AuthenticatedUser(""),
        ],
        ids=["plain dict", "not authenticated", "empty identity"],
    )
    @pytest.mark.asyncio
    async def test_user_that_is_not_an_authenticated_identity_is_ignored(
        self, name, user, fake_spicedb
    ):
        config = {"configurable": {"subject_id": "alice", "langgraph_auth_user": user}}

        await call(name, COMPONENTS[name](), config)

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_no_subject_raises_before_any_request(self, name, fake_spicedb):
        with pytest.raises(ValueError, match="subject_id"):
            await call(name, COMPONENTS[name](), {})

        assert fake_spicedb.requests == []


@pytest.mark.parametrize("name", [name for name in COMPONENTS if name not in NODES])
@pytest.mark.asyncio
async def test_authenticated_user_wins_over_the_constructor_default(name, fake_spicedb):
    component = COMPONENTS[name](subject_id="mallory")

    await call(name, component, {"configurable": authenticated("bob")})

    assert fake_spicedb.subject_ids() == ["bob"]


@pytest.mark.parametrize("name", NODES)
class TestNodesIgnoreGraphState:
    @pytest.mark.asyncio
    async def test_subject_id_in_state_is_not_checked(self, name, fake_spicedb):
        config = {"configurable": {"subject_id": "alice"}}

        await call(name, COMPONENTS[name](), config, state={"subject_id": "mallory"})

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_subject_id_only_in_state_raises_and_says_where_it_goes(self, name, fake_spicedb):
        with pytest.raises(ValueError, match=r"graph state.*context="):
            await call(name, COMPONENTS[name](), {}, state={"subject_id": "alice"})

        assert fake_spicedb.requests == []


@pytest.mark.parametrize("name", ["create_check_permissions_node", "AuthorizationNode"])
@pytest.mark.asyncio
async def test_auth_config_in_state_raises_instead_of_changing_the_check(name, fake_spicedb):
    config = {"configurable": {"subject_id": "alice"}}

    with pytest.raises(ValueError, match="auth_config"):
        await call(name, COMPONENTS[name](), config, state={"auth_config": {"permission": "view"}})

    assert fake_spicedb.requests == []


def rag_graph(name: str):
    """A graph on RAGAuthState, the state class most 0.2 graphs used."""
    graph = StateGraph(RAGAuthState)
    graph.add_node("auth", COMPONENTS[name]())
    graph.add_edge(START, "auth")
    graph.add_edge("auth", END)
    return graph.compile()


class TestOldStateKeysInARAGAuthStateGraph:
    """
    LangGraph drops input keys a state doesn't declare. RAGAuthState declares the keys 0.2
    read, so a graph built on it raises instead of quietly checking something else.
    """

    @pytest.mark.parametrize("name", ["create_check_permissions_node", "AuthorizationNode"])
    @pytest.mark.asyncio
    async def test_auth_config_raises(self, name, fake_spicedb):
        with pytest.raises(ValueError, match="auth_config"):
            await rag_graph(name).ainvoke(
                {**INPUTS[name], "auth_config": {"permission": "edit"}},
                {"configurable": {"subject_id": "alice"}},
            )

        assert fake_spicedb.requests == []

    @pytest.mark.parametrize("name", NODES)
    @pytest.mark.asyncio
    async def test_subject_id_only_in_state_raises_and_says_where_it_goes(self, name, fake_spicedb):
        with pytest.raises(ValueError, match=r"graph state.*context="):
            await rag_graph(name).ainvoke({**INPUTS[name], "subject_id": "alice"})

        assert fake_spicedb.requests == []


def test_authorization_node_no_longer_maps_a_subject_state_key():
    with pytest.raises(ValueError, match="subject_id"):
        AuthorizationNode(state_keys={"subject_id": "user_id"})


@dataclass
class DataclassContext:
    subject_id: str | None = None
    zedtoken: str | None = None


class TypedDictContext(TypedDict, total=False):
    subject_id: str
    zedtoken: str


class State(TypedDict, total=False):
    question: str
    retrieved_documents: list
    authorized_documents: list
    auth_results: dict
    messages: list
    out: Any


def in_graph(name: str, component, context_schema: type):
    """A compiled graph that runs the component the way an application would, and its input."""
    if name in NODES:
        node, graph_input = component, INPUTS[name]
    elif name in ("SpiceDBPermissionTool", "SpiceDBBulkPermissionTool"):
        node = ToolNode([component])
        tool_call = {"name": component.name, "args": INPUTS[name], "id": "call_1"}
        graph_input = {"messages": [AIMessage(content="", tool_calls=[tool_call])]}
    else:

        async def node(state):
            # No config passed: the component picks up the run's config, as in a real node
            return {"out": await component.ainvoke(INPUTS[name])}

        graph_input = {}
    graph = StateGraph(State, context_schema=context_schema)
    graph.add_node("component", node)
    graph.add_edge(START, "component")
    graph.add_edge("component", END)
    return graph.compile(), graph_input


@pytest.mark.parametrize("name", COMPONENTS)
@pytest.mark.parametrize("context_schema", [DataclassContext, TypedDictContext])
class TestInsideAGraph:
    @pytest.mark.asyncio
    async def test_context_subject_is_checked(self, name, context_schema, fake_spicedb):
        app, graph_input = in_graph(name, COMPONENTS[name](), context_schema)

        await app.ainvoke(graph_input, context=context_schema(subject_id="alice"))

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_context_wins_over_configurable(self, name, context_schema, fake_spicedb):
        app, graph_input = in_graph(name, COMPONENTS[name](), context_schema)

        await app.ainvoke(
            graph_input,
            {"configurable": {"subject_id": "mallory"}},
            context=context_schema(subject_id="alice"),
        )

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_authenticated_user_wins_over_context(self, name, context_schema, fake_spicedb):
        app, graph_input = in_graph(name, COMPONENTS[name](), context_schema)

        await app.ainvoke(
            graph_input,
            {"configurable": authenticated("bob")},
            context=context_schema(subject_id="alice"),
        )

        assert fake_spicedb.subject_ids() == ["bob"]

    @pytest.mark.asyncio
    async def test_context_zedtoken_is_read(self, name, context_schema, fake_spicedb):
        app, graph_input = in_graph(name, COMPONENTS[name](), context_schema)

        await app.ainvoke(
            graph_input, context=context_schema(subject_id="alice", zedtoken="written-at-token")
        )

        assert fake_spicedb.requests[-1].consistency.at_least_as_fresh.token == "written-at-token"
