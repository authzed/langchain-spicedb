"""
ZedTokens: a caller can make one required, pass one in any shape SpiceDB hands out, read
the revision a check or lookup used, and gets a ZedTokenError naming the token when
SpiceDB can't read at it.
"""

import grpc
import pytest
from authzed.api.v1 import (
    CheckPermissionResponse,
    Consistency,
    DeleteRelationshipsResponse,
    LookupResourcesResponse,
    WriteRelationshipsResponse,
    ZedToken,
)
from authzed.api.v1.permission_service_pb2 import LookupPermissionship
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from langchain_spicedb import (
    MissingZedTokenError,
    PermissionCheckError,
    RAGAuthState,
    SpiceDBBulkPermissionTool,
    SpiceDBPermissionTool,
    ZedTokenError,
)
from langchain_spicedb.core import CheckResult, LookupResult, SpiceDBAuthorizer

from .conftest import FakeRpcError
from .test_core import OPERATIONS, run
from .test_identity import COMPONENTS, INPUTS, NODES, TypedDictContext, call

TOKEN = "written-at-token"
ALICE = {"configurable": {"subject_id": "alice"}}
FRESH = Consistency(at_least_as_fresh=ZedToken(token=TOKEN))
FULLY_CONSISTENT = Consistency(fully_consistent=True)


def authorizer(**kwargs) -> SpiceDBAuthorizer:
    return SpiceDBAuthorizer(resource_type="article", resource_id_key="article_id", **kwargs)


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
class TestRequiredToken:
    @pytest.mark.asyncio
    async def test_missing_token_raises_before_any_request(self, operation, fake_spicedb):
        with pytest.raises(MissingZedTokenError):
            await run(operation, authorizer(consistency="at_least_as_fresh"))

        assert fake_spicedb.requests == []

    @pytest.mark.asyncio
    async def test_token_reads_at_least_as_fresh(self, operation, fake_spicedb):
        await run(operation, authorizer(consistency="at_least_as_fresh"), zedtoken=TOKEN)

        assert fake_spicedb.requests[-1].consistency == FRESH


@pytest.mark.asyncio
async def test_required_token_is_enforced_with_nothing_to_filter(fake_spicedb):
    with pytest.raises(MissingZedTokenError):
        await authorizer(consistency="at_least_as_fresh").filter_documents([], subject_id="alice")


@pytest.mark.parametrize("name", COMPONENTS)
class TestComponentsCanRequireAToken:
    @pytest.mark.asyncio
    async def test_missing_token_raises_before_any_request(self, name, fake_spicedb):
        component = COMPONENTS[name](consistency="at_least_as_fresh")

        with pytest.raises(MissingZedTokenError):
            await call(name, component, ALICE)

        assert fake_spicedb.requests == []

    @pytest.mark.asyncio
    async def test_configurable_token_reads_at_least_as_fresh(self, name, fake_spicedb):
        component = COMPONENTS[name](consistency="at_least_as_fresh")

        await call(name, component, {"configurable": {"subject_id": "alice", "zedtoken": TOKEN}})

        assert fake_spicedb.requests[-1].consistency == FRESH


# Everything a caller might hold after a SpiceDB call, all meaning the same token
TOKEN_SHAPES = {
    "string": TOKEN,
    "string with whitespace": f"  {TOKEN}\n",
    "ZedToken": ZedToken(token=TOKEN),
    "WriteRelationshipsResponse": WriteRelationshipsResponse(written_at=ZedToken(token=TOKEN)),
    "DeleteRelationshipsResponse": DeleteRelationshipsResponse(deleted_at=ZedToken(token=TOKEN)),
    "CheckPermissionResponse": CheckPermissionResponse(checked_at=ZedToken(token=TOKEN)),
    "LookupResourcesResponse": LookupResourcesResponse(looked_up_at=ZedToken(token=TOKEN)),
}

NO_TOKEN = {
    "None": None,
    "empty string": "",
    "whitespace": "   ",
    "response without a token": WriteRelationshipsResponse(),
}


@pytest.mark.parametrize("token", TOKEN_SHAPES.values(), ids=TOKEN_SHAPES.keys())
def test_any_token_shape_reads_at_least_as_fresh(token, fake_spicedb):
    authorizer().check_permission_sync("alice", "123", zedtoken=token)

    assert fake_spicedb.requests[-1].consistency == FRESH


@pytest.mark.parametrize("token", NO_TOKEN.values(), ids=NO_TOKEN.keys())
class TestBlankTokens:
    def test_count_as_no_token(self, token, fake_spicedb):
        authorizer().check_permission_sync("alice", "123", zedtoken=token)

        assert fake_spicedb.requests[-1].consistency == Consistency(minimize_latency=True)

    def test_do_not_satisfy_a_required_token(self, token, fake_spicedb):
        with pytest.raises(MissingZedTokenError):
            authorizer(consistency="at_least_as_fresh").check_permission_sync(
                "alice", "123", zedtoken=token
            )


def test_something_that_is_not_a_token_raises_type_error(fake_spicedb):
    with pytest.raises(TypeError, match="ZedToken"):
        authorizer().check_permission_sync("alice", "123", zedtoken=12345)

    assert fake_spicedb.requests == []


# What SpiceDB 1.57.1 answers when it can't read at a token, from a real server
TOKEN_ERRORS = {
    "malformed": (grpc.StatusCode.INVALID_ARGUMENT, "invalid revision requested"),
    "from the future": (
        grpc.StatusCode.OUT_OF_RANGE,
        "invalid zedtoken: failed to lookup namespaces: revision was invalid",
    ),
    "expired": (grpc.StatusCode.OUT_OF_RANGE, "invalid revision: revision has expired"),
    "other datastore": (
        grpc.StatusCode.UNKNOWN,
        (
            "ZedToken specified references a different datastore instance but "
            "at-exact-snapshot was requested"
        ),
    ),
    # --mismatch-zed-token-behavior=error, from pkg/middleware/consistency/consistency.go
    "other datastore, error mode": (
        grpc.StatusCode.INTERNAL,
        (
            "unexpected consistency middleware error: ZedToken specified references a "
            "different datastore instance"
        ),
    ),
}


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
@pytest.mark.parametrize("code,details", TOKEN_ERRORS.values(), ids=TOKEN_ERRORS.keys())
class TestTokenErrors:
    @pytest.mark.asyncio
    async def test_raise_zedtoken_error_naming_the_token(
        self, operation, code, details, fake_spicedb
    ):
        fake_spicedb.error = FakeRpcError(code, details)

        with pytest.raises(ZedTokenError) as raised:
            await run(operation, authorizer(), zedtoken=TOKEN)

        assert raised.value.code == code
        assert "written-at" in str(raised.value)
        assert isinstance(raised.value, PermissionCheckError)

    @pytest.mark.asyncio
    async def test_are_left_alone_when_no_token_was_sent(
        self, operation, code, details, fake_spicedb
    ):
        fake_spicedb.error = FakeRpcError(code, details)

        with pytest.raises(grpc.RpcError):
            await run(operation, authorizer())


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
@pytest.mark.asyncio
async def test_other_invalid_arguments_are_not_blamed_on_the_token(operation, fake_spicedb):
    fake_spicedb.error = FakeRpcError(grpc.StatusCode.INVALID_ARGUMENT, "object id is invalid")

    with pytest.raises(grpc.RpcError):
        await run(operation, authorizer(), zedtoken=TOKEN)


FILTERS = {key: OPERATIONS[key] for key in ("filter_documents", "filter_documents_sync")}
LOOKUPS = {key: OPERATIONS[key] for key in ("lookup_resources", "lookup_resources_sync")}
FUTURE = TOKEN_ERRORS["from the future"]


@pytest.mark.parametrize("operation", FILTERS.values(), ids=FILTERS.keys())
class TestBulkItemTokenErrors:
    """CheckBulkPermissions reports a token from the future per item, not for the request."""

    @pytest.mark.asyncio
    async def test_raise_zedtoken_error(self, operation, fake_spicedb):
        fake_spicedb.item_errors = {"123": (FUTURE[0].value[0], FUTURE[1])}

        with pytest.raises(ZedTokenError):
            await run(operation, authorizer(), zedtoken=TOKEN)

    @pytest.mark.asyncio
    async def test_stay_permission_check_errors_without_a_token(self, operation, fake_spicedb):
        fake_spicedb.item_errors = {"123": (FUTURE[0].value[0], FUTURE[1])}

        with pytest.raises(PermissionCheckError) as raised:
            await run(operation, authorizer())

        assert not isinstance(raised.value, ZedTokenError)


@pytest.mark.parametrize("operation", LOOKUPS.values(), ids=LOOKUPS.keys())
@pytest.mark.asyncio
async def test_token_error_partway_through_a_lookup_stream(operation, fake_spicedb):
    fake_spicedb.lookup_results = [
        ("123", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
    ]
    fake_spicedb.stream_error = FakeRpcError(*FUTURE)

    with pytest.raises(ZedTokenError):
        await run(operation, authorizer(), zedtoken=TOKEN)


TOOLS = {
    "SpiceDBPermissionTool": (SpiceDBPermissionTool, {"resource_id": "123"}),
    "SpiceDBBulkPermissionTool": (SpiceDBBulkPermissionTool, {"resource_ids": "123"}),
}


async def call_tool_with_token(tool, args, sync):
    """Invoke the tool the way an agent does, with a tool call, as alice with a ZedToken."""
    tool_call = {"type": "tool_call", "id": "call_1", "name": tool.name, "args": args}
    config = {"configurable": {"subject_id": "alice", "zedtoken": TOKEN}}
    if sync:
        return tool.invoke(tool_call, config=config)
    return await tool.ainvoke(tool_call, config=config)


# A bad token is the application's bug, so the model doesn't get to retry around it
@pytest.mark.parametrize("tool_cls,args", TOOLS.values(), ids=TOOLS.keys())
@pytest.mark.parametrize("sync", [True, False], ids=["invoke", "ainvoke"])
@pytest.mark.asyncio
async def test_tools_raise_token_errors(tool_cls, args, sync, fake_spicedb):
    fake_spicedb.error = FakeRpcError(*TOKEN_ERRORS["malformed"])

    with pytest.raises(ZedTokenError):
        await call_tool_with_token(tool_cls(resource_type="article"), args, sync)


@pytest.mark.parametrize("sync", [True, False], ids=["invoke", "ainvoke"])
@pytest.mark.asyncio
async def test_bulk_tool_raises_token_errors_reported_per_item(sync, fake_spicedb):
    fake_spicedb.item_errors = {"123": (FUTURE[0].value[0], FUTURE[1])}

    with pytest.raises(ZedTokenError):
        await call_tool_with_token(
            SpiceDBBulkPermissionTool(resource_type="article"), {"resource_ids": "123"}, sync
        )


class TestRevisions:
    @pytest.mark.asyncio
    async def test_check_returns_the_revision_it_checked_at(self, fake_spicedb):
        fake_spicedb.allowed = {"123"}

        assert await authorizer().check("alice", "123") == CheckResult(
            allowed=True, checked_at="fake-revision"
        )
        assert authorizer().check_sync("alice", "456") == CheckResult(
            allowed=False, checked_at="fake-revision"
        )

    @pytest.mark.asyncio
    async def test_lookup_returns_the_revision_it_looked_up_at(self, fake_spicedb):
        fake_spicedb.lookup_results = [
            ("123", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
        ]
        expected = LookupResult(resource_ids=["123"], looked_up_at="fake-revision")

        assert await authorizer().lookup("alice") == expected
        assert authorizer().lookup_sync("alice") == expected

    @pytest.mark.asyncio
    async def test_lookup_with_no_results_has_no_revision(self, fake_spicedb):
        assert await authorizer().lookup("alice") == LookupResult(
            resource_ids=[], looked_up_at=None
        )

    @pytest.mark.asyncio
    async def test_lookup_node_reports_the_revision(self, fake_spicedb):
        fake_spicedb.lookup_results = [
            ("123", LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION)
        ]

        result = await COMPONENTS["create_lookup_resources_node"]()({"question": "q"}, ALICE)

        assert result["auth_results"]["looked_up_at"] == "fake-revision"


@pytest.mark.parametrize(
    "name", ["SpiceDBPreFilterRetriever", "SpiceDBPermissionTool", "SpiceDBBulkPermissionTool"]
)
def test_constructors_do_not_take_a_zedtoken(name):
    with pytest.raises(TypeError, match="zedtoken"):
        COMPONENTS[name](zedtoken=TOKEN)


@pytest.mark.parametrize("name", NODES)
class TestNodeTokenSources:
    @pytest.mark.asyncio
    async def test_different_state_and_run_tokens_read_fully_consistent(self, name, fake_spicedb):
        """ZedTokens can't be compared, and a fully consistent read is fresher than both."""
        config = {"configurable": {"subject_id": "alice", "zedtoken": "other-token"}}

        await call(name, COMPONENTS[name](), config, state={"zedtoken": TOKEN})

        assert fake_spicedb.requests[-1].consistency == FULLY_CONSISTENT

    @pytest.mark.asyncio
    async def test_the_same_token_in_both_reads_at_least_as_fresh(self, name, fake_spicedb):
        config = {"configurable": {"subject_id": "alice", "zedtoken": ZedToken(token=TOKEN)}}

        await call(name, COMPONENTS[name](), config, state={"zedtoken": TOKEN})

        assert fake_spicedb.requests[-1].consistency == FRESH

    @pytest.mark.asyncio
    async def test_state_token_is_used_without_one_in_the_run(self, name, fake_spicedb):
        await call(name, COMPONENTS[name](), ALICE, state={"zedtoken": TOKEN})

        assert fake_spicedb.requests[-1].consistency == FRESH

    @pytest.mark.asyncio
    async def test_configurable_token_is_used_without_one_in_state(self, name, fake_spicedb):
        config = {"configurable": {"subject_id": "alice", "zedtoken": TOKEN}}

        await call(name, COMPONENTS[name](), config)

        assert fake_spicedb.requests[-1].consistency == FRESH

    @pytest.mark.asyncio
    async def test_different_tokens_satisfy_a_required_token(self, name, fake_spicedb):
        config = {"configurable": {"subject_id": "alice", "zedtoken": "other-token"}}
        node = COMPONENTS[name](consistency="at_least_as_fresh")

        await call(name, node, config, state={"zedtoken": TOKEN})

        assert fake_spicedb.requests[-1].consistency == FULLY_CONSISTENT

    @pytest.mark.asyncio
    async def test_something_that_is_not_a_token_still_raises(self, name, fake_spicedb):
        config = {"configurable": {"subject_id": "alice", "zedtoken": TOKEN}}

        with pytest.raises(TypeError, match="zedtoken must be"):
            await call(name, COMPONENTS[name](), config, state={"zedtoken": 42})

        assert fake_spicedb.requests == []


def token_graph(name: str, *nodes) -> StateGraph:
    """A graph that runs the nodes in order, then the SpiceDB node under test."""
    graph = StateGraph(RAGAuthState, context_schema=TypedDictContext)
    previous = START
    for step, node in enumerate([*nodes, COMPONENTS[name]()]):
        graph.add_node(f"step_{step}", node)
        graph.add_edge(previous, f"step_{step}")
        previous = f"step_{step}"
    graph.add_edge(previous, END)
    return graph


@pytest.mark.parametrize("name", NODES)
class TestTheNewEnemyProblem:
    """
    The two ways a node ends up with different tokens in state and in the run's context.
    Preferring either source reads before bob lost access in one of them.
    """

    @pytest.mark.asyncio
    async def test_a_token_left_in_state_by_an_earlier_turn(self, name, fake_spicedb):
        app = token_graph(name).compile(checkpointer=InMemorySaver())
        thread = {"configurable": {"thread_id": "conversation"}}
        await app.ainvoke(
            {**INPUTS[name], "zedtoken": "turn-1-token"}, thread, context={"subject_id": "alice"}
        )

        # Between turns the app revokes bob's access and passes the new token in context
        await app.ainvoke(
            INPUTS[name], thread, context={"subject_id": "alice", "zedtoken": "revoked-token"}
        )

        assert fake_spicedb.requests[-1].consistency == FULLY_CONSISTENT

    @pytest.mark.asyncio
    async def test_a_node_writes_relationships_during_the_run(self, name, fake_spicedb):
        def stop_sharing(state):
            return {"zedtoken": "revoked-token"}

        app = token_graph(name, stop_sharing).compile()

        await app.ainvoke(INPUTS[name], context={"subject_id": "alice", "zedtoken": "start-token"})

        assert fake_spicedb.requests[-1].consistency == FULLY_CONSISTENT


@pytest.mark.parametrize("name", NODES)
@pytest.mark.asyncio
async def test_string_token_in_state_works_with_a_checkpointer(name, fake_spicedb):
    """
    The docs say to put the token string in graph state: a checkpointer, which every
    LangGraph Server deployment has, can't save a ZedToken or a write response.
    """
    graph = StateGraph(RAGAuthState)
    graph.add_node("auth", COMPONENTS[name]())
    graph.add_edge(START, "auth")
    graph.add_edge("auth", END)
    app = graph.compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"subject_id": "alice", "thread_id": "conversation"}}

    await app.ainvoke({**INPUTS[name], "zedtoken": "turn-1-token"}, thread)
    await app.ainvoke({**INPUTS[name], "zedtoken": "turn-2-token"}, thread)

    tokens = [request.consistency.at_least_as_fresh.token for request in fake_spicedb.requests]
    assert tokens == ["turn-1-token", "turn-2-token"]
