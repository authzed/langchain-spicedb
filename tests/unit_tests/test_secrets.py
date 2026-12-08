"""The SpiceDB token is sent to SpiceDB but never shown when a component is printed or serialized."""

from unittest.mock import Mock

import pytest
from langchain_core.load import dumpd
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from langchain_spicedb import (
    SpiceDBAuthFilter,
    SpiceDBBulkPermissionTool,
    SpiceDBPermissionTool,
    SpiceDBPreFilterRetriever,
)
from langchain_spicedb.core import SpiceDBAuthorizer

TOKEN = "s3cr3t-token-value"
SENT_TOKEN = (("authorization", f"Bearer {TOKEN}"),)


def retriever(**kwargs) -> SpiceDBPreFilterRetriever:
    vector_store = Mock()
    vector_store.similarity_search.return_value = []
    return SpiceDBPreFilterRetriever(
        vector_store=vector_store,
        filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
        subject_id="alice",
        resource_type="article",
        **kwargs,
    )


# Pydantic components that hold the token as a field
COMPONENTS = {
    "SpiceDBPermissionTool": lambda: SpiceDBPermissionTool(
        spicedb_token=TOKEN, resource_type="article"
    ),
    "SpiceDBBulkPermissionTool": lambda: SpiceDBBulkPermissionTool(
        spicedb_token=TOKEN, resource_type="article"
    ),
    "SpiceDBPreFilterRetriever": lambda: retriever(spicedb_token=TOKEN),
}


@pytest.mark.parametrize("make", COMPONENTS.values(), ids=COMPONENTS.keys())
class TestTokenIsHidden:
    def test_repr(self, make):
        assert TOKEN not in repr(make())

    def test_model_dump(self, make):
        assert TOKEN not in str(make().model_dump())

    def test_serialized_chain(self, make):
        chain = RunnableLambda(lambda x: x) | make()

        assert TOKEN not in str(dumpd(chain))


class TestTokenIsHiddenFromErrorReports:
    """
    Error reporters such as Sentry record the local variables of every frame in a
    traceback, and the authorizer and the call metadata it sends are among them.
    """

    def test_authorizer_attributes(self):
        authorizer = SpiceDBAuthorizer(spicedb_token=TOKEN)

        assert TOKEN not in repr(vars(authorizer))

    def test_metadata_prints_masked(self):
        _, value = SpiceDBAuthorizer(spicedb_token=TOKEN)._metadata[0]

        # rich and structlog shorten long strings by slicing them before repr()
        for printed in (repr(value), str(value), f"{value}", repr(value[:40])):
            assert TOKEN not in printed


class TestTokenIsStillSent:
    @pytest.mark.parametrize(
        "tool_cls,args",
        [
            (SpiceDBPermissionTool, {"resource_id": "123"}),
            (SpiceDBBulkPermissionTool, {"resource_ids": "123"}),
        ],
    )
    def test_tools(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(spicedb_token=TOKEN, resource_type="article")

        tool.invoke(args, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.metadata == [SENT_TOKEN]

    def test_retriever(self, fake_spicedb):
        retriever(spicedb_token=TOKEN).invoke("test query")

        assert fake_spicedb.metadata == [SENT_TOKEN]

    def test_secret_str_is_accepted(self, fake_spicedb):
        auth = SpiceDBAuthFilter(spicedb_token=SecretStr(TOKEN), resource_id_key="article_id")

        auth.invoke([], config={"configurable": {"subject_id": "alice"}})
        auth.authorizer.check_permission_sync(subject_id="alice", resource_id="123")

        assert fake_spicedb.metadata == [SENT_TOKEN]
