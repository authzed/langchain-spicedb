"""Unit tests for SpiceDBAuthFilter."""

import pytest
from authzed.api.v1 import Consistency, ZedToken
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document

from langchain_spicedb import SpiceDBAuthFilter

DOCS = [Document(page_content="Doc 1", metadata={"article_id": "123"})]


def auth_filter(**kwargs) -> SpiceDBAuthFilter:
    return SpiceDBAuthFilter(resource_type="article", resource_id_key="article_id", **kwargs)


class TestAuthFilterConsistency:
    """SpiceDBAuthFilter passes consistency settings through to SpiceDB."""

    @pytest.mark.asyncio
    async def test_zedtoken_in_config_reads_at_least_as_fresh(self, fake_spicedb):
        await auth_filter().ainvoke(
            DOCS, config={"configurable": {"subject_id": "alice", "zedtoken": "written-at-token"}}
        )

        assert fake_spicedb.requests[-1].consistency == Consistency(
            at_least_as_fresh=ZedToken(token="written-at-token")
        )

    @pytest.mark.asyncio
    async def test_constructor_consistency_is_used(self, fake_spicedb):
        auth = auth_filter(consistency="fully_consistent")

        await auth.ainvoke(DOCS, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.requests[-1].consistency == Consistency(fully_consistent=True)

    @pytest.mark.asyncio
    async def test_with_config_keeps_consistency(self, fake_spicedb):
        auth = auth_filter(consistency="fully_consistent").with_config(
            configurable={"subject_id": "alice"}
        )

        await auth.ainvoke(DOCS)

        assert fake_spicedb.requests[-1].consistency == Consistency(fully_consistent=True)


class TestAuthFilterSyncCalls:
    """Sync calls use their own connection instead of asyncio.run()."""

    @pytest.mark.asyncio
    async def test_sync_invoke_works_inside_running_event_loop(self, fake_spicedb):
        fake_spicedb.allowed = {"123"}

        docs = auth_filter().invoke(DOCS, config={"configurable": {"subject_id": "alice"}})

        assert docs == DOCS

    def test_repeated_sync_invokes_reuse_one_connection(self, fake_spicedb):
        auth = auth_filter()

        for _ in range(3):
            auth.invoke(DOCS, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.connections == ["sync"]


class ChainStarts(BaseCallbackHandler):
    """Records the name and tags of every chain run that starts."""

    def __init__(self):
        self.starts = []

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.starts.append({"name": kwargs.get("name"), "tags": kwargs.get("tags")})


async def invoke(runnable, input, sync: bool):
    return runnable.invoke(input) if sync else await runnable.ainvoke(input)


@pytest.mark.parametrize("sync", [True, False], ids=["invoke", "ainvoke"])
class TestAuthFilterWithConfig:
    """with_config follows the Runnable contract."""

    @pytest.mark.asyncio
    async def test_accepts_a_config_dict(self, sync, fake_spicedb):
        auth = auth_filter().with_config({"configurable": {"subject_id": "alice"}})

        await invoke(auth, DOCS, sync)

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_keeps_run_name_tags_and_callbacks(self, sync, fake_spicedb):
        recorder = ChainStarts()
        auth = auth_filter().with_config(
            run_name="authorize",
            tags=["authz"],
            callbacks=[recorder],
            configurable={"subject_id": "alice"},
        )

        await invoke(auth, DOCS, sync)

        assert recorder.starts == [{"name": "authorize", "tags": ["authz"]}]

    @pytest.mark.asyncio
    async def test_subject_id_keyword_still_works_but_is_deprecated(self, sync, fake_spicedb):
        with pytest.warns(DeprecationWarning, match="configurable"):
            auth = auth_filter().with_config(subject_id="alice")

        await invoke(auth, DOCS, sync)

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.asyncio
    async def test_subject_id_as_first_argument_still_works_but_is_deprecated(
        self, sync, fake_spicedb
    ):
        # 0.2 took subject_id as with_config's first positional argument
        with pytest.warns(DeprecationWarning, match="configurable"):
            auth = auth_filter().with_config("alice")

        await invoke(auth, DOCS, sync)

        assert fake_spicedb.subject_ids() == ["alice"]
