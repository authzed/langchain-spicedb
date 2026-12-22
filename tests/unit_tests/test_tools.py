"""Unit tests for SpiceDB Tools.

These tests validate the tools in isolation using mocks, without requiring
a real SpiceDB instance.
"""

from unittest.mock import AsyncMock, Mock, patch

import grpc
import pytest
from authzed.api.v1 import Consistency, ZedToken
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool

from langchain_spicedb import SpiceDBBulkPermissionTool, SpiceDBPermissionTool
from langchain_spicedb.core import PermissionCheckError

from .conftest import FakeRpcError


class TestSpiceDBPermissionToolUnit:
    """Unit tests for SpiceDBPermissionTool."""

    @pytest.fixture
    def mock_authorizer(self):
        """Create a mock SpiceDB authorizer."""
        with patch("langchain_spicedb.tools.SpiceDBAuthorizer") as mock:
            mock_instance = AsyncMock()
            # Configure async methods to return values
            mock_instance.check_permission = AsyncMock(return_value=True)
            mock_instance.check_permission_sync = Mock(return_value=True)
            mock.return_value = mock_instance
            yield mock

    def test_tool_initialization(self, mock_authorizer):
        """Test that SpiceDBPermissionTool initializes correctly."""
        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        assert tool.name == "check_spicedb_permission"
        assert "permission" in tool.description.lower()
        assert "resource" in tool.description.lower()
        assert tool.subject_type == "user"
        assert tool.resource_type == "article"

    def test_tool_inherits_from_base_tool(self):
        """Test that SpiceDBPermissionTool is a BaseTool."""
        assert issubclass(SpiceDBPermissionTool, BaseTool)

    def test_tool_schema(self, mock_authorizer):
        """Test that tool has correct input schema."""
        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        # Check that tool accepts required parameters
        schema = tool.args_schema
        assert schema is not None

        # Verify required fields in schema
        fields = schema.model_fields
        assert "subject_id" not in fields
        assert "resource_id" in fields
        assert "permission" in fields

    def test_synchronous_permission_check(self, mock_authorizer):
        """Test synchronous permission checking."""
        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool._run(
            resource_id="123", permission="view", config={"configurable": {"subject_id": "alice"}}
        )

        assert result == "true"
        mock_authorizer.return_value.check_permission_sync.assert_called_once_with(
            subject_id="alice", resource_id="123", permission="view", zedtoken=None
        )

    @pytest.mark.asyncio
    async def test_asynchronous_permission_check(self, mock_authorizer):
        """Test asynchronous permission checking."""
        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = await tool._arun(
            resource_id="123", permission="view", config={"configurable": {"subject_id": "alice"}}
        )

        assert result == "true"
        mock_authorizer.return_value.check_permission.assert_called_once()

    def test_permission_denied(self, mock_authorizer):
        """Test handling of permission denial."""
        # Configure authorizer to return False
        mock_authorizer.return_value.check_permission_sync.return_value = False

        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool._run(
            resource_id="123", permission="view", config={"configurable": {"subject_id": "bob"}}
        )

        assert result == "false"

    def test_tool_invoke_method(self, mock_authorizer):
        """Test tool invocation using invoke method."""
        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool.invoke(
            {"resource_id": "123", "permission": "view"},
            config={"configurable": {"subject_id": "alice"}},
        )

        assert result == "true"

    @pytest.mark.asyncio
    async def test_tool_ainvoke_method(self, mock_authorizer):
        """Test tool invocation using ainvoke method."""
        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = await tool.ainvoke(
            {"resource_id": "123", "permission": "view"},
            config={"configurable": {"subject_id": "alice"}},
        )

        assert result == "true"

    def test_different_permissions(self, mock_authorizer):
        """Test tool with different permission types."""
        tool = SpiceDBPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        for permission in ["view", "edit", "delete", "admin"]:
            result = tool._run(
                resource_id="123",
                permission=permission,
                config={"configurable": {"subject_id": "alice"}},
            )
            assert result in ["true", "false"]

    def test_tool_parameters_passed_to_authorizer(self, mock_authorizer):
        """Test that tool parameters are correctly passed to authorizer."""
        SpiceDBPermissionTool(
            spicedb_endpoint="custom:50051",
            spicedb_token="custom_token",
            subject_type="service",
            resource_type="document",
            use_tls=True,
        )

        # Verify authorizer was initialized
        mock_authorizer.assert_called_once()

        # Verify key parameters were passed (handle both positional and keyword args)
        call_args = mock_authorizer.call_args
        if hasattr(call_args, "kwargs"):
            call_kwargs = call_args.kwargs
        else:
            call_kwargs = call_args[1] if len(call_args) > 1 else call_args[0]

        assert call_kwargs.get("spicedb_endpoint") == "custom:50051"
        assert call_kwargs.get("spicedb_token").get_secret_value() == "custom_token"
        assert call_kwargs.get("subject_type") == "service"
        assert call_kwargs.get("resource_type") == "document"


class TestSpiceDBBulkPermissionToolUnit:
    """Unit tests for SpiceDBBulkPermissionTool."""

    @pytest.fixture
    def mock_authorizer(self):
        """Create a mock SpiceDB authorizer."""
        with patch("langchain_spicedb.tools.SpiceDBAuthorizer") as mock:
            mock_instance = AsyncMock()
            # Configure _batch_check_permissions to return authorized IDs
            mock_instance._batch_check_permissions = AsyncMock(
                return_value=(["123", "456"], "checked-at-token")  # (authorized IDs, ZedToken)
            )
            mock_instance._batch_check_permissions_sync = Mock(
                return_value=(["123", "456"], "checked-at-token")
            )
            mock.return_value = mock_instance
            yield mock

    def test_bulk_tool_initialization(self, mock_authorizer):
        """Test that SpiceDBBulkPermissionTool initializes correctly."""
        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        assert tool.name == "check_spicedb_bulk_permissions"
        assert "permission" in tool.description.lower()
        assert "multiple" in tool.description.lower() or "bulk" in tool.description.lower()

    def test_bulk_tool_inherits_from_base_tool(self):
        """Test that SpiceDBBulkPermissionTool is a BaseTool."""
        assert issubclass(SpiceDBBulkPermissionTool, BaseTool)

    def test_bulk_tool_schema(self, mock_authorizer):
        """Test that bulk tool has correct input schema."""
        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        schema = tool.args_schema
        assert schema is not None

        fields = schema.model_fields
        assert "subject_id" not in fields
        assert "resource_ids" in fields
        assert "permission" in fields

    def test_synchronous_bulk_permission_check(self, mock_authorizer):
        """Test synchronous bulk permission checking."""
        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool._run(
            resource_ids="123,456,789",
            permission="view",
            config={"configurable": {"subject_id": "alice"}},
        )

        # Result should contain authorized resource IDs
        assert isinstance(result, str)
        assert "123" in result
        assert "456" in result
        assert "can access" in result or ":" in result  # Accept either format

        mock_authorizer.return_value._batch_check_permissions_sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_asynchronous_bulk_permission_check(self, mock_authorizer):
        """Test asynchronous bulk permission checking."""
        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = await tool._arun(
            resource_ids="123,456,789",
            permission="view",
            config={"configurable": {"subject_id": "alice"}},
        )

        # Result should contain authorized resource IDs
        assert isinstance(result, str)
        assert "123" in result
        assert "456" in result
        assert "can access" in result or ":" in result

        mock_authorizer.return_value._batch_check_permissions.assert_called_once()

    def test_bulk_check_with_single_resource(self, mock_authorizer):
        """Test bulk check with single resource ID."""
        mock_authorizer.return_value._batch_check_permissions_sync.return_value = (
            ["123"],
            "checked-at-token",
        )

        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool._run(
            resource_ids="123", permission="view", config={"configurable": {"subject_id": "alice"}}
        )

        assert isinstance(result, str)
        assert "123" in result

    def test_bulk_check_with_whitespace(self, mock_authorizer):
        """Test bulk check handles whitespace in resource IDs."""
        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        # Should handle spacing around commas
        result = tool._run(
            resource_ids="123, 456, 789",
            permission="view",
            config={"configurable": {"subject_id": "alice"}},
        )

        assert isinstance(result, str)

    def test_bulk_tool_invoke_method(self, mock_authorizer):
        """Test bulk tool invocation using invoke method."""
        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool.invoke(
            {
                "resource_ids": "123,456,789",
                "permission": "view",
            },
            config={"configurable": {"subject_id": "alice"}},
        )

        assert isinstance(result, str)
        assert "123" in result

    @pytest.mark.asyncio
    async def test_bulk_tool_ainvoke_method(self, mock_authorizer):
        """Test bulk tool invocation using ainvoke method."""
        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = await tool.ainvoke(
            {
                "resource_ids": "123,456,789",
                "permission": "view",
            },
            config={"configurable": {"subject_id": "alice"}},
        )

        assert isinstance(result, str)
        assert "123" in result

    def test_all_denied_bulk_check(self, mock_authorizer):
        """Test bulk check when all permissions are denied."""
        mock_authorizer.return_value._batch_check_permissions_sync.return_value = (
            [],  # No authorized IDs
            "checked-at-token",
        )

        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool._run(
            resource_ids="123,456",
            permission="view",
            config={"configurable": {"subject_id": "bob"}},
        )

        assert isinstance(result, str)
        # When no resources are authorized, should say "cannot access"
        assert "cannot access" in result.lower() or "no" in result.lower()

    def test_all_allowed_bulk_check(self, mock_authorizer):
        """Test bulk check when all permissions are allowed."""
        mock_authorizer.return_value._batch_check_permissions_sync.return_value = (
            ["123", "456"],  # All authorized
            "checked-at-token",
        )

        tool = SpiceDBBulkPermissionTool(
            spicedb_endpoint="localhost:50051",
            spicedb_token="test_token",
            subject_type="user",
            resource_type="article",
        )

        result = tool._run(
            resource_ids="123,456",
            permission="view",
            config={"configurable": {"subject_id": "alice"}},
        )

        assert isinstance(result, str)
        assert "123" in result
        assert "456" in result


TOOL_CASES = [
    pytest.param(SpiceDBPermissionTool, {"resource_id": "123"}, id="single"),
    pytest.param(SpiceDBBulkPermissionTool, {"resource_ids": "123"}, id="bulk"),
]


class TestSubjectIdComesFromTrustedConfig:
    """The model must never choose whose permissions are checked."""

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    def test_subject_id_is_not_in_schema_sent_to_model(self, tool_cls, args):
        tool = tool_cls(resource_type="article")

        properties = convert_to_openai_tool(tool)["function"]["parameters"]["properties"]

        assert "subject_id" not in properties
        assert set(args) <= set(properties)

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    @pytest.mark.asyncio
    async def test_model_supplied_subject_id_is_ignored(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(resource_type="article")
        injected_call = {
            "type": "tool_call",
            "id": "call_1",
            "name": tool.name,
            "args": {"subject_id": "admin", **args},
        }

        await tool.ainvoke(injected_call, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    def test_sync_invoke_reads_subject_id_from_config(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(resource_type="article")

        tool.invoke(args, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    @pytest.mark.asyncio
    async def test_constructor_subject_id_used_without_config(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(resource_type="article", subject_id="alice")

        await tool.ainvoke(args)

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    @pytest.mark.asyncio
    async def test_missing_subject_id_fails_closed(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(resource_type="article")

        with pytest.raises(ValueError):
            await tool.ainvoke(args)

        assert fake_spicedb.requests == []


class TestToolConsistency:
    """Tools read the ZedToken from runtime config, like the subject."""

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    @pytest.mark.asyncio
    async def test_zedtoken_in_config_reads_at_least_as_fresh(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(resource_type="article")

        await tool.ainvoke(
            args, config={"configurable": {"subject_id": "alice", "zedtoken": "written-at-token"}}
        )

        assert fake_spicedb.requests[-1].consistency == Consistency(
            at_least_as_fresh=ZedToken(token="written-at-token")
        )

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    @pytest.mark.asyncio
    async def test_constructor_consistency_is_used(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(resource_type="article", consistency="fully_consistent")

        await tool.ainvoke(args, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.requests[-1].consistency == Consistency(fully_consistent=True)


class TestToolSyncCalls:
    """Sync calls use their own connection instead of asyncio.run()."""

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    @pytest.mark.asyncio
    async def test_sync_invoke_works_inside_running_event_loop(self, tool_cls, args, fake_spicedb):
        # Jupyter runs every notebook cell inside an event loop
        tool = tool_cls(resource_type="article")

        tool.invoke(args, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.subject_ids() == ["alice"]

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    def test_repeated_sync_calls_reuse_one_connection(self, tool_cls, args, fake_spicedb):
        tool = tool_cls(resource_type="article")

        for _ in range(3):
            tool.invoke(args, config={"configurable": {"subject_id": "alice"}})

        assert fake_spicedb.connections == ["sync"]


# What SpiceDB says about a permission missing from the schema; the model must never see it
SCHEMA_DETAILS = "relation/permission `delete` not found under definition `article`"


async def call_tool(tool, sync: bool, **args):
    """Invoke the tool the way an agent does, with a tool call, as user alice."""
    call = {"type": "tool_call", "id": "call_1", "name": tool.name, "args": args}
    config = {"configurable": {"subject_id": "alice"}}
    return tool.invoke(call, config=config) if sync else await tool.ainvoke(call, config=config)


@pytest.mark.parametrize("sync", [True, False], ids=["invoke", "ainvoke"])
class TestRejectedArgumentsGoBackToTheModel:
    """When SpiceDB rejects what the model asked for, the model hears about it instead of the
    run ending; the message names only what the model sent."""

    @pytest.mark.parametrize("code", ["INVALID_ARGUMENT", "FAILED_PRECONDITION"])
    @pytest.mark.asyncio
    async def test_single_check(self, sync, code, fake_spicedb):
        fake_spicedb.error = FakeRpcError(grpc.StatusCode[code], SCHEMA_DETAILS)
        tool = SpiceDBPermissionTool(resource_type="article")

        message = await call_tool(tool, sync, resource_id="roadmap", permission="delete")

        assert isinstance(message, ToolMessage)
        assert message.status == "error"
        assert message.content == (
            f"Error: SpiceDB rejected this check ({code}). The permission 'delete' or "
            "resource ID 'roadmap' may not exist. Use a permission and ID that exist, "
            "or tell the user you can't check this."
        )

    @pytest.mark.asyncio
    async def test_bulk_check_item(self, sync, fake_spicedb):
        fake_spicedb.item_errors = {
            "roadmap": (grpc.StatusCode.FAILED_PRECONDITION.value[0], SCHEMA_DETAILS)
        }
        tool = SpiceDBBulkPermissionTool(resource_type="article")

        message = await call_tool(tool, sync, resource_ids="roadmap,salaries", permission="delete")

        assert message.status == "error"
        assert message.content == (
            "Error: SpiceDB rejected this check (FAILED_PRECONDITION). The permission "
            "'delete' or one of the resource IDs may not exist. Use a permission and IDs "
            "that exist, or tell the user you can't check this."
        )

    @pytest.mark.asyncio
    async def test_bulk_check_request(self, sync, fake_spicedb):
        fake_spicedb.error = FakeRpcError(grpc.StatusCode.INVALID_ARGUMENT, "invalid id")
        tool = SpiceDBBulkPermissionTool(resource_type="article")

        message = await call_tool(tool, sync, resource_ids="report.pdf")

        assert message.status == "error"
        assert message.content.startswith("Error: SpiceDB rejected this check (INVALID_ARGUMENT).")

    @pytest.mark.parametrize("tool_cls,args", TOOL_CASES)
    @pytest.mark.parametrize(
        "code", ["UNAVAILABLE", "DEADLINE_EXCEEDED", "PERMISSION_DENIED", "UNAUTHENTICATED"]
    )
    @pytest.mark.asyncio
    async def test_outages_and_bad_tokens_still_raise(
        self, sync, code, tool_cls, args, fake_spicedb
    ):
        fake_spicedb.error = FakeRpcError(grpc.StatusCode[code])

        with pytest.raises(grpc.RpcError):
            await call_tool(tool_cls(resource_type="article"), sync, **args)

    @pytest.mark.asyncio
    async def test_bulk_item_errors_the_model_did_not_cause_still_raise(self, sync, fake_spicedb):
        fake_spicedb.item_errors = {"roadmap": (grpc.StatusCode.OUT_OF_RANGE.value[0], "zedtoken")}
        tool = SpiceDBBulkPermissionTool(resource_type="article")

        with pytest.raises(PermissionCheckError):
            await call_tool(tool, sync, resource_ids="roadmap")

    @pytest.mark.asyncio
    async def test_raising_can_be_turned_back_on(self, sync, fake_spicedb):
        fake_spicedb.error = FakeRpcError(grpc.StatusCode.FAILED_PRECONDITION, SCHEMA_DETAILS)
        tool = SpiceDBPermissionTool(resource_type="article", handle_tool_error=False)

        with pytest.raises(ToolException):
            await call_tool(tool, sync, resource_id="roadmap", permission="delete")


@pytest.mark.parametrize("sync", [True, False], ids=["invoke", "ainvoke"])
@pytest.mark.asyncio
async def test_bulk_tool_skips_empty_ids(sync, fake_spicedb):
    tool = SpiceDBBulkPermissionTool(resource_type="article")

    await call_tool(tool, sync, resource_ids="roadmap, ,salaries,")

    assert [item.resource.object_id for item in fake_spicedb.requests[-1].items] == [
        "roadmap",
        "salaries",
    ]


class TestBulkResultKeepsTheUserPrivate:
    """
    The user's ID comes from the server, often an identity provider's subject. The bulk
    tool's result goes to the model provider and into the conversation, so it leaves it out.
    """

    USER = "auth0|8f3a2c"

    @pytest.mark.asyncio
    async def test_allowed_resources(self, fake_spicedb):
        fake_spicedb.allowed = {"123"}

        result = await SpiceDBBulkPermissionTool(resource_type="article").ainvoke(
            {"resource_ids": "123,456"}, config={"configurable": {"subject_id": self.USER}}
        )

        assert result == "The user can access: 123"

    @pytest.mark.asyncio
    async def test_no_allowed_resources(self, fake_spicedb):
        result = await SpiceDBBulkPermissionTool(resource_type="article").ainvoke(
            {"resource_ids": "123,456"}, config={"configurable": {"subject_id": self.USER}}
        )

        assert result == "The user cannot access any of the requested resources"
