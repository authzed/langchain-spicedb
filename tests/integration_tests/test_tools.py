"""Integration tests for SpiceDB Tools.

These tests require a running SpiceDB instance and will make real authorization checks.
Set environment variables SPICEDB_ENDPOINT and SPICEDB_TOKEN to run these tests.
"""

import os
import uuid

import pytest
from authzed.api.v1 import (
    ObjectReference,
    Relationship,
    RelationshipUpdate,
    SubjectReference,
    SyncClient,
    WriteRelationshipsRequest,
    WriteSchemaRequest,
)
from grpcutil import insecure_bearer_token_credentials

from langchain_spicedb import (
    SpiceDBBulkPermissionTool,
    SpiceDBPermissionTool,
)

SCHEMA = """
definition user {}

definition article {
    relation viewer: user
    relation editor: user
    relation deleter: user
    permission view = viewer + editor + deleter
    permission edit = editor + deleter
    permission delete = deleter
}
"""

RELATIONSHIPS = [
    ("article", "123", "viewer", "user", "tim"),
    ("article", "456", "viewer", "user", "tim"),
    ("article", "123", "viewer", "user", "alice"),
    ("article", "456", "editor", "user", "alice"),
    ("article", "789", "viewer", "user", "alice"),
]


@pytest.fixture(scope="session", autouse=True)
def spicedb_setup():
    """
    Write schema and seed relationships once per test session.

    Returns the write's ZedToken. Checks that pass it see the schema and relationships;
    without it, `spicedb serve` may answer from a snapshot taken before they were written.
    """
    if not os.getenv("SPICEDB_ENDPOINT"):
        return None

    endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")
    client = SyncClient(endpoint, insecure_bearer_token_credentials(token))

    client.WriteSchema(WriteSchemaRequest(schema=SCHEMA))

    updates = [
        RelationshipUpdate(
            operation=RelationshipUpdate.OPERATION_TOUCH,
            relationship=Relationship(
                resource=ObjectReference(object_type=res_type, object_id=res_id),
                relation=relation,
                subject=SubjectReference(
                    object=ObjectReference(object_type=sub_type, object_id=sub_id)
                ),
            ),
        )
        for res_type, res_id, relation, sub_type, sub_id in RELATIONSHIPS
    ]
    response = client.WriteRelationships(WriteRelationshipsRequest(updates=updates))
    return response.written_at.token


@pytest.fixture
def spicedb_config():
    """Get SpiceDB configuration from environment."""
    endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")

    return {
        "spicedb_endpoint": endpoint,
        "spicedb_token": token,
    }


@pytest.fixture
def as_user(spicedb_setup):
    """Runtime config that checks as subject_id and sees the data spicedb_setup wrote."""

    def config(subject_id: str) -> dict:
        return {"configurable": {"subject_id": subject_id, "zedtoken": spicedb_setup}}

    return config


class TestSpiceDBPermissionToolIntegration:
    """Integration tests for SpiceDBPermissionTool with real SpiceDB."""

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_permission_check_with_real_spicedb(self, spicedb_config, as_user):
        """Test permission checking with real SpiceDB instance."""
        tool = SpiceDBPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Check permission for a test resource
        result = tool._run(resource_id="123", permission="view", config=as_user("tim"))

        # Result should be "true" or "false"
        assert result in ["true", "false"]

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    @pytest.mark.asyncio
    async def test_async_permission_check_with_real_spicedb(self, spicedb_config, as_user):
        """Test async permission checking with real SpiceDB instance."""
        tool = SpiceDBPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Check permission for a test resource
        result = await tool._arun(resource_id="123", permission="view", config=as_user("tim"))

        # Result should be "true" or "false"
        assert result in ["true", "false"]

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_permission_check_multiple_resources(self, spicedb_config, as_user):
        """Test checking permissions for multiple different resources."""
        tool = SpiceDBPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Check multiple resources
        for resource_id in ["123", "456", "789"]:
            result = tool._run(
                resource_id=resource_id,
                permission="view",
                config=as_user("tim"),
            )
            assert result in ["true", "false"]

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_permission_check_different_permissions(self, spicedb_config, as_user):
        """Test checking different permission types."""
        tool = SpiceDBPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Check different permissions
        for permission in ["view", "edit"]:
            result = tool._run(
                resource_id="123",
                permission=permission,
                config=as_user("tim"),
            )
            assert result in ["true", "false"]

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_permission_check_different_subjects(self, spicedb_config, as_user):
        """Test checking permissions for different subjects."""
        tool = SpiceDBPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Check for different users
        for subject_id in ["tim", "alice", "bob"]:
            result = tool._run(
                resource_id="123",
                permission="view",
                config=as_user(subject_id),
            )
            assert result in ["true", "false"]

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_tool_invoke_with_real_spicedb(self, spicedb_config, as_user):
        """Test tool invocation using invoke method with real SpiceDB."""
        tool = SpiceDBPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        result = tool.invoke(
            {"resource_id": "123", "permission": "view"},
            config=as_user("tim"),
        )

        assert result in ["true", "false"]

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    @pytest.mark.asyncio
    async def test_tool_ainvoke_with_real_spicedb(self, spicedb_config, as_user):
        """Test tool async invocation with real SpiceDB."""
        tool = SpiceDBPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        result = await tool.ainvoke(
            {"resource_id": "123", "permission": "view"},
            config=as_user("tim"),
        )

        assert result in ["true", "false"]

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_tool_with_tls(self, spicedb_config, as_user):
        """Test tool with TLS enabled (if endpoint supports it)."""
        # Only test if we're connecting to a non-localhost endpoint
        if "localhost" not in spicedb_config["spicedb_endpoint"]:
            tool = SpiceDBPermissionTool(
                subject_type="user",
                resource_type="article",
                use_tls=True,
                **spicedb_config,
            )

            result = tool._run(resource_id="123", permission="view", config=as_user("tim"))
            assert result in ["true", "false"]


class TestSpiceDBBulkPermissionToolIntegration:
    """Integration tests for SpiceDBBulkPermissionTool with real SpiceDB."""

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_bulk_permission_check_with_real_spicedb(self, spicedb_config, as_user):
        """Test bulk permission checking with real SpiceDB instance."""
        tool = SpiceDBBulkPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Check permissions for multiple resources
        result = tool._run(
            resource_ids="123,456",
            permission="view",
            config=as_user("tim"),
        )

        # Result should contain permission results - either success or failure
        assert isinstance(result, str)
        # Should contain either resource IDs (if authorized) or "cannot access" (if not)
        assert "123" in result or "456" in result or "cannot access" in result

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    @pytest.mark.asyncio
    async def test_async_bulk_permission_check_with_real_spicedb(self, spicedb_config, as_user):
        """Test async bulk permission checking with real SpiceDB instance."""
        tool = SpiceDBBulkPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Check permissions for multiple resources
        result = await tool._arun(
            resource_ids="123,456",
            permission="view",
            config=as_user("tim"),
        )

        # Result should contain permission results - either success or failure
        assert isinstance(result, str)
        assert "123" in result or "456" in result or "cannot access" in result

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_bulk_check_single_resource(self, spicedb_config, as_user):
        """Test bulk check with single resource."""
        tool = SpiceDBBulkPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        result = tool._run(resource_ids="123", permission="view", config=as_user("tim"))

        assert isinstance(result, str)
        # Should contain either resource ID (if authorized) or "cannot access" (if not)
        assert "123" in result or "cannot access" in result

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_bulk_check_with_whitespace(self, spicedb_config, as_user):
        """Test bulk check handles whitespace in resource IDs."""
        tool = SpiceDBBulkPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        # Should handle spacing around commas
        result = tool._run(
            resource_ids="123, 456",
            permission="view",
            config=as_user("tim"),
        )

        assert isinstance(result, str)
        # Should contain either resource IDs (if authorized) or "cannot access" (if not)
        assert "123" in result or "456" in result or "cannot access" in result

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_bulk_check_different_subjects(self, spicedb_config, as_user):
        """Test bulk checking for different subjects."""
        tool = SpiceDBBulkPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        for subject_id in ["tim", "alice", "bob"]:
            result = tool._run(
                resource_ids="123,456",
                permission="view",
                config=as_user(subject_id),
            )
            assert isinstance(result, str)
            # Should contain either resource IDs (if authorized) or "cannot access" (if not)
            assert "123" in result or "456" in result or "cannot access" in result

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_bulk_tool_invoke_with_real_spicedb(self, spicedb_config, as_user):
        """Test bulk tool invocation using invoke method with real SpiceDB."""
        tool = SpiceDBBulkPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        result = tool.invoke(
            {
                "resource_ids": "123,456",
                "permission": "view",
            },
            config=as_user("tim"),
        )

        assert isinstance(result, str)
        # Should contain either resource IDs (if authorized) or "cannot access" (if not)
        assert "123" in result or "456" in result or "cannot access" in result

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    @pytest.mark.asyncio
    async def test_bulk_tool_ainvoke_with_real_spicedb(self, spicedb_config, as_user):
        """Test bulk tool async invocation with real SpiceDB."""
        tool = SpiceDBBulkPermissionTool(
            subject_type="user",
            resource_type="article",
            **spicedb_config,
        )

        result = await tool.ainvoke(
            {
                "resource_ids": "123,456",
                "permission": "view",
            },
            config=as_user("tim"),
        )

        assert isinstance(result, str)
        # Should contain either resource IDs (if authorized) or "cannot access" (if not)
        assert "123" in result or "456" in result or "cannot access" in result

    @pytest.mark.skipif(
        not os.getenv("SPICEDB_ENDPOINT"),
        reason="SPICEDB_ENDPOINT not set - skipping integration test",
    )
    def test_bulk_tool_with_tls(self, spicedb_config, as_user):
        """Test bulk tool with TLS enabled (if endpoint supports it)."""
        # Only test if we're connecting to a non-localhost endpoint
        if "localhost" not in spicedb_config["spicedb_endpoint"]:
            tool = SpiceDBBulkPermissionTool(
                subject_type="user",
                resource_type="article",
                use_tls=True,
                **spicedb_config,
            )

            result = tool._run(
                resource_ids="123,456",
                permission="view",
                config=as_user("tim"),
            )
            assert isinstance(result, str)


def write_viewer(spicedb_config, operation, user: str) -> str:
    """Grant or revoke view on article 123 for user; return the write's ZedToken."""
    client = SyncClient(
        spicedb_config["spicedb_endpoint"],
        insecure_bearer_token_credentials(spicedb_config["spicedb_token"]),
    )
    response = client.WriteRelationships(
        WriteRelationshipsRequest(
            updates=[
                RelationshipUpdate(
                    operation=operation,
                    relationship=Relationship(
                        resource=ObjectReference(object_type="article", object_id="123"),
                        relation="viewer",
                        subject=SubjectReference(
                            object=ObjectReference(object_type="user", object_id=user)
                        ),
                    ),
                )
            ]
        )
    )
    return response.written_at.token


READ_YOUR_WRITES_CASES = [
    pytest.param(
        SpiceDBPermissionTool, {"resource_id": "123"}, lambda result: result == "true", id="single"
    ),
    pytest.param(
        SpiceDBBulkPermissionTool,
        {"resource_ids": "123"},
        lambda result: "can access: 123" in result,
        id="bulk",
    ),
]


@pytest.mark.skipif(
    not os.getenv("SPICEDB_ENDPOINT"),
    reason="SPICEDB_ENDPOINT not set - skipping integration test",
)
class TestReadYourWrites:
    """With the write's ZedToken, a check made right after a write always sees it."""

    @pytest.mark.parametrize("tool_cls,args,granted", READ_YOUR_WRITES_CASES)
    @pytest.mark.asyncio
    async def test_checks_see_grant_and_revoke_immediately(
        self, spicedb_config, tool_cls, args, granted
    ):
        tool = tool_cls(subject_type="user", resource_type="article", **spicedb_config)
        user = f"user-{uuid.uuid4().hex}"

        # Without the ZedToken, about half of these checks return the old answer
        for _ in range(5):
            for operation, expected in (
                (RelationshipUpdate.OPERATION_TOUCH, True),
                (RelationshipUpdate.OPERATION_DELETE, False),
            ):
                zedtoken = write_viewer(spicedb_config, operation, user)

                result = await tool.ainvoke(
                    args, config={"configurable": {"subject_id": user, "zedtoken": zedtoken}}
                )

                assert granted(result) is expected


@pytest.mark.skipif(
    not os.getenv("SPICEDB_ENDPOINT"),
    reason="SPICEDB_ENDPOINT not set - skipping integration test",
)
@pytest.mark.asyncio
async def test_bulk_check_error_is_reported_instead_of_denying(spicedb_config, as_user):
    """An item SpiceDB can't check goes back to the model as an error, not as a denial."""
    tool = SpiceDBBulkPermissionTool(subject_type="user", resource_type="article", **spicedb_config)

    result = await tool.ainvoke(
        {"resource_ids": "123,456", "permission": "no_such_permission"},
        config=as_user("tim"),
    )

    assert result.startswith("Error: SpiceDB rejected this check (FAILED_PRECONDITION).")


@pytest.mark.skipif(
    not os.getenv("SPICEDB_ENDPOINT"),
    reason="SPICEDB_ENDPOINT not set - skipping integration test",
)
def test_unknown_permission_is_reported_to_the_model(spicedb_config, as_user):
    """A permission the schema doesn't define doesn't end the agent's run."""
    tool = SpiceDBPermissionTool(subject_type="user", resource_type="article", **spicedb_config)

    result = tool.invoke(
        {"resource_id": "123", "permission": "no_such_permission"},
        config=as_user("tim"),
    )

    assert result == (
        "Error: SpiceDB rejected this check (FAILED_PRECONDITION). The permission "
        "'no_such_permission' or resource ID '123' may not exist. Use a permission and ID "
        "that exist, or tell the user you can't check this."
    )
