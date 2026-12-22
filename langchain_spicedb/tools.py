"""
SpiceDB Tools - BaseTool implementations for permission checking in agents.

This module provides LangChain tools that agents can use to check
SpiceDB permissions before taking actions.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import grpc
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, SecretStr

from ._config import reject_constructor_zedtoken, subject_id_from, zedtoken_from
from .core import (
    DEFAULT_MAX_ATTEMPTS,
    ConsistencyMode,
    PermissionCheckError,
    SpiceDBAuthorizer,
    ZedTokenError,
)

# SpiceDB answers with these when the request itself is wrong, e.g. a permission that isn't
# in the schema or a malformed ID. Outages, timeouts and bad tokens answer differently.
_REJECTED = (grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.FAILED_PRECONDITION)


@contextmanager
def _rejections_go_to_the_model(suspects: str, fix: str) -> Iterator[None]:
    """
    Raise a ToolException when SpiceDB rejects the model's arguments, so the tool hands
    the model an error result instead of ending the run. Every other error propagates.

    The message names only what the model sent. SpiceDB's own details can include schema
    names, and the user's ID never appears. A ZedToken SpiceDB can't read at comes from the
    application, not the model, so it raises.
    """
    try:
        yield
    except ZedTokenError:
        raise
    except (grpc.RpcError, PermissionCheckError) as error:
        code = error.code if isinstance(error, PermissionCheckError) else error.code()
        if code not in _REJECTED:
            raise
        raise ToolException(
            f"Error: SpiceDB rejected this check ({code.name}). {suspects} may not exist. "
            f"Use {fix} that exist, or tell the user you can't check this."
        ) from error


def _parse_ids(resource_ids: str) -> list[str]:
    """Split the model's comma-separated resource IDs, skipping empty ones like a trailing comma."""
    return [rid.strip() for rid in resource_ids.split(",") if rid.strip()]


def _describe_access(authorized_ids: list[str]) -> str:
    """
    The result the model reads. It doesn't name the user: their ID comes from the server,
    often an identity provider's subject, and would go to the model provider.
    """
    if authorized_ids:
        return f"The user can access: {', '.join(authorized_ids)}"
    return "The user cannot access any of the requested resources"


class SpiceDBAuthTool(BaseTool):
    """
    Base class for SpiceDB authorization tools.

    Provides shared configuration and authorizer management for all tools
    that interact with SpiceDB for permission checking.
    """

    spicedb_endpoint: str = Field(default="localhost:50051", description="SpiceDB server address")
    spicedb_token: SecretStr = Field(
        default=SecretStr("somerandomkeyhere"),
        description="Pre-shared key for SpiceDB authentication",
    )
    resource_type: str = Field(default="document", description="SpiceDB resource type")
    subject_type: str = Field(default="user", description="SpiceDB subject type")
    use_tls: bool = Field(default=False, description="Whether to use TLS for SpiceDB connection")
    subject_id: str | None = Field(
        default=None,
        description="Default subject ID; config['configurable']['subject_id'] overrides it",
    )
    consistency: ConsistencyMode = Field(
        default="minimize_latency",
        description="SpiceDB read consistency; a zedtoken in config['configurable'] or the "
        "run's context adds at_least_as_fresh for a single call, and 'at_least_as_fresh' "
        "requires one",
    )
    timeout: float | None = Field(
        default=None,
        description="Seconds each SpiceDB request may take; None waits indefinitely",
    )
    max_attempts: int = Field(
        default=DEFAULT_MAX_ATTEMPTS,
        description="Tries per SpiceDB request for failures that usually pass on their own, "
        "such as a SpiceDB restart; 1 turns retries off",
    )
    handle_tool_error: bool | str | Callable[[ToolException], str] | None = Field(
        default=True,
        description="Return a check SpiceDB rejected (an unknown permission, a malformed ID) "
        "to the model as an error result; set False to raise ToolException instead",
    )

    _authorizer: SpiceDBAuthorizer | None = None

    def __init__(
        self,
        spicedb_endpoint: str = "localhost:50051",
        spicedb_token: str | SecretStr = "somerandomkeyhere",
        resource_type: str = "document",
        subject_type: str = "user",
        use_tls: bool = False,
        subject_id: str | None = None,
        consistency: ConsistencyMode = "minimize_latency",
        timeout: float | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        **kwargs: Any,
    ):
        """
        Initialize SpiceDB authorization tool.

        Args:
            spicedb_endpoint: SpiceDB server address
            spicedb_token: Pre-shared key for SpiceDB authentication
            resource_type: SpiceDB resource type (e.g., 'document', 'article')
            subject_type: SpiceDB subject type (e.g., 'user')
            use_tls: Whether to use TLS for SpiceDB connection
            subject_id: Default subject ID (can be overridden in config)
            consistency: "minimize_latency" (default), "at_least_as_fresh" or
                "fully_consistent"; see SpiceDBAuthorizer
            timeout: Seconds each SpiceDB request may take; None (default) waits indefinitely
            max_attempts: Tries per SpiceDB request when it fails in a way that usually passes on
                its own, such as a SpiceDB restart; 1 turns retries off. See SpiceDBAuthorizer
            **kwargs: Additional arguments passed to BaseTool
        """
        reject_constructor_zedtoken(type(self).__name__, kwargs)
        # Pass all fields to parent __init__ for Pydantic v2 compatibility
        super().__init__(
            spicedb_endpoint=spicedb_endpoint,
            spicedb_token=spicedb_token,
            resource_type=resource_type,
            subject_type=subject_type,
            use_tls=use_tls,
            subject_id=subject_id,
            consistency=consistency,
            timeout=timeout,
            max_attempts=max_attempts,
            **kwargs,
        )

        # Initialize authorizer after Pydantic validation
        self._authorizer = SpiceDBAuthorizer(
            spicedb_endpoint=self.spicedb_endpoint,
            spicedb_token=self.spicedb_token,
            resource_type=self.resource_type,
            subject_type=self.subject_type,
            permission="view",  # Default, can be overridden per call
            use_tls=self.use_tls,
            consistency=self.consistency,
            timeout=self.timeout,
            max_attempts=self.max_attempts,
        )

    def _get_subject_id(self, config: RunnableConfig | None) -> str:
        """
        Get the subject ID: the user LangGraph Server authenticated, else the run's
        context, else config["configurable"], else the constructor default.

        The subject is never read from the tool's arguments, which the model writes,
        so a prompt-injected tool call cannot check permissions as another user.
        """
        subject_id = subject_id_from(config, self.subject_id)
        if not subject_id:
            raise ValueError(
                "subject_id must be provided in config, in the LangGraph run's context, "
                "or in the constructor. Example: config={'configurable': {'subject_id': 'alice'}}"
            )
        return subject_id

    def _get_zedtoken(self, config: RunnableConfig | None) -> str | None:
        """Get the ZedToken to read at least as fresh as, from the run's context or config."""
        return zedtoken_from(config)


class SpiceDBPermissionInput(BaseModel):
    """Input schema for SpiceDB permission check tool."""

    resource_id: str = Field(
        description="ONLY the ID portion of the resource, without the type prefix. Examples: '123', 'doc1', 'article-456'. Do NOT include the resource type (e.g., use '123' not 'article 123' or 'article-123')."
    )
    permission: str = Field(
        default="view", description="The permission to check (e.g., 'view', 'edit', 'delete')"
    )


class SpiceDBPermissionTool(SpiceDBAuthTool):
    """
    LangChain tool for checking SpiceDB permissions in agent workflows.

    This tool allows agents to explicitly check whether the current user has
    permission to access a resource before retrieving or operating on it.

    The user is taken from config["configurable"]["subject_id"] (or the
    subject_id passed to the constructor), never from the model's tool call.

    Example:
        >>> from langchain.agents import create_agent
        >>> from langchain_spicedb import SpiceDBPermissionTool
        >>>
        >>> # Create tool
        >>> permission_tool = SpiceDBPermissionTool(
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ...     resource_type="article",
        ... )
        >>>
        >>> # Use in agent
        >>> tools = [permission_tool, other_tools...]
        >>> agent = create_agent(
        ...     llm,
        ...     tools,
        ...     system_prompt="You are a helpful assistant."
        ... )
        >>>
        >>> # Pass the authenticated user at call time
        >>> result = agent.invoke(
        ...     {"messages": [{"role": "user", "content": "Can I view document doc1?"}]},
        ...     config={"configurable": {"subject_id": "alice"}},
        ... )
    """

    name: str = "check_spicedb_permission"
    description: str = """
    Check if the current user has permission to access a resource in SpiceDB.
    Use this tool before retrieving sensitive documents or taking actions
    that require authorization. Returns 'true' if permission is granted,
    'false' if denied.

    IMPORTANT: resource_id should be ONLY the ID portion, not including the resource type.
    For example, if checking "article 123", use resource_id='123' (not 'article 123').

    Input should be:
    - resource_id: ONLY the ID portion (e.g., '123', 'doc1', 'article-456')
    - permission: Permission to check (e.g., 'view', 'edit')
    """
    args_schema: type[BaseModel] = SpiceDBPermissionInput

    def _run(
        self,
        resource_id: str,
        permission: str = "view",
        *,
        config: RunnableConfig,
    ) -> str:
        """
        Synchronously check if the current user has permission for a resource.

        Args:
            resource_id: Resource ID to check access to
            permission: Permission to check (default: 'view')
            config: Runnable config carrying configurable.subject_id

        Returns:
            String 'true' if permission granted, 'false' if denied
        """
        subject_id = self._get_subject_id(config)
        with self._rejections(resource_id, permission):
            has_permission = self._authorizer.check_permission_sync(
                subject_id=subject_id,
                resource_id=resource_id,
                permission=permission,
                zedtoken=self._get_zedtoken(config),
            )
        return "true" if has_permission else "false"

    async def _arun(
        self,
        resource_id: str,
        permission: str = "view",
        *,
        config: RunnableConfig,
    ) -> str:
        """
        Asynchronously check if the current user has permission for a resource.

        Args:
            resource_id: Resource ID to check access to
            permission: Permission to check (default: 'view')
            config: Runnable config carrying configurable.subject_id
                (and optionally configurable.zedtoken)

        Returns:
            String 'true' if permission granted, 'false' if denied
        """
        subject_id = self._get_subject_id(config)
        with self._rejections(resource_id, permission):
            has_permission = await self._authorizer.check_permission(
                subject_id=subject_id,
                resource_id=resource_id,
                permission=permission,
                zedtoken=self._get_zedtoken(config),
            )

        return "true" if has_permission else "false"

    @staticmethod
    def _rejections(resource_id: str, permission: str):
        return _rejections_go_to_the_model(
            f"The permission '{permission}' or resource ID '{resource_id}'",
            "a permission and ID",
        )


class SpiceDBBulkPermissionInput(BaseModel):
    """Input schema for bulk permission check tool."""

    resource_ids: str = Field(
        description="Comma-separated list of resource IDs (ONLY the ID portions, no type prefix). Examples: '123,456,789' or 'doc1,doc2,doc3'. Do NOT include resource type."
    )
    permission: str = Field(default="view", description="The permission to check")


class SpiceDBBulkPermissionTool(SpiceDBAuthTool):
    """
    LangChain tool for checking permissions for multiple resources at once.

    This is useful when an agent needs to check access to multiple documents
    before proceeding with an action.

    The user is taken from config["configurable"]["subject_id"] (or the
    subject_id passed to the constructor), never from the model's tool call.

    Example:
        >>> bulk_tool = SpiceDBBulkPermissionTool(
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ...     resource_type="article",
        ... )
        >>>
        >>> # Agent checks multiple documents
        >>> result = bulk_tool.invoke(
        ...     {"resource_ids": "doc1,doc2,doc3", "permission": "view"},
        ...     config={"configurable": {"subject_id": "alice"}},
        ... )
        >>> # Returns: "The user can access: doc1, doc3"
    """

    name: str = "check_spicedb_bulk_permissions"
    description: str = """
    Check if the current user has permission to access multiple resources in SpiceDB.
    Returns a comma-separated list of resource IDs the user can access.

    IMPORTANT: resource_ids should be ONLY the ID portions, not including resource type.
    For example, for "articles 123, 456, 789", use resource_ids='123,456,789'.

    Input should be:
    - resource_ids: Comma-separated IDs (ONLY ID portions, e.g., '123,456,789')
    - permission: Permission to check (default: 'view')
    """
    args_schema: type[BaseModel] = SpiceDBBulkPermissionInput

    def _run(
        self,
        resource_ids: str,
        permission: str = "view",
        *,
        config: RunnableConfig,
    ) -> str:
        """Check permissions for multiple resources."""
        subject_id = self._get_subject_id(config)
        with self._rejections(permission):
            authorized_ids, _ = self._authorizer._batch_check_permissions_sync(
                subject_id=subject_id,
                subject_type=self.subject_type,
                resource_ids=_parse_ids(resource_ids),
                resource_type=self.resource_type,
                permission=permission,
                zedtoken=self._get_zedtoken(config),
            )
        return _describe_access(authorized_ids)

    async def _arun(
        self,
        resource_ids: str,
        permission: str = "view",
        *,
        config: RunnableConfig,
    ) -> str:
        """Async check permissions for multiple resources."""
        subject_id = self._get_subject_id(config)
        with self._rejections(permission):
            authorized_ids, _ = await self._authorizer._batch_check_permissions(
                subject_id=subject_id,
                subject_type=self.subject_type,
                resource_ids=_parse_ids(resource_ids),
                resource_type=self.resource_type,
                permission=permission,
                zedtoken=self._get_zedtoken(config),
            )
        return _describe_access(authorized_ids)

    @staticmethod
    def _rejections(permission: str):
        return _rejections_go_to_the_model(
            f"The permission '{permission}' or one of the resource IDs", "a permission and IDs"
        )
