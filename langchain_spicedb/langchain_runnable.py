"""
LangChain Runnable wrapper for SpiceDB authorization.

This module provides a LangChain Runnable interface to the SpiceDB authorizer,
allowing it to be seamlessly integrated into LangChain chains.
"""

from typing import Any

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import SecretStr

from ._config import move_subject_id_into_configurable, subject_id_from, zedtoken_from
from .core import DEFAULT_MAX_ATTEMPTS, AuthorizationResult, ConsistencyMode, SpiceDBAuthorizer


class SpiceDBAuthFilter(Runnable):
    """
    LangChain Runnable for SpiceDB authorization filtering.

    This class wraps the SpiceDB authorizer as a LangChain Runnable,
    allowing it to be used in chains with the pipe operator (|).

    Example:
        >>> # Match these to your SpiceDB schema and your documents' metadata
        >>> auth = SpiceDBAuthFilter(
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ...     subject_type="user",
        ...     resource_type="article",
        ...     resource_id_key="article_id",
        ...     permission="view",
        ... )
        >>>
        >>> # Use in a chain
        >>> chain = retriever | auth | prompt | llm
        >>>
        >>> # Pass subject_id in config at runtime
        >>> result = await chain.ainvoke(
        ...     "What is SpiceDB?",
        ...     config={"configurable": {"subject_id": "alice"}}
        ... )
        >>>
        >>> # Right after granting or revoking access, pass the write's ZedToken
        >>> # so the check sees that change
        >>> result = await chain.ainvoke(
        ...     "What is SpiceDB?",
        ...     config={"configurable": {"subject_id": "alice", "zedtoken": token}}
        ... )
    """

    def __init__(
        self,
        spicedb_endpoint: str = "localhost:50051",
        spicedb_token: str | SecretStr = "somerandomkeyhere",
        resource_type: str = "document",
        subject_type: str = "user",
        permission: str = "view",
        resource_id_key: str = "resource_id",
        use_tls: bool = False,
        subject_id: str | None = None,
        return_metrics: bool = False,
        consistency: ConsistencyMode = "minimize_latency",
        timeout: float | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ):
        """
        Initialize SpiceDB authorization filter.

        Args:
            spicedb_endpoint: SpiceDB server address
            spicedb_token: Pre-shared key for SpiceDB authentication
            resource_type: SpiceDB resource type (e.g., "document", "article")
            subject_type: SpiceDB subject type (e.g., "user")
            permission: Permission to check (e.g., "view", "edit")
            resource_id_key: Key in document metadata containing resource ID
            use_tls: Whether to use TLS for SpiceDB connection
            subject_id: Default subject ID (can be overridden in config)
            return_metrics: If True, return AuthorizationResult instead of just docs
            consistency: "minimize_latency" (default), "at_least_as_fresh" or
                "fully_consistent"; see SpiceDBAuthorizer
            timeout: Seconds each SpiceDB request may take; None (default) waits indefinitely
            max_attempts: Tries per SpiceDB request when it fails in a way that usually passes on
                its own, such as a SpiceDB restart; 1 turns retries off. See SpiceDBAuthorizer
        """
        super().__init__()
        self.authorizer = SpiceDBAuthorizer(
            spicedb_endpoint=spicedb_endpoint,
            spicedb_token=spicedb_token,
            resource_type=resource_type,
            subject_type=subject_type,
            permission=permission,
            resource_id_key=resource_id_key,
            use_tls=use_tls,
            consistency=consistency,
            timeout=timeout,
            max_attempts=max_attempts,
        )
        self.default_subject_id = subject_id
        self.return_metrics = return_metrics

    def invoke(
        self,
        input: list[Document] | dict[str, Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document] | AuthorizationResult:
        """Filter documents based on SpiceDB permissions, synchronously."""
        return self._call_with_config(self._filter_sync, input, config)

    async def ainvoke(
        self,
        input: list[Document] | dict[str, Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document] | AuthorizationResult:
        """
        Filter documents based on SpiceDB permissions.

        Args:
            input: Either a list of documents or a dict with "documents" key
            config: Runnable config that may contain subject_id and zedtoken in configurable

        Returns:
            Filtered documents or AuthorizationResult if return_metrics=True
        """
        return await self._acall_with_config(self._filter, input, config)

    def with_config(
        self,
        config: RunnableConfig | None = None,
        *,
        subject_id: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        """
        Bind config to this filter, like any Runnable.

        with_config(subject_id="alice") still works but is deprecated; use
        with_config(configurable={"subject_id": "alice"}).
        """
        if isinstance(config, str):
            # 0.2 took subject_id as the first argument
            config, subject_id = None, config
        if subject_id is not None:
            kwargs = move_subject_id_into_configurable(config, subject_id, kwargs)
        return super().with_config(config, **kwargs)

    def _filter_sync(
        self, input: list[Document] | dict[str, Any], config: RunnableConfig
    ) -> list[Document] | AuthorizationResult:
        documents, subject_id, zedtoken = self._parse(input, config)
        result = self.authorizer.filter_documents_sync(
            documents=documents, subject_id=subject_id, zedtoken=zedtoken
        )
        return result if self.return_metrics else result.authorized_documents

    async def _filter(
        self, input: list[Document] | dict[str, Any], config: RunnableConfig
    ) -> list[Document] | AuthorizationResult:
        documents, subject_id, zedtoken = self._parse(input, config)
        result = await self.authorizer.filter_documents(
            documents=documents, subject_id=subject_id, zedtoken=zedtoken
        )
        return result if self.return_metrics else result.authorized_documents

    def _parse(
        self,
        input: list[Document] | dict[str, Any],
        config: RunnableConfig | None,
    ) -> tuple[list[Document], str, str | None]:
        """
        Get the documents from the input, and the subject and ZedToken from config: the
        user LangGraph Server authenticated, else the run's context, else configurable.
        """
        if isinstance(input, list):
            documents = input
        elif isinstance(input, dict):
            documents = input.get("documents", input.get("docs", []))
        else:
            raise ValueError(f"Unsupported input type: {type(input)}")  # noqa: TRY004 -- public API; switching to TypeError would break callers

        subject_id = subject_id_from(config, self.default_subject_id)
        if not subject_id:
            raise ValueError(
                "subject_id must be provided in config, in the LangGraph run's context, "
                "or in the constructor. Example: config={'configurable': {'subject_id': 'alice'}}"
            )

        return documents, subject_id, zedtoken_from(config)
