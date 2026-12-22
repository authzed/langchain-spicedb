"""
SpiceDB Retriever - Pre-filter authorization via LookupResources.

This module provides a LangChain BaseRetriever implementation that uses
SpiceDB's LookupResources API to pre-filter documents before vector search.
"""

from collections.abc import Callable
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableConfig, ensure_config
from pydantic import ConfigDict, SecretStr

from ._config import (
    authenticated_identity,
    move_subject_id_into_configurable,
    reject_constructor_zedtoken,
    subject_id_from,
    zedtoken_from,
)
from .core import (
    DEFAULT_MAX_ATTEMPTS,
    ConsistencyMode,
    SpiceDBAuthorizer,
    _keep_authorized_documents,
)


class SpiceDBPreFilterRetriever(BaseRetriever):
    """
    LangChain retriever that pre-filters using SpiceDB's LookupResources API.

    This retriever follows the pre-filter authorization pattern:
    1. Call SpiceDB LookupResources to get all resource IDs the user can access
    2. Pass those IDs through filter_factory to build vector store search kwargs
    3. Run similarity_search with the filter applied
    4. Drop any result whose resource_id_key metadata isn't one of those IDs, so a
       filter the vector store ignores can't return documents the user may not see

    Use pre-filter when users have access to only a small fraction
    of a large corpus and you want to avoid retrieving unauthorized content.

    Example:
        >>> from langchain_spicedb import SpiceDBPreFilterRetriever
        >>>
        >>> retriever = SpiceDBPreFilterRetriever(
        ...     vector_store=knowledge,
        ...     filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
        ...     resource_id_key="article_id",
        ...     resource_type="article",
        ...     permission="view",
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ... )
        >>>
        >>> chain = retriever | prompt | llm
        >>>
        >>> # Pass the user (and optionally a ZedToken) in config at runtime
        >>> answer = await chain.ainvoke(
        ...     "What is SpiceDB?",
        ...     config={"configurable": {"subject_id": "tim"}},
        ... )
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: Any
    """The vector store to search after pre-filtering by authorized IDs."""

    filter_factory: Callable[[list[str]], dict[str, Any]]
    """
    Required. Converts a list of authorized resource IDs into search_kwargs
    for the vector store's similarity_search call.

    Example for Chroma, PGVector and Pinecone:
        lambda ids: {"filter": {"article_id": {"$in": ids}}}
    """

    resource_id_key: str = "resource_id"
    """
    Metadata key holding each document's resource ID. Results whose ID isn't in the
    LookupResources set are dropped, so use the key filter_factory filters on.
    """

    subject_id: str | None = None
    """Default user ID; config["configurable"]["subject_id"] overrides it per call."""

    spicedb_endpoint: str = "localhost:50051"
    """SpiceDB server address."""

    spicedb_token: SecretStr = SecretStr("somerandomkeyhere")
    """Pre-shared key for SpiceDB authentication."""

    resource_type: str = "document"
    """SpiceDB resource type (e.g., 'document', 'article')."""

    subject_type: str = "user"
    """SpiceDB subject type (e.g., 'user')."""

    permission: str = "view"
    """Permission to check (e.g., 'view', 'edit')."""

    use_tls: bool = False
    """Whether to use TLS for SpiceDB connection."""

    k: int = 4
    """Number of documents to retrieve from the vector store."""

    consistency: ConsistencyMode = "minimize_latency"
    """SpiceDB read consistency: "minimize_latency", "at_least_as_fresh" or "fully_consistent"."""

    timeout: float | None = None
    """Seconds each SpiceDB request may take; None (default) waits indefinitely."""

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    """Tries per SpiceDB request for failures that usually pass on their own; 1 turns retries off."""

    _authorizer: SpiceDBAuthorizer | None = None
    """Internal SpiceDB authorizer instance."""

    def __init__(
        self,
        vector_store: Any,
        filter_factory: Callable[[list[str]], dict[str, Any]],
        subject_id: str | None = None,
        spicedb_endpoint: str = "localhost:50051",
        spicedb_token: str | SecretStr = "somerandomkeyhere",
        resource_type: str = "document",
        subject_type: str = "user",
        permission: str = "view",
        use_tls: bool = False,
        k: int = 4,
        consistency: ConsistencyMode = "minimize_latency",
        resource_id_key: str = "resource_id",
        timeout: float | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        **kwargs: Any,
    ):
        """
        Initialize SpiceDBPreFilterRetriever.

        Args:
            vector_store: The vector store to search (must support asimilarity_search)
            filter_factory: Converts authorized IDs to vector store search_kwargs
            subject_id: Default user ID (can be overridden in config)
            spicedb_endpoint: SpiceDB server address
            spicedb_token: Pre-shared key for SpiceDB authentication
            resource_type: SpiceDB resource type
            subject_type: SpiceDB subject type
            permission: Permission to check
            use_tls: Whether to use TLS for SpiceDB connection
            k: Number of documents to return from vector store
            consistency: "minimize_latency" (default), "at_least_as_fresh" or
                "fully_consistent"; see SpiceDBAuthorizer. Pass the ZedToken per call in
                config["configurable"]["zedtoken"] or the LangGraph run's context.
            resource_id_key: Metadata key holding each document's resource ID; results
                whose ID LookupResources didn't return are dropped
            timeout: Seconds each SpiceDB request may take; None (default) waits indefinitely
            max_attempts: Tries per SpiceDB request when it fails in a way that usually passes on
                its own, such as a SpiceDB restart; 1 turns retries off. See SpiceDBAuthorizer
        """
        reject_constructor_zedtoken(type(self).__name__, kwargs)
        super().__init__(
            vector_store=vector_store,
            filter_factory=filter_factory,
            subject_id=subject_id,
            spicedb_endpoint=spicedb_endpoint,
            spicedb_token=spicedb_token,
            resource_type=resource_type,
            subject_type=subject_type,
            permission=permission,
            use_tls=use_tls,
            k=k,
            consistency=consistency,
            resource_id_key=resource_id_key,
            timeout=timeout,
            max_attempts=max_attempts,
            **kwargs,
        )

        self._authorizer = SpiceDBAuthorizer(
            spicedb_endpoint=self.spicedb_endpoint,
            spicedb_token=self.spicedb_token,
            resource_type=self.resource_type,
            subject_type=self.subject_type,
            permission=self.permission,
            use_tls=self.use_tls,
            consistency=self.consistency,
            timeout=self.timeout,
            max_attempts=self.max_attempts,
        )

    def invoke(
        self, input: str, config: RunnableConfig | None = None, **kwargs: Any
    ) -> list[Document]:
        """Retrieve the documents the user from config (or the constructor) may see."""
        return super().invoke(input, config, **self._per_call(config, kwargs))

    async def ainvoke(
        self, input: str, config: RunnableConfig | None = None, **kwargs: Any
    ) -> list[Document]:
        """Retrieve the documents the user from config (or the constructor) may see."""
        return await super().ainvoke(input, config, **self._per_call(config, kwargs))

    def with_config(
        self,
        config: RunnableConfig | None = None,
        *,
        subject_id: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        """
        Bind config to this retriever, like any Runnable.

        with_config(subject_id="alice") still works but is deprecated; use
        with_config(configurable={"subject_id": "alice"}).
        """
        if isinstance(config, str):
            # 0.2 took subject_id as the first argument
            config, subject_id = None, config
        if subject_id is not None:
            kwargs = move_subject_id_into_configurable(config, subject_id, kwargs)
        return super().with_config(config, **kwargs)

    def _per_call(self, config: RunnableConfig | None, kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        This call's subject and ZedToken, passed on to the retrieval methods: the user
        LangGraph Server authenticated, else the run's context, else configurable, else
        the constructor. Keyword arguments to invoke win, except over the authenticated user.
        """
        config = ensure_config(config)
        values = {
            "subject_id": subject_id_from(config, self.subject_id),
            "zedtoken": zedtoken_from(config),
            **kwargs,
        }
        if identity := authenticated_identity(config):
            values["subject_id"] = identity
        return values

    def _require_subject_id(self, subject_id: str | None) -> str:
        subject_id = subject_id or self.subject_id
        if not subject_id:
            raise ValueError(
                "subject_id must be provided in config, in the LangGraph run's context, "
                "or in the constructor. Example: config={'configurable': {'subject_id': 'alice'}}"
            )
        return subject_id

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        subject_id: str | None = None,
        zedtoken: Any = None,
    ) -> list[Document]:
        """Pre-filter then retrieve documents, synchronously."""
        authorized_ids = self._authorizer.lookup_resources_sync(
            subject_id=self._require_subject_id(subject_id),
            zedtoken=zedtoken,
        )

        if not authorized_ids:
            return []

        search_kwargs = self.filter_factory(authorized_ids)
        docs = self.vector_store.similarity_search(query, k=self.k, **search_kwargs)
        return _keep_authorized_documents(docs, authorized_ids, self.resource_id_key)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        subject_id: str | None = None,
        zedtoken: Any = None,
    ) -> list[Document]:
        """
        Pre-filter then retrieve documents.

        1. LookupResources → authorized_ids
        2. filter_factory(authorized_ids) → search_kwargs
        3. vector_store.asimilarity_search(query, k, **search_kwargs) → docs
        """
        authorized_ids = await self._authorizer.lookup_resources(
            subject_id=self._require_subject_id(subject_id),
            zedtoken=zedtoken,
        )

        if not authorized_ids:
            return []

        search_kwargs = self.filter_factory(authorized_ids)
        docs = await self.vector_store.asimilarity_search(query, k=self.k, **search_kwargs)
        return _keep_authorized_documents(docs, authorized_ids, self.resource_id_key)
