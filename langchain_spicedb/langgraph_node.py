"""
LangGraph node wrapper for SpiceDB authorization.

This module provides functions to create LangGraph-compatible nodes
for SpiceDB authorization that can be added to state graphs.
"""

from collections.abc import Callable
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from pydantic import SecretStr

from ._config import subject_id_from, zedtoken_from
from .core import (
    _FRESHER_THAN_ANY_TOKEN,
    DEFAULT_MAX_ATTEMPTS,
    ConsistencyMode,
    SpiceDBAuthorizer,
    _keep_authorized_documents,
    _token_string,
)

_WHERE_THE_USER_GOES = (
    "Pass the user in the run's context, e.g. app.invoke(state, context={'subject_id': "
    "'alice'}), or in config={'configurable': {'subject_id': 'alice'}}. On LangGraph Server, "
    "the user your auth handler authenticated is used."
)


def _subject_id(state: dict[str, Any], config: RunnableConfig | None) -> str:
    """
    The user to check, from the authenticated LangGraph user, the run's context or
    configurable. Never from state: other nodes write it, and so do API callers on
    LangGraph Server, so whoever controls it could check as anyone.
    """
    subject_id = subject_id_from(config)
    if subject_id:
        return subject_id
    if state.get("subject_id"):
        raise ValueError(
            "subject_id is no longer read from graph state, which other nodes and API "
            f"callers can write. {_WHERE_THE_USER_GOES}"
        )
    raise ValueError(f"No subject_id for this run. {_WHERE_THE_USER_GOES}")


def _reject_auth_config(state: dict[str, Any]) -> None:
    """auth_config used to change what was checked; anything that writes state could weaken it."""
    if state.get("auth_config"):
        raise ValueError(
            "auth_config in graph state is no longer supported, because anything that writes "
            "state could change the permission, resource type or subject type being checked. "
            "Set them when you build the node, and use one node per kind of check."
        )


def _zedtoken(state: dict[str, Any], key: str, config: RunnableConfig | None) -> Any:
    """
    The ZedToken to read at, from state, where a write earlier in the run leaves it, or
    from the run's context or configurable, where the app passes it.

    When the two differ, either could be newer: a node may have written since the run
    started, or a checkpointer may have kept the state one from an earlier turn. Tokens
    can't be compared, so the read is fully consistent, which is fresher than both.
    """
    in_state, in_run = _token_string(state.get(key)), _token_string(zedtoken_from(config))
    if in_state and in_run and in_state != in_run:
        return _FRESHER_THAN_ANY_TOKEN
    return in_state or in_run


class RAGAuthState(TypedDict, total=False):
    """
    Example TypedDict for LangGraph state with SpiceDB authorization.

    You can use this directly or extend it for your own state. Nodes read the user from
    the run's context or config, which graph nodes can't change, never from state.

    Example:
        >>> from langgraph.graph import StateGraph
        >>> from langchain_spicedb import RAGAuthState
        >>>
        >>> graph = StateGraph(RAGAuthState)
        >>> # ... add nodes and edges

    Or extend it:
        >>> class MyCustomState(RAGAuthState):
        ...     custom_field: str
        ...     another_field: int
    """

    # Input fields
    retrieved_documents: list[Any]

    # Optional ZedToken from the last relationship write; checks read at least this fresh
    zedtoken: str

    # Output fields (set by authorization node)
    authorized_documents: list[Any]
    auth_results: dict[str, Any]

    # Common RAG fields (optional)
    question: str
    context: str
    answer: str

    # 0.2 read these and the nodes now reject them. They're declared because LangGraph
    # drops input keys a state doesn't declare, and the nodes couldn't see them to say so.
    subject_id: str
    auth_config: dict[str, Any]


def create_check_permissions_node(
    spicedb_endpoint: str = "localhost:50051",
    spicedb_token: str | SecretStr = "somerandomkeyhere",
    resource_type: str = "document",
    subject_type: str = "user",
    permission: str = "view",
    resource_id_key: str = "resource_id",
    use_tls: bool = False,
    consistency: ConsistencyMode = "minimize_latency",
    timeout: float | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
):
    """
    Create a LangGraph node for SpiceDB authorization.

    This function returns an async function that can be added as a node
    to a LangGraph StateGraph.

    Args:
        spicedb_endpoint: SpiceDB server address
        spicedb_token: Pre-shared key for SpiceDB authentication
        resource_type: SpiceDB resource type
        subject_type: SpiceDB subject type
        permission: Permission to check
        resource_id_key: Key in document metadata containing resource ID
        use_tls: Whether to use TLS for SpiceDB connection
        consistency: "minimize_latency" (default), "at_least_as_fresh" or
            "fully_consistent"; see SpiceDBAuthorizer
        timeout: Seconds each SpiceDB request may take; None (default) waits indefinitely
        max_attempts: Tries per SpiceDB request when it fails in a way that usually passes on its
            own, such as a SpiceDB restart; 1 turns retries off. See SpiceDBAuthorizer

    Returns:
        Async function that can be used as a LangGraph node

    Example:
        >>> from langgraph.graph import StateGraph
        >>> from langchain_spicedb import create_check_permissions_node
        >>>
        >>> graph = StateGraph(MyState)
        >>> graph.add_node("authorize", create_check_permissions_node(
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ...     resource_type="article",
        ... ))
        >>> graph.add_edge("retrieve", "authorize")
        >>> graph.add_edge("authorize", "generate")
    """
    authorizer = SpiceDBAuthorizer(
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

    async def authorization_node(
        state: dict[str, Any], config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        """
        LangGraph node that filters documents based on SpiceDB permissions.

        The user comes from the user LangGraph Server authenticated, the run's context
        (context={"subject_id": ...}) or config["configurable"]["subject_id"].

        Expected state keys:
            - retrieved_documents: List of documents to filter

        Optional state keys:
            - zedtoken: Read data at least as fresh as this ZedToken (else the run's
              context or configurable is used; if they hold a different one, the read
              is fully consistent)

        Returns updated state with:
            - authorized_documents: Filtered documents
            - auth_results: Authorization metrics
        """
        _reject_auth_config(state)
        result = await authorizer.filter_documents(
            documents=state.get("retrieved_documents", []),
            subject_id=_subject_id(state, config),
            zedtoken=_zedtoken(state, "zedtoken", config),
        )

        # Update state
        return {
            "authorized_documents": result.authorized_documents,
            "auth_results": result.to_dict(),
        }

    return authorization_node


class AuthorizationNode:
    """
    Reusable class-based LangGraph node for SpiceDB authorization.

    This provides more flexibility than the function-based approach,
    allowing you to configure and reuse the node across multiple graphs.

    Example:
        >>> auth_node = AuthorizationNode(
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ...     resource_type="article",
        ... )
        >>>
        >>> graph = StateGraph(MyState)
        >>> graph.add_node("authorize", auth_node)
        >>> # Reuse in another graph
        >>> graph2 = StateGraph(MyState)
        >>> graph2.add_node("authorize", auth_node)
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
        state_keys: dict[str, str] | None = None,
        consistency: ConsistencyMode = "minimize_latency",
        timeout: float | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ):
        """
        Initialize authorization node.

        Args:
            spicedb_endpoint: SpiceDB server address
            spicedb_token: Pre-shared key for SpiceDB authentication
            resource_type: SpiceDB resource type
            subject_type: SpiceDB subject type
            permission: Permission to check
            resource_id_key: Key in document metadata containing resource ID
            use_tls: Whether to use TLS for SpiceDB connection
            state_keys: Custom state key mappings (e.g., {"documents": "docs"}) for
                documents, zedtoken, authorized_documents and auth_results
            consistency: "minimize_latency" (default), "at_least_as_fresh" or
                "fully_consistent"; see SpiceDBAuthorizer
            timeout: Seconds each SpiceDB request may take; None (default) waits indefinitely
            max_attempts: Tries per SpiceDB request when it fails in a way that usually passes on
                its own, such as a SpiceDB restart; 1 turns retries off. See SpiceDBAuthorizer
        """
        if "subject_id" in (state_keys or {}):
            raise ValueError(
                "state_keys['subject_id'] is no longer supported: nodes don't read the user "
                f"from graph state. {_WHERE_THE_USER_GOES}"
            )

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

        # State key mappings
        default_keys = {
            "documents": "retrieved_documents",
            "zedtoken": "zedtoken",
            "authorized_documents": "authorized_documents",
            "auth_results": "auth_results",
        }
        self.state_keys = {**default_keys, **(state_keys or {})}

    async def __call__(
        self, state: dict[str, Any], config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        """
        Process state through authorization.

        Args:
            state: LangGraph state dict
            config: The run's config, which LangGraph passes in; the user comes from the
                authenticated LangGraph user, the run's context or its configurable

        Returns:
            Updated state with authorized documents and metrics
        """
        _reject_auth_config(state)
        result = await self.authorizer.filter_documents(
            documents=state.get(self.state_keys["documents"], []),
            subject_id=_subject_id(state, config),
            zedtoken=_zedtoken(state, self.state_keys["zedtoken"], config),
        )

        # Update state with custom keys
        auth_docs_key = self.state_keys["authorized_documents"]
        auth_results_key = self.state_keys["auth_results"]

        return {
            auth_docs_key: result.authorized_documents,
            auth_results_key: result.to_dict(),
        }


def create_lookup_resources_node(
    vector_store: Any,
    filter_factory: Callable[[list[str]], dict[str, Any]],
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
):
    """
    Create a LangGraph node for pre-filter authorization via LookupResources.

    Unlike create_check_permissions_node (which post-filters after a separate retrieval step),
    this node performs retrieval and authorization in one step: it calls SpiceDB's
    LookupResources first, then runs a filtered vector store search so no
    unauthorized documents are ever fetched. Results whose resource_id_key metadata
    isn't one of the authorized IDs are dropped, so a filter the vector store ignores
    can't return documents the subject may not see.

    Args:
        vector_store: Vector store that supports asimilarity_search
        filter_factory: Converts authorized IDs to vector store search_kwargs.
            Example: lambda ids: {"filter": {"article_id": {"$in": ids}}}
            The returned dict must not contain 'k' or 'query' as keys — those
            are passed separately and will cause a TypeError if duplicated.
        spicedb_endpoint: SpiceDB server address
        spicedb_token: Pre-shared key for SpiceDB authentication
        resource_type: SpiceDB resource type
        subject_type: SpiceDB subject type
        permission: Permission to check
        use_tls: Whether to use TLS for SpiceDB connection
        k: Number of documents to return from the vector store
        consistency: "minimize_latency" (default), "at_least_as_fresh" or
            "fully_consistent"; see SpiceDBAuthorizer
        resource_id_key: Metadata key holding each document's resource ID (use the key
            filter_factory filters on)
        timeout: Seconds each SpiceDB request may take; None (default) waits indefinitely
        max_attempts: Tries per SpiceDB request when it fails in a way that usually passes on its
            own, such as a SpiceDB restart; 1 turns retries off. See SpiceDBAuthorizer

    Returns:
        Async function usable as a LangGraph node

    The user comes from the user LangGraph Server authenticated, the run's context
    (context={"subject_id": ...}) or config["configurable"]["subject_id"].

    Expected state keys:
        - question (str, required): Query string for the vector store search
        - zedtoken (str, optional): Read data at least as fresh as this ZedToken (else
          the run's context or configurable is used; if they hold a different one, the
          read is fully consistent)

    Returns state update with:
        - authorized_documents: Documents the subject is authorized to see
        - auth_results: {"looked_up_at": ZedToken of the revision SpiceDB used, or None
          if it found nothing}

    Example:
        >>> graph.add_node("retrieve_authorized", create_lookup_resources_node(
        ...     vector_store=vector_store,
        ...     filter_factory=lambda ids: {"filter": {"article_id": {"$in": ids}}},
        ...     resource_id_key="article_id",
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ...     resource_type="article",
        ... ))
        >>> graph.add_edge("retrieve_authorized", "generate")
    """
    authorizer = SpiceDBAuthorizer(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        resource_type=resource_type,
        subject_type=subject_type,
        permission=permission,
        use_tls=use_tls,
        consistency=consistency,
        timeout=timeout,
        max_attempts=max_attempts,
    )

    async def pre_filter_auth_node(
        state: dict[str, Any], config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        subject_id = _subject_id(state, config)

        question = state.get("question")
        if not question:
            raise ValueError("question must be present in state")

        looked_up = await authorizer.lookup(
            subject_id=subject_id, zedtoken=_zedtoken(state, "zedtoken", config)
        )
        auth_results = {"looked_up_at": looked_up.looked_up_at}

        if not looked_up.resource_ids:
            return {"authorized_documents": [], "auth_results": auth_results}

        search_kwargs = filter_factory(looked_up.resource_ids)
        docs = await vector_store.asimilarity_search(question, k=k, **search_kwargs)

        return {
            "authorized_documents": _keep_authorized_documents(
                docs, looked_up.resource_ids, resource_id_key
            ),
            "auth_results": auth_results,
        }

    return pre_filter_auth_node
