"""
SpiceDB RAG Authorization

Authorization library for RAG pipelines using SpiceDB.
Designed for LangChain and LangGraph integrations with support for any vector store
(Pinecone, FAISS, Weaviate, etc.).

Example (LangChain):
    >>> from langchain_spicedb import SpiceDBAuthFilter
    >>>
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
    >>> chain = retriever | auth | prompt | llm
    >>> await chain.ainvoke("question", config={"configurable": {"subject_id": "alice"}})

Example (LangGraph):
    >>> from langchain_spicedb import create_check_permissions_node
    >>>
    >>> graph = StateGraph(MyState)
    >>> graph.add_node("authorize", create_check_permissions_node(
    ...     spicedb_endpoint="localhost:50051",
    ...     spicedb_token="somerandomkeyhere",
    ...     subject_type="user",
    ...     resource_type="article",
    ...     resource_id_key="article_id",
    ...     permission="view",
    ... ))
"""

from importlib.metadata import PackageNotFoundError, version

from .core import MissingZedTokenError, PermissionCheckError, ZedTokenError
from .langchain_runnable import SpiceDBAuthFilter
from .langgraph_node import (
    AuthorizationNode,
    RAGAuthState,
    create_check_permissions_node,
    create_lookup_resources_node,
)
from .retrievers import SpiceDBPreFilterRetriever
from .tools import SpiceDBBulkPermissionTool, SpiceDBPermissionTool

try:
    # The release workflow sets the version in pyproject.toml from the git tag
    __version__ = version("langchain-spicedb")
except PackageNotFoundError:  # a source checkout that was never installed
    __version__ = "0.0.0"

__all__ = [
    "AuthorizationNode",
    "MissingZedTokenError",
    "PermissionCheckError",
    "RAGAuthState",
    "SpiceDBAuthFilter",
    "SpiceDBBulkPermissionTool",
    "SpiceDBPermissionTool",
    "SpiceDBPreFilterRetriever",
    "ZedTokenError",
    "create_check_permissions_node",
    "create_lookup_resources_node",
]
