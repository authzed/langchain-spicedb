"""
SpiceDBPreFilterRetriever Example - Pre-filter Authorization RAG Pipeline

Pre-filter approach:
  1. Ask SpiceDB which article IDs the user can access (LookupResources)
  2. Pass those IDs to the vector store as a filter
  3. Retrieve only semantically relevant documents the user is authorized to see

Contrast with post-filter (SpiceDBAuthFilter):
  Post-filter: fetch top-k docs → check each with SpiceDB → drop unauthorized
  Pre-filter:  get authorized IDs → search only within those IDs → no wasted fetches

Schema and test data are written automatically at startup.
"""

import asyncio
import os
import re

import grpc
from authzed.api.v1 import (
    Client,
    DeleteRelationshipsRequest,
    ObjectReference,
    ReadSchemaRequest,
    Relationship,
    RelationshipFilter,
    RelationshipUpdate,
    SubjectReference,
    WriteRelationshipsRequest,
    WriteSchemaRequest,
)
from dotenv import load_dotenv
from grpcutil import bearer_token_credentials, insecure_bearer_token_credentials
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from langchain_spicedb import SpiceDBPreFilterRetriever

load_dotenv()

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
    ("article", "123", "viewer", "user", "alice"),
    ("article", "456", "editor", "user", "alice"),
    ("article", "456", "deleter", "user", "tim"),
    ("article", "789", "viewer", "user", "alice"),
    ("article", "101", "viewer", "user", "alice"),
]

SAMPLE_DOCS = [
    Document(
        page_content="Python is a high-level programming language known for its simplicity.",
        metadata={"resource_id": "123"},
    ),
    Document(
        page_content="JavaScript is primarily used for web development and runs in browsers.",
        metadata={"resource_id": "456"},
    ),
    Document(
        page_content="Machine learning enables computers to learn patterns from data.",
        metadata={"resource_id": "789"},
    ),
    Document(
        page_content="SpiceDB is an authorization database based on Google Zanzibar.",
        metadata={"resource_id": "101"},
    ),
]


async def stop_unless_spicedb_is_ours(client: Client, endpoint: str) -> None:
    """
    Stop before changing a SpiceDB that holds more than the examples' data. This example
    replaces the schema and deletes every article relationship, so it only runs on a
    SpiceDB with no schema, or one that defines nothing but user and article.
    """
    try:
        schema = (await client.ReadSchema(ReadSchemaRequest())).schema_text
    except grpc.RpcError as error:
        if error.code() == grpc.StatusCode.NOT_FOUND:  # no schema written yet
            return
        raise
    found = re.findall(r"^\s*(?:definition|caveat)\s+([\w/]+)", schema, re.MULTILINE)
    others = sorted(set(found) - {"user", "article"})
    if others:
        raise SystemExit(
            f"Stopped: the SpiceDB at {endpoint} defines {', '.join(others)}, which the "
            "examples don't use. They replace the schema and delete every article "
            "relationship, so they only run on an empty SpiceDB or one they set up. Start "
            "one just for them:\n\n"
            "  docker run --rm -p 50052:50051 authzed/spicedb serve "
            '--grpc-preshared-key "somerandomkeyhere"\n\n'
            "then set SPICEDB_ENDPOINT=localhost:50052."
        )


async def setup_spicedb(endpoint: str, token: str, use_tls: bool = False) -> str:
    """
    Write schema and seed relationships so the example is self-contained.

    Returns the write's ZedToken. Reads that pass it see these relationships;
    without it, SpiceDB may answer from data a few seconds old.
    """
    creds = bearer_token_credentials(token) if use_tls else insecure_bearer_token_credentials(token)
    client = Client(endpoint, creds)
    await stop_unless_spicedb_is_ours(client, endpoint)
    await client.WriteSchema(WriteSchemaRequest(schema=SCHEMA))

    # Clear all existing article relationships so this example starts from a known state
    await client.DeleteRelationships(
        DeleteRelationshipsRequest(relationship_filter=RelationshipFilter(resource_type="article"))
    )

    updates = []
    for res_type, res_id, relation, sub_type, sub_id in RELATIONSHIPS:
        updates.append(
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
        )
    response = await client.WriteRelationships(WriteRelationshipsRequest(updates=updates))
    print("✓ SpiceDB schema and relationships written")
    print()
    return response.written_at.token


class MockVectorStore:
    """
    In-memory vector store for demonstration.

    Accepts Pinecone-style metadata filters:
        {"resource_id": {"$in": ["123", "456"]}}

    In production, replace with Pinecone, Chroma, FAISS, Weaviate, etc.
    """

    def __init__(self, docs: list):
        self._docs = {d.metadata["resource_id"]: d for d in docs}

    async def asimilarity_search(
        self, query: str, k: int = 4, filter: dict | None = None, **kwargs
    ) -> list:
        if filter and "resource_id" in filter:
            allowed_ids = set(filter["resource_id"]["$in"])
            print(f"  → Pre-filter applied: searching only article IDs {sorted(allowed_ids)}")
            candidates = [d for aid, d in self._docs.items() if aid in allowed_ids]
        else:
            print(f"  → No filter: searching all {len(self._docs)} articles")
            candidates = list(self._docs.values())

        query_words = set(query.lower().split())

        def score(doc):
            return len(query_words & set(doc.page_content.lower().split()))

        return sorted(candidates, key=score, reverse=True)[:k]


def chat_model():
    """
    The chat model LLM_MODEL names, such as "anthropic:claude-sonnet-5-5" or
    "openai:<model>", or None if it isn't set. Needs the `langchain` package, the
    provider's integration (langchain-anthropic, langchain-openai, ...) and its API key.
    """
    model = os.getenv("LLM_MODEL")
    if not model:
        return None
    from langchain.chat_models import init_chat_model

    # Provider defaults for everything else: some models reject a non-default temperature
    return init_chat_model(model)


async def demo_without_llm():
    """Show pre-filter retrieval for multiple users without calling an LLM."""
    print("=" * 80)
    print("SpiceDBPreFilterRetriever Demo - Document Pre-filtering")
    print("=" * 80)
    print()

    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")
    use_tls = os.getenv("SPICEDB_TLS", "false").lower() == "true"

    zedtoken = await setup_spicedb(spicedb_endpoint, spicedb_token, use_tls)

    vector_store = MockVectorStore(SAMPLE_DOCS)

    print(f"Corpus: {len(SAMPLE_DOCS)} articles")
    print("  article 123: Python")
    print("  article 456: JavaScript")
    print("  article 789: Machine Learning")
    print("  article 101: SpiceDB")
    print()
    print("Permissions:")
    print("  tim   can view: 123, 456")
    print("  alice can view: 123, 456, 789, 101")
    print()

    # One retriever serves every user; the user comes from config on each call
    retriever = SpiceDBPreFilterRetriever(
        vector_store=vector_store,
        filter_factory=lambda ids: {"filter": {"resource_id": {"$in": ids}}},
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        resource_type="article",
        subject_type="user",
        permission="view",
        use_tls=use_tls,
    )

    for user, query in [
        ("tim", "What programming languages are mentioned?"),
        ("alice", "Tell me about authorization databases"),
    ]:
        print("-" * 60)
        print(f'User: {user}  |  Query: "{query}"')
        # The ZedToken makes the lookup see the relationships written above
        docs = await retriever.ainvoke(
            query, config={"configurable": {"subject_id": user, "zedtoken": zedtoken}}
        )
        print(f"  Retrieved {len(docs)} document(s):")
        for doc in docs:
            aid = doc.metadata["resource_id"]
            print(f"    ✓ article {aid}: {doc.page_content}")
        print()


async def main():
    """Full RAG pipeline with answer generation."""
    print("=" * 80)
    print("SpiceDBPreFilterRetriever Example - Authorization-Aware RAG")
    print("=" * 80)
    print()

    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")
    use_tls = os.getenv("SPICEDB_TLS", "false").lower() == "true"

    zedtoken = await setup_spicedb(spicedb_endpoint, spicedb_token, use_tls)

    vector_store = MockVectorStore(SAMPLE_DOCS)

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    llm = chat_model()

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Answer the question based only on the provided context. "
                    "If the context doesn't contain enough information, say so."
                ),
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    # One retriever serves every user; the user comes from config on each call
    retriever = SpiceDBPreFilterRetriever(
        vector_store=vector_store,
        filter_factory=lambda ids: {"filter": {"resource_id": {"$in": ids}}},
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        resource_type="article",
        subject_type="user",
        permission="view",
        use_tls=use_tls,
    )

    chain = (
        RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    for user, query in [
        ("tim", "What programming languages are available?"),
        ("alice", "Tell me about SpiceDB and authorization"),
    ]:
        print()
        print("-" * 80)
        print(f'User: {user}  |  Query: "{query}"')
        print("-" * 80)

        # The ZedToken makes the lookup see the relationships written above
        answer = await chain.ainvoke(
            query, config={"configurable": {"subject_id": user, "zedtoken": zedtoken}}
        )
        print(f"\nAnswer:\n{answer}")
        print()


if __name__ == "__main__":
    print()
    print("Prerequisites:")
    print("1. SpiceDB running on localhost:50051 (or set SPICEDB_ENDPOINT)")
    print("2. Set SPICEDB_TOKEN environment variable")
    print("3. Optional: LLM_MODEL (e.g. anthropic:claude-sonnet-5-5) plus that provider's key")
    print()
    print("Schema and test data are written automatically at startup.")
    print()
    if os.getenv("LLM_MODEL"):
        asyncio.run(main())
    else:
        asyncio.run(demo_without_llm())
