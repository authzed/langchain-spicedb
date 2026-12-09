"""
SpiceDBAuthFilter Example - Post-filter Authorization RAG Pipeline

This example demonstrates how to use SpiceDBAuthFilter in a LangChain chain.
SpiceDBAuthFilter sits between a retriever and the rest of the chain,
filtering documents based on SpiceDB permissions.

The filter is reusable across users — pass subject_id at call time via config.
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

from langchain_spicedb import SpiceDBAuthFilter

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

    Returns the write's ZedToken. Checks that pass it see these relationships;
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
    response = await client.WriteRelationships(WriteRelationshipsRequest(updates=updates))
    print("✓ SpiceDB schema and relationships written")
    print()
    return response.written_at.token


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


async def main():
    print("=" * 80)
    print("SpiceDBAuthFilter Example - Authorization-Aware RAG")
    print("=" * 80)
    print()

    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")
    use_tls = os.getenv("SPICEDB_TLS", "false").lower() == "true"

    zedtoken = await setup_spicedb(spicedb_endpoint, spicedb_token, use_tls)

    sample_docs = [
        Document(
            page_content="Python is a high-level programming language known for simplicity.",
            metadata={"resource_id": "123", "topic": "python"},
        ),
        Document(
            page_content="JavaScript is primarily used for web development.",
            metadata={"resource_id": "456", "topic": "javascript"},
        ),
        Document(
            page_content="SpiceDB is an authorization database for managing permissions.",
            metadata={"resource_id": "789", "topic": "authorization"},
        ),
    ]

    async def mock_retriever(query: str):
        print(f"Retrieving documents for query: '{query}'")
        return sample_docs

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    llm = chat_model()

    auth = SpiceDBAuthFilter(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        resource_type="article",
        subject_type="user",
        permission="view",
        use_tls=use_tls,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Answer the question based only on the provided context. "
                    "If you don't have enough information, say so."
                ),
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    # Build chain once, reuse for different users via config
    chain = (
        RunnableParallel(
            {
                "context": RunnableLambda(mock_retriever) | auth | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    for user, query in [
        ("alice", "What programming languages are mentioned?"),
        ("tim", "Tell me about SpiceDB"),
    ]:
        print()
        print("-" * 80)
        print(f"User: {user} | Query: {query}")
        print("-" * 80)

        answer = await chain.ainvoke(
            query,
            # The ZedToken makes the checks see the relationships written above
            config={"configurable": {"subject_id": user, "zedtoken": zedtoken}},
        )
        print(f"\nAnswer:\n{answer}")
        print()


async def demo_without_llm():
    """Run the authorization filter without a chat model, for quick testing."""
    print("=" * 80)
    print("SpiceDBAuthFilter Demo - Document Filtering Only")
    print("=" * 80)
    print()

    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")
    use_tls = os.getenv("SPICEDB_TLS", "false").lower() == "true"

    zedtoken = await setup_spicedb(spicedb_endpoint, spicedb_token, use_tls)

    sample_docs = [
        Document(page_content="Article 1", metadata={"resource_id": "123"}),
        Document(page_content="Article 2", metadata={"resource_id": "456"}),
        Document(page_content="Article 3", metadata={"resource_id": "789"}),
    ]

    auth = SpiceDBAuthFilter(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        resource_type="article",
        subject_type="user",
        permission="view",
        use_tls=use_tls,
    )

    for user in ["alice", "tim", "unauthorized_user"]:
        print(f"User: {user}")
        authorized = await auth.ainvoke(
            sample_docs,
            config={"configurable": {"subject_id": user, "zedtoken": zedtoken}},
        )
        ids = [d.metadata["resource_id"] for d in authorized]
        print(f"  Authorized articles: {ids if ids else 'none'}")
        print()


if __name__ == "__main__":
    print()
    print("Prerequisites:")
    print("1. SpiceDB must be running on localhost:50051 (or set SPICEDB_ENDPOINT)")
    print("2. Set SPICEDB_TOKEN environment variable")
    print("3. Optional: LLM_MODEL (e.g. anthropic:claude-sonnet-5-5) plus that provider's key")
    print()
    print("Schema and test data are written automatically at startup.")
    print()
    if os.getenv("LLM_MODEL"):
        asyncio.run(main())
    else:
        asyncio.run(demo_without_llm())
