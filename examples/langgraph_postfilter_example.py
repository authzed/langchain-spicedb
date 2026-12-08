"""
LangGraph Authorization Example - Inspecting and Running an Authorized RAG Graph

This example builds a LangGraph workflow with SpiceDB authorization, inspects
its structure, and runs it live against a real SpiceDB instance.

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
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from langchain_spicedb import RAGAuthState, create_check_permissions_node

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
    ("article", "123", "viewer", "user", "alice"),
    ("article", "101", "viewer", "user", "alice"),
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


# Mock retriever for demonstration
sample_docs = [
    Document(
        page_content="Python is a high-level programming language.",
        metadata={"resource_id": "123", "topic": "python"},
    ),
    Document(
        page_content="JavaScript is used for web development.",
        metadata={"resource_id": "456", "topic": "javascript"},
    ),
    Document(
        page_content="SpiceDB is an authorization database.",
        metadata={"resource_id": "101", "topic": "authorization"},
    ),
]


def retrieve_node(state: RAGAuthState) -> dict:
    """Retrieve documents from vector store"""
    print(f"📥 [retrieve_node] Retrieving documents for: {state['question']}")
    return {"retrieved_documents": sample_docs}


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


async def generate_node(state: RAGAuthState) -> dict:
    """Generate answer from authorized documents"""
    docs = state["authorized_documents"]
    print(f"🤖 [generate_node] Generating answer from {len(docs)} authorized docs")

    context = "\n\n".join(doc.page_content for doc in docs)

    llm = chat_model()
    if llm:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Answer the question using only the provided context. Be concise."),
                ("human", "Question: {question}\n\nContext:\n{context}"),
            ]
        )
        messages = prompt.format_messages(question=state["question"], context=context)
        response = await llm.ainvoke(messages)
        answer = response.content
    else:
        answer = (
            f"[LLM_MODEL not set: showing the authorized context instead]\n\n"
            f"Question: {state['question']}\n\n"
            f"Authorized documents ({len(docs)}):\n{context}"
        )

    return {"answer": answer}


async def main():
    print("=" * 80)
    print("LangGraph Visualization & Inspection Example")
    print("=" * 80)
    print()

    # Configuration
    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")
    use_tls = os.getenv("SPICEDB_TLS", "false").lower() == "true"
    subject_id = os.getenv("SUBJECT_ID", "alice")

    zedtoken = await setup_spicedb(spicedb_endpoint, spicedb_token, use_tls)

    # =========================================================================
    # BUILD THE GRAPH
    # =========================================================================

    graph = StateGraph(RAGAuthState)

    # Add nodes
    graph.add_node("retrieve", retrieve_node)
    graph.add_node(
        "authorize",
        create_check_permissions_node(
            spicedb_endpoint=spicedb_endpoint,
            spicedb_token=spicedb_token,
            resource_type="article",
        ),
    )
    graph.add_node("generate", generate_node)

    # Add edges
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "authorize")
    graph.add_edge("authorize", "generate")
    graph.add_edge("generate", END)

    # Compile
    app = graph.compile()

    print("✅ Graph compiled successfully!")
    print()

    # =========================================================================
    # METHOD 1: Inspect Graph Structure
    # =========================================================================

    print("METHOD 1: Inspect Graph Nodes")
    print("-" * 80)

    # Get all nodes in the graph
    nodes = list(graph.nodes.keys())
    print(f"Total nodes in graph: {len(nodes)}")
    print(f"Node names: {nodes}")
    print()

    # Check if authorization node exists
    if "authorize" in nodes:
        print("✅ Authorization node EXISTS in the graph")
    else:
        print("❌ Authorization node NOT FOUND")
    print()

    # =========================================================================
    # METHOD 2: Inspect Graph Edges (Flow)
    # =========================================================================

    print("METHOD 2: Inspect Graph Edges (Execution Flow)")
    print("-" * 80)

    # Show the execution flow
    edges = graph.edges
    print("Execution flow:")
    if isinstance(edges, set):
        # Sort edges in execution order (topological sort approximation)
        # Order nodes by their position in the flow
        node_order = {"__start__": 0, "retrieve": 1, "authorize": 2, "generate": 3, "__end__": 4}
        sorted_edges = sorted(
            edges, key=lambda e: (node_order.get(e[0], 999), node_order.get(e[1], 999))
        )
        for edge in sorted_edges:
            print(f"  {edge[0]} → {edge[1]}")
    elif isinstance(edges, dict):
        # edges is a dict {source: target(s)}
        for source, targets in edges.items():
            if isinstance(targets, list):
                for target in targets:
                    print(f"  {source} → {target}")
            else:
                print(f"  {source} → {targets}")
    else:
        print(f"  Edges: {edges}")
    print()

    # Run the graph
    result = await app.ainvoke(
        {
            "question": "What is Python?",
            # The ZedToken makes the checks see the relationships written above
            "zedtoken": zedtoken,
        },
        # The user goes in the run's context, which graph nodes can't change
        context={"subject_id": subject_id},
    )

    print()
    print("Execution trace:")
    print(
        f"  1. retrieve_node    → retrieved_documents: {len(result.get('retrieved_documents', []))} docs"
    )
    print(
        f"  2. authorize_node   → authorized_documents: {len(result.get('authorized_documents', []))} docs"
    )
    answer_preview = result.get("answer", "N/A")
    print(f"  3. generate_node    → answer: {answer_preview}")
    print()

    # =========================================================================
    # METHOD 3: Inspect Authorization Metrics
    # =========================================================================

    print("METHOD 3: Inspect Authorization Metrics")
    print("-" * 80)

    if "auth_results" in result:
        auth_metrics = result["auth_results"]
        print(f"  Total retrieved:     {auth_metrics['total_retrieved']}")
        print(f"  Total authorized:    {auth_metrics['total_authorized']}")
        print(f"  Authorization rate:  {auth_metrics['authorization_rate']:.1%}")
        print(f"  Check latency:       {auth_metrics['check_latency_ms']:.2f}ms")
        print(f"  Denied resource IDs: {auth_metrics['denied_resource_ids']}")
        print()
        print("✅ Authorization node executed successfully!")
    else:
        print("❌ No authorization metrics found (node may not have executed)")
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

    asyncio.run(main())
