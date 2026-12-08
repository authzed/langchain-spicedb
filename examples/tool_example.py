"""
SpiceDBPermissionTool Example - Authorization Checks in Agentic Workflows

This example demonstrates how to use SpiceDBPermissionTool to give LangChain agents
the ability to check permissions before performing actions.

The tool allows agents to:
1. Check if a user has specific permissions on resources
2. Make authorization-aware decisions
3. Provide permission-based responses to users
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
from langchain.agents import create_agent

from langchain_spicedb import SpiceDBBulkPermissionTool, SpiceDBPermissionTool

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
    print("SpiceDBPermissionTool Example - Authorization-Aware Agent")
    print("=" * 80)
    print()

    # Configuration
    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")
    use_tls = os.getenv("SPICEDB_TLS", "false").lower() == "true"

    print("Configuration:")
    print(f"  SpiceDB Endpoint: {spicedb_endpoint}")
    print("  Resource Type: article")
    print("  Subject Type: user")
    print()

    zedtoken = await setup_spicedb(spicedb_endpoint, spicedb_token, use_tls)

    # Create SpiceDB permission checking tools
    permission_tool = SpiceDBPermissionTool(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        subject_type="user",
        resource_type="article",
        use_tls=False,
    )

    bulk_permission_tool = SpiceDBBulkPermissionTool(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        subject_type="user",
        resource_type="article",
        use_tls=False,
    )

    # Initialize LLM
    llm = chat_model()

    # Create agent with SpiceDB tools
    tools = [permission_tool, bulk_permission_tool]
    agent = create_agent(
        llm,
        tools,
        system_prompt="""You are a helpful assistant that helps users understand their permissions.

You have access to tools that check permissions in our authorization system (SpiceDB).

When a user asks about accessing resources:
1. Extract ONLY the numeric or alphanumeric ID from the resource reference
   - Example: "article 123" -> use resource_id='123'
   - Example: "articles 123, 456, 789" -> use resource_ids='123,456,789'
   - DO NOT include the resource type in the ID (no 'article-123' or 'article 123')
2. Use the permission tools to check their access
3. Provide clear, helpful responses about what they can and cannot do
4. If they don't have access, politely explain they lack the required permission

Permissions are always checked for the signed-in user. You cannot check
permissions on behalf of anyone else.

Available resource types: article
Available permissions: view, edit, delete
""",
        debug=True,
    )

    print("-" * 80)
    print("Example 1: Checking Single Resource Permission")
    print("-" * 80)
    print()

    # The signed-in user comes from config, never from the prompt, so the
    # model cannot be talked into checking someone else's permissions.
    # The ZedToken makes the checks see the relationships written above.
    as_alice = {"configurable": {"subject_id": "alice", "zedtoken": zedtoken}}

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Can I view article 123?"}]},
        config=as_alice,
    )
    print(f"\nAgent Response:\n{result['messages'][-1].content}")
    print()
    print("=" * 80)
    print()

    print("-" * 80)
    print("Example 2: Checking Multiple Resources")
    print("-" * 80)
    print()

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Which of these articles can I view: 123, 456, 789?",
                }
            ]
        },
        config=as_alice,
    )
    print(f"\nAgent Response:\n{result['messages'][-1].content}")
    print()
    print("=" * 80)
    print()

    print("-" * 80)
    print("Example 3: Different Permission Types")
    print("-" * 80)
    print()

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Can I edit article 101?"}]},
        config=as_alice,
    )
    print(f"\nAgent Response:\n{result['messages'][-1].content}")
    print()
    print("=" * 80)
    print()

    print("-" * 80)
    print("Example 4: Permission-Based Workflow Decision")
    print("-" * 80)
    print()

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "I want to delete article 456. Am I allowed to?",
                }
            ]
        },
        config={"configurable": {"subject_id": "bob", "zedtoken": zedtoken}},
    )
    print(f"\nAgent Response:\n{result['messages'][-1].content}")
    print()
    print("=" * 80)
    print()


async def direct_tool_usage():
    """
    Example showing direct tool usage without an agent
    """
    print("=" * 80)
    print("Direct Tool Usage Example - No Agent Required")
    print("=" * 80)
    print()

    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")

    # Create the permission tool
    permission_tool = SpiceDBPermissionTool(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        subject_type="user",
        resource_type="article",
    )

    print("Checking permissions directly (no LLM needed):")
    print()

    # Direct async check 1
    print("1. Async check - Can tim view article 123?")
    result = await permission_tool.ainvoke(
        {"resource_id": "123", "permission": "view"},
        config={"configurable": {"subject_id": "tim"}},
    )
    print(f"   Result: {result}")
    print()

    # Direct async check 2
    print("2. Async check - Can alice view article 456?")
    result = await permission_tool.ainvoke(
        {"resource_id": "456", "permission": "view"},
        config={"configurable": {"subject_id": "alice"}},
    )
    print(f"   Result: {result}")
    print()

    # Bulk permission check
    bulk_tool = SpiceDBBulkPermissionTool(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        subject_type="user",
        resource_type="article",
    )

    print("3. Bulk check - Which articles can tim view?")
    result = await bulk_tool.ainvoke(
        {"resource_ids": "123,456,789", "permission": "view"},
        config={"configurable": {"subject_id": "tim"}},
    )
    print(f"   Result: {result}")
    print()

    # Conditional logic based on permissions
    print("4. Using permission check in application logic:")
    user = "tim"
    article = "123"
    can_view = await permission_tool.ainvoke(
        {"resource_id": article, "permission": "view"},
        config={"configurable": {"subject_id": user}},
    )

    if can_view == "true":
        print(f"   ✓ User {user} has access to article {article}")
        print("   → Proceeding to show article content...")
    else:
        print(f"   ✗ User {user} does NOT have access to article {article}")
        print("   → Returning 403 Forbidden...")
    print()


async def multi_permission_workflow():
    """
    Example showing a workflow that checks multiple permission types
    """
    print("=" * 80)
    print("Multi-Permission Workflow Example")
    print("=" * 80)
    print()

    spicedb_endpoint = os.getenv("SPICEDB_ENDPOINT", "localhost:50051")
    spicedb_token = os.getenv("SPICEDB_TOKEN", "somerandomkeyhere")

    tool = SpiceDBPermissionTool(
        spicedb_endpoint=spicedb_endpoint,
        spicedb_token=spicedb_token,
        subject_type="user",
        resource_type="article",
    )

    user = "tim"
    article = "123"

    print(f"Checking what user '{user}' can do with article '{article}':")
    print()

    permissions = ["view", "edit", "delete"]
    results = {}

    for permission in permissions:
        result = await tool.ainvoke(
            {"resource_id": article, "permission": permission},
            config={"configurable": {"subject_id": user}},
        )
        results[permission] = result == "true"
        status = "✓" if results[permission] else "✗"
        print(f"  {status} {permission}")

    print()
    print("Summary:")
    allowed = [p for p, allowed in results.items() if allowed]
    if allowed:
        print(f"  User can: {', '.join(allowed)}")
    else:
        print("  User has no permissions on this article")
    print()


if __name__ == "__main__":
    print()
    print("Prerequisites:")
    print("1. SpiceDB running on localhost:50051 (or set SPICEDB_ENDPOINT)")
    print("2. Set SPICEDB_TOKEN environment variable")
    print("3. Set LLM_MODEL (e.g. anthropic:claude-sonnet-5-5) and that provider's API key")
    print()
    print("Schema and test data are written automatically at startup.")
    print()
    print("=" * 80)
    print()

    if os.getenv("LLM_MODEL"):
        asyncio.run(main())
    else:
        print("LLM_MODEL isn't set, and the agent example needs a chat model.")
        print()

    # These work without a model, once a previous run has written the test data
    # asyncio.run(direct_tool_usage())
    # asyncio.run(multi_permission_workflow())
