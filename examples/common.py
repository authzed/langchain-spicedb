"""
What the example scripts share: writing the schema and test data to SpiceDB, and the chat
model LLM_MODEL names. Each script imports this file from its own folder, which Python
finds when you run `python examples/<script>.py`.
"""

import os
import re
from pathlib import Path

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
from grpcutil import bearer_token_credentials, insecure_bearer_token_credentials

# The schema every example writes, kept in schema.zed so `zed schema write` can load it too
SCHEMA = (Path(__file__).parent / "schema.zed").read_text()


async def stop_unless_spicedb_is_ours(client: Client, endpoint: str) -> None:
    """
    Stop before changing a SpiceDB that holds more than the examples' data. The examples
    replace the schema and delete every article relationship, so they only run on a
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


async def setup_spicedb(
    endpoint: str,
    token: str,
    relationships: list[tuple[str, str, str, str, str]],
    use_tls: bool = False,
) -> str:
    """
    Write the schema and an example's relationships, given as (resource type, resource
    ID, relation, subject type, subject ID), so the example is self-contained.

    Returns the write's ZedToken. Reads that pass it see these relationships;
    without it, SpiceDB may answer from data a few seconds old.
    """
    creds = bearer_token_credentials(token) if use_tls else insecure_bearer_token_credentials(token)
    client = Client(endpoint, creds)
    await stop_unless_spicedb_is_ours(client, endpoint)
    await client.WriteSchema(WriteSchemaRequest(schema=SCHEMA))

    # Clear all existing article relationships so the example starts from a known state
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
        for res_type, res_id, relation, sub_type, sub_id in relationships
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
