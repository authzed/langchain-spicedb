# LangGraph guide

There are two ways to put authorization in a graph: add a node that filters what an earlier node retrieved, or replace your retrieve node with one that only fetches what the user may see.

The examples build on the vector store and the `written` response from the [README's quick start](../README.md#quick-start-two-users-one-vector-store), and `llm` stands for any LangChain chat model. Each run passes the user as `context={"subject_id": ...}` and the write's ZedToken in state as `zedtoken`, so the checks see the relationships the quick start just wrote.

## Post-filter: retrieve, then authorize

`create_check_permissions_node` reads `retrieved_documents` and `zedtoken` from state and the user from the run's context. It checks every document in one bulk call and writes back `authorized_documents` and a metrics dict, `auth_results`:

```python
from langgraph.graph import END, StateGraph

from langchain_spicedb import RAGAuthState, create_check_permissions_node


def retrieve(state: RAGAuthState) -> dict:
    return {"retrieved_documents": vector_store.similarity_search(state["question"], k=10)}


def generate(state: RAGAuthState) -> dict:
    context = "\n\n".join(doc.page_content for doc in state["authorized_documents"])
    reply = llm.invoke(
        f"Answer using only this context:\n\n{context}\n\nQuestion: {state['question']}"
    )
    return {"answer": reply.content}


graph = StateGraph(RAGAuthState)
graph.add_node("retrieve", retrieve)
graph.add_node(
    "authorize",
    create_check_permissions_node(
        spicedb_endpoint="localhost:50051",
        spicedb_token="somerandomkeyhere",
        resource_type="article",
        resource_id_key="article_id",
    ),
)
graph.add_node("generate", generate)
graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "authorize")
graph.add_edge("authorize", "generate")
graph.add_edge("generate", END)
app = graph.compile()

result = await app.ainvoke(
    {"question": "What are we working on?", "zedtoken": written.written_at.token},
    context={"subject_id": "bob"},
)
```

The nodes are async, so run the graph with `ainvoke` or `astream`; `app.invoke()` raises `No synchronous function provided`.

## Pre-filter: fetch only what's allowed

`create_lookup_resources_node` asks SpiceDB for every document the user can see, then runs a filtered search. It does the retrieval itself, so it replaces your retrieve node:

```python
from langchain_spicedb import create_lookup_resources_node

prefilter = StateGraph(RAGAuthState)
prefilter.add_node(
    "retrieve_authorized",
    create_lookup_resources_node(
        vector_store=vector_store,
        # InMemoryVectorStore filters with a function; Pinecone and Chroma take
        # {"filter": {"article_id": {"$in": ids}}}
        filter_factory=lambda ids: {"filter": lambda doc: doc.metadata["article_id"] in ids},
        resource_id_key="article_id",
        spicedb_endpoint="localhost:50051",
        spicedb_token="somerandomkeyhere",
        resource_type="article",
        k=4,
    ),
)
prefilter.add_node("generate", generate)
prefilter.set_entry_point("retrieve_authorized")
prefilter.add_edge("retrieve_authorized", "generate")
prefilter.add_edge("generate", END)
prefilter_app = prefilter.compile()

result = await prefilter_app.ainvoke(
    {"question": "What are we working on?", "zedtoken": written.written_at.token},
    context={"subject_id": "bob"},
)
```

It reads `question` and `zedtoken` from state. It writes `authorized_documents`, and `auth_results` with just `looked_up_at`, the revision SpiceDB used; nothing was filtered after the fact, so there are no other metrics.

## Bring your own state

`RAGAuthState` is a `TypedDict` with the keys the nodes use: `question`, `zedtoken`, `retrieved_documents`, `authorized_documents`, `auth_results`, `context` and `answer`. Extend it when your graph needs more:

```python
class SupportState(RAGAuthState):
    conversation: list
    customer_tier: str
```

The user isn't a state key. It goes in the run's context, which nodes can read but not change.

## Different key names? Use `AuthorizationNode`

`AuthorizationNode` is the same post-filter as `create_check_permissions_node`, with its state keys mapped onto yours:

```python
from typing import TypedDict

from langchain_spicedb import AuthorizationNode


class SearchState(TypedDict, total=False):
    question: str
    zedtoken: str
    candidates: list
    context_docs: list
    auth_results: dict


authorize = AuthorizationNode(
    spicedb_endpoint="localhost:50051",
    spicedb_token="somerandomkeyhere",
    resource_type="article",
    resource_id_key="article_id",
    state_keys={
        "documents": "candidates",
        "authorized_documents": "context_docs",
    },
)

search = StateGraph(SearchState)
search.add_node(
    "find", lambda state: {"candidates": vector_store.similarity_search(state["question"])}
)
search.add_node("authorize", authorize)
search.set_entry_point("find")
search.add_edge("find", "authorize")
search.add_edge("authorize", END)

result = await search.compile().ainvoke(
    {"question": "What are we working on?", "zedtoken": written.written_at.token},
    context={"subject_id": "bob"},
)
```

You can remap `documents`, `zedtoken`, `authorized_documents` and `auth_results`. One instance can go into as many graphs as you like, sharing its connection to SpiceDB.

Declare `zedtoken` in your state even if you don't remap it. LangGraph drops input keys a state doesn't declare, so the token would never reach the node, and the check could miss a permission you just granted or keep one you just revoked.

## Different checks for different requests

A node's resource type, permission and subject type are fixed when you build it. Nothing in state can change them, so nothing that writes state can weaken the check (an `auth_config` dict in state raises `ValueError`).

When one app serves several kinds of request, build a node per check:

```python
view_check = create_check_permissions_node(
    spicedb_endpoint="localhost:50051",
    spicedb_token="somerandomkeyhere",
    resource_type="article",
    resource_id_key="article_id",
    permission="view",
)
edit_check = create_check_permissions_node(
    spicedb_endpoint="localhost:50051",
    spicedb_token="somerandomkeyhere",
    resource_type="article",
    resource_id_key="article_id",
    permission="edit",  # needs an edit permission in your schema; the quick start's has only view
)
```

Then compile one graph with each, the way the post-filter graph above is built, and have your request handler pick the graph, for example by endpoint. The request itself never chooses the check.

## Where the user comes from

The nodes take the user from the user LangGraph Server authenticated, then the run's `context`, then `config["configurable"]`, but never from graph state, which any node or API caller can write. The [README](../README.md#the-user-comes-from-your-server-never-the-prompt) explains the order, and a `subject_id` left in state raises a `ValueError` that says where to put it.

On LangGraph Server, `context` and `configurable` arrive with the API request, so they're no safer than state. Add a custom auth handler that returns your SpiceDB user ID as its `identity`; the nodes then use it and ignore everything else.

The ZedToken can stay in state. A node that writes relationships partway through a run can leave its token there for the nodes after it. If the run's context has a different token, the nodes read `fully_consistent`, because either could be the newer one.

## When nothing is authorized, say so

If the filter removes everything, `generate` gets empty context, and some models answer from what they already know. Route around it:

```python
def route(state: RAGAuthState) -> str:
    return "generate" if state["authorized_documents"] else "no_access"


def no_access(state: RAGAuthState) -> dict:
    return {"answer": "I couldn't find anything you have access to about that."}


graph = StateGraph(RAGAuthState)
graph.add_node("retrieve", retrieve)
graph.add_node(
    "authorize",
    create_check_permissions_node(
        spicedb_endpoint="localhost:50051",
        spicedb_token="somerandomkeyhere",
        resource_type="article",
        resource_id_key="article_id",
    ),
)
graph.add_node("generate", generate)
graph.add_node("no_access", no_access)
graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "authorize")
graph.add_conditional_edges("authorize", route, ["generate", "no_access"])
graph.add_edge("generate", END)
graph.add_edge("no_access", END)
app = graph.compile()

result = await app.ainvoke(
    {"question": "What are we working on?", "zedtoken": written.written_at.token},
    context={"subject_id": "carol"},
)
```

## Log the metrics

The post-filter nodes put the same fields as `AuthorizationResult` in `auth_results` ([field list](configuration.md#what-you-get-back)). Log them. A sudden drop in `authorization_rate` usually means a broken metadata key or a schema change, not a wave of users losing access, and `checked_at` tells you which permissions an answer was based on.

To check that `authorize` really sits between retrieval and generation, print the graph and paste it into [mermaid.live](https://mermaid.live):

```python
print(app.get_graph().draw_mermaid())
```
