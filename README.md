# langchain-spicedb

## Intro (human-authored)

SpiceDB is an open-source permissions database inspired by Google’s [Zanzibar](https://zanzibar.tech) paper for building fine-grained, relationship-based authorization (ReBAC) at scale. It is used by companies such as OpenAI, Turo, Reddit, Zoom and many more for their access control.

This library makes it easy to integrate SpiceDB into your AI Applications that use langchain. For a production-like example of this library in action check out this [Agentic RAG with fine-grained authz](https://github.com/authzed/examples/tree/main/agentic-rag-authorization) repo.

## A typical use case

Say you ask your company's AI assistant what's on the Q3 roadmap. It searches the wiki, pulls the five most relevant chunks and hands them to the LLM. One of those chunks comes from a board deck you were never meant to see. Nothing stopped it: the vector store has no idea who you are, and the LLM summarizes whatever it's given.

**langchain-spicedb** checks every chunk against [SpiceDB](https://github.com/authzed/spicedb) before the model reads it. It ships as ordinary LangChain and LangGraph components that fit the chain or graph you already have, with any vector store. Web apps check permissions on every request; an LLM reading your documents deserves the same. The library and the principles mentioned here can also be used to build access control for AI Agents.

## Two ways to keep the wrong chunks out

You can check permissions after retrieval, or before it.

```mermaid
flowchart LR
    subgraph post["Post-filter: SpiceDBAuthFilter, create_check_permissions_node"]
        direction LR
        Q1([question]) --> VS1[(Vector store<br/>top-k search)]
        VS1 -->|k chunks| CB{{SpiceDB<br/>CheckBulkPermissions}}
        CB -->|allowed chunks| L1[LLM]
    end
    subgraph pre["Pre-filter: SpiceDBPreFilterRetriever, create_lookup_resources_node"]
        direction LR
        U2([subject_id]) --> LR{{SpiceDB<br/>LookupResources}}
        LR -->|allowed IDs| FF[filter_factory]
        FF -->|"id $in [...]"| VS2[(Vector store<br/>filtered search)]
        Q2([question]) --> VS2
        VS2 -->|allowed chunks| L2[LLM]
    end
```

**Post-filtering** searches the whole corpus, then asks SpiceDB in one bulk call which results the user can see. Search quality is whatever your vector store gives you, but if a user can see 2% of the corpus, most of their top-k gets thrown away.

**Pre-filtering** asks SpiceDB for every document the user can see, turns that list into a vector store filter, and then searches. It suits users who see a small slice of a big corpus, and struggles when the slice is big, because the filter has to carry every allowed ID.

The post-filtering technique is more commonly used but it would depend on your use case.

## Install

```bash
pip install langchain-spicedb
```

That includes LangChain support. For LangGraph, use `pip install "langchain-spicedb[langgraph]"`. You'll need Python 3.11 or later.

## Quick start: two users, one vector store

Start SpiceDB locally:

```bash
docker run --rm -p 50051:50051 authzed/spicedb serve --grpc-preshared-key "somerandomkeyhere"
```

Then run this. It tells SpiceDB that alice can view the roadmap and the salary bands and bob can only view the roadmap, then asks the same question as each of them. You don't need an LLM or an API key, but LangChain's in-memory vector store needs numpy (`pip install numpy`).

```python
from authzed.api.v1 import (
    InsecureClient,
    ObjectReference,
    Relationship,
    RelationshipUpdate,
    SubjectReference,
    WriteRelationshipsRequest,
    WriteSchemaRequest,
)
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from langchain_spicedb import SpiceDBAuthFilter

ENDPOINT, TOKEN = "localhost:50051", "somerandomkeyhere"

# 1. Tell SpiceDB who can view what
spicedb = InsecureClient(ENDPOINT, TOKEN)
spicedb.WriteSchema(
    WriteSchemaRequest(
        schema="""
        definition user {}

        definition article {
            relation viewer: user
            permission view = viewer
        }
        """
    )
)


def viewer(article_id: str, user: str) -> RelationshipUpdate:
    return RelationshipUpdate(
        operation=RelationshipUpdate.OPERATION_TOUCH,
        relationship=Relationship(
            resource=ObjectReference(object_type="article", object_id=article_id),
            relation="viewer",
            subject=SubjectReference(object=ObjectReference(object_type="user", object_id=user)),
        ),
    )


written = spicedb.WriteRelationships(
    WriteRelationshipsRequest(
        updates=[viewer("roadmap", "alice"), viewer("salaries", "alice"), viewer("roadmap", "bob")]
    )
)

# 2. A vector store that knows nothing about permissions
vector_store = InMemoryVectorStore(DeterministicFakeEmbedding(size=256))
vector_store.add_documents(
    [
        Document("Q3 roadmap: ship the agent SDK.", metadata={"article_id": "roadmap"}),
        Document("2026 salary bands by level.", metadata={"article_id": "salaries"}),
    ]
)

# 3. Filter whatever the retriever finds by what SpiceDB says
auth = SpiceDBAuthFilter(
    spicedb_endpoint=ENDPOINT,
    spicedb_token=TOKEN,
    resource_type="article",
    resource_id_key="article_id",
)
chain = vector_store.as_retriever() | auth

for user in ("alice", "bob"):
    docs = chain.invoke(
        "What are we working on?",
        config={"configurable": {"subject_id": user, "zedtoken": written.written_at.token}},
    )
    print(user, "->", [doc.metadata["article_id"] for doc in docs])
```

```
alice -> ['salaries', 'roadmap']
bob -> ['roadmap']
```

Same chain, same question, different answers. The user arrives in `config` at call time, so one chain serves everyone. The `zedtoken` makes the checks see the relationships you wrote a moment ago ([why](https://github.com/authzed/langchain-spicedb#fresh-permissions-need-a-zedtoken)).

To get an answer instead of a list of documents, add a prompt and a model after the filter:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


prompt = ChatPromptTemplate.from_template(
    "Answer using only this context:\n\n{context}\n\nQuestion: {question}"
)
rag = (
    {"context": vector_store.as_retriever() | auth | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm  # any LangChain chat model, e.g. init_chat_model("anthropic:claude-sonnet-5-5")
    | StrOutputParser()
)

answer = rag.invoke(
    "What are we working on?",
    config={"configurable": {"subject_id": "bob", "zedtoken": written.written_at.token}},
)
```

Bob's prompt only ever contains the roadmap. The salary bands never reach the model, so no clever prompt can coax them out of it.

## Which component to choose?

| Component | Use it to |
|---|---|
| `SpiceDBAuthFilter` | Post-filter an LCEL chain, as in the quick start. `return_metrics=True` adds counts, denied IDs and latency |
| `SpiceDBPreFilterRetriever` | Pre-filter an LCEL chain |
| `create_check_permissions_node` | Post-filter in a LangGraph graph |
| `create_lookup_resources_node` | Pre-filter in a LangGraph graph; it replaces your retrieve node |
| `SpiceDBPermissionTool`, `SpiceDBBulkPermissionTool` | Let an agent ask "may this user do X?" before it acts |

### Pre-filtering a chain

`SpiceDBPreFilterRetriever` runs `LookupResources`, then a filtered search. Vector stores don't share a filter syntax, so you pass `filter_factory` to turn the allowed IDs into yours. Results whose `resource_id_key` isn't one of those IDs are dropped, so a filter your store silently ignores costs you results, not someone else's documents.

```python
from langchain_spicedb import SpiceDBPreFilterRetriever

retriever = SpiceDBPreFilterRetriever(
    vector_store=vector_store,
    # InMemoryVectorStore filters with a function. Pinecone and Chroma take
    # a dict instead: lambda ids: {"filter": {"article_id": {"$in": ids}}}
    filter_factory=lambda ids: {"filter": lambda doc: doc.metadata["article_id"] in ids},
    resource_id_key="article_id",
    spicedb_endpoint="localhost:50051",
    spicedb_token="somerandomkeyhere",
    resource_type="article",
)

docs = retriever.invoke(
    "What are we working on?",
    config={"configurable": {"subject_id": "bob", "zedtoken": written.written_at.token}},
)
```

### LangGraph

`create_check_permissions_node` reads `retrieved_documents` and `zedtoken` from state and the user from the run's context, then writes `authorized_documents` and `auth_results`:

```python
from langgraph.graph import END, StateGraph
from langchain_spicedb import RAGAuthState, create_check_permissions_node

graph = StateGraph(RAGAuthState)
graph.add_node("retrieve", retrieve)  # your node, writes retrieved_documents
graph.add_node(
    "authorize",
    create_check_permissions_node(
        spicedb_endpoint="localhost:50051",
        spicedb_token="somerandomkeyhere",
        resource_type="article",
        resource_id_key="article_id",
    ),
)
graph.add_node("generate", generate)  # your node, reads authorized_documents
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

The nodes are async, so run the graph with `ainvoke` or `astream`. The [LangGraph guide](https://github.com/authzed/langchain-spicedb/blob/main/docs/langgraph-guide.md) covers the pre-filter node, custom state and what to do when nothing is authorized.

### Agents

Sometimes the question isn't "which documents can bob read?" but "is bob allowed to do this?". `SpiceDBPermissionTool` checks one resource and `SpiceDBBulkPermissionTool` checks several. (`create_agent` comes from the separate `langchain` package.)

```python
from langchain.agents import create_agent
from langchain_spicedb import SpiceDBPermissionTool

check = SpiceDBPermissionTool(
    spicedb_endpoint="localhost:50051",
    spicedb_token="somerandomkeyhere",
    resource_type="article",
)
agent = create_agent(llm, [check])

await agent.ainvoke(
    {"messages": [{"role": "user", "content": "Can I view the salaries article?"}]},
    config={"configurable": {"subject_id": "bob"}},
)
```

The model picks the resource and the permission. It does *not* pick the user.

## The user comes from your server, never the prompt

Every component takes `subject_id` from the first of these that has one:

1. The user LangGraph Server authenticated, if you've added a custom auth handler. When it's there, nothing else counts.
2. The run's `context=`.
3. `config["configurable"]`.
4. The constructor's `subject_id` (chains, retrievers and tools only).

Never from tool arguments or graph state. The model writes tool arguments, so the tools leave `subject_id` out of the schema it sees. Any node can write graph state, including one that runs model output, and on LangGraph Server so can whoever calls the API.

You still have to fill it in from your authenticated session, not from anything a user typed. On LangGraph Server, `context` and `configurable` also arrive with the request, so add a custom auth handler that returns your SpiceDB user ID as its `identity`.

Use an ID that never changes, such as your identity provider's `sub` claim. Email addresses change, and SpiceDB doesn't allow `@` in IDs, so a check for `alice@example.com` fails with `INVALID_ARGUMENT`.

## Upgrading from 0.2

The changes you're most likely to hit:

- The agent tools and the LangGraph nodes no longer take the user from tool arguments or graph state. Pass it in `config={"configurable": {"subject_id": ...}}`, or for a graph, `context={"subject_id": ...}`.
- The post-filter nodes no longer accept `auth_config` in state. Build one node per kind of check.
- Post-filtering raises `PermissionCheckError` when SpiceDB can't evaluate a resource, instead of treating it as denied.
- The pre-filter components drop results whose `resource_id_key` (default `"resource_id"`) isn't an ID SpiceDB returned. Set it if your chunks use another key.
- `with_config` returns a standard `RunnableBinding`. `with_config(subject_id=...)` and `with_config("alice")` still work but are deprecated, and other keywords, such as the retriever's `k`, are ignored.
- Python 3.11+, `langchain-core` 1.0+ and `pydantic` 2.9+ are required.

The [changelog](https://github.com/authzed/langchain-spicedb/blob/main/CHANGELOG.md) has the full migration table.

## Fail closed

- SpiceDB errors (unreachable, wrong token, unknown resource type) are raised, never swallowed. A network blip doesn't hand anyone extra documents.
- If SpiceDB can't evaluate a check, say for a permission that doesn't exist, you get a `PermissionCheckError`, not a silent "denied".
- Chunks without a resource ID in their metadata are dropped.
- The SpiceDB token is kept as a `SecretStr`, out of logs, `repr()` and serialized chains.
- The one exception is the agent tools. When SpiceDB rejects what the model asked for, such as a permission your schema lacks or an ID like `report.pdf`, the model gets an error result naming only its own arguments, and the run carries on.

## Fresh permissions need a ZedToken

SpiceDB answers most reads from a snapshot that can be a few seconds old (`minimize_latency`). Right after you share a document, a check may not see the share yet. Right after you revoke access, the user can still read the document for a few seconds.

A **ZedToken** fixes that. It is an opaque, encoded string in SpiceDB that represents a specific point-in-time snapshot. Every write returns one, and passing it with the next request tells SpiceDB to answer from data at least that fresh (`at_least_as_fresh`), still using its cache:

```python
written = spicedb.WriteRelationships(WriteRelationshipsRequest(updates=updates))
zedtoken = written.written_at.token  # store it with the user or the resource

# Chains, retrievers and tools read it from config (or the LangGraph run's context)
chain.invoke(
    "What are we working on?",
    config={"configurable": {"subject_id": "alice", "zedtoken": zedtoken}},
)

# LangGraph nodes also read it from state. Your own state class must declare `zedtoken`
await app.ainvoke({"question": "...", "zedtoken": zedtoken}, context={"subject_id": "alice"})
```

Config and the authorizer methods also take a `ZedToken` or the write response itself. In graph state, pass the string: a checkpointer can't save the objects, so the run fails.

If a node finds one token in state and a different one in the run's context or config, it can't tell which is newer, so it reads `fully_consistent`. That happens when a checkpointer kept the token from an earlier turn, or when a node wrote relationships during the run. Pass the token in one place to keep SpiceDB's cache.

- To make the token mandatory, build the component with `consistency="at_least_as_fresh"`. A call without one raises `MissingZedTokenError` before anything is sent, so a forgotten token shows up in your tests rather than as a stale answer.
- If SpiceDB can't read at the token, because it's malformed or from a revision this SpiceDB doesn't have (another cluster's, or one from before a restore), you get a `ZedTokenError` that names it. The agent tools raise it too: it's your bug, not the model's.
- `consistency="fully_consistent"` always reads the latest data and skips SpiceDB's cache, so save it for low-traffic or audit paths. It overrides any ZedToken.

Results report the revision they were read at: `checked_at` from post-filtering and `looked_up_at` from `create_lookup_resources_node`. Log it, and you can tell which permissions an answer was based on.

## Read this before you ship

- Every chunk needs its resource ID in metadata, under `resource_id_key`. Chunks of one document can share an ID.
- Pre-filtering puts every ID the user can see into your vector store query, and many stores cap how many values an `$in` filter holds. If users can see thousands of documents, post-filter instead.
- Post-filtering can come back short: if a user can see few of the top-k results, that's all they get. Retrieve more (`vector_store.as_retriever(search_kwargs={"k": 20})`) or pre-filter.
- Caveat context isn't supported yet, so access that depends on a caveat counts as no access.
- `use_tls=False` sends the token in plaintext. That's fine on localhost or a private network, and nowhere else.
- SpiceDB calls wait indefinitely unless you pass `timeout=` (seconds), so a stalled SpiceDB hangs the request. Calls that fail because SpiceDB is restarting or overloaded are tried up to 4 times (`max_attempts`), and `timeout` covers all of them.

## More docs

- [Configuration](https://github.com/authzed/langchain-spicedb/blob/main/docs/configuration.md): every setting, what your documents need, results, errors and troubleshooting
- [LangGraph guide](https://github.com/authzed/langchain-spicedb/blob/main/docs/langgraph-guide.md): both nodes, custom state, routing
- [Examples](https://github.com/authzed/langchain-spicedb/blob/main/examples/README.md): a runnable script for every component
- [Tests](https://github.com/authzed/langchain-spicedb/blob/main/tests/README.md): running the unit and integration suites
- [Changelog](https://github.com/authzed/langchain-spicedb/blob/main/CHANGELOG.md)
- [SpiceDB docs](https://authzed.com/docs): schemas, relationships and everything else on the SpiceDB side

## Contributing

Bug reports and pull requests are welcome on [GitHub](https://github.com/authzed/langchain-spicedb/issues). If you change behavior, add a test; the [testing guide](https://github.com/authzed/langchain-spicedb/blob/main/tests/README.md) explains both suites.

## License

Apache-2.0
