# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2026-12-22

### Documentation

- The README's links to other files and to its own sections work on PyPI. They were relative, so on PyPI they returned 404s.

## [0.3.0] - 2026-12-22

### Breaking Changes

| Symbol | Change | Migration |
|--------|--------|-----------|
| `SpiceDBPermissionTool`, `SpiceDBBulkPermissionTool` | `subject_id` removed from the tool input schema | Pass the user via `config={"configurable": {"subject_id": "alice"}}` or `SpiceDBPermissionTool(subject_id="alice", ...)` |
| `create_check_permissions_node`, `create_lookup_resources_node`, `AuthorizationNode` | No longer read `subject_id` from graph state. A `subject_id` found only in state raises `ValueError`, and so does `AuthorizationNode(state_keys={"subject_id": ...})` | Pass the user in the run's context, `app.ainvoke(state, context={"subject_id": "alice"})`, or in `config={"configurable": {"subject_id": "alice"}}` |
| `create_check_permissions_node`, `AuthorizationNode` | An `auth_config` dict in state (per-run `resource_type`, `permission`, `subject_type`) raises `ValueError` instead of changing the check. `RAGAuthState` still declares `subject_id` and `auth_config`, only so that graphs built on it raise rather than drop them | Set them when you build the node, and build one node or graph per kind of check |
| Post-filter components | Raise `PermissionCheckError` when SpiceDB can't check a resource (for example, an unknown permission). Previously that resource was silently treated as denied | Catch `langchain_spicedb.PermissionCheckError` if you need to handle it |
| `SpiceDBPermissionTool`, `SpiceDBBulkPermissionTool` | When SpiceDB rejects the model's arguments (`FAILED_PRECONDITION` or `INVALID_ARGUMENT`, e.g. an unknown permission or a malformed ID), the tool returns an error result to the model. Previously the single-check tool raised and the bulk tool reported those resources as denied | Pass `handle_tool_error=False` to raise `ToolException` instead |
| `SpiceDBPreFilterRetriever`, `create_lookup_resources_node` | Search results whose `resource_id_key` metadata (default `"resource_id"`) isn't one of the `LookupResources` IDs are dropped | Pass `resource_id_key` if your chunks keep their ID under another key |
| `SpiceDBAuthFilter.with_config`, `SpiceDBPreFilterRetriever.with_config` | Now the standard `Runnable.with_config`, returning a `RunnableBinding` instead of a new instance. `with_config(subject_id=...)` and `with_config("alice")` still work but are deprecated | `with_config(configurable={"subject_id": "alice"})`, or pass `config` when invoking |
| `spicedb_token` on the tools and `SpiceDBPreFilterRetriever` | Stored as `pydantic.SecretStr` | Use `.get_secret_value()` if you read the attribute |
| `spicedb_token` default, on every component | Now `"somerandomkeyhere"`, the key the docs start SpiceDB with. It was `"sometoken"`, so leaving the token out against the docs' SpiceDB failed with `PERMISSION_DENIED` | Pass `spicedb_token="sometoken"` if your SpiceDB uses that key |
| `SpiceDBAuthorizer.client` | Removed | The authorizer manages its own connections |
| Python, dependencies | Python 3.11+, `langchain-core>=1.0` (now required), `authzed>=0.18.1`, `grpcio>=1.63`, `protobuf>=5.27.3`, `pydantic>=2.9.0` (langsmith 0.16.6, which `langchain-core` installs, fails to import on older pydantic). `grpcio-tools` is no longer installed | `pip install langchain-spicedb`; the `[langchain]` extra is no longer needed |

### Added

- Consistency control. Every component accepts `consistency="minimize_latency"` (the default, as before), `"at_least_as_fresh"` or `"fully_consistent"`. `"at_least_as_fresh"` requires a ZedToken: a call without one raises `MissingZedTokenError` before anything is sent.
- Read-your-writes with ZedTokens. Pass the `written_at` token from `WriteRelationships` in `config["configurable"]["zedtoken"]` or the LangGraph run's `context` (the nodes also read the `zedtoken` state key, and read `fully_consistent` when it holds a different token from the run's, since either could be newer), or as `zedtoken=` to the `SpiceDBAuthorizer` methods. The token string, a `ZedToken` and the write response itself all work, except in graph state, where only the string does: checkpointers can't save the objects.
- `ZedTokenError`, a `PermissionCheckError`, when SpiceDB can't read at a ZedToken: it's malformed, from a revision this SpiceDB doesn't have (bulk checks report this per resource), or from another datastore. The agent tools raise it instead of passing it to the model. It and `MissingZedTokenError` are exported from `langchain_spicedb`.
- The revision SpiceDB read at: `AuthorizationResult.checked_at` (`auth_results["checked_at"]` in LangGraph), `auth_results["looked_up_at"]` from `create_lookup_resources_node`, and `SpiceDBAuthorizer.check()` and `lookup()` (with `_sync` versions), which return `CheckResult(allowed, checked_at)` and `LookupResult(resource_ids, looked_up_at)`.
- Every component reads the user and the ZedToken from the LangGraph run's `context` as well as from `config["configurable"]`. The LangGraph nodes take the `config` LangGraph passes in.
- `timeout` on every component and on `SpiceDBAuthorizer`: the seconds each SpiceDB request may take before it fails with `DEADLINE_EXCEEDED`. It's unset by default, which keeps the old behavior of waiting indefinitely.
- Retries. A SpiceDB request that fails with `UNAVAILABLE` or `RESOURCE_EXHAUSTED`, which usually pass on their own (a restart, a deploy, SpiceDB shedding load), is tried up to 4 times, waiting about 0.1s, 0.2s and 0.4s. It uses gRPC's own retry policy, which also stops retrying while most calls to SpiceDB fail, so an overloaded SpiceDB isn't hit harder. Set `max_attempts` on any component or on `SpiceDBAuthorizer`: `1` turns retries off and `5` is gRPC's limit. Other errors fail at once, as before, and `timeout` covers all attempts.
- `PermissionCheckError.code`: the gRPC status SpiceDB reported for the resource.
- `SpiceDBPreFilterRetriever` reads `subject_id` and `zedtoken` from `config["configurable"]` on each call, like the other components, so one retriever can serve every user. The `subject_id` constructor argument is now optional.
- `SpiceDBAuthorizer.check_permission_sync()`, `filter_documents_sync()` and `lookup_resources_sync()`.
- `SpiceDBAuthFilter` runs show up in callbacks and LangSmith traces, with any `run_name` and `tags` you set.

### Security

- The LangGraph nodes no longer take the user, or what to check, from graph state. Any node could write it, including one that runs model output, and on LangGraph Server so could whoever calls the API. They could check permissions as another user, or use `auth_config` to switch the check to a weaker permission or another resource type. The user now comes from the authenticated LangGraph Server user, the run's context or `config["configurable"]`, and what to check is fixed when the node is built.
- Every component prefers the user LangGraph Server's custom auth authenticated (`config["configurable"]["langgraph_auth_user"]`) over a `subject_id` in context, configurable or the constructor, so a request can't name someone else. Like LangGraph's own `Runtime.server_info`, only an authenticated user object with an `identity` counts, not a plain dict.
- `SpiceDBBulkPermissionTool` results no longer name the user ("The user can access: 123" instead of "alice can access: 123"). The ID now comes from your server, often an identity provider's subject, and the result goes to the model provider.
- Tools no longer let the model choose whose permissions are checked. `subject_id` was part of the model-written tool arguments, so a prompt injection could check access as another user. It now comes only from runtime config or the constructor.
- `SpiceDBPreFilterRetriever` and `create_lookup_resources_node` check search results against the IDs from `LookupResources`. Previously they returned whatever the vector store did, so a `filter_factory` the store ignored returned every document, including ones the user can't see. InMemoryVectorStore, PGVector, FAISS and Pinecone skip search arguments they don't recognize, so the wrong keyword (such as the `where` the docstring suggested for Chroma) or a typo was enough.
- `SpiceDBAuthorizer.lookup_resources()` (used by `SpiceDBPreFilterRetriever` and `create_lookup_resources_node`) now excludes resources that SpiceDB returns as `CONDITIONAL`. Previously, on schemas with caveats, resources whose caveat was missing context were treated as authorized.
- The SpiceDB token no longer appears in `repr()` or `model_dump()` of the tools and `SpiceDBPreFilterRetriever`, or in a serialized chain (`dumpd`) that contains them.
- The SpiceDB token no longer appears in `SpiceDBAuthorizer`'s attributes, and the gRPC call metadata prints it masked. Error reporters that record the local variables of a failed call, as Sentry and structlog do by default, capture `'**********'` instead.

### Fixed

- Post-filtering (`SpiceDBAuthFilter`, `create_check_permissions_node`, `AuthorizationNode`) kept only the last chunk when several retrieved chunks shared a resource ID. All authorized chunks are now kept, in retrieval order, and metrics count every chunk.
- `lookup_resources()` de-duplicates resource IDs, since SpiceDB may stream the same resource more than once.
- Passing `spicedb_token` as a `SecretStr` sent the masked `"**********"` to SpiceDB instead of the token.
- `use_tls=False` only worked against localhost; a plaintext host such as `spicedb:50051` in docker-compose failed with "Endpoint is neither UDS or TCP loopback address".
- Sync calls (`invoke`, a tool's `_run`) used `asyncio.run()`, so they failed inside a running event loop such as a Jupyter notebook and opened a new gRPC channel on every call. They now use a sync channel that is reused. `SpiceDBPreFilterRetriever.invoke()` calls the vector store's sync `similarity_search`.
- Checking more than 10,000 resources failed, because SpiceDB rejects larger `CheckBulkPermissions` requests. They are now split into batches that all read the same snapshot.
- One component shared by threads that each run their own event loop, such as Flask or Django views that call `asyncio.run(chain.ainvoke(...))`, sometimes failed with "attached to a different loop" or "Event loop is closed". Each thread now keeps the connection for its own loop.
- Components couldn't be deep-copied or pickled after their first SpiceDB call. A copy now opens its own connections.
- In an agent, asking about a permission the schema doesn't define (the tool's own description suggests `delete`) or an ID SpiceDB rejects ended the whole run with a gRPC error. The model now gets an error result and can recover.
- `SpiceDBBulkPermissionTool` skips empty IDs, so a trailing comma from the model no longer fails the check.
- The tools silently ignored a `zedtoken=` constructor argument. A component constructor given `zedtoken=` now raises `TypeError` and points to the per-call setting.
- `with_config({"configurable": ...})` on `SpiceDBAuthFilter` and `SpiceDBPreFilterRetriever` stored the whole dict as the subject ID, and `run_name`, `tags` and `callbacks` were dropped.
- `langchain_spicedb.__version__` reported 0.1.0; it now reads the installed package version.
- `pip install langchain-spicedb` without extras installed no LangChain components, because `langchain-core` was optional.

### Documentation

- Rewrote the README around a quick start that runs as written, with diagrams of the two filtering patterns and sections on trusted identity, failing closed, consistency and limitations.
- Rewrote `docs/configuration.md` and `docs/langgraph-guide.md` for the current API. The LangGraph guide no longer suggests a `skip_auth` state flag, which let state bypass authorization, or a two-stage check whose second node overwrote the first.
- Docker commands no longer pass `--grpc-no-tls`, which current SpiceDB rejects as an unknown flag.
- `examples/retriever_example.py` now writes its own schema and data like the other examples. They share that setup in `examples/common.py`, which writes the schema from `examples/schema.zed`. Every example clears the old `article` relationships first, so its results no longer depend on which example ran before it. Because of that, they first read the schema and stop without changing anything if it defines more than `user` and `article`, so pointing one at a real SpiceDB by mistake doesn't delete its data.
- The `SpiceDBPreFilterRetriever.filter_factory` docstring showed `{"where": ...}` for Chroma; langchain-chroma takes `filter`, like Pinecone and PGVector.
- The examples keep resource IDs under the default `resource_id` metadata key.
- The examples work with any LangChain chat model: set `LLM_MODEL` to a `provider:model` string such as `anthropic:claude-sonnet-5-5`. They no longer hard-code OpenAI's gpt-4o-mini, which OpenAI retires on 2027-01-14, or need `langchain-openai` installed. The `dev` extra installs `langchain` instead of `langchain-openai`, and the `dev` and `test` extras install `langgraph`, which the unit tests use.
- The docs and examples pass the user to graphs as `context={"subject_id": ...}`, and the write's ZedToken with every call (in state for graphs). Without the token, a check right after a write could miss it, and the LangGraph examples showed alice no documents. The guide's custom state declares `zedtoken`, because LangGraph drops input keys a state doesn't declare, and its `auth_config` section now shows one node per kind of check.

### Removed

- `docs/langchain-integration/`. These pages were merged into LangChain's docs in [langchain-ai/docs#2303](https://github.com/langchain-ai/docs/pull/2303), and LangChain's integration tables link to this repository.
- `examples/langchain_example.py` and `examples/pre_filter_example.py`, which duplicated `retriever_example.py` and `prefilter_retriever_example.py`.

## [0.2.0] - 2026-05-19

### Breaking Changes

| Symbol | Change | Migration |
|--------|--------|-----------|
| `SpiceDBRetriever` | Removed | Use `base_retriever \| SpiceDBAuthFilter` and pass `subject_id` via `config={"configurable": {"subject_id": "alice"}}` |
| `SpiceDBAuthLambda` | Removed | Use `SpiceDBAuthFilter` directly in chains: `RunnableLambda(retriever) \| auth_filter` |
| `create_auth_node` | Renamed to `create_check_permissions_node` | Update imports and call sites |
| `fail_open` parameter | Removed from all components | Remove the argument — errors now propagate instead of silently granting access |

### Added

- `SpiceDBPreFilterRetriever` — LangChain `BaseRetriever` using SpiceDB's `LookupResources` API. Fetches authorized resource IDs first, then runs a filtered vector store search. Use when users have access to a small fraction of a large corpus.
- `create_check_permissions_node` — LangGraph node factory (renamed from `create_auth_node`). Post-filter: checks permissions on already-retrieved documents.
- `create_lookup_resources_node` — LangGraph node factory for pre-filter authorization. Calls `LookupResources`, runs a filtered vector search, and writes `authorized_documents` to state. No separate retrieval node needed.
- `SpiceDBAuthorizer.lookup_resources()` — underlying method wrapping SpiceDB's `LookupResources` streaming gRPC API.

### Removed

- `SpiceDBRetriever` — superseded by `SpiceDBAuthFilter` (more composable, supports runtime user injection).
- `SpiceDBAuthLambda` — superseded by `SpiceDBAuthFilter`.
- `fail_open` parameter — was silently granting full access on SpiceDB failures; errors now always propagate.

## [0.1.0] - 2026-04-01

Initial release.

- `SpiceDBAuthFilter` — post-filter authorization as a LangChain `Runnable`
- `SpiceDBPermissionTool` — single permission check for LangChain agents
- `SpiceDBBulkPermissionTool` — bulk permission checks for LangChain agents
- `create_auth_node` / `AuthorizationNode` — post-filter LangGraph nodes
- `RAGAuthState` — typed state for LangGraph RAG workflows
