# Configuration

Every setting, what the components need from your documents, what they return, and what to check when answers look wrong.

## Connecting to SpiceDB

Every component takes these:

| Parameter | Default | What it does |
|---|---|---|
| `spicedb_endpoint` | `"localhost:50051"` | SpiceDB's gRPC address, as `host:port` |
| `spicedb_token` | `"somerandomkeyhere"` | The preshared key SpiceDB was started with, as a `str` or `pydantic.SecretStr`. Stored as a `SecretStr` either way |
| `use_tls` | `False` | Connect over TLS, trusting the system's root certificates |
| `consistency` | `"minimize_latency"` | `"minimize_latency"` (a ZedToken is optional), `"at_least_as_fresh"` (a ZedToken is required) or `"fully_consistent"`. See [Fresh permissions need a ZedToken](../README.md#fresh-permissions-need-a-zedtoken) |
| `timeout` | `None` | Seconds each SpiceDB request may take before it fails with `DEADLINE_EXCEEDED`, retries included. `None` waits indefinitely |
| `max_attempts` | `4` | How many times to try a request that fails with `UNAVAILABLE` or `RESOURCE_EXHAUSTED`, which usually pass on their own (SpiceDB restarting, or shedding load). The waits between attempts are about 0.1s, 0.2s and 0.4s. `1` turns retries off; gRPC allows up to `5`. Other errors aren't retried |

With `use_tls=False`, the connection is plaintext and works with any host: `localhost`, a docker-compose service like `spicedb:50051`, or a Kubernetes service. The token is sent unencrypted too, so use plaintext only on your machine or a private network.

The library doesn't read environment variables, so pass them in:

```python
import os

from pydantic import SecretStr

from langchain_spicedb import SpiceDBAuthFilter

auth = SpiceDBAuthFilter(
    spicedb_endpoint=os.environ["SPICEDB_ENDPOINT"],
    spicedb_token=SecretStr(os.environ["SPICEDB_TOKEN"]),
    use_tls=True,
    resource_type="article",
    resource_id_key="article_id",
)
```

## Mapping to your schema

| Parameter | Default | What it does |
|---|---|---|
| `resource_type` | `"document"` | The definition your documents live under, e.g. `article` |
| `subject_type` | `"user"` | The definition your users live under |
| `permission` | `"view"` | The permission to check. The tools let the model choose it per call |
| `resource_id_key` | `"resource_id"` | The document metadata key that holds the resource ID |

For this schema:

```
definition employee {}

definition wiki_page {
    relation reader: employee
    permission read = reader
}
```

you'd pass `resource_type="wiki_page"`, `subject_type="employee"` and `permission="read"`. SpiceDB would also accept the relation `reader`, but checking the permission keeps the rules about who counts as a reader in your schema.

The pre-filter components also take `filter_factory`, which turns the allowed IDs into your vector store's filter. Set `resource_id_key` to the key that filter uses: results whose ID isn't in the allowed list are dropped.

## Per-call settings

The user and the ZedToken change with every request, so they aren't constructor settings. Each component takes the first source that has a value, except that a node with different ZedTokens in state and in the run reads fully consistent (see below):

| Component | `subject_id` | `zedtoken` |
|---|---|---|
| `SpiceDBAuthFilter`, `SpiceDBPreFilterRetriever`, `SpiceDBPermissionTool`, `SpiceDBBulkPermissionTool` | authenticated user, run `context`, `config["configurable"]`, constructor `subject_id` | run `context`, `config["configurable"]` |
| `create_check_permissions_node`, `create_lookup_resources_node`, `AuthorizationNode` | authenticated user, run `context`, `config["configurable"]` | state (`zedtoken`, or the key mapped by `AuthorizationNode`'s `state_keys`), run `context`, `config["configurable"]` |

- The authenticated user is `config["configurable"]["langgraph_auth_user"]`, which LangGraph Server's custom auth sets. Its `identity` becomes the `subject_id`, and when it's there the other sources are ignored. A plain dict in that key doesn't count.
- The run `context` is what you pass as `app.invoke(..., context=...)` or `agent.invoke(..., context=...)`: a dict, or an object with `subject_id` and `zedtoken` attributes.
- Graph state is never read for the user ([why](../README.md#the-user-comes-from-your-server-never-the-prompt)), and a `subject_id` found only in state raises `ValueError`. A ZedToken in state is fine, because a wrong one can only fail the request or read stale data.
- A ZedToken can be the token string, a `ZedToken`, or the SpiceDB response that carries it, such as a `WriteRelationshipsResponse`. In LangGraph state, use the string: a checkpointer can't save the objects, so the run fails.
- A node with a ZedToken in state and a different one in the run's `context` or `configurable` reads `fully_consistent`. Either could be newer: a checkpointer may have kept the state one from an earlier turn, or a node may have written relationships during the run. Tokens can't be compared, and preferring either source would sometimes read from before a revoke. These reads skip SpiceDB's cache, so pass the token in one place when you can.

If there's no user, the component raises `ValueError` before contacting SpiceDB.

## What your documents need

Each chunk's resource ID lives in `doc.metadata[resource_id_key]`:

```python
Document(
    page_content="Q3 roadmap: ship the agent SDK.",
    metadata={"article_id": "roadmap", "title": "Q3 roadmap"},
)
```

- The key is read as is. Nested keys like `"source.id"` aren't supported.
- Chunks of one document should share its ID. Each ID is checked once, and every chunk of an authorized document is kept, in retrieval order.
- A chunk without the key is dropped. It counts toward `total_retrieved` but isn't listed in `denied_resource_ids`.
- IDs must follow SpiceDB's rules: letters, digits and `/ _ | - = +`. An ID with a space, like `"article 123"`, makes SpiceDB reject the request.

## What you get back

`SpiceDBAuthFilter` returns the authorized documents, or with `return_metrics=True`, an `AuthorizationResult`:

| Field | Meaning |
|---|---|
| `authorized_documents` | The chunks the user may see, in retrieval order |
| `total_retrieved` | How many chunks came in |
| `total_authorized` | How many chunks went out |
| `authorization_rate` | `total_authorized / total_retrieved` (0.0 when nothing came in) |
| `denied_resource_ids` | Each denied resource ID, once |
| `check_latency_ms` | Time spent on the check |
| `checked_at` | The ZedToken of the revision SpiceDB checked at, or `None` if nothing was checked |

The post-filter nodes write `authorized_documents` to state and the other fields to `auth_results`. `create_lookup_resources_node` writes `authorized_documents` and `auth_results={"looked_up_at": ...}`, the revision `LookupResources` used (`None` if it found nothing). LangGraph drops keys your state doesn't declare, so declare `auth_results` if you want it.

Calling `SpiceDBAuthorizer` directly, `check()` and `lookup()` (and their `_sync` versions) return `CheckResult(allowed, checked_at)` and `LookupResult(resource_ids, looked_up_at)`. `check_permission()` and `lookup_resources()` return just the answer.

The tools return text for the model to read: `"true"` or `"false"` from `SpiceDBPermissionTool`, and `"The user can access: 123, 456"` or `"The user cannot access any of the requested resources"` from `SpiceDBBulkPermissionTool`.

## Errors

Nothing is swallowed. When SpiceDB can't answer, you get an exception, not an empty result:

| You see | It usually means |
|---|---|
| gRPC `UNAVAILABLE` | SpiceDB isn't reachable at that endpoint, even after `max_attempts` tries, or `use_tls` doesn't match the server |
| gRPC `DEADLINE_EXCEEDED` | SpiceDB didn't answer within `timeout` |
| gRPC `PERMISSION_DENIED` | The token doesn't match SpiceDB's preshared key |
| gRPC `FAILED_PRECONDITION` | The resource type or permission isn't in the schema (single checks and lookups) |
| gRPC `INVALID_ARGUMENT` | A resource or subject ID breaks SpiceDB's ID rules |
| `PermissionCheckError` | A bulk check couldn't evaluate one resource. The message names it, and `.code` holds the gRPC status |
| `ZedTokenError` | SpiceDB can't read at your ZedToken: it's malformed (`INVALID_ARGUMENT`) or from a revision this SpiceDB doesn't have (`OUT_OF_RANGE`). A `PermissionCheckError` subclass |
| `MissingZedTokenError` | `consistency="at_least_as_fresh"` and the call had no ZedToken. Raised before anything is sent. A `ValueError` subclass |
| `ValueError` | No `subject_id`; a `subject_id` or `auth_config` a node found only in graph state; or an unknown `consistency` |
| `TypeError` | `zedtoken=` passed to a constructor, or a ZedToken that isn't a string, a `ZedToken` or a response carrying one |

gRPC errors are `grpc.RpcError` from sync calls and `grpc.aio.AioRpcError` from async ones; both have `.code()` and `.details()`.

The agent tools handle the errors a model can cause. When SpiceDB answers `FAILED_PRECONDITION` or `INVALID_ARGUMENT` to what the model asked for (an unknown permission, a malformed ID), the model gets an error result that names only its own arguments:

```
Error: SpiceDB rejected this check (FAILED_PRECONDITION). The permission 'delete' or resource ID 'roadmap' may not exist. Use a permission and ID that exist, or tell the user you can't check this.
```

Pass `handle_tool_error=False` to raise a `ToolException` instead. Every other error, `ZedTokenError` included, stops the run. A wrong `resource_type` in your own setup also looks like `FAILED_PRECONDITION`, so if every tool call comes back as an error, check your schema mapping.

## When something looks wrong

**Everyone gets nothing.** Check that `resource_id_key` matches your metadata, and that those IDs are the ones you wrote relationships for. With pre-filtering, also check that `filter_factory` uses the keyword your vector store expects; if the store ignores the filter, its results are mostly other people's documents, and those get dropped. Then ask SpiceDB directly:

```bash
zed permission check article:roadmap view user:bob \
  --endpoint localhost:50051 --token somerandomkeyhere --insecure
```

If that says `true` and the library says no, see the next item.

**A permission you just granted doesn't show up, or one you just revoked still does.** SpiceDB answered from a snapshot a few seconds old. Pass the ZedToken from your write ([how](../README.md#fresh-permissions-need-a-zedtoken)), and consider `consistency="at_least_as_fresh"` so a forgotten token raises instead. `zed permission check --consistency-full` shows what the latest data says.

SpiceDB doesn't reject every stale or foreign token. One older than its garbage-collection window (24 hours by default) just reads newer data. So does one from another datastore, unless the server runs with `--mismatch-zed-token-behavior=error`, which turns it into a `ZedTokenError`. Don't set that flag to `min-latency`: the server then ignores such tokens, and `"at_least_as_fresh"` guarantees nothing.

**On LangGraph Server, everyone is checked as the same user, or as nobody.** With a custom auth handler, its `identity` is the SpiceDB subject ID, so return the ID your relationships use. Without one, there's no authenticated user, and each request's `context` or `configurable` is used.

**Can't connect.** Run `docker ps` to check SpiceDB is running, then check the endpoint and port. A TLS client can't talk to a plaintext server or the reverse, so make sure `use_tls` matches how the server was started.

**`address already in use` when starting SpiceDB.** Something else has port 50051. Map another one, `docker run --rm -p 50052:50051 authzed/spicedb serve --grpc-preshared-key "somerandomkeyhere"`, and use `localhost:50052`.

**Schema errors.** `zed schema read --endpoint localhost:50051 --token somerandomkeyhere --insecure` shows the schema SpiceDB actually has. Names are case-sensitive.
