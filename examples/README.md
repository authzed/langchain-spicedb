# Examples

One runnable script per component. Each writes the schema and its test data at startup, replacing SpiceDB's schema and its `article` relationships, so point them at a throwaway SpiceDB. If the SpiceDB defines anything besides `user` and `article`, they stop before changing it.

## Set up

Start SpiceDB:

```bash
docker run --rm -p 50051:50051 authzed/spicedb serve --grpc-preshared-key "somerandomkeyhere"
```

From the repository root, install the package, what the examples use, and the LangChain integration for your model provider:

```bash
pip install -e ".[langgraph]" langchain python-dotenv langchain-anthropic  # or langchain-openai, ...
```

The scripts read these environment variables, or a `.env` file in the repository root:

```bash
SPICEDB_ENDPOINT=localhost:50051       # the default
SPICEDB_TOKEN=somerandomkeyhere        # the default
LLM_MODEL=anthropic:claude-sonnet-5-5  # optional; turns on LLM answers
ANTHROPIC_API_KEY=sk-ant-...           # the key for that provider, e.g. OPENAI_API_KEY for openai:
SUBJECT_ID=alice                       # optional; the user for the LangGraph examples
```

`LLM_MODEL` is any `provider:model` string that LangChain's `init_chat_model` accepts, such as `anthropic:claude-sonnet-5-5` or `openai:<model>`. Without it, every script except `tool_example.py` still runs and shows which documents each user gets. With it, they also generate answers.

## The scripts

| Script | Shows | Without `LLM_MODEL` |
|---|---|---|
| `retriever_example.py` | `SpiceDBAuthFilter` post-filtering an LCEL chain | Filters the same documents for alice, tim and a user with no access |
| `prefilter_retriever_example.py` | `SpiceDBPreFilterRetriever` pre-filtering an LCEL chain | Prints the IDs each user's search is limited to, and what comes back |
| `tool_example.py` | `SpiceDBPermissionTool` and `SpiceDBBulkPermissionTool` in a `create_agent` agent | Needs a model |
| `langgraph_postfilter_example.py` | `create_check_permissions_node` in a retrieve, authorize, generate graph | Prints the graph, the authorized documents and the `auth_results` metrics |
| `langgraph_prefilter_example.py` | `create_lookup_resources_node` replacing the retrieve step | Prints the graph and which articles were never fetched |

Run any of them from the repository root:

```bash
python examples/retriever_example.py
SUBJECT_ID=tim python examples/langgraph_postfilter_example.py
```

Like a server would, every script passes the user at call time: in `config={"configurable": {"subject_id": ...}}` for chains, retrievers and tools, and in `context=` for LangGraph.

`common.py` holds the setup the scripts share: the check that stops before changing a SpiceDB they didn't set up, writing `schema.zed` and each script's relationships, and the chat model `LLM_MODEL` names. Each script imports it from its own folder, so run them by path as above, not with `python -m`, and copy `common.py` along with any script you take elsewhere. To load the schema yourself, run `zed schema write examples/schema.zed`.

## If something goes wrong

Check that SpiceDB is running and ask it directly:

```bash
docker ps | grep spicedb
zed permission check article:123 view user:tim \
  --endpoint localhost:50051 --token somerandomkeyhere --insecure
```

The configuration guide's [troubleshooting section](../docs/configuration.md#when-something-looks-wrong) covers connection errors, empty results and schema errors.
