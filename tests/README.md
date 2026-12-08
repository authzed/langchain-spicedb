# Tests

The unit tests run anywhere in a few seconds. The integration tests need a real SpiceDB, because a fake can only ever agree with itself.

## Unit tests

```bash
pip install -e ".[test]"
pytest tests/unit_tests
```

`test_examples.py` imports each example script to check it won't change a SpiceDB it didn't set up. It needs `python-dotenv`, and `tool_example.py` needs `langchain`; the `dev` extra installs both, and without them those tests skip.

`test_retries.py` serves the fake SpiceDB below over a real local gRPC server that fails on demand, because retries happen in the gRPC channel the fake otherwise replaces.

Two tests in `test_connection.py` start a small gRPC server and reach it through this machine's network address rather than `localhost`, the way a docker-compose client would. Some firewalls (macOS in stealth mode, for one) block that, and the tests skip.

### A fake SpiceDB instead of mocks

Most unit tests use the `fake_spicedb` fixture from `unit_tests/conftest.py`. It replaces only the connection the authorizer opens, so everything above it, from building requests to consistency and error handling, runs for real. It answers sync and async calls with real authzed protobuf messages and records every request.

```python
import pytest
from langchain_core.documents import Document

from langchain_spicedb import SpiceDBAuthFilter


@pytest.mark.asyncio
async def test_bob_only_sees_the_roadmap(fake_spicedb):
    fake_spicedb.allowed = {"roadmap"}
    auth = SpiceDBAuthFilter(resource_type="article", resource_id_key="article_id")

    docs = await auth.ainvoke(
        [
            Document("Q3 roadmap", metadata={"article_id": "roadmap"}),
            Document("Salary bands", metadata={"article_id": "salaries"}),
        ],
        config={"configurable": {"subject_id": "bob"}},
    )

    assert [doc.metadata["article_id"] for doc in docs] == ["roadmap"]
    assert set(fake_spicedb.subject_ids()) == {"bob"}
```

What you can set on it:

| Attribute | Effect |
|---|---|
| `allowed` | Resource IDs that checks report as `HAS_PERMISSION`; everything else is denied |
| `lookup_results` | `(resource_id, LookupPermissionship)` pairs that `LookupResources` streams back |
| `item_errors` | `resource_id -> (gRPC code, message)` for bulk-check items SpiceDB fails to evaluate |
| `error` | An exception every call raises |
| `stream_error` | An exception `LookupResources` raises after streaming its results |
| `revision` | The ZedToken every response reports |

Afterwards you can inspect `requests`, `metadata` (what was sent with each request, token included), `connections` (one `"sync"` or `"async"` entry per connection opened) and `subject_ids()`. To fail a call with a gRPC status, set `error` to a `FakeRpcError(grpc.StatusCode.X, "details")` from the same file.

## Integration tests

Start a SpiceDB you don't mind losing, because the tests replace its schema and write relationships:

```bash
docker run --rm -p 50051:50051 authzed/spicedb serve --grpc-preshared-key "somerandomkeyhere"
```

Then point the tests at it:

```bash
SPICEDB_ENDPOINT=localhost:50051 SPICEDB_TOKEN=somerandomkeyhere pytest tests/integration_tests
```

Without `SPICEDB_ENDPOINT`, they skip. Write the endpoint with `localhost`, not `127.0.0.1`: two TLS tests skip themselves only when it says `localhost`, and otherwise try TLS against your plaintext server and fail.

GitHub Actions runs both suites on Python 3.11 to 3.15, with SpiceDB started by `authzed/action-spicedb` (see `.github/workflows/test.yaml`).

## Writing a new test

- For a bug fix, write the test first and watch it fail for the reason the bug report gives.
- In unit tests, use `fake_spicedb` rather than mocking `SpiceDBAuthorizer`, so the code that builds requests is tested too.
- In integration tests, write relationships for a fresh user ID, pass the write's ZedToken to the check, and assert the exact answer. A test that accepts either "true" or "false" can't fail.
