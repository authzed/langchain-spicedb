"""Shared fixtures for unit tests."""

from unittest.mock import patch

import grpc
import pytest
from authzed.api.v1 import (
    CheckBulkPermissionsPair,
    CheckBulkPermissionsResponse,
    CheckBulkPermissionsResponseItem,
    CheckPermissionResponse,
    LookupResourcesResponse,
    ZedToken,
)
from google.rpc.status_pb2 import Status

# SpiceDB rejects CheckBulkPermissions requests with more items than this
MAX_BULK_CHECK_ITEMS = 10_000


class FakeRpcError(grpc.RpcError):
    """A failed gRPC call, as grpc raises it, with the status code SpiceDB answered."""

    def __init__(self, code: grpc.StatusCode, details: str = ""):
        super().__init__(details)
        self._code = code
        self._details = details

    def code(self):
        return self._code

    def details(self):
        return self._details


class FakeSpiceDB:
    """
    Stands in for SpiceDB's permissions service so the real SpiceDBAuthorizer code runs.

    Answers with real protobuf responses and records every request. This object
    serves sync calls; FakeSpiceDB.aio serves the same data to async calls.
    """

    def __init__(self):
        # Resource IDs that checks report as HAS_PERMISSION; everything else is NO_PERMISSION
        self.allowed: set[str] = set()
        # (resource_id, LookupPermissionship) pairs streamed back by LookupResources
        self.lookup_results: list[tuple[str, int]] = []
        self.requests: list = []
        # Metadata and timeout sent with each request, in the same order as requests
        self.metadata: list = []
        self.timeouts: list = []
        # "sync" or "async" for every connection the authorizer opened, and its max_attempts
        self.connections: list[str] = []
        self.max_attempts: list[int] = []
        # ZedToken for the revision every response reports it was evaluated at
        self.revision = "fake-revision"
        # resource_id -> (gRPC status code, message) for bulk items SpiceDB fails to check
        self.item_errors: dict[str, tuple[int, str]] = {}
        # If set, every call records its request and then raises this
        self.error: Exception | None = None
        # If set, LookupResources streams its results and then raises this, as gRPC does
        # when the server fails a stream it has started
        self.stream_error: Exception | None = None
        self.aio = AsyncFakeSpiceDB(self)

    def _record(self, request, metadata, timeout):
        self.requests.append(request)
        self.metadata.append(metadata)
        self.timeouts.append(timeout)
        if self.error:
            raise self.error

    def _permissionship(self, resource_id: str) -> int:
        if resource_id in self.allowed:
            return CheckPermissionResponse.PERMISSIONSHIP_HAS_PERMISSION
        return CheckPermissionResponse.PERMISSIONSHIP_NO_PERMISSION

    def CheckPermission(self, request, metadata=None, timeout=None):
        self._record(request, metadata, timeout)
        return CheckPermissionResponse(
            checked_at=ZedToken(token=self.revision),
            permissionship=self._permissionship(request.resource.object_id),
        )

    def CheckBulkPermissions(self, request, metadata=None, timeout=None):
        self._record(request, metadata, timeout)
        if len(request.items) > MAX_BULK_CHECK_ITEMS:
            raise ValueError(
                f"check count of {len(request.items)} is greater than maximum allowed "
                f"of {MAX_BULK_CHECK_ITEMS}"
            )
        return CheckBulkPermissionsResponse(
            checked_at=ZedToken(token=self.revision),
            pairs=[self._bulk_pair(item) for item in request.items],
        )

    def _bulk_pair(self, item) -> CheckBulkPermissionsPair:
        resource_id = item.resource.object_id
        if resource_id in self.item_errors:
            code, message = self.item_errors[resource_id]
            return CheckBulkPermissionsPair(request=item, error=Status(code=code, message=message))
        return CheckBulkPermissionsPair(
            request=item,
            item=CheckBulkPermissionsResponseItem(permissionship=self._permissionship(resource_id)),
        )

    def LookupResources(self, request, metadata=None, timeout=None):
        self._record(request, metadata, timeout)
        responses = [
            LookupResourcesResponse(
                looked_up_at=ZedToken(token=self.revision),
                resource_object_id=resource_id,
                permissionship=permissionship,
            )
            for resource_id, permissionship in self.lookup_results
        ]

        def stream():
            yield from responses
            if self.stream_error:
                raise self.stream_error

        return stream()

    def subject_ids(self) -> list[str]:
        """Subject IDs sent to SpiceDB, one per checked item."""
        ids = []
        for request in self.requests:
            items = getattr(request, "items", None) or [request]
            ids.extend(item.subject.object.object_id for item in items)
        return ids


class AsyncFakeSpiceDB:
    """The async face of a FakeSpiceDB, shaped like a stub on a grpc.aio channel."""

    def __init__(self, fake: FakeSpiceDB):
        self._fake = fake

    async def CheckPermission(self, request, metadata=None, timeout=None):
        return self._fake.CheckPermission(request, metadata, timeout)

    async def CheckBulkPermissions(self, request, metadata=None, timeout=None):
        return self._fake.CheckBulkPermissions(request, metadata, timeout)

    def LookupResources(self, request, metadata=None, timeout=None):
        responses = self._fake.LookupResources(request, metadata, timeout)

        async def stream():
            for response in responses:
                yield response

        return stream()


@pytest.fixture
def fake_spicedb():
    """Route every SpiceDB connection the authorizer opens to a FakeSpiceDB."""
    fake = FakeSpiceDB()

    def connect(endpoint, use_tls, aio, max_attempts):
        fake.connections.append("async" if aio else "sync")
        fake.max_attempts.append(max_attempts)
        return fake.aio if aio else fake

    with patch("langchain_spicedb.core._connect", side_effect=connect):
        yield fake
