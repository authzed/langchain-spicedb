"""Connection tests against a real in-process gRPC server."""

import asyncio
import copy
import pickle
import socket
import threading
import time
import traceback
from concurrent import futures

import grpc
import pytest
from authzed.api.v1 import CheckPermissionResponse
from authzed.api.v1.permission_service_pb2_grpc import (
    PermissionsServiceServicer,
    add_PermissionsServiceServicer_to_server,
)
from langchain_core.documents import Document

from langchain_spicedb.core import SpiceDBAuthorizer

TOKEN = "connection-test-token"


class AlwaysAllow(PermissionsServiceServicer):
    """Grants every check made with the expected bearer token."""

    def CheckPermission(self, request, context):
        if ("authorization", f"Bearer {TOKEN}") not in context.invocation_metadata():
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "missing or wrong bearer token")
        return CheckPermissionResponse(
            permissionship=CheckPermissionResponse.PERMISSIONSHIP_HAS_PERMISSION
        )


def non_loopback_ip():
    """This machine's address on its default route, like a docker-compose host name."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            # Connecting a UDP socket only picks a route; no packet is sent
            sock.connect(("192.0.2.1", 9))
        except OSError:
            return None
        ip = sock.getsockname()[0]
    return None if ip.startswith("127.") else ip


@pytest.fixture(params=["loopback", "non-loopback"])
def endpoint(request):
    """
    A plaintext gRPC server, reached through localhost or through a non-loopback
    address the way a docker-compose service name would be.
    """
    ip = "127.0.0.1" if request.param == "loopback" else non_loopback_ip()
    if ip is None:
        pytest.skip("no non-loopback network interface")

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    add_PermissionsServiceServicer_to_server(AlwaysAllow(), server)
    port = server.add_insecure_port(f"{ip}:0")
    server.start()
    endpoint = f"{ip}:{port}"

    # Some host firewalls (macOS in stealth mode) drop traffic to the machine's
    # own non-loopback address, so make sure plain gRPC can get through first
    with grpc.insecure_channel(endpoint) as channel:
        try:
            grpc.channel_ready_future(channel).result(timeout=1)
        except grpc.FutureTimeoutError:
            server.stop(grace=None)
            pytest.skip(f"this machine cannot reach itself at {ip}")

    yield endpoint
    server.stop(grace=None)


@pytest.mark.asyncio
async def test_plaintext_connection_sends_token(endpoint):
    authorizer = SpiceDBAuthorizer(spicedb_endpoint=endpoint, spicedb_token=TOKEN, use_tls=False)

    assert await authorizer.check_permission(subject_id="alice", resource_id="123")


def test_sync_plaintext_connection_sends_token(endpoint):
    authorizer = SpiceDBAuthorizer(spicedb_endpoint=endpoint, spicedb_token=TOKEN, use_tls=False)

    assert authorizer.check_permission_sync(subject_id="alice", resource_id="123")


@pytest.mark.parametrize(
    "make_copy",
    [copy.copy, copy.deepcopy, lambda authorizer: pickle.loads(pickle.dumps(authorizer))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_copy_of_a_connected_authorizer_connects_on_its_own(endpoint, make_copy):
    authorizer = SpiceDBAuthorizer(spicedb_endpoint=endpoint, spicedb_token=TOKEN)
    authorizer.check_permission_sync(subject_id="alice", resource_id="123")
    asyncio.run(authorizer.check_permission(subject_id="alice", resource_id="123"))

    copied = make_copy(authorizer)

    assert copied.check_permission_sync(subject_id="alice", resource_id="123")
    assert asyncio.run(copied.check_permission(subject_id="alice", resource_id="123"))


class NeverAnswers(PermissionsServiceServicer):
    """Holds every check open, like a SpiceDB that has stalled."""

    def __init__(self):
        self.release = threading.Event()

    def CheckPermission(self, request, context):
        self.release.wait(10)
        return CheckPermissionResponse()


@pytest.fixture
def stalled_endpoint():
    servicer = NeverAnswers()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    add_PermissionsServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    yield f"127.0.0.1:{port}"
    servicer.release.set()
    server.stop(grace=None)


@pytest.mark.asyncio
async def test_call_to_a_stalled_server_fails_after_the_timeout(stalled_endpoint):
    authorizer = SpiceDBAuthorizer(
        spicedb_endpoint=stalled_endpoint, spicedb_token=TOKEN, timeout=0.2
    )
    start = time.monotonic()

    with pytest.raises(grpc.aio.AioRpcError) as raised:
        await authorizer.check_permission(subject_id="alice", resource_id="123")

    assert raised.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    assert time.monotonic() - start < 2


def test_sync_call_to_a_stalled_server_fails_after_the_timeout(stalled_endpoint):
    authorizer = SpiceDBAuthorizer(
        spicedb_endpoint=stalled_endpoint, spicedb_token=TOKEN, timeout=0.2
    )
    start = time.monotonic()

    with pytest.raises(grpc.RpcError) as raised:
        authorizer.check_permission_sync(subject_id="alice", resource_id="123")

    assert raised.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    assert time.monotonic() - start < 2


class RejectsEverything(PermissionsServiceServicer):
    """Fails every call, as SpiceDB does for a permission its schema doesn't define."""

    def CheckPermission(self, request, context):
        context.abort(grpc.StatusCode.FAILED_PRECONDITION, "permission not found")

    CheckBulkPermissions = CheckPermission
    LookupResources = CheckPermission


@pytest.fixture
def rejecting_endpoint():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    add_PermissionsServiceServicer_to_server(RejectsEverything(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    yield f"127.0.0.1:{port}"
    server.stop(grace=None)


OPERATION_ARGS = {
    "check_permission": {"subject_id": "alice", "resource_id": "123"},
    "filter_documents": {
        "documents": [Document(page_content="x", metadata={"resource_id": "123"})],
        "subject_id": "alice",
    },
    "lookup_resources": {"subject_id": "alice"},
}


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("operation", OPERATION_ARGS)
def test_failed_call_leaves_no_token_in_traceback_locals(rejecting_endpoint, operation, mode):
    """Error reporters such as Sentry record the local variables of every frame in a traceback."""
    authorizer = SpiceDBAuthorizer(spicedb_endpoint=rejecting_endpoint, spicedb_token=TOKEN)
    args = OPERATION_ARGS[operation]

    with pytest.raises(grpc.RpcError) as raised:
        if mode == "sync":
            getattr(authorizer, f"{operation}_sync")(**args)
        else:
            asyncio.run(getattr(authorizer, operation)(**args))

    report = traceback.TracebackException.from_exception(raised.value, capture_locals=True)
    assert TOKEN not in "".join(report.format())
