"""
Core SpiceDB Authorization Engine

This module provides framework-agnostic authorization logic that can be used
with any RAG pipeline, regardless of the framework (LangChain, LangGraph, etc.)
or vector store (Pinecone, FAISS, Weaviate, etc.).
"""

import asyncio
import json
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import grpc
from authzed.api.v1 import (
    CheckBulkPermissionsRequest,
    CheckBulkPermissionsRequestItem,
    CheckBulkPermissionsResponse,
    CheckPermissionRequest,
    CheckPermissionResponse,
    Consistency,
    LookupResourcesRequest,
    LookupResourcesResponse,
    ObjectReference,
    SubjectReference,
    ZedToken,
)
from authzed.api.v1.permission_service_pb2 import LookupPermissionship
from authzed.api.v1.permission_service_pb2_grpc import PermissionsServiceStub
from pydantic import SecretStr

ConsistencyMode = Literal["minimize_latency", "at_least_as_fresh", "fully_consistent"]
CONSISTENCY_MODES = get_args(ConsistencyMode)

# SpiceDB rejects CheckBulkPermissions requests with more items than this
MAX_BULK_CHECK_ITEMS = 10_000

# Tries per SpiceDB request for failures that usually pass on their own; gRPC allows up to 5
DEFAULT_MAX_ATTEMPTS = 4
MAX_ATTEMPTS_LIMIT = 5
# gRPC waits about this long before the first retry and doubles it up to the maximum. Keep it
# at 1.25ms or more: gRPC jitters the wait by x0.8-1.2 and truncates it to whole milliseconds,
# and since grpcio 1.72 it silently drops a retry whose wait comes out as 0ms, so the call
# fails at its deadline, or before grpcio 1.84 hangs forever (grpc/grpc#41036, #44124)
_RETRY_INITIAL_BACKOFF = "0.1s"
_RETRY_MAX_BACKOFF = "1s"

# Fields of SpiceDB responses (and of CheckResult, LookupResult) that carry a revision's ZedToken
_TOKEN_FIELDS = ("written_at", "deleted_at", "checked_at", "looked_up_at")

# Passed as the zedtoken to read fully consistent whatever the authorizer's consistency. The
# LangGraph nodes use it when two ZedTokens disagree: tokens can't be compared, and a fully
# consistent read is at least as fresh as both
_FRESHER_THAN_ANY_TOKEN = object()


class PermissionCheckError(Exception):
    """SpiceDB could not evaluate the permission check for a resource."""

    def __init__(self, message: str, code: grpc.StatusCode | None = None):
        super().__init__(message)
        self.code = code
        """The gRPC status SpiceDB reported, e.g. FAILED_PRECONDITION for an unknown permission."""


class ZedTokenError(PermissionCheckError):
    """
    SpiceDB can't read at the ZedToken passed in: it's malformed, from a revision this
    SpiceDB doesn't have (another SpiceDB, or a restored database), or from another datastore.
    """


class MissingZedTokenError(ValueError):
    """consistency="at_least_as_fresh" requires a ZedToken, and the call didn't have one."""


@dataclass(frozen=True)
class CheckResult:
    """Whether the subject has the permission, and the revision SpiceDB checked at."""

    allowed: bool
    checked_at: str | None


@dataclass(frozen=True)
class LookupResult:
    """The resources the subject has the permission on, and the revision SpiceDB used."""

    resource_ids: list[str]
    looked_up_at: str | None


def _token_string(zedtoken: Any) -> str | None:
    """
    The token from anything that holds one: a string, a ZedToken, or a SpiceDB response
    such as WriteRelationshipsResponse. A blank token counts as none.
    """
    value = zedtoken
    field_name = next((name for name in _TOKEN_FIELDS if hasattr(value, name)), None)
    if field_name:
        value = getattr(value, field_name)
    if isinstance(value, ZedToken):
        value = value.token
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(
            "zedtoken must be a ZedToken, its token string, or a SpiceDB response that "
            f"carries one such as WriteRelationshipsResponse, not {type(zedtoken).__name__}"
        )
    return value.strip() or None


def _sent_token(consistency: Consistency) -> str | None:
    """The caller's ZedToken this request sends, if any."""
    if consistency.HasField("at_least_as_fresh"):
        return consistency.at_least_as_fresh.token
    return None


def _is_zedtoken_error(code: grpc.StatusCode | None, details: str) -> bool:
    """Whether SpiceDB's error means it can't read at the ZedToken the request sent."""
    return (
        (code == grpc.StatusCode.INVALID_ARGUMENT and "revision" in details)
        or code == grpc.StatusCode.OUT_OF_RANGE
        or "different datastore instance" in details
    )


def _zedtoken_error(token: str, code: grpc.StatusCode | None, details: str) -> ZedTokenError:
    shown = token if len(token) <= 16 else f"{token[:12]}..."
    return ZedTokenError(
        f"SpiceDB can't read at ZedToken {shown!r} "
        f"({code.name if code else 'UNKNOWN'}): {details}. Pass a token this SpiceDB "
        "issued, such as the written_at token of your last relationship write; a token "
        "from another SpiceDB or from before a database restore doesn't work.",
        code=code,
    )


@contextmanager
def _zedtoken_errors(consistency: Consistency) -> Iterator[None]:
    """Raise ZedTokenError when SpiceDB can't read at the ZedToken this request sent."""
    token = _sent_token(consistency)
    try:
        yield
    except grpc.RpcError as error:
        code, details = error.code(), error.details() or ""
        if token and _is_zedtoken_error(code, details):
            raise _zedtoken_error(token, code, details) from error
        raise


class _MaskedHeader(str):
    """
    A call metadata value that gRPC sends as is but that prints masked.

    grpc keeps the metadata in local variables while it makes a call, and error
    reporters such as Sentry record the locals of every frame in a traceback.
    Slices stay masked, because rich and structlog shorten long strings that way.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "'**********'"

    def __str__(self) -> str:
        return "**********"

    def __format__(self, format_spec: str) -> str:
        return "**********"

    def __getitem__(self, key: Any) -> "_MaskedHeader":
        return _MaskedHeader(str.__getitem__(self, key))


def _retry_policy(max_attempts: int) -> str:
    """
    A gRPC service config that retries SpiceDB calls failing in ways that usually pass on
    their own: SpiceDB unreachable (a restart, a deploy, a network blip) or shedding load.
    The wait between attempts starts at about 0.1s and doubles, up to 1s. Every call only
    reads, so retrying is safe.
    """
    return json.dumps(
        {
            "methodConfig": [
                {
                    "name": [{"service": "authzed.api.v1.PermissionsService"}],
                    "retryPolicy": {
                        "maxAttempts": max_attempts,
                        "initialBackoff": _RETRY_INITIAL_BACKOFF,
                        "maxBackoff": _RETRY_MAX_BACKOFF,
                        "backoffMultiplier": 2,
                        "retryableStatusCodes": ["UNAVAILABLE", "RESOURCE_EXHAUSTED"],
                    },
                }
            ],
            # Stops retrying while most calls to this server fail, so an overloaded
            # SpiceDB isn't hit harder, and starts again as calls succeed
            "retryThrottling": {"maxTokens": 10, "tokenRatio": 0.1},
        }
    )


def _connect(endpoint: str, use_tls: bool, aio: bool, max_attempts: int) -> PermissionsServiceStub:
    """
    Open a channel to SpiceDB's permissions service.

    The token is sent as call metadata rather than as channel credentials, because
    gRPC only lets a plaintext channel carry credentials to localhost. That would
    break hosts such as "spicedb:50051" in docker-compose.
    """
    channels = grpc.aio if aio else grpc
    # gRPC rejects a retry policy of a single attempt, so no retries means no policy
    options = [("grpc.service_config", _retry_policy(max_attempts))] if max_attempts > 1 else []
    if use_tls:
        channel = channels.secure_channel(endpoint, grpc.ssl_channel_credentials(), options)
    else:
        channel = channels.insecure_channel(endpoint, options)
    return PermissionsServiceStub(channel)


def _authorized_resource_ids(responses: Iterable[LookupResourcesResponse]) -> list[str]:
    """
    Unique IDs of the resources LookupResources found the subject has permission on.

    Results can repeat. CONDITIONAL means a caveat is missing context, which is not
    access; this matches check_permission, which only accepts HAS_PERMISSION.
    """
    authorized_ids: dict[str, None] = {}
    for response in responses:
        if response.permissionship == LookupPermissionship.LOOKUP_PERMISSIONSHIP_HAS_PERMISSION:
            authorized_ids[response.resource_object_id] = None
    return list(authorized_ids)


def _check_result(response: CheckPermissionResponse) -> CheckResult:
    return CheckResult(
        allowed=response.permissionship == CheckPermissionResponse.PERMISSIONSHIP_HAS_PERMISSION,
        checked_at=response.checked_at.token or None,
    )


def _lookup_result(responses: list[LookupResourcesResponse]) -> LookupResult:
    """Every response carries the revision; with no responses there's none to report."""
    return LookupResult(
        resource_ids=_authorized_resource_ids(responses),
        looked_up_at=(responses[0].looked_up_at.token or None) if responses else None,
    )


def _keep_authorized_documents(
    documents: list[Any], authorized_ids: list[str], resource_id_key: str
) -> list[Any]:
    """
    The documents whose resource ID is in authorized_ids, in search order.

    A working pre-filter already guarantees this. Checking again means a filter the
    vector store ignores (a wrong keyword, a shape it doesn't support) can't return
    documents the subject may not see. Documents without the ID key are dropped too.
    """
    allowed = set(authorized_ids)
    return [
        doc
        for doc in documents
        if (rid := doc.metadata.get(resource_id_key)) is not None and str(rid) in allowed
    ]


def _batches(resource_ids: list[str]) -> list[list[str]]:
    return [
        resource_ids[i : i + MAX_BULK_CHECK_ITEMS]
        for i in range(0, len(resource_ids), MAX_BULK_CHECK_ITEMS)
    ]


def _authorized_by_bulk_check(
    response: CheckBulkPermissionsResponse,
    resource_ids: list[str],
    resource_type: str,
    consistency: Consistency,
) -> list[str]:
    """
    IDs from a CheckBulkPermissions response that have HAS_PERMISSION.

    Raises PermissionCheckError if SpiceDB could not check an item, rather than
    reporting it as denied, so a broken schema or request doesn't look like a
    user without access. SpiceDB reports a ZedToken from the future per item, so
    that raises ZedTokenError.
    """
    authorized_ids = []
    token = _sent_token(consistency)
    for resource_id, pair in zip(resource_ids, response.pairs):
        if pair.HasField("error"):
            code = next((c for c in grpc.StatusCode if c.value[0] == pair.error.code), None)
            if token and _is_zedtoken_error(code, pair.error.message):
                raise _zedtoken_error(token, code, pair.error.message)
            raise PermissionCheckError(
                f"SpiceDB could not check {resource_type}:{resource_id} "
                f"({code.name if code else pair.error.code}): {pair.error.message}",
                code=code,
            )
        if pair.item.permissionship == CheckPermissionResponse.PERMISSIONSHIP_HAS_PERMISSION:
            authorized_ids.append(resource_id)
    return authorized_ids


@dataclass
class AuthorizationResult:
    """
    Result of authorization check with metrics.

    Attributes:
        authorized_documents: Documents that passed authorization
        total_retrieved: Total number of documents checked
        total_authorized: Number of documents authorized
        authorization_rate: Percentage of documents authorized (0.0 to 1.0)
        denied_resource_ids: List of resource IDs that were denied
        check_latency_ms: Total time spent on authorization checks in milliseconds
        checked_at: ZedToken of the SpiceDB revision the checks were evaluated at,
            or None if no check was made
    """

    authorized_documents: list[Any]
    total_retrieved: int
    total_authorized: int
    authorization_rate: float
    denied_resource_ids: list[str] = field(default_factory=list)
    check_latency_ms: float = 0.0
    checked_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "total_retrieved": self.total_retrieved,
            "total_authorized": self.total_authorized,
            "authorization_rate": self.authorization_rate,
            "denied_resource_ids": self.denied_resource_ids,
            "check_latency_ms": self.check_latency_ms,
            "checked_at": self.checked_at,
        }


class SpiceDBAuthorizer:
    """
    Core SpiceDB authorization engine for RAG pipelines.

    This class provides document filtering based on SpiceDB permissions.
    It's framework-agnostic and can be used with any RAG implementation.

    Each operation has an async method and a synchronous ``*_sync`` twin. The sync
    methods use their own gRPC channel, so they also work where an event loop is
    already running, such as a Jupyter notebook.

    Example:
        >>> authorizer = SpiceDBAuthorizer(
        ...     spicedb_endpoint="localhost:50051",
        ...     spicedb_token="somerandomkeyhere",
        ...     resource_type="article",
        ... )
        >>> result = await authorizer.filter_documents(docs, subject_id="alice")
        >>> print(f"Authorized {result.total_authorized}/{result.total_retrieved}")
    """

    def __init__(
        self,
        spicedb_endpoint: str = "localhost:50051",
        spicedb_token: str | SecretStr = "somerandomkeyhere",
        resource_type: str = "document",
        subject_type: str = "user",
        permission: str = "view",
        resource_id_key: str = "resource_id",
        use_tls: bool = False,
        consistency: ConsistencyMode = "minimize_latency",
        timeout: float | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ):
        """
        Initialize SpiceDB authorizer.

        Args:
            spicedb_endpoint: SpiceDB server address (e.g., "localhost:50051")
            spicedb_token: Pre-shared key for SpiceDB authentication
            resource_type: SpiceDB resource type (e.g., "document", "article")
            subject_type: SpiceDB subject type (e.g., "user", "service")
            permission: Permission to check (e.g., "view", "edit")
            resource_id_key: Key in document metadata containing resource ID
            use_tls: Whether to use TLS for SpiceDB connection
            consistency: How fresh SpiceDB reads must be. "minimize_latency" (SpiceDB's
                default) may use data a few seconds old; pass a ZedToken per call to read
                your own writes. "at_least_as_fresh" requires that ZedToken on every call
                and raises MissingZedTokenError without one. "fully_consistent" always
                reads the latest data but bypasses SpiceDB's cache.
            timeout: Seconds each SpiceDB request may take before it fails with
                DEADLINE_EXCEEDED. None (the default) waits indefinitely, so a stalled
                server blocks the call. A bulk check of more than 10,000 resources is
                several requests, each with this timeout.
            max_attempts: How many times to try a request that fails with UNAVAILABLE or
                RESOURCE_EXHAUSTED, failures that usually pass on their own, such as a
                SpiceDB restart. 4 (the default) waits about 0.1s, 0.2s and 0.4s between
                attempts; 1 turns retries off; 5 is gRPC's limit. Other failures, such as
                a wrong token, aren't retried, and timeout covers all attempts together.
        """
        if consistency not in CONSISTENCY_MODES:
            raise ValueError(
                f"Unknown consistency {consistency!r}; expected one of {CONSISTENCY_MODES}"
            )
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or not 1 <= max_attempts <= MAX_ATTEMPTS_LIMIT
        ):
            # gRPC refuses a retry policy of one attempt and silently caps it at 5
            raise ValueError(
                f"max_attempts must be a whole number from 1 (no retries) to "
                f"{MAX_ATTEMPTS_LIMIT}, gRPC's limit; got {max_attempts!r}"
            )

        self.spicedb_endpoint = spicedb_endpoint
        # Kept as SecretStr so printing or logging the authorizer doesn't reveal it
        self.spicedb_token = SecretStr(
            spicedb_token.get_secret_value()
            if isinstance(spicedb_token, SecretStr)
            else spicedb_token
        )
        self.resource_type = resource_type
        self.subject_type = subject_type
        self.permission = permission
        self.resource_id_key = resource_id_key
        self.use_tls = use_tls
        self.consistency = consistency
        self.timeout = timeout
        self.max_attempts = max_attempts

        self._metadata = (
            ("authorization", _MaskedHeader(f"Bearer {self.spicedb_token.get_secret_value()}")),
        )

        self._reset_connections()

    def _reset_connections(self) -> None:
        # Channels are opened on first use. Sync calls share one channel. Async calls
        # need one per event loop, because a grpc.aio channel is bound to the loop it
        # was created in. Each thread keeps the one for the loop it last ran, so
        # threads that run their own loops don't swap channels under each other.
        self._sync_stub: PermissionsServiceStub | None = None
        self._sync_stub_lock = threading.Lock()
        self._async_stubs = threading.local()

    # copy.copy and copy.deepcopy call these, as pickle does; the library itself never
    # pickles. Without them, copying a component, such as tool.model_copy(deep=True),
    # fails on the lock or an open channel. A copy leaves those out and opens its own.
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for name in ("_sync_stub", "_sync_stub_lock", "_async_stubs"):
            del state[name]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._reset_connections()

    @property
    def _sync_permissions(self) -> PermissionsServiceStub:
        if self._sync_stub is None:
            with self._sync_stub_lock:
                if self._sync_stub is None:
                    self._sync_stub = _connect(
                        self.spicedb_endpoint,
                        self.use_tls,
                        aio=False,
                        max_attempts=self.max_attempts,
                    )
        return self._sync_stub

    @property
    def _async_permissions(self) -> PermissionsServiceStub:
        loop = asyncio.get_running_loop()
        this_thread = self._async_stubs
        if getattr(this_thread, "loop", None) is not loop:
            this_thread.stub = _connect(
                self.spicedb_endpoint, self.use_tls, aio=True, max_attempts=self.max_attempts
            )
            this_thread.loop = loop
        return this_thread.stub

    def _consistency(self, zedtoken: Any) -> Consistency:
        """
        Build the consistency for a read, before any request is sent.

        fully_consistent already sees every write, so it wins over a ZedToken.
        """
        if self.consistency == "fully_consistent" or zedtoken is _FRESHER_THAN_ANY_TOKEN:
            return Consistency(fully_consistent=True)
        token = _token_string(zedtoken)
        if token:
            return Consistency(at_least_as_fresh=ZedToken(token=token))
        if self.consistency == "at_least_as_fresh":
            raise MissingZedTokenError(
                'consistency="at_least_as_fresh" needs a ZedToken on every call, usually the '
                "written_at token of your last relationship write. Pass it as zedtoken: in "
                "config['configurable'], the LangGraph run's context, or state for the "
                'LangGraph nodes. Or use consistency="minimize_latency" to make it '
                "optional. No request was sent to SpiceDB."
            )
        return Consistency(minimize_latency=True)

    async def filter_documents(
        self,
        documents: list[Any],
        subject_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        include_metrics: bool = True,
        zedtoken: Any = None,
    ) -> AuthorizationResult:
        """
        Filter documents based on SpiceDB permissions.

        This method checks each document against SpiceDB permissions and returns
        only the documents the subject has access to.

        Args:
            documents: List of documents to filter (must have .metadata dict)
            subject_id: ID of the subject (user) requesting access
            subject_type: Override default subject type
            resource_type: Override default resource type
            permission: Override default permission
            include_metrics: Whether to include detailed metrics
            zedtoken: Read data at least as fresh as this ZedToken, usually the
                written_at token from the WriteRelationships call that granted or
                revoked access

        Returns:
            AuthorizationResult containing authorized documents and metrics
        """
        start_time = time.time()
        resource_ids = self._unique_resource_ids(documents)
        authorized_ids, checked_at = await self._batch_check_permissions(
            subject_id=subject_id,
            subject_type=subject_type or self.subject_type,
            resource_ids=resource_ids,
            resource_type=resource_type or self.resource_type,
            permission=permission or self.permission,
            zedtoken=zedtoken,
        )
        return self._filter_result(
            documents, resource_ids, authorized_ids, checked_at, start_time, include_metrics
        )

    def filter_documents_sync(
        self,
        documents: list[Any],
        subject_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        include_metrics: bool = True,
        zedtoken: Any = None,
    ) -> AuthorizationResult:
        """Synchronous version of filter_documents."""
        start_time = time.time()
        resource_ids = self._unique_resource_ids(documents)
        authorized_ids, checked_at = self._batch_check_permissions_sync(
            subject_id=subject_id,
            subject_type=subject_type or self.subject_type,
            resource_ids=resource_ids,
            resource_type=resource_type or self.resource_type,
            permission=permission or self.permission,
            zedtoken=zedtoken,
        )
        return self._filter_result(
            documents, resource_ids, authorized_ids, checked_at, start_time, include_metrics
        )

    async def check(
        self,
        subject_id: str,
        resource_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> CheckResult:
        """
        Check if a subject has permission for a single resource.

        Args:
            subject_id: ID of the subject (user)
            resource_id: ID of the resource
            subject_type: Override default subject type
            resource_type: Override default resource type
            permission: Override default permission
            zedtoken: Read data at least as fresh as this ZedToken: its token string, a
                ZedToken, or a response that carries one, such as WriteRelationshipsResponse

        Returns:
            CheckResult with whether permission is granted and the ZedToken of the
            revision SpiceDB checked at

        Raises:
            MissingZedTokenError: consistency is "at_least_as_fresh" and there's no zedtoken
            ZedTokenError: SpiceDB can't read at the zedtoken
        """
        request = self._check_request(
            subject_id, resource_id, subject_type, resource_type, permission, zedtoken
        )
        with _zedtoken_errors(request.consistency):
            response = await self._async_permissions.CheckPermission(
                request, metadata=self._metadata, timeout=self.timeout
            )
        return _check_result(response)

    def check_sync(
        self,
        subject_id: str,
        resource_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> CheckResult:
        """Synchronous version of check."""
        request = self._check_request(
            subject_id, resource_id, subject_type, resource_type, permission, zedtoken
        )
        with _zedtoken_errors(request.consistency):
            response = self._sync_permissions.CheckPermission(
                request, metadata=self._metadata, timeout=self.timeout
            )
        return _check_result(response)

    async def check_permission(
        self,
        subject_id: str,
        resource_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> bool:
        """Like check, but only returns whether permission is granted."""
        result = await self.check(
            subject_id, resource_id, subject_type, resource_type, permission, zedtoken
        )
        return result.allowed

    def check_permission_sync(
        self,
        subject_id: str,
        resource_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> bool:
        """Synchronous version of check_permission."""
        return self.check_sync(
            subject_id, resource_id, subject_type, resource_type, permission, zedtoken
        ).allowed

    async def lookup(
        self,
        subject_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> LookupResult:
        """
        Look up all resources a subject has permission to access.

        Uses SpiceDB's LookupResources streaming API to return all resource
        IDs the subject is authorized to access. Results can be used to
        pre-filter a vector store search.

        Args:
            subject_id: ID of the subject (user)
            subject_type: Override default subject type
            resource_type: Override default resource type
            permission: Override default permission
            zedtoken: Read data at least as fresh as this ZedToken: its token string, a
                ZedToken, or a response that carries one, such as WriteRelationshipsResponse

        Returns:
            LookupResult with the unique authorized resource IDs (empty means no access)
            and the ZedToken of the revision SpiceDB used (None if nothing was found).
            Resources that are only conditionally permitted (a caveat needs context
            that was not supplied) are excluded.

        Raises:
            MissingZedTokenError: consistency is "at_least_as_fresh" and there's no zedtoken
            ZedTokenError: SpiceDB can't read at the zedtoken
            grpc.RpcError: Any other SpiceDB communication error
        """
        request = self._lookup_request(
            subject_id, subject_type, resource_type, permission, zedtoken
        )
        with _zedtoken_errors(request.consistency):
            responses = self._async_permissions.LookupResources(
                request, metadata=self._metadata, timeout=self.timeout
            )
            return _lookup_result([response async for response in responses])

    def lookup_sync(
        self,
        subject_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> LookupResult:
        """Synchronous version of lookup."""
        request = self._lookup_request(
            subject_id, subject_type, resource_type, permission, zedtoken
        )
        with _zedtoken_errors(request.consistency):
            responses = self._sync_permissions.LookupResources(
                request, metadata=self._metadata, timeout=self.timeout
            )
            return _lookup_result(list(responses))

    async def lookup_resources(
        self,
        subject_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> list[str]:
        """Like lookup, but only returns the authorized resource IDs."""
        result = await self.lookup(subject_id, subject_type, resource_type, permission, zedtoken)
        return result.resource_ids

    def lookup_resources_sync(
        self,
        subject_id: str,
        subject_type: str | None = None,
        resource_type: str | None = None,
        permission: str | None = None,
        zedtoken: Any = None,
    ) -> list[str]:
        """Synchronous version of lookup_resources."""
        return self.lookup_sync(
            subject_id, subject_type, resource_type, permission, zedtoken
        ).resource_ids

    async def _batch_check_permissions(
        self,
        subject_id: str,
        subject_type: str,
        resource_ids: list[str],
        resource_type: str,
        permission: str,
        zedtoken: Any = None,
    ) -> tuple[list[str], str | None]:
        """
        Check permissions for multiple resources using SpiceDB's native bulk API.

        Uses CheckBulkPermissionsRequest, which is significantly more efficient than
        making N individual CheckPermissionRequest calls. More than
        MAX_BULK_CHECK_ITEMS resources are split into several requests; the later
        ones read the snapshot the first one used, so every result comes from the
        same revision.

        Args:
            subject_id: ID of the subject (user)
            subject_type: Type of the subject (e.g., "user")
            resource_ids: List of resource IDs to check
            resource_type: Type of the resources (e.g., "article")
            permission: Permission to check (e.g., "view")
            zedtoken: Read data at least as fresh as this ZedToken

        Returns:
            Tuple of the authorized resource IDs and the ZedToken of the revision
            SpiceDB checked at (None if nothing was checked)

        Raises:
            MissingZedTokenError: consistency is "at_least_as_fresh" and there's no zedtoken,
                even if there's nothing to check
            ZedTokenError: SpiceDB can't read at the zedtoken
            PermissionCheckError: SpiceDB could not check one of the resources.
        """
        authorized_ids: list[str] = []
        checked_at: ZedToken | None = None
        first_batch = self._consistency(zedtoken)
        for batch in _batches(resource_ids):
            consistency = self._batch_consistency(first_batch, checked_at)
            with _zedtoken_errors(consistency):
                response = await self._async_permissions.CheckBulkPermissions(
                    self._bulk_request(
                        subject_id, subject_type, batch, resource_type, permission, consistency
                    ),
                    metadata=self._metadata,
                    timeout=self.timeout,
                )
            authorized_ids += _authorized_by_bulk_check(response, batch, resource_type, consistency)
            checked_at = checked_at or response.checked_at
        return authorized_ids, checked_at.token if checked_at else None

    def _batch_check_permissions_sync(
        self,
        subject_id: str,
        subject_type: str,
        resource_ids: list[str],
        resource_type: str,
        permission: str,
        zedtoken: Any = None,
    ) -> tuple[list[str], str | None]:
        """Synchronous version of _batch_check_permissions."""
        authorized_ids: list[str] = []
        checked_at: ZedToken | None = None
        first_batch = self._consistency(zedtoken)
        for batch in _batches(resource_ids):
            consistency = self._batch_consistency(first_batch, checked_at)
            with _zedtoken_errors(consistency):
                response = self._sync_permissions.CheckBulkPermissions(
                    self._bulk_request(
                        subject_id, subject_type, batch, resource_type, permission, consistency
                    ),
                    metadata=self._metadata,
                    timeout=self.timeout,
                )
            authorized_ids += _authorized_by_bulk_check(response, batch, resource_type, consistency)
            checked_at = checked_at or response.checked_at
        return authorized_ids, checked_at.token if checked_at else None

    @staticmethod
    def _batch_consistency(
        first_batch: Consistency, first_batch_checked_at: ZedToken | None
    ) -> Consistency:
        """The first batch reads as configured; later ones read the same snapshot."""
        if first_batch_checked_at:
            return Consistency(at_exact_snapshot=first_batch_checked_at)
        return first_batch

    def _subject(self, subject_id: str, subject_type: str | None) -> SubjectReference:
        return SubjectReference(
            object=ObjectReference(
                object_type=subject_type or self.subject_type,
                object_id=subject_id,
            )
        )

    def _check_request(
        self,
        subject_id: str,
        resource_id: str,
        subject_type: str | None,
        resource_type: str | None,
        permission: str | None,
        zedtoken: Any,
    ) -> CheckPermissionRequest:
        return CheckPermissionRequest(
            consistency=self._consistency(zedtoken),
            resource=ObjectReference(
                object_type=resource_type or self.resource_type,
                object_id=str(resource_id),
            ),
            permission=permission or self.permission,
            subject=self._subject(subject_id, subject_type),
        )

    def _lookup_request(
        self,
        subject_id: str,
        subject_type: str | None,
        resource_type: str | None,
        permission: str | None,
        zedtoken: Any,
    ) -> LookupResourcesRequest:
        return LookupResourcesRequest(
            consistency=self._consistency(zedtoken),
            subject=self._subject(subject_id, subject_type),
            permission=permission or self.permission,
            resource_object_type=resource_type or self.resource_type,
        )

    def _bulk_request(
        self,
        subject_id: str,
        subject_type: str,
        resource_ids: list[str],
        resource_type: str,
        permission: str,
        consistency: Consistency,
    ) -> CheckBulkPermissionsRequest:
        subject = self._subject(subject_id, subject_type)
        return CheckBulkPermissionsRequest(
            consistency=consistency,
            items=[
                CheckBulkPermissionsRequestItem(
                    resource=ObjectReference(
                        object_type=resource_type,
                        object_id=str(resource_id),
                    ),
                    permission=permission,
                    subject=subject,
                )
                for resource_id in resource_ids
            ],
        )

    def _unique_resource_ids(self, documents: list[Any]) -> list[str]:
        """Resource IDs of the documents in order; several chunks can share one ID."""
        return list(dict.fromkeys(rid for rid in map(self._get_resource_id, documents) if rid))

    def _filter_result(
        self,
        documents: list[Any],
        resource_ids: list[str],
        authorized_ids: list[str],
        checked_at: str | None,
        start_time: float,
        include_metrics: bool,
    ) -> AuthorizationResult:
        """Keep every chunk of each authorized resource, in retrieval order."""
        authorized = set(authorized_ids)
        authorized_documents = [
            doc for doc in documents if self._get_resource_id(doc) in authorized
        ]
        denied_ids = [rid for rid in resource_ids if rid not in authorized]

        return AuthorizationResult(
            authorized_documents=authorized_documents,
            total_retrieved=len(documents),
            total_authorized=len(authorized_documents),
            authorization_rate=len(authorized_documents) / len(documents) if documents else 0.0,
            denied_resource_ids=denied_ids if include_metrics else [],
            check_latency_ms=(time.time() - start_time) * 1000,
            checked_at=checked_at,
        )

    def _get_resource_id(self, doc: Any) -> str | None:
        """
        Extract resource ID from document metadata.

        Args:
            doc: Document object (must have .metadata dict)

        Returns:
            Resource ID string or None if not found
        """
        if not hasattr(doc, "metadata"):
            return None

        if not isinstance(doc.metadata, dict):
            return None

        return doc.metadata.get(self.resource_id_key)
