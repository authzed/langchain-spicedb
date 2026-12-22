"""Helpers for reading per-call settings from a LangChain RunnableConfig."""

import warnings
from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig


def configurable(config: RunnableConfig | None) -> dict[str, Any]:
    """The config's "configurable" values, or an empty dict."""
    return (config or {}).get("configurable") or {}


def authenticated_identity(config: RunnableConfig | None) -> str | None:
    """
    The identity of the user LangGraph Server authenticated for this run, if any.

    The server puts that user in configurable["langgraph_auth_user"]. Like LangGraph's own
    Runtime.server_info, only an object with an identity counts, so a plain dict that came
    in with a request isn't mistaken for it.
    """
    user = configurable(config).get("langgraph_auth_user")
    if user is None or not getattr(user, "is_authenticated", True):
        return None
    identity = getattr(user, "identity", None)
    return identity if isinstance(identity, str) and identity else None


def _context_value(config: RunnableConfig | None, key: str) -> Any:
    """A value from the context= of the LangGraph run this call is part of, if any."""
    # LangGraph keeps the run's Runtime here; langgraph.runtime.get_runtime() reads the same key
    context = getattr(configurable(config).get("__pregel_runtime"), "context", None)
    if isinstance(context, Mapping):
        return context.get(key)
    return getattr(context, key, None)


def subject_id_from(config: RunnableConfig | None, default: str | None = None) -> str | None:
    """
    The user to check permissions for, from the first source that has one: the user
    LangGraph Server authenticated, the run's context, config["configurable"], then the
    component's default. Graph state is never a source, because nodes and API callers
    can write it.
    """
    return (
        authenticated_identity(config)
        or _context_value(config, "subject_id")
        or configurable(config).get("subject_id")
        or default
    )


def zedtoken_from(config: RunnableConfig | None) -> Any:
    """The ZedToken from the run's context, else from config["configurable"]."""
    return _context_value(config, "zedtoken") or configurable(config).get("zedtoken")


def reject_constructor_zedtoken(component: str, kwargs: dict[str, Any]) -> None:
    """A ZedToken changes with every write, so it belongs to a call, not to a component."""
    if "zedtoken" in kwargs:
        raise TypeError(
            f"{component} doesn't take a zedtoken. Tokens change with every write, so pass "
            "one per call: config={'configurable': {'zedtoken': ...}} or the LangGraph run's "
            "context."
        )


def move_subject_id_into_configurable(
    config: RunnableConfig | None, subject_id: str, kwargs: dict[str, Any]
) -> dict[str, Any]:
    """
    Support the deprecated with_config(subject_id=...) by moving the subject into
    configurable, where every component reads it. Returns the new with_config kwargs.
    """
    warnings.warn(
        "with_config(subject_id=...) is deprecated; use "
        "with_config(configurable={'subject_id': ...}) instead",
        DeprecationWarning,
        stacklevel=3,
    )
    merged = {**configurable(config), **(kwargs.get("configurable") or {})}
    return {**kwargs, "configurable": {**merged, "subject_id": subject_id}}
