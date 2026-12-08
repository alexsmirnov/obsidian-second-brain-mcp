"""Message envelope, method names, timeouts and error hints of the extension bridge."""

import re
import time
import uuid
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel

BridgeMethod = Literal[
    "navigate",
    "snapshot",
    "click",
    "hover",
    "typeText",
    "selectOption",
    "listWebMCPTools",
    "invokeWebMCPTool",
    "screenshot",
    "ping",
    "newTab",
    "listTabs",
    "switchTab",
    "closeTab",
    "goBack",
    "goForward",
    "reload",
    "waitForNavigation",
    "scrollPage",
    "handleDialog",
    "evaluate",
]

DEFAULT_TIMEOUT = 60.0
TRIGGERED_NAVIGATION_MARGIN = 6.0
TRUSTED_TYPING_BASE = 5.0
TRUSTED_TYPING_PER_KEY = 0.25

_LINE_BREAK = re.compile(r"\r\n?")
_KEY_PRESS = re.compile(r"[\n\t,]")
_TYPED_BREAK = re.compile(r"[\n\t]")

# Seconds, copied from the extension's OPERATION_TIMEOUTS (milliseconds).
OPERATION_TIMEOUTS: Mapping[str, float] = MappingProxyType(
    {
        "navigate": 30.0,
        "newTab": 30.0,
        "goBack": 30.0,
        "goForward": 30.0,
        "reload": 30.0,
        "waitForNavigation": 30.0,
        "snapshot": 15.0,
        "click": 10.0,
        "hover": 10.0,
        "typeText": 10.0,
        "selectOption": 10.0,
        "screenshot": 15.0,
        "listTabs": 5.0,
        "switchTab": 5.0,
        "closeTab": 5.0,
        "listWebMCPTools": 10.0,
        "invokeWebMCPTool": 30.0,
        "scrollPage": 10.0,
        "handleDialog": 10.0,
        "evaluate": 30.0,
        "ping": 5.0,
    }
)

ERROR_RECOVERY: Mapping[str, str] = MappingProxyType(
    {
        "CONNECTION_LOST": (
            "The connection to the Chrome extension was lost. It should reconnect "
            "automatically. If not, try reloading the extension."
        ),
        "TAB_NOT_FOUND": (
            "The specified tab was not found. Use list_tabs to see available tabs."
        ),
        "STALE_SNAPSHOT": (
            "The snapshot is stale because the page has changed. Take a new "
            "page_snapshot before interacting with elements."
        ),
        "NAVIGATION_TIMEOUT": (
            "Navigation timed out. The page may still be loading. Try "
            "wait_for_navigation or reload."
        ),
        "NO_ACTIVE_TAB": (
            "No active tab found. Use new_tab to open a page or list_tabs to check "
            "available tabs."
        ),
        "UNKNOWN_METHOD": (
            "The requested method is not supported. Check the tool name and try again."
        ),
        "HANDLER_ERROR": (
            "An internal error occurred while processing the request. Try again or "
            "take a new snapshot. If a browser dialog is blocking, use handle_dialog "
            "to dismiss it first."
        ),
        "CONTENT_SCRIPT_ERROR": (
            "The content script encountered an error. Try reloading the page and "
            "taking a new snapshot."
        ),
        "SCREENSHOT_FAILED": (
            "Failed to capture a screenshot. Ensure the tab is visible and not a "
            "chrome:// page."
        ),
        "DIALOG_NOT_FOUND": (
            "No JavaScript dialog (alert/confirm/prompt) was detected on this tab. "
            "The dialog may have already been dismissed."
        ),
        "PARTIAL_INPUT": (
            "Only part of the text was typed. Do not simply retry: the field may "
            "already hold the first part, and a key press may have submitted it or "
            "opened a dialog. If a dialog is open, answer it with handle_dialog, "
            "then take a new page_snapshot to see what was entered before typing "
            "the rest."
        ),
    }
)


class BridgeMessage(BaseModel):
    """One request, response or error exchanged with the extension."""

    id: str
    type: Literal["request", "response", "ack", "error"]
    method: str
    payload: Any = None
    timestamp: float


def create_request(method: BridgeMethod, payload: dict[str, Any]) -> BridgeMessage:
    """Build a request with a fresh id and a millisecond timestamp."""
    return BridgeMessage(
        id=str(uuid.uuid4()),
        type="request",
        method=method,
        payload=payload,
        timestamp=time.time() * 1000,
    )


def type_text_timeout(text: str, press_keys: bool) -> float | None:
    """Bridge timeout in seconds for type_text, or None for the method default.

    Text with a newline or tab gets the trusted-typing budget even without
    ``press_keys``: the extension retypes it with real key presses when the
    field rejects the inserted value.
    """
    key_presses = len(_KEY_PRESS.findall(_LINE_BREAK.sub("\n", text)))
    budget = (
        OPERATION_TIMEOUTS["typeText"]
        + TRUSTED_TYPING_BASE
        + TRUSTED_TYPING_PER_KEY * key_presses
    )
    if press_keys:
        return budget + TRIGGERED_NAVIGATION_MARGIN
    return budget if _TYPED_BREAK.search(text) else None
