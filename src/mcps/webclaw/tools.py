"""The WebClaw browser tools, served over MCP and executed by the extension.

Tool names, descriptions and output text follow the original WebClaw server.
Arguments are snake_case here; the payloads sent to the extension keep the
extension's camelCase keys.
"""

import asyncio
import json
import re
from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated, Any, Literal, Protocol

from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool
from mcp_types import ImageContent
from pydantic import AfterValidator, AnyUrl, Field, PositiveInt, ValidationError

from mcps.webclaw.protocol import (
    ERROR_RECOVERY,
    OPERATION_TIMEOUTS,
    TRIGGERED_NAVIGATION_MARGIN,
    BridgeMessage,
    BridgeMethod,
    type_text_timeout,
)

_MAX_WEBMCP_LISTING_CHARS = 8000
_NAVIGATION_WAIT_MARGIN = 2.0
_PNG_PREFIX = re.compile(r"^data:image/png;base64,")
_SNAPSHOT_ID_HELP = (
    'Value of the "Snapshot ID:" line at the top of the page_snapshot output '
    "that the ref came from"
)


def _check_url(value: str) -> str:
    try:
        AnyUrl(value)
    except ValidationError as error:
        raise ValueError("Invalid URL") from error
    return value


Url = Annotated[
    str, AfterValidator(_check_url), Field(json_schema_extra={"format": "uri"})
]
Ref = Annotated[
    str,
    Field(
        pattern=r"^@?e[0-9]+$",
        description=(
            'Element ref from the latest page_snapshot, e.g. "@e19" '
            '(a bare "e19" is also accepted)'
        ),
    ),
]
SnapshotId = Annotated[str, Field(min_length=1, description=_SNAPSHOT_ID_HELP)]
ActiveTab = Annotated[
    int | None, Field(description="Target tab ID (defaults to active tab)")
]
TargetTab = Annotated[int | None, Field(description="Target tab ID")]

_DESCRIPTIONS = {
    "navigate_to": (
        "Navigate the browser to a URL and wait for the page to load and render"
    ),
    "page_snapshot": (
        "Get a compact accessibility tree snapshot of the current page with @ref "
        "labels for interactive elements. For large pages (e.g., search results, "
        "feeds), use interactive_only: true or focus_region to reduce token usage."
    ),
    "click": (
        "Click an element identified by its @ref from the latest page snapshot. "
        "If the click starts a page navigation, waits for it to load and reports "
        "the new URL."
    ),
    "hover": (
        "Hover over an element to trigger mouseover events and reveal hidden UI "
        "(e.g., dropdown menus, tooltips)"
    ),
    "type_text": (
        "Type text into an input element identified by its @ref. "
        "By default the text is inserted as the value, including any newlines or "
        'tabs. Set press_keys to send "\\n" as Enter, "\\t" as Tab and, on '
        'chip/tag inputs, "," as the Comma key as real key presses (for chip/tag '
        "editors, date pickers or submitting a field). "
        "Enter may submit a form or send a chat message."
    ),
    "select_option": "Select an option in a dropdown/select element by its @ref",
    "list_webmcp_tools": (
        "List all WebMCP tools registered by the current page (native WebMCP only)"
    ),
    "invoke_webmcp_tool": "Invoke a WebMCP tool declared by the current page",
    "screenshot": "Capture a screenshot of the current visible tab",
    "new_tab": "Open a new browser tab",
    "list_tabs": "List all open browser tabs",
    "switch_tab": "Switch to a specific browser tab",
    "close_tab": "Close a browser tab",
    "go_back": "Navigate back in browser history",
    "go_forward": "Navigate forward in browser history",
    "reload": "Reload the current page",
    "wait_for_navigation": (
        "Wait for the current page to finish loading and rendering. Call it after "
        "an action that may navigate; it also waits briefly for a navigation that "
        "is about to start."
    ),
    "scroll_page": "Scroll the page or scroll to a specific element",
    "handle_dialog": (
        "Handle a native browser dialog (alert/confirm/prompt). Use this when a "
        "dialog is blocking page interaction."
    ),
    "evaluate": (
        "Evaluate a JavaScript expression in the page context and return the "
        "result. Useful for reading page state not available in the accessibility "
        "snapshot (e.g., localStorage, cookies, JS variables, computed styles). "
        "Works on pages with a strict Content Security Policy (e.g., LinkedIn) "
        "because it runs through the Chrome debugger, so Chrome may show a "
        '"debugging this browser" banner. Top-level await is allowed.'
    ),
}


class BridgeClient(Protocol):
    """What the tools need from the bridge; ``BridgeServer`` satisfies it."""

    @property
    def connection_token(self) -> object | None: ...

    async def request(
        self,
        method: BridgeMethod,
        payload: dict[str, Any],
        timeout: float | None = None,
        token: object | None = None,
    ) -> BridgeMessage: ...


def _payload(**fields: Any) -> dict[str, Any]:
    """Bridge payload without unset fields, as JSON drops ``undefined``."""
    return {key: value for key, value in fields.items() if value is not None}


def _ref(ref: str) -> str:
    return ref if ref.startswith("@") else f"@{ref}"


def _error_text(payload: Any) -> str:
    details = payload if isinstance(payload, dict) else {}
    message = details.get("message")
    if message is None:
        message = json.dumps(payload, ensure_ascii=False)
    recovery = ERROR_RECOVERY.get(details.get("code", ""))
    return f"{message}\nHint: {recovery}" if recovery else str(message)


def _result(reply: BridgeMessage) -> dict[str, Any]:
    if reply.type == "error":
        raise ToolError(_error_text(reply.payload))
    return reply.payload if isinstance(reply.payload, dict) else {}


def _triggered_navigation(result: dict[str, Any]) -> str:
    """Describe a navigation that a click or key press started, if any."""
    if result.get("navigated") is not True:
        return ""
    if result.get("loaded") is False:
        return (
            f"\nNavigation started to {result.get('url')} but is still loading: "
            "call wait_for_navigation before the next snapshot."
        )
    return (
        f"\nNavigated to: {result.get('title')}\nURL: {result.get('url')}"
        "\nTake a new page_snapshot before the next action."
    )


def _webmcp_listing(tools: list[dict[str, Any]]) -> str:
    listing = ""
    shown = 0
    for tool in tools:
        schema = tool.get("inputSchema")
        schema_text = json.dumps(
            {"type": "object"} if schema is None else schema,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        line = (
            f"- {tool.get('name')} [{tool.get('source')}]: {tool.get('description')}"
            f"\n  inputSchema: {schema_text}\n"
        )
        if len(listing) + len(line) > _MAX_WEBMCP_LISTING_CHARS and shown > 0:
            listing += f"\n... and {len(tools) - shown} more tools (output truncated)"
            break
        listing += line
        shown += 1
    return f"Found {len(tools)} tools:\n{listing}"


@contextmanager
def _tool_errors() -> Generator[None]:
    """Report bridge failures to the MCP client as tool errors."""
    try:
        yield
    except (ConnectionError, TimeoutError) as error:
        raise ToolError(str(error)) from error


class WebClawTools:
    """The 20 browser tools plus the shared session-tab state.

    Calls without a ``tab_id`` use one session tab, opened on first use. All
    callers share it. The tab is forgotten when the extension reconnects.
    """

    def __init__(self, bridge: BridgeClient) -> None:
        self._bridge = bridge
        self._session_tab: int | None = None
        self._tab_lock = asyncio.Lock()
        functions = (
            self.navigate_to,
            self.page_snapshot,
            self.click,
            self.hover,
            self.type_text,
            self.select_option,
            self.list_webmcp_tools,
            self.invoke_webmcp_tool,
            self.screenshot,
            self.new_tab,
            self.list_tabs,
            self.switch_tab,
            self.close_tab,
            self.go_back,
            self.go_forward,
            self.reload,
            self.wait_for_navigation,
            self.scroll_page,
            self.handle_dialog,
            self.evaluate,
        )
        self._tools = tuple(
            Tool.from_function(
                function,
                name=function.__name__,
                description=_DESCRIPTIONS[function.__name__],
                output_schema=None,
            )
            for function in functions
        )

    @property
    def tools(self) -> tuple[Tool, ...]:
        return self._tools

    def reset_session(self) -> None:
        """Forget the session tab, as when the extension reconnects."""
        self._session_tab = None

    async def navigate_to(
        self,
        url: Annotated[Url, Field(description="The URL to navigate to")],
        tab_id: ActiveTab = None,
    ) -> str:
        result = await self._in_tab("navigate", {"url": url}, tab_id)
        return (
            f"Navigated to: {result.get('title')}\nURL: {result.get('url')}"
            f"\nTab: {result.get('tabId')}"
        )

    async def page_snapshot(
        self,
        tab_id: ActiveTab = None,
        focus_region: Annotated[
            str | None,
            Field(
                description=(
                    "Focus on a specific landmark region (e.g., "
                    '"main", "nav", "header", "footer", "sidebar", '
                    '"complementary", "banner", "contentinfo")'
                )
            ),
        ] = None,
        interactive_only: Annotated[
            bool | None,
            Field(
                description=(
                    "Only include interactive elements (buttons, links, inputs) "
                    "and their structural ancestors. Useful for large pages where "
                    "you need to find clickable elements without token overflow."
                )
            ),
        ] = None,
    ) -> str:
        result = await self._in_tab(
            "snapshot",
            _payload(focusRegion=focus_region, interactiveOnly=interactive_only),
            tab_id,
        )
        return (
            f"Page: {result.get('title')}\nURL: {result.get('url')}"
            f"\nSnapshot ID: {result.get('snapshotId')}\n\n{result.get('text')}"
        )

    async def click(
        self, ref: Ref, snapshot_id: SnapshotId, tab_id: TargetTab = None
    ) -> str:
        ref = _ref(ref)
        result = await self._in_tab(
            "click",
            {"ref": ref, "snapshotId": snapshot_id},
            tab_id,
            OPERATION_TIMEOUTS["click"] + TRIGGERED_NAVIGATION_MARGIN,
        )
        return f"Clicked {ref}{_triggered_navigation(result)}"

    async def hover(
        self, ref: Ref, snapshot_id: SnapshotId, tab_id: TargetTab = None
    ) -> str:
        ref = _ref(ref)
        await self._in_tab("hover", {"ref": ref, "snapshotId": snapshot_id}, tab_id)
        return f"Hovered over {ref}. Take a new page_snapshot to see revealed elements."

    async def type_text(
        self,
        ref: Ref,
        text: Annotated[str, Field(description="Text to type")],
        snapshot_id: SnapshotId,
        clear_first: Annotated[
            bool | None,
            Field(description="Clear existing text before typing (default: true)"),
        ] = None,
        press_keys: Annotated[
            bool | None,
            Field(
                description=(
                    'Send "\\n" as Enter, "\\t" as Tab and, on chip/tag inputs, '
                    '"," as the Comma key as trusted key presses (default: false). '
                    "Enter can submit forms or send chat messages; leave this off "
                    "to insert multi-line text as is."
                )
            ),
        ] = None,
        tab_id: TargetTab = None,
    ) -> str:
        ref = _ref(ref)
        result = await self._in_tab(
            "typeText",
            _payload(
                ref=ref,
                text=text,
                snapshotId=snapshot_id,
                clearFirst=clear_first,
                pressKeys=press_keys,
            ),
            tab_id,
            type_text_timeout(text, press_keys is True),
        )
        warning = result.get("warning")
        return (
            f'Typed "{text}" into {ref}'
            + (f"\nWarning: {warning}" if warning else "")
            + _triggered_navigation(result)
        )

    async def select_option(
        self,
        ref: Ref,
        value: Annotated[str, Field(description="Option value or text to select")],
        snapshot_id: SnapshotId,
        tab_id: TargetTab = None,
    ) -> str:
        ref = _ref(ref)
        await self._in_tab(
            "selectOption",
            {"ref": ref, "value": value, "snapshotId": snapshot_id},
            tab_id,
        )
        return f'Selected "{value}" in {ref}'

    async def list_webmcp_tools(self, tab_id: TargetTab = None) -> str:
        result = await self._in_tab("listWebMCPTools", {}, tab_id)
        tools = result.get("tools") or []
        if not tools:
            return "No native WebMCP on this page."
        return _webmcp_listing(tools)

    async def invoke_webmcp_tool(
        self,
        tool_name: Annotated[
            str,
            Field(min_length=1, description="Name of the WebMCP tool to invoke"),
        ],
        args: Annotated[
            dict[str, Any] | None, Field(description="Arguments to pass to the tool")
        ] = None,
        tab_id: TargetTab = None,
    ) -> str:
        result = await self._in_tab(
            "invokeWebMCPTool", _payload(toolName=tool_name, args=args), tab_id
        )
        if not result.get("success"):
            raise ToolError(f"Tool execution failed: {result.get('error')}")
        return json.dumps(result.get("result"), indent=2, ensure_ascii=False)

    async def screenshot(self, tab_id: TargetTab = None) -> ImageContent:
        result = await self._in_tab("screenshot", {}, tab_id)
        data = _PNG_PREFIX.sub("", str(result.get("dataUrl")))
        return ImageContent(type="image", data=data, mime_type="image/png")

    async def new_tab(
        self,
        url: Annotated[
            Url | None, Field(description="URL to open (defaults to new tab page)")
        ] = None,
    ) -> str:
        result = await self._direct("newTab", _payload(url=url))
        opened = f"Opened new tab ({result.get('tabId')})"
        if result.get("url"):
            opened += f"\nURL: {result['url']}"
        if result.get("title"):
            opened += f"\nTitle: {result['title']}"
        return opened

    async def list_tabs(self) -> str:
        result = await self._direct("listTabs", {})
        tabs = result.get("tabs") or []
        lines = []
        for tab in tabs:
            title = tab.get("title")
            url = tab.get("url")
            lines.append(
                f"{'* ' if tab.get('active') else '  '}[{tab.get('tabId')}] "
                f"{'(no title)' if title is None else title} - "
                f"{'(no url)' if url is None else url}"
            )
        return f"{len(tabs)} tabs:\n" + "\n".join(lines)

    async def switch_tab(
        self, tab_id: Annotated[int, Field(description="Tab ID to switch to")]
    ) -> str:
        result = await self._direct("switchTab", {"tabId": tab_id})
        return (
            f"Switched to tab {result.get('tabId')}: {result.get('title')}"
            f"\nURL: {result.get('url')}"
        )

    async def close_tab(
        self, tab_id: Annotated[int, Field(description="Tab ID to close")]
    ) -> str:
        await self._direct("closeTab", {"tabId": tab_id})
        return f"Closed tab {tab_id}"

    async def go_back(self, tab_id: ActiveTab = None) -> str:
        result = await self._in_tab("goBack", {}, tab_id)
        return f"Went back to: {result.get('title')}\nURL: {result.get('url')}"

    async def go_forward(self, tab_id: ActiveTab = None) -> str:
        result = await self._in_tab("goForward", {}, tab_id)
        return f"Went forward to: {result.get('title')}\nURL: {result.get('url')}"

    async def reload(
        self,
        tab_id: ActiveTab = None,
        bypass_cache: Annotated[
            bool | None, Field(description="Bypass browser cache (default: false)")
        ] = None,
    ) -> str:
        result = await self._in_tab(
            "reload", _payload(bypassCache=bypass_cache), tab_id
        )
        return f"Reloaded: {result.get('title')}\nURL: {result.get('url')}"

    async def wait_for_navigation(
        self,
        tab_id: ActiveTab = None,
        timeout_ms: Annotated[
            PositiveInt | None,
            Field(description="Maximum wait time in milliseconds (default: 30000)"),
        ] = None,
    ) -> str:
        load_timeout = (
            OPERATION_TIMEOUTS["waitForNavigation"]
            if timeout_ms is None
            else timeout_ms / 1000
        )
        result = await self._in_tab(
            "waitForNavigation",
            _payload(timeoutMs=timeout_ms),
            tab_id,
            load_timeout + _NAVIGATION_WAIT_MARGIN,
        )
        return f"Page loaded: {result.get('title')}\nURL: {result.get('url')}"

    async def scroll_page(
        self,
        tab_id: ActiveTab = None,
        direction: Annotated[
            Literal["up", "down"] | None,
            Field(description="Scroll direction (default: down)"),
        ] = None,
        amount: Annotated[
            PositiveInt | None,
            Field(description="Scroll amount in pixels (default: viewport height)"),
        ] = None,
        ref: Ref | None = None,
        snapshot_id: Annotated[
            str | None,
            Field(
                min_length=1,
                description=f"{_SNAPSHOT_ID_HELP} (required when using ref)",
            ),
        ] = None,
    ) -> str:
        ref = None if ref is None else _ref(ref)
        await self._in_tab(
            "scrollPage",
            _payload(
                direction=direction, amount=amount, ref=ref, snapshotId=snapshot_id
            ),
            tab_id,
        )
        if ref:
            return f"Scrolled to element {ref}"
        return f"Scrolled {direction or 'down'}"

    async def handle_dialog(
        self,
        action: Annotated[
            Literal["accept", "dismiss"],
            Field(description="Whether to accept or dismiss the dialog"),
        ],
        prompt_text: Annotated[
            str | None,
            Field(description="Text to enter in a prompt() dialog before accepting"),
        ] = None,
        tab_id: ActiveTab = None,
    ) -> str:
        # The dialog lives on an existing tab, so never open a session tab for
        # it: use the requested tab, else the session tab, else let the
        # extension pick the active one.
        result = await self._direct(
            "handleDialog",
            _payload(
                action=action,
                promptText=prompt_text,
                tabId=tab_id if tab_id is not None else self._session_tab,
            ),
        )
        if not result.get("handled"):
            return "No dialog was found on this tab."
        text = f"Handled {result.get('dialogType')} dialog: {action}"
        if result.get("message"):
            text += f"\nMessage: {result['message']}"
        if result.get("defaultPrompt"):
            text += f"\nDefault prompt: {result['defaultPrompt']}"
        return text

    async def evaluate(
        self,
        expression: Annotated[
            str,
            Field(
                min_length=1,
                description=(
                    "JavaScript expression to evaluate in the page context. "
                    'Examples: "document.title", "localStorage.getItem(\'key\')", '
                    '"(() => { return document.querySelectorAll(\'a\').length; })()"'
                ),
            ),
        ],
        tab_id: ActiveTab = None,
    ) -> str:
        result = await self._in_tab("evaluate", {"expression": expression}, tab_id)
        return f"[{result.get('type')}] {result.get('result')}"

    async def _direct(
        self, method: BridgeMethod, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Send a request that needs no tab resolution."""
        with _tool_errors():
            reply = await self._bridge.request(method, payload)
        return _result(reply)

    async def _in_tab(
        self,
        method: BridgeMethod,
        params: dict[str, Any],
        tab_id: int | None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send a request to ``tab_id`` or the session tab.

        When the session tab was closed behind our back, opens a new one and
        retries once. An explicit ``tab_id`` is never retried.
        """
        token = self._bridge.connection_token
        if token is None:
            raise ToolError("WebClaw extension is not connected")
        with _tool_errors():
            resolved = await self._resolve_tab(token, tab_id)
            reply = await self._bridge.request(
                method, {**params, "tabId": resolved}, timeout, token
            )
            if (
                reply.type == "error"
                and tab_id is None
                and self._bridge.connection_token is token
                and isinstance(reply.payload, dict)
                and reply.payload.get("code") == "TAB_NOT_FOUND"
            ):
                if self._session_tab == resolved:
                    self._session_tab = None
                resolved = await self._resolve_tab(token, None)
                reply = await self._bridge.request(
                    method, {**params, "tabId": resolved}, timeout, token
                )
        return _result(reply)

    async def _resolve_tab(self, token: object, requested: int | None) -> int:
        """Requested tab, else the session tab, else a newly opened session tab."""
        if requested is not None:
            return requested
        # Concurrent first calls must share one new tab, not open one each.
        async with self._tab_lock:
            if self._session_tab is not None:
                return self._session_tab
            reply = await self._bridge.request("newTab", {}, None, token)
            if reply.type == "error":
                raise ToolError("Failed to create session tab")
            tab_id = _result(reply)["tabId"]
            if self._bridge.connection_token is not token:
                raise ToolError("WebClaw extension disconnected")
            self._session_tab = tab_id
            return tab_id
