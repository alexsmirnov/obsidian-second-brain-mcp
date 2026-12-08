import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from mcp_types import ImageContent, TextContent

from mcps.webclaw.protocol import type_text_timeout
from mcps.webclaw.tools import WebClawTools
from tests.webclaw_fakes import FakeBridge, err, ok

TOOL_NAMES = {
    "navigate_to",
    "page_snapshot",
    "click",
    "hover",
    "type_text",
    "select_option",
    "list_webmcp_tools",
    "invoke_webmcp_tool",
    "screenshot",
    "new_tab",
    "list_tabs",
    "switch_tab",
    "close_tab",
    "go_back",
    "go_forward",
    "reload",
    "wait_for_navigation",
    "scroll_page",
    "handle_dialog",
    "evaluate",
}
CLICK_DESCRIPTION = (
    "Click an element identified by its @ref from the latest page snapshot. "
    "If the click starts a page navigation, waits for it to load and reports the "
    "new URL."
)
TYPE_TEXT_DESCRIPTION = (
    "Type text into an input element identified by its @ref. "
    "By default the text is inserted as the value, including any newlines or tabs. "
    'Set press_keys to send "\\n" as Enter, "\\t" as Tab and, on chip/tag inputs, '
    '"," as the Comma key as real key presses (for chip/tag editors, date pickers '
    "or submitting a field). Enter may submit a form or send a chat message."
)


@pytest.fixture
def bridge() -> FakeBridge:
    return FakeBridge()


@pytest.fixture
def webclaw(bridge: FakeBridge) -> WebClawTools:
    return WebClawTools(bridge)


@pytest.fixture
async def client(webclaw: WebClawTools) -> AsyncGenerator[Client]:
    server = FastMCP("webclaw-test")
    for tool in webclaw.tools:
        server.add_tool(tool)
    async with Client(server) as connected:
        yield connected


async def call(client: Client, name: str, **arguments: Any) -> CallToolResult:
    return await client.call_tool(name, arguments, raise_on_error=False)


def text_of(result: CallToolResult) -> str:
    assert isinstance(result.content[0], TextContent)
    return result.content[0].text


def sent(bridge: FakeBridge) -> list[tuple[str, dict[str, Any]]]:
    return [(call.method, call.payload) for call in bridge.calls]


async def test_lists_twenty_tools_with_snake_case_arguments(client: Client) -> None:
    # Act
    tools = {tool.name: tool for tool in await client.list_tools()}

    # Assert
    assert set(tools) == TOOL_NAMES
    type_text = tools["type_text"].input_schema
    assert set(type_text["properties"]) == {
        "ref",
        "text",
        "snapshot_id",
        "clear_first",
        "press_keys",
        "tab_id",
    }
    assert set(type_text["required"]) == {"ref", "text", "snapshot_id"}
    assert set(tools["screenshot"].input_schema["properties"]) == {"tab_id"}
    assert set(tools["page_snapshot"].input_schema["properties"]) == {
        "tab_id",
        "focus_region",
        "interactive_only",
    }
    assert tools["click"].description == CLICK_DESCRIPTION
    assert tools["type_text"].description == TYPE_TEXT_DESCRIPTION


async def test_text_results_carry_no_structured_content(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["listTabs"] = ok("listTabs", {"tabs": []})

    result = await call(client, "list_tabs")

    assert result.structured_content is None


async def test_session_tab_is_created_once_and_reused(
    client: Client, bridge: FakeBridge
) -> None:
    # Arrange
    bridge.replies["newTab"] = ok("newTab", {"tabId": 5})
    bridge.replies["snapshot"] = [
        ok("snapshot", {"text": "T", "snapshotId": "s1", "url": "u", "title": "P"})
        for _ in range(2)
    ]

    # Act
    first = await call(client, "page_snapshot")
    await call(client, "page_snapshot")

    # Assert
    assert sent(bridge) == [
        ("newTab", {}),
        ("snapshot", {"tabId": 5}),
        ("snapshot", {"tabId": 5}),
    ]
    assert text_of(first) == "Page: P\nURL: u\nSnapshot ID: s1\n\nT"
    assert {call.token for call in bridge.calls} == {bridge.connection_token}


async def test_concurrent_first_calls_share_one_session_tab(
    client: Client, bridge: FakeBridge
) -> None:
    # Arrange
    bridge.replies["newTab"] = [ok("newTab", {"tabId": 5}), ok("newTab", {"tabId": 6})]
    bridge.replies["goBack"] = ok("goBack", {"url": "u", "title": "T"})
    bridge.delay = 0.05  # keeps the first newTab in flight while the others start

    # Act
    results = await asyncio.gather(
        call(client, "go_back"), call(client, "go_back"), call(client, "go_back")
    )

    # Assert
    assert not any(result.is_error for result in results)
    assert [method for method, _ in sent(bridge)].count("newTab") == 1
    used_tabs = {p["tabId"] for method, p in sent(bridge) if method == "goBack"}
    assert used_tabs == {5}


async def test_tab_not_found_recreates_session_tab_once(
    client: Client, bridge: FakeBridge
) -> None:
    # Arrange
    bridge.replies["newTab"] = [ok("newTab", {"tabId": 5}), ok("newTab", {"tabId": 6})]
    bridge.replies["goBack"] = [
        err("goBack", "TAB_NOT_FOUND", "gone"),
        ok("goBack", {"url": "u", "title": "T", "tabId": 6}),
    ]

    # Act
    result = await call(client, "go_back")

    # Assert
    assert sent(bridge) == [
        ("newTab", {}),
        ("goBack", {"tabId": 5}),
        ("newTab", {}),
        ("goBack", {"tabId": 6}),
    ]
    assert text_of(result) == "Went back to: T\nURL: u"


async def test_explicit_tab_not_found_is_not_retried(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["goBack"] = err("goBack", "TAB_NOT_FOUND", "gone")

    result = await call(client, "go_back", tab_id=9)

    assert result.is_error
    assert text_of(result) == (
        "gone\nHint: The specified tab was not found. Use list_tabs to see "
        "available tabs."
    )
    assert sent(bridge) == [("goBack", {"tabId": 9})]


async def test_unknown_error_code_has_no_hint(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["navigate"] = err("navigate", "TEST_ERROR", "Test navigation failed")

    result = await call(client, "navigate_to", url="https://example.test/", tab_id=7)

    assert result.is_error
    assert text_of(result) == "Test navigation failed"


async def test_navigate_sends_url_as_given(client: Client, bridge: FakeBridge) -> None:
    bridge.replies["navigate"] = ok("navigate", {"url": "u", "title": "T", "tabId": 7})

    result = await call(client, "navigate_to", url="https://example.test", tab_id=7)

    assert sent(bridge) == [("navigate", {"url": "https://example.test", "tabId": 7})]
    assert text_of(result) == "Navigated to: T\nURL: u\nTab: 7"


async def test_invalid_url_is_rejected(client: Client, bridge: FakeBridge) -> None:
    result = await call(client, "navigate_to", url="not a url", tab_id=7)

    assert result.is_error
    assert bridge.calls == []


async def test_type_text_payload_is_camel_case_and_omits_unset(
    client: Client, bridge: FakeBridge
) -> None:
    # Act
    result = await call(
        client,
        "type_text",
        ref="e3",
        text="hi",
        snapshot_id="s1",
        press_keys=True,
        tab_id=7,
    )

    # Assert
    assert sent(bridge) == [
        (
            "typeText",
            {
                "ref": "@e3",
                "text": "hi",
                "snapshotId": "s1",
                "pressKeys": True,
                "tabId": 7,
            },
        )
    ]
    assert bridge.calls[0].timeout == type_text_timeout("hi", True)
    assert text_of(result) == 'Typed "hi" into @e3'


async def test_type_text_reports_warning_and_navigation(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["typeText"] = ok(
        "typeText",
        {"warning": "synthetic keys", "navigated": True, "title": "T", "url": "u"},
    )

    result = await call(
        client, "type_text", ref="@e1", text="a", snapshot_id="s", tab_id=1
    )

    assert text_of(result) == (
        'Typed "a" into @e1\nWarning: synthetic keys'
        "\nNavigated to: T\nURL: u\nTake a new page_snapshot before the next action."
    )


@pytest.mark.parametrize("ref", ["x1", "e", "@e", "e1x", "@@e1"])
async def test_invalid_ref_is_rejected(
    client: Client, bridge: FakeBridge, ref: str
) -> None:
    result = await call(client, "click", ref=ref, snapshot_id="s", tab_id=1)

    assert result.is_error
    assert bridge.calls == []


@pytest.mark.parametrize(
    "reply, suffix",
    [
        (
            {"navigated": True, "loaded": False, "url": "u"},
            "\nNavigation started to u but is still loading: call "
            "wait_for_navigation before the next snapshot.",
        ),
        (
            {"navigated": True, "title": "T", "url": "u"},
            "\nNavigated to: T\nURL: u\nTake a new page_snapshot before the next "
            "action.",
        ),
        ({}, ""),
    ],
)
async def test_click_reports_triggered_navigation(
    client: Client, bridge: FakeBridge, reply: dict[str, Any], suffix: str
) -> None:
    bridge.replies["click"] = ok("click", reply)

    result = await call(client, "click", ref="e1", snapshot_id="s", tab_id=1)

    assert text_of(result) == f"Clicked @e1{suffix}"
    assert bridge.calls[0].timeout == 16.0


async def test_screenshot_returns_inline_png(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["screenshot"] = ok(
        "screenshot", {"dataUrl": "data:image/png;base64,cG5n", "tabId": 7}
    )

    result = await call(client, "screenshot", tab_id=7)

    assert result.content == [
        ImageContent(type="image", data="cG5n", mime_type="image/png")
    ]
    assert result.structured_content is None


async def test_list_tabs_format(client: Client, bridge: FakeBridge) -> None:
    bridge.replies["listTabs"] = ok(
        "listTabs",
        {
            "tabs": [
                {
                    "tabId": 7,
                    "title": "Test tab",
                    "url": "https://example.test/",
                    "active": True,
                },
                {"tabId": 8, "url": "x", "active": False},
            ]
        },
    )

    result = await call(client, "list_tabs")

    assert text_of(result) == (
        "2 tabs:\n* [7] Test tab - https://example.test/\n  [8] (no title) - x"
    )
    assert sent(bridge) == [("listTabs", {})]


async def test_list_webmcp_tools_truncates_long_listings(
    client: Client, bridge: FakeBridge
) -> None:
    # Arrange
    tools = [
        {
            "name": f"tool{index}",
            "description": "d" * 60,
            "source": "page",
            "inputSchema": {"type": "object"},
        }
        for index in range(300)
    ]
    bridge.replies["listWebMCPTools"] = ok("listWebMCPTools", {"tools": tools})

    # Act
    text = text_of(await call(client, "list_webmcp_tools", tab_id=1))

    # Assert
    shown = text.count("- tool")
    listing = text.removeprefix("Found 300 tools:\n").split("\n... and")[0]
    assert text.startswith("Found 300 tools:\n- tool0 [page]: ")
    assert 0 < shown < 300
    assert len(listing) <= 8000
    assert text.endswith(f"\n... and {300 - shown} more tools (output truncated)")


@pytest.mark.parametrize("reply", [{"tools": []}, {}])
async def test_list_webmcp_tools_without_tools(
    client: Client, bridge: FakeBridge, reply: dict[str, Any]
) -> None:
    bridge.replies["listWebMCPTools"] = ok("listWebMCPTools", reply)

    result = await call(client, "list_webmcp_tools", tab_id=1)

    assert text_of(result) == "No native WebMCP on this page."


async def test_invoke_webmcp_tool_failure_is_an_error(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["invokeWebMCPTool"] = ok(
        "invokeWebMCPTool", {"success": False, "error": "boom"}
    )

    result = await call(client, "invoke_webmcp_tool", tool_name="t", tab_id=1)

    assert result.is_error
    assert text_of(result) == "Tool execution failed: boom"


async def test_handle_dialog_does_not_create_a_session_tab(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["handleDialog"] = ok("handleDialog", {"handled": False})

    result = await call(client, "handle_dialog", action="accept")

    assert sent(bridge) == [("handleDialog", {"action": "accept"})]
    assert text_of(result) == "No dialog was found on this tab."


async def test_handle_dialog_uses_session_tab_and_reports_dialog(
    client: Client, bridge: FakeBridge
) -> None:
    # Arrange
    bridge.replies["newTab"] = ok("newTab", {"tabId": 5})
    bridge.replies["goBack"] = ok("goBack", {"url": "u", "title": "T"})
    bridge.replies["handleDialog"] = ok(
        "handleDialog",
        {
            "handled": True,
            "dialogType": "prompt",
            "message": "Name?",
            "defaultPrompt": "anon",
        },
    )
    await call(client, "go_back")
    bridge.calls.clear()

    # Act
    result = await call(
        client, "handle_dialog", action="accept", prompt_text="Ada"
    )

    # Assert
    assert sent(bridge) == [
        ("handleDialog", {"action": "accept", "promptText": "Ada", "tabId": 5})
    ]
    assert text_of(result) == (
        "Handled prompt dialog: accept\nMessage: Name?\nDefault prompt: anon"
    )


@pytest.mark.parametrize(
    "arguments, payload, timeout",
    [
        ({"timeout_ms": 1000}, {"timeoutMs": 1000, "tabId": 7}, 3.0),
        ({}, {"tabId": 7}, 32.0),
    ],
)
async def test_wait_for_navigation_timeout_budget(
    client: Client,
    bridge: FakeBridge,
    arguments: dict[str, Any],
    payload: dict[str, Any],
    timeout: float,
) -> None:
    bridge.replies["waitForNavigation"] = ok(
        "waitForNavigation", {"url": "u", "title": "T", "tabId": 7}
    )

    result = await call(client, "wait_for_navigation", tab_id=7, **arguments)

    assert sent(bridge) == [("waitForNavigation", payload)]
    assert bridge.calls[0].timeout == timeout
    assert text_of(result) == "Page loaded: T\nURL: u"


SIMPLE_CALLS = [
    pytest.param(
        "page_snapshot",
        {"focus_region": "main", "interactive_only": True, "tab_id": 7},
        "snapshot",
        {"focusRegion": "main", "interactiveOnly": True, "tabId": 7},
        {"text": "T", "snapshotId": "s9", "url": "u", "title": "P"},
        "Page: P\nURL: u\nSnapshot ID: s9\n\nT",
        id="page_snapshot",
    ),
    pytest.param(
        "hover",
        {"ref": "e2", "snapshot_id": "s1", "tab_id": 7},
        "hover",
        {"ref": "@e2", "snapshotId": "s1", "tabId": 7},
        {},
        "Hovered over @e2. Take a new page_snapshot to see revealed elements.",
        id="hover",
    ),
    pytest.param(
        "select_option",
        {"ref": "@e4", "value": "B", "snapshot_id": "s1", "tab_id": 7},
        "selectOption",
        {"ref": "@e4", "value": "B", "snapshotId": "s1", "tabId": 7},
        {},
        'Selected "B" in @e4',
        id="select_option",
    ),
    pytest.param(
        "list_webmcp_tools",
        {"tab_id": 7},
        "listWebMCPTools",
        {"tabId": 7},
        {
            "tools": [
                {
                    "name": "n",
                    "description": "d",
                    "source": "native",
                    "inputSchema": {"type": "object"},
                }
            ]
        },
        'Found 1 tools:\n- n [native]: d\n  inputSchema: {"type":"object"}\n',
        id="list_webmcp_tools",
    ),
    pytest.param(
        "invoke_webmcp_tool",
        {"tool_name": "t", "args": {"x": 1}, "tab_id": 7},
        "invokeWebMCPTool",
        {"toolName": "t", "args": {"x": 1}, "tabId": 7},
        {"success": True, "result": {"a": 1}},
        '{\n  "a": 1\n}',
        id="invoke_webmcp_tool",
    ),
    pytest.param(
        "new_tab",
        {"url": "https://example.test/"},
        "newTab",
        {"url": "https://example.test/"},
        {"tabId": 9, "url": "https://example.test/", "title": "X"},
        "Opened new tab (9)\nURL: https://example.test/\nTitle: X",
        id="new_tab",
    ),
    pytest.param(
        "new_tab",
        {},
        "newTab",
        {},
        {"tabId": 9, "url": "", "title": ""},
        "Opened new tab (9)",
        id="new_tab_blank",
    ),
    pytest.param(
        "switch_tab",
        {"tab_id": 4},
        "switchTab",
        {"tabId": 4},
        {"tabId": 4, "url": "u", "title": "T"},
        "Switched to tab 4: T\nURL: u",
        id="switch_tab",
    ),
    pytest.param(
        "close_tab",
        {"tab_id": 4},
        "closeTab",
        {"tabId": 4},
        {},
        "Closed tab 4",
        id="close_tab",
    ),
    pytest.param(
        "go_forward",
        {"tab_id": 7},
        "goForward",
        {"tabId": 7},
        {"url": "u", "title": "T"},
        "Went forward to: T\nURL: u",
        id="go_forward",
    ),
    pytest.param(
        "reload",
        {"tab_id": 7, "bypass_cache": True},
        "reload",
        {"bypassCache": True, "tabId": 7},
        {"url": "u", "title": "T"},
        "Reloaded: T\nURL: u",
        id="reload",
    ),
    pytest.param(
        "scroll_page",
        {"ref": "e2", "snapshot_id": "s1", "tab_id": 7},
        "scrollPage",
        {"ref": "@e2", "snapshotId": "s1", "tabId": 7},
        {},
        "Scrolled to element @e2",
        id="scroll_to_ref",
    ),
    pytest.param(
        "scroll_page",
        {"direction": "up", "amount": 300, "tab_id": 7},
        "scrollPage",
        {"direction": "up", "amount": 300, "tabId": 7},
        {},
        "Scrolled up",
        id="scroll_up",
    ),
    pytest.param(
        "scroll_page",
        {"tab_id": 7},
        "scrollPage",
        {"tabId": 7},
        {},
        "Scrolled down",
        id="scroll_default",
    ),
    pytest.param(
        "evaluate",
        {"expression": "1+1", "tab_id": 7},
        "evaluate",
        {"expression": "1+1", "tabId": 7},
        {"result": "2", "type": "number"},
        "[number] 2",
        id="evaluate",
    ),
]


@pytest.mark.parametrize(
    "tool, arguments, method, payload, reply, text", SIMPLE_CALLS
)
async def test_tool_maps_arguments_to_bridge_payload_and_formats_reply(
    client: Client,
    bridge: FakeBridge,
    tool: str,
    arguments: dict[str, Any],
    method: str,
    payload: dict[str, Any],
    reply: dict[str, Any],
    text: str,
) -> None:
    bridge.replies[method] = ok(method, reply)

    result = await call(client, tool, **arguments)

    assert not result.is_error
    assert text_of(result) == text
    assert [(c.method, c.payload, c.timeout) for c in bridge.calls] == [
        (method, payload, None)
    ]


async def test_invoke_webmcp_tool_success_is_pretty_json(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.replies["invokeWebMCPTool"] = ok(
        "invokeWebMCPTool", {"success": True, "result": {"a": 1}}
    )

    result = await call(client, "invoke_webmcp_tool", tool_name="t", tab_id=1)

    assert text_of(result) == json.dumps({"a": 1}, indent=2)


async def test_required_tab_id_is_enforced(client: Client, bridge: FakeBridge) -> None:
    results = [await call(client, "switch_tab"), await call(client, "close_tab")]

    assert all(result.is_error for result in results)
    assert bridge.calls == []


async def test_disconnect_becomes_tool_error(
    client: Client, bridge: FakeBridge
) -> None:
    bridge.disconnect_on = {"listTabs"}

    result = await call(client, "list_tabs")

    assert result.is_error
    assert "WebClaw extension disconnected" in text_of(result)


async def test_connection_lost_while_creating_session_tab_fails_the_call(
    client: Client, bridge: FakeBridge
) -> None:
    # Arrange
    bridge.replies["newTab"] = ok("newTab", {"tabId": 5})

    def replace_connection(method: str) -> None:
        if method == "newTab":
            bridge.connection_token = object()

    bridge.on_request = replace_connection

    # Act
    result = await call(client, "page_snapshot")

    # Assert
    assert result.is_error
    assert "WebClaw extension disconnected" in text_of(result)
    assert [call.method for call in bridge.calls] == ["newTab"]


async def test_reset_session_forgets_the_session_tab(
    client: Client, bridge: FakeBridge, webclaw: WebClawTools
) -> None:
    # Arrange
    bridge.replies["newTab"] = [ok("newTab", {"tabId": 5}), ok("newTab", {"tabId": 6})]
    bridge.replies["goBack"] = ok("goBack", {"url": "u", "title": "T"})
    await call(client, "go_back")

    # Act
    webclaw.reset_session()
    await call(client, "go_back")

    # Assert
    assert sent(bridge) == [
        ("newTab", {}),
        ("goBack", {"tabId": 5}),
        ("newTab", {}),
        ("goBack", {"tabId": 6}),
    ]
