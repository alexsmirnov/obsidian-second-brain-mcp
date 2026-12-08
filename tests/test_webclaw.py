import asyncio
import logging
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
import pytest
import uvicorn
from fastmcp import Client
from fastmcp.server.http import StarletteWithLifespan
from mcp_types import ImageContent, TextContent

from mcps.config import create_config
from mcps.server import create_server
from tests.webclaw_fakes import OTHER_KEY, fake_extension, loopback_socket

KEY = "42" * 32
TABS = {
    "tabs": [
        {
            "tabId": 7,
            "title": "Test tab",
            "url": "https://example.test/",
            "active": True,
        }
    ]
}


@asynccontextmanager
async def serve_http(app: StarletteWithLifespan) -> AsyncGenerator[str]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        host, port = listener.getsockname()
        server = uvicorn.Server(
            uvicorn.Config(app, lifespan="on", ws="none", log_config=None)
        )
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            yield f"http://{host}:{port}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)


async def listed(client: Client) -> set[str]:
    return {tool.name for tool in await client.list_tools()}


async def wait_until_listed(client: Client, name: str) -> None:
    """Tools appear once the server has promoted the paired extension."""
    async with asyncio.timeout(5):
        while name not in await listed(client):
            await asyncio.sleep(0.02)


async def wait_until_unlisted(client: Client) -> None:
    async with asyncio.timeout(5):
        while await client.list_tools():
            await asyncio.sleep(0.02)


async def test_webclaw_without_pairing_key_logs_disabled_and_does_not_listen(
    bridge_port: int, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    caplog.set_level(logging.INFO, logger="mcps")
    server = create_server(create_config())

    # Act / Assert
    async with serve_http(server.mcp.http_app()) as url:
        async with httpx.AsyncClient(base_url=url) as http:
            assert (await http.get("/webclaw/mcp")).status_code == 404
            assert (await http.get("/health")).text == "ok"
        async with Client(f"{url}/mcp", mode="legacy", init_timeout=5) as client:
            assert await client.ping()
            with loopback_socket(bridge_port):
                pass
    assert "WebClaw disabled" in caplog.text


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_webclaw_tools_follow_authenticated_connection(
    bridge_port: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    mode: Literal["auto", "legacy"],
) -> None:
    # Arrange
    caplog.set_level(logging.INFO, logger="mcps")
    monkeypatch.setenv("WEBCLAW_BRIDGE_KEY", KEY)
    server = create_server(create_config())
    forbidden_path = tmp_path / "screenshot.png"
    key = bytes.fromhex(KEY)
    peer_behavior = {
        "responses": {
            "listTabs": TABS,
            "screenshot": {"dataUrl": "data:image/png;base64,cG5n", "tabId": 7},
        },
        "errors": {"navigate": ("TEST_ERROR", "Test navigation failed")},
        "hang": {"waitForNavigation"},
    }

    @server.mcp.tool
    def main_only() -> str:
        return "main server"

    # Act / Assert: the endpoints have distinct identities and tool catalogs.
    async with (
        serve_http(server.mcp.http_app()) as url,
        Client(f"{url}/mcp", mode=mode, init_timeout=5) as main,
        Client(f"{url}/webclaw/mcp", mode=mode, init_timeout=5) as client,
    ):
        assert main.server_info is not None
        assert main.server_info.name == "Development Automation Server"
        assert "Obsidian Vault" in (main.instructions or "")
        assert client.server_info is not None
        assert client.server_info.name == "WebClaw"
        assert "Chrome" in (client.instructions or "")
        assert "Obsidian Vault" not in (client.instructions or "")
        assert "main_only" in await listed(main)
        assert "main_only" not in await listed(client)

        # A listener alone and a wrong key cannot expose tools.
        assert "list_tabs" not in await listed(client)
        async with fake_extension(bridge_port, OTHER_KEY) as peer:
            await asyncio.wait_for(peer.closed.wait(), 5)
        assert "list_tabs" not in await listed(client)
        assert "WebClaw Chrome extension connected" not in caplog.text

        async with fake_extension(bridge_port, key, **peer_behavior) as peer:
            await peer.wait_paired()
            await wait_until_listed(client, "list_tabs")
            tools = {tool.name: tool for tool in await client.list_tools()}
            assert "list_tabs" not in await listed(main)
            assert "drop_files" not in tools
            assert set(tools["screenshot"].input_schema["properties"]) == {"tab_id"}

            tabs = await client.call_tool("list_tabs")
            assert isinstance(tabs.content[0], TextContent)
            assert "Test tab" in tabs.content[0].text
            await client.call_tool(
                "screenshot",
                {"tab_id": 7, "save_path": str(forbidden_path)},
                raise_on_error=False,
            )
            assert not forbidden_path.exists()
            screenshot = await client.call_tool("screenshot", {"tab_id": 7})
            assert screenshot.content == [
                ImageContent(type="image", data="cG5n", mime_type="image/png")
            ]
            error = await client.call_tool(
                "navigate_to",
                {"url": "https://example.test/", "tab_id": 7},
                raise_on_error=False,
            )
            assert error.is_error
            assert isinstance(error.content[0], TextContent)
            assert "Test navigation failed" in error.content[0].text

            pending = asyncio.create_task(
                client.call_tool(
                    "wait_for_navigation",
                    {"tab_id": 7},
                    raise_on_error=False,
                )
            )
            await peer.wait_for_request("waitForNavigation")

        interrupted = await asyncio.wait_for(pending, timeout=3)
        assert interrupted.is_error
        assert any(
            isinstance(item, TextContent) and "disconnected" in item.text
            for item in interrupted.content
        )
        assert "list_tabs" not in await listed(client)
        stale = await client.call_tool("list_tabs", raise_on_error=False)
        assert stale.is_error

        async with fake_extension(bridge_port, key, **peer_behavior) as peer:
            await peer.wait_paired()
            await wait_until_listed(client, "list_tabs")
        await wait_until_unlisted(client)

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
    ]
    assert any("WebClaw configured" in message for message in messages)
    connection_events = [msg for msg in messages if msg.startswith("WebClaw Chrome")]
    assert connection_events == [
        "WebClaw Chrome extension connected",
        "WebClaw Chrome extension disconnected",
        "WebClaw Chrome extension connected",
        "WebClaw Chrome extension disconnected",
    ]
    assert KEY not in caplog.text

    with pytest.raises(OSError):
        _, writer = await asyncio.open_connection("127.0.0.1", bridge_port)
        writer.close()
        await writer.wait_closed()


@pytest.mark.parametrize("transport, main_path", [("http", "/mcp"), ("sse", "/sse")])
async def test_webclaw_listener_conflict_does_not_block_mcp(
    bridge_port: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    transport: Literal["http", "sse"],
    main_path: str,
) -> None:
    # Arrange
    monkeypatch.setenv("WEBCLAW_BRIDGE_KEY", KEY)
    server = create_server(create_config())
    app = server.mcp.http_app(transport=transport)

    # Act / Assert
    with loopback_socket(bridge_port) as listener:
        listener.listen()
        async with (
            serve_http(app) as url,
            Client(f"{url}{main_path}", mode="legacy", init_timeout=5) as main,
            Client(f"{url}/webclaw/mcp", init_timeout=5) as client,
        ):
            assert await main.ping()
            assert not await client.list_tools()
    assert "WebClaw unavailable" in caplog.text
    assert KEY not in caplog.text


def test_webclaw_rejects_conflicting_main_http_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEBCLAW_BRIDGE_KEY", KEY)
    server = create_server(create_config())

    with pytest.raises(ValueError, match="/webclaw/mcp is reserved"):
        server.mcp.http_app(path="/webclaw/mcp")
