import asyncio
import logging
import shutil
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

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src/mcps/_vendor/webclaw"
KEY = "42" * 32


@pytest.fixture
def bridge_port(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.delenv("CONTAINER", raising=False)
    for port in range(18109, 18079, -1):
        with socket.socket() as listener:
            try:
                listener.bind(("127.0.0.1", port))
            except OSError:
                continue
        monkeypatch.setenv("WEBCLAW_PORT", str(port))
        return port
    pytest.fail("No free loopback port in the WebClaw range")


@pytest.fixture
def built_bridge() -> None:
    if (
        not shutil.which("node")
        or not (VENDOR / "packages/mcp-server/dist/cli.js").is_file()
    ):
        pytest.skip("Build the vendored WebClaw bridge to run this integration test")


@asynccontextmanager
async def extension(port: int, key: str) -> AsyncGenerator[asyncio.StreamReader]:
    node = shutil.which("node")
    assert node is not None
    process = await asyncio.create_subprocess_exec(
        node,
        str(ROOT / "tests/fixtures/webclaw-extension.mjs"),
        str(VENDOR),
        str(port),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env={"WEBCLAW_BRIDGE_KEY": key},
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        async with asyncio.timeout(8):
            yield process.stdout
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 3)
        except TimeoutError:
            process.kill()
            await process.wait()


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
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", bridge_port))
    assert "WebClaw disabled" in caplog.text


@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.usefixtures("built_bridge")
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
        assert "main_only" in {tool.name for tool in await main.list_tools()}
        assert "main_only" not in {tool.name for tool in await client.list_tools()}

        # A listener alone and a wrong key cannot expose tools.
        assert "list_tabs" not in {tool.name for tool in await client.list_tools()}
        async with extension(bridge_port, "24" * 32) as peer:
            assert await peer.readline() == b"closed\n"
        assert "list_tabs" not in {tool.name for tool in await client.list_tools()}
        assert "WebClaw Chrome extension connected" not in caplog.text

        async with extension(bridge_port, KEY) as peer:
            assert await peer.readline() == b"paired\n"
            tools = {tool.name: tool for tool in await client.list_tools()}
            assert "list_tabs" in tools
            assert "list_tabs" not in {tool.name for tool in await main.list_tools()}
            assert "drop_files" not in tools
            assert "savePath" not in tools["screenshot"].input_schema["properties"]

            tabs = await client.call_tool("list_tabs")
            assert isinstance(tabs.content[0], TextContent)
            assert "Test tab" in tabs.content[0].text
            await client.call_tool(
                "screenshot",
                {"tabId": 7, "savePath": str(forbidden_path)},
                raise_on_error=False,
            )
            assert not forbidden_path.exists()
            screenshot = await client.call_tool("screenshot", {"tabId": 7})
            assert screenshot.content == [
                ImageContent(type="image", data="cG5n", mimeType="image/png")
            ]
            error = await client.call_tool(
                "navigate_to",
                {"url": "https://example.test/", "tabId": 7},
                raise_on_error=False,
            )
            assert error.is_error
            assert isinstance(error.content[0], TextContent)
            assert "Test navigation failed" in error.content[0].text

            pending = asyncio.create_task(
                client.call_tool(
                    "wait_for_navigation",
                    {"tabId": 7},
                    raise_on_error=False,
                )
            )
            assert await peer.readline() == b"waiting\n"

        interrupted = await asyncio.wait_for(pending, timeout=3)
        assert interrupted.is_error
        assert any(
            isinstance(item, TextContent) and "disconnected" in item.text
            for item in interrupted.content
        )
        assert "list_tabs" not in {tool.name for tool in await client.list_tools()}
        stale = await client.call_tool("list_tabs", raise_on_error=False)
        assert stale.is_error

        async with extension(bridge_port, KEY) as peer:
            assert await peer.readline() == b"paired\n"
            assert "list_tabs" in {tool.name for tool in await client.list_tools()}
        assert not await client.list_tools()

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


@pytest.mark.usefixtures("built_bridge")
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
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", bridge_port))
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
