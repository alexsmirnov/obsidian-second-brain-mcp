"""FastMCP provider that serves the WebClaw tools while an extension is paired."""

import logging
import os
from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager

from fastmcp.server.providers import Provider
from fastmcp.tools import Tool
from fastmcp.utilities.versions import VersionSpec

from mcps.config import WebClawSettings
from mcps.webclaw.bridge import BridgeServer
from mcps.webclaw.channel import parse_bridge_key
from mcps.webclaw.tools import WebClawTools

logger = logging.getLogger(__name__)


class WebClawProvider(Provider):
    """Listens for the Chrome extension for the lifetime of the MCP server.

    Browser tools are listed only while a paired extension is connected, so a
    client that refreshes its tool list sees them appear and disappear.
    """

    def __init__(self, settings: WebClawSettings) -> None:
        super().__init__()
        key = settings.bridge_key
        assert key is not None
        self._port = settings.port
        self._bridge = BridgeServer(
            parse_bridge_key(key.get_secret_value()),
            on_connection_changed=self._on_connection_changed,
        )
        self._webclaw = WebClawTools(self._bridge)

    @asynccontextmanager
    async def lifespan(self) -> AsyncGenerator[None]:
        host = "0.0.0.0" if os.environ.get("CONTAINER") == "true" else "127.0.0.1"
        async with AsyncExitStack() as stack:
            try:
                await stack.enter_async_context(self._bridge.serve(host, self._port))
            except OSError as error:
                logger.warning("WebClaw unavailable: %s", error)
            yield

    async def _list_tools(self) -> Sequence[Tool]:
        return self._webclaw.tools if self._bridge.connection_token else []

    async def _get_tool(
        self, name: str, version: VersionSpec | None = None
    ) -> Tool | None:
        tools = await self._list_tools()
        return next((tool for tool in tools if tool.name == name), None)

    def _on_connection_changed(self, connected: bool) -> None:
        state = "connected" if connected else "disconnected"
        logger.info(f"WebClaw Chrome extension {state}")
        self._webclaw.reset_session()
