import logging
import os
from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.server.providers import Provider
from fastmcp.server.providers.proxy import ProxyProvider
from fastmcp.tools import Tool
from fastmcp.utilities.versions import VersionSpec
from mcp_types import LoggingMessageNotificationParams

from mcps.config import WebClawSettings

logger = logging.getLogger(__name__)
_ENTRYPOINT = (
    Path(__file__).resolve().parents[1]
    / "_vendor/webclaw/packages/mcp-server/dist/cli.js"
)


async def _log_connection_state(message: LoggingMessageNotificationParams) -> None:
    if message.logger == "webclaw.connection" and message.data in (
        "connected",
        "disconnected",
    ):
        logger.info(f"WebClaw Chrome extension {message.data}")


class WebClawProvider(Provider):
    """Share one optional stdio bridge for the lifetime of the MCP server."""

    def __init__(self, settings: WebClawSettings) -> None:
        super().__init__()
        self._settings = settings
        self._proxy: ProxyProvider | None = None

    @asynccontextmanager
    async def lifespan(self) -> AsyncGenerator[None]:
        key = self._settings.bridge_key
        assert key is not None
        host = "0.0.0.0" if os.environ.get("CONTAINER") == "true" else "127.0.0.1"
        async with AsyncExitStack() as stack:
            try:
                if not _ENTRYPOINT.is_file():
                    raise FileNotFoundError("vendored bridge has not been built")
                transport = StdioTransport(
                    command="node",
                    args=[str(_ENTRYPOINT), host],
                    env={
                        "WEBCLAW_BRIDGE_KEY": key.get_secret_value(),
                        "WEBCLAW_PORT": str(self._settings.port),
                    },
                    keep_alive=False,
                )
                client = await stack.enter_async_context(
                    Client(
                        transport,
                        mode="legacy",
                        init_timeout=5,
                        log_handler=_log_connection_state,
                    )
                )
            except Exception as error:
                logger.warning("WebClaw unavailable: %s", error)
            else:
                # A listing from before disconnect must not resolve a stale call.
                self._proxy = ProxyProvider(lambda: client, cache_ttl=0)
            try:
                yield
            finally:
                self._proxy = None

    async def _list_tools(self) -> Sequence[Tool]:
        return await self._proxy.list_tools() if self._proxy else []

    async def _get_tool(
        self, name: str, version: VersionSpec | None = None
    ) -> Tool | None:
        return await self._proxy.get_tool(name, version) if self._proxy else None
