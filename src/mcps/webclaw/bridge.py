"""WebSocket listener the paired Chrome extension connects to.

One extension is active at a time. A newer extension that finishes pairing
replaces the older one; a candidate that fails pairing never disturbs the
active connection.
"""

import asyncio
import re
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from pydantic import ValidationError
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.protocol import State

from mcps.webclaw.channel import BridgeChannel, BridgeProtocolError
from mcps.webclaw.protocol import (
    DEFAULT_TIMEOUT,
    OPERATION_TIMEOUTS,
    BridgeMessage,
    BridgeMethod,
    create_request,
)

_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})
_ORIGIN_PREFIXES = ("chrome-extension://", "moz-extension://", "safari-web-extension://")
_PORT_SUFFIX = re.compile(r":\d+$")
_POLICY_VIOLATION = 1008
_CLOSE_REASON = "Bridge authentication or frame verification failed"
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_CLOSE_TIMEOUT = 2.0


class BridgeDisconnectedError(ConnectionError):
    def __init__(self) -> None:
        super().__init__("WebClaw extension disconnected")


class BridgeNotConnectedError(ConnectionError):
    def __init__(self) -> None:
        super().__init__("WebClaw extension is not connected")


class BridgeTimeoutError(TimeoutError):
    def __init__(self, method: str) -> None:
        super().__init__(f"WebClaw request {method} timed out")


def is_allowed_handshake(host: str | None, origin: str | None) -> bool:
    """Accept loopback hosts and extension origins, as the extension requires.

    Both checks mirror the original bridge: the port is stripped from the host
    and the origin is matched by scheme prefix.
    """
    if not host or _PORT_SUFFIX.sub("", host) not in _ALLOWED_HOSTS:
        return False
    return not origin or origin.startswith(_ORIGIN_PREFIXES)


def _check_handshake(connection: ServerConnection, request: Request) -> Response | None:
    headers = request.headers
    if is_allowed_handshake(headers.get("Host"), headers.get("Origin")):
        return None
    return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden\n")


def _parse_reply(value: Any) -> BridgeMessage | None:
    """Return a response or error message, or None for anything the bridge ignores."""
    if not isinstance(value, dict):
        return None
    timestamp = value.get("timestamp")
    if (
        not all(isinstance(value.get(name), str) for name in ("id", "type", "method"))
        or isinstance(timestamp, bool)
        or not isinstance(timestamp, int | float)
    ):
        return None
    try:
        message = BridgeMessage.model_validate(value, strict=True)
    except ValidationError:
        return None
    return message if message.type in ("response", "error") else None


@dataclass(eq=False)
class _Connection:
    socket: ServerConnection
    channel: BridgeChannel
    pending: dict[str, asyncio.Future[BridgeMessage]] = field(default_factory=dict)
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def fail_pending(self) -> None:
        for future in self.pending.values():
            if not future.done():
                future.set_exception(BridgeDisconnectedError())
        self.pending.clear()


class BridgeServer:
    """Accepts one paired extension at a time and correlates its replies."""

    def __init__(
        self,
        key: bytes,
        on_connection_changed: Callable[[bool], None] = lambda _connected: None,
        handshake_timeout: float = 3.0,
    ) -> None:
        self._key = key
        self._on_connection_changed = on_connection_changed
        self._handshake_timeout = handshake_timeout
        self._active: _Connection | None = None

    @property
    def connection_token(self) -> object | None:
        """Identity of the active connection, or None when no extension is paired."""
        return self._active

    @asynccontextmanager
    async def serve(self, host: str, port: int) -> AsyncGenerator[None]:
        """Listen until the context exits; raises OSError when the bind fails."""
        async with serve(
            self._handle,
            host,
            port,
            process_request=_check_handshake,
            max_size=_MAX_MESSAGE_BYTES,
            ping_interval=None,
            close_timeout=_CLOSE_TIMEOUT,
        ):
            yield

    async def request(
        self,
        method: BridgeMethod,
        payload: dict[str, Any],
        timeout: float | None = None,
        token: object | None = None,
    ) -> BridgeMessage:
        """Send a request over the active connection (or the one ``token`` names)."""
        connection = self._active
        if (
            connection is None
            or (token is not None and token is not connection)
            or connection.socket.state is not State.OPEN
        ):
            raise BridgeNotConnectedError
        request = create_request(method, payload)
        reply = asyncio.get_running_loop().create_future()
        connection.pending[request.id] = reply
        limit = OPERATION_TIMEOUTS.get(method, DEFAULT_TIMEOUT)
        try:
            async with asyncio.timeout(limit if timeout is None else timeout):
                async with connection.send_lock:
                    frame = connection.channel.seal(request.model_dump(mode="json"))
                    await connection.socket.send(frame)
                return await reply
        except TimeoutError as error:
            raise BridgeTimeoutError(method) from error
        except ConnectionClosed as error:
            raise BridgeDisconnectedError from error
        finally:
            connection.pending.pop(request.id, None)

    async def _handle(self, socket: ServerConnection) -> None:
        connection = _Connection(socket, BridgeChannel("server", self._key))
        try:
            await self._pair(connection)
            await self._promote(connection)
            await self._read_replies(connection)
        except (BridgeProtocolError, TimeoutError):
            await socket.close(_POLICY_VIOLATION, _CLOSE_REASON)
        except ConnectionClosed:
            pass
        finally:
            connection.fail_pending()
            if self._active is connection:
                self._active = None
                self._on_connection_changed(False)

    async def _pair(self, connection: _Connection) -> None:
        async with asyncio.timeout(self._handshake_timeout):
            while not connection.channel.ready:
                frame = await connection.socket.recv()
                if not isinstance(frame, bytes):
                    raise BridgeProtocolError("Pairing frames are binary")
                event = connection.channel.receive(frame)
                if event.reply is not None:
                    await connection.socket.send(event.reply)

    async def _promote(self, connection: _Connection) -> None:
        """Make a fully paired connection the active one, replacing any earlier one."""
        if connection.socket.state is not State.OPEN:
            raise ConnectionClosed(None, None)
        previous, self._active = self._active, connection
        if previous is not None:
            previous.fail_pending()
        self._on_connection_changed(True)
        if previous is not None:
            await previous.socket.close()

    async def _read_replies(self, connection: _Connection) -> None:
        async for frame in connection.socket:
            if not isinstance(frame, bytes):
                raise BridgeProtocolError("Bridge frames are binary")
            reply = _parse_reply(connection.channel.receive(frame).message)
            if reply is None:
                continue
            pending = connection.pending.get(reply.id)
            if pending is not None and not pending.done():
                pending.set_result(reply)
