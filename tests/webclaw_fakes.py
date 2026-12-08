"""Test doubles for the WebClaw bridge: a fake Chrome extension and helpers."""

import asyncio
import os
import socket
import time
from collections.abc import AsyncGenerator, Callable, Collection, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from mcps.webclaw.bridge import BridgeDisconnectedError
from mcps.webclaw.channel import BridgeChannel, BridgeProtocolError
from mcps.webclaw.protocol import BridgeMessage

KEY = bytes.fromhex("42" * 32)
OTHER_KEY = bytes.fromhex("24" * 32)
EXTENSION_ORIGIN = "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def loopback_socket(port: int) -> socket.socket:
    """Loopback socket bound to ``port``; like asyncio listeners, it tolerates
    ports in TIME_WAIT left by earlier tests but not a live listener."""
    probe = socket.socket()
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", port))
    except OSError:
        probe.close()
        raise
    return probe


class ConnectionLog:
    """Records ``on_connection_changed`` calls and lets tests wait for them."""

    def __init__(self) -> None:
        self.values: list[bool] = []
        self._changed = asyncio.Event()

    def __call__(self, connected: bool) -> None:
        self.values.append(connected)
        self._changed.set()

    async def wait_for_count(self, count: int, timeout: float = 5.0) -> None:
        async with asyncio.timeout(timeout):
            while len(self.values) < count:
                self._changed.clear()
                await self._changed.wait()


class FakeExtension:
    """Plays the Chrome extension: pairs, records requests and answers them."""

    def __init__(
        self,
        socket: ClientConnection,
        channel: BridgeChannel,
        responses: Mapping[str, Any],
        errors: Mapping[str, tuple[str, str]],
        hang: Collection[str],
    ) -> None:
        self.paired = asyncio.Event()
        self.closed = asyncio.Event()
        self.requests: list[BridgeMessage] = []
        self._socket = socket
        self._channel = channel
        self._responses = responses
        self._errors = errors
        self._hang = hang
        self._task = asyncio.create_task(self._run())

    async def wait_paired(self, timeout: float = 5.0) -> None:
        await asyncio.wait_for(self.paired.wait(), timeout)

    async def wait_for_request(
        self, method: str, timeout: float = 5.0
    ) -> BridgeMessage:
        async with asyncio.timeout(timeout):
            while True:
                for request in self.requests:
                    if request.method == method:
                        return request
                await asyncio.sleep(0.01)

    async def send(self, message: Any) -> None:
        await self._socket.send(self._channel.seal(message))

    async def close(self) -> None:
        await self._socket.close()
        await self._task

    async def _run(self) -> None:
        try:
            opening = self._channel.opening_frame()
            assert opening is not None
            await self._socket.send(opening)
            async for frame in self._socket:
                if not isinstance(frame, bytes):
                    continue
                event = self._channel.receive(frame)
                if event.reply is not None:
                    await self._socket.send(event.reply)
                if event.ready:
                    self.paired.set()
                if event.message is not None:
                    await self._answer(BridgeMessage.model_validate(event.message))
        except BridgeProtocolError:
            await self._socket.close()
        except ConnectionClosed:
            pass
        finally:
            self.closed.set()

    async def _answer(self, request: BridgeMessage) -> None:
        self.requests.append(request)
        if request.method in self._hang:
            return
        reply: dict[str, Any] = {
            "id": request.id,
            "method": request.method,
            "timestamp": time.time() * 1000,
        }
        if request.method in self._errors:
            code, message = self._errors[request.method]
            reply |= {"type": "error", "payload": {"code": code, "message": message}}
        else:
            reply |= {
                "type": "response",
                "payload": self._responses.get(request.method, {}),
            }
        await self.send(reply)


@asynccontextmanager
async def fake_extension(
    port: int,
    key: bytes = KEY,
    *,
    origin: str | None = EXTENSION_ORIGIN,
    responses: Mapping[str, Any] | None = None,
    errors: Mapping[str, tuple[str, str]] | None = None,
    hang: Collection[str] = frozenset(),
    random_bytes: Callable[[int], bytes] = os.urandom,
) -> AsyncGenerator[FakeExtension]:
    async with connect(
        f"ws://127.0.0.1:{port}", origin=origin, open_timeout=5  # type: ignore[arg-type]
    ) as socket:
        channel = BridgeChannel("extension", key, random_bytes)
        peer = FakeExtension(socket, channel, responses or {}, errors or {}, hang)
        try:
            yield peer
        finally:
            await peer.close()


def ok(method: str, payload: Any = None) -> BridgeMessage:
    """A successful extension reply."""
    return BridgeMessage(
        id="reply", type="response", method=method, payload=payload or {}, timestamp=1
    )


def err(method: str, code: str, message: str) -> BridgeMessage:
    """An extension error reply."""
    return BridgeMessage(
        id="reply",
        type="error",
        method=method,
        payload={"code": code, "message": message},
        timestamp=1,
    )


@dataclass(frozen=True)
class BridgeCall:
    method: str
    payload: dict[str, Any]
    timeout: float | None
    token: object | None


class FakeBridge:
    """Scripted ``BridgeClient``: replies per method, in order when given a list."""

    def __init__(self) -> None:
        self.connection_token: object | None = object()
        self.calls: list[BridgeCall] = []
        self.replies: dict[str, BridgeMessage | list[BridgeMessage]] = {}
        self.delay = 0.0
        self.disconnect_on: set[str] = set()
        self.on_request: Callable[[str], None] = lambda _method: None

    async def request(
        self,
        method: str,
        payload: dict[str, Any],
        timeout: float | None = None,
        token: object | None = None,
    ) -> BridgeMessage:
        self.calls.append(BridgeCall(method, dict(payload), timeout, token))
        await asyncio.sleep(self.delay)  # a real bridge waits for the extension
        self.on_request(method)
        if method in self.disconnect_on:
            raise BridgeDisconnectedError
        reply = self.replies.get(method, ok(method))
        if isinstance(reply, list):
            assert reply, f"no scripted reply left for {method}"
            return reply.pop(0)
        return reply


async def upgrade_status(port: int, *, host: str, origin: str | None) -> int:
    """HTTP status of a raw WebSocket upgrade request with the given headers."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    lines = [
        "GET / HTTP/1.1",
        f"Host: {host}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
        "Sec-WebSocket-Version: 13",
    ]
    if origin is not None:
        lines.append(f"Origin: {origin}")
    try:
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
        status_line = await asyncio.wait_for(reader.readline(), 5)
    finally:
        writer.close()
        await writer.wait_closed()
    return int(status_line.split()[1])
