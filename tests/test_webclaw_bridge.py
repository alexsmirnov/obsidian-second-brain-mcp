import asyncio
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from dataclasses import dataclass

import pytest
from websockets.asyncio.client import connect

from mcps.webclaw.bridge import (
    BridgeDisconnectedError,
    BridgeNotConnectedError,
    BridgeServer,
    BridgeTimeoutError,
    is_allowed_handshake,
)
from tests.webclaw_fakes import (
    KEY,
    OTHER_KEY,
    ConnectionLog,
    fake_extension,
    loopback_socket,
    upgrade_status,
)


@dataclass
class Bridge:
    server: BridgeServer
    log: ConnectionLog
    port: int


@pytest.fixture
async def bridge(bridge_port: int) -> AsyncGenerator[Bridge]:
    log = ConnectionLog()
    server = BridgeServer(KEY, on_connection_changed=log)
    async with server.serve("127.0.0.1", bridge_port):
        yield Bridge(server, log, bridge_port)


async def test_paired_extension_answers_request(bridge: Bridge) -> None:
    # Arrange
    responses = {"listTabs": {"tabs": []}}

    # Act
    async with fake_extension(bridge.port, responses=responses) as peer:
        await bridge.log.wait_for_count(1)
        reply = await bridge.server.request("listTabs", {})
    await bridge.log.wait_for_count(2)

    # Assert
    assert reply.type == "response"
    assert reply.payload == {"tabs": []}
    assert bridge.log.values == [True, False]
    assert [request.method for request in peer.requests] == ["listTabs"]


@pytest.mark.parametrize(
    "host, origin",
    [("127.0.0.1", "https://evil.test"), ("example.test", None)],
)
async def test_rejects_bad_origin_or_host(
    bridge: Bridge, host: str, origin: str | None
) -> None:
    status = await upgrade_status(bridge.port, host=host, origin=origin)

    assert status == 403
    assert bridge.server.connection_token is None


async def test_missing_origin_is_allowed(bridge: Bridge) -> None:
    async with fake_extension(bridge.port, origin=None):
        await bridge.log.wait_for_count(1)

        assert bridge.server.connection_token is not None


@pytest.mark.parametrize(
    "host, origin, allowed",
    [
        ("127.0.0.1:18080", None, True),
        ("localhost:1", "chrome-extension://abc", True),
        ("[::1]:18080", "moz-extension://abc", True),
        ("[::1]", "safari-web-extension://abc", True),
        ("127.0.0.1.evil:1", None, False),
        ("example.test", None, False),
        ("", None, False),
        (None, None, False),
        ("127.0.0.1", "https://x", False),
        ("127.0.0.1", "chrome-extension:abc", False),
    ],
)
def test_handshake_host_and_origin_rules(
    host: str | None, origin: str | None, allowed: bool
) -> None:
    assert is_allowed_handshake(host, origin) is allowed


async def test_wrong_key_closes_socket_without_connecting(bridge: Bridge) -> None:
    async with fake_extension(bridge.port, OTHER_KEY) as peer:
        await asyncio.wait_for(peer.closed.wait(), 5)

        assert not peer.paired.is_set()
    assert bridge.log.values == []
    assert bridge.server.connection_token is None


async def test_silent_client_is_closed_after_handshake_timeout(
    bridge_port: int,
) -> None:
    server = BridgeServer(KEY, handshake_timeout=0.2)
    async with server.serve("127.0.0.1", bridge_port):
        async with connect(f"ws://127.0.0.1:{bridge_port}") as silent:
            await asyncio.wait_for(silent.wait_closed(), 1)

            assert silent.close_code == 1008


async def test_disconnect_fails_pending_request(bridge: Bridge) -> None:
    async with fake_extension(bridge.port, hang={"waitForNavigation"}) as peer:
        await bridge.log.wait_for_count(1)
        pending = asyncio.create_task(bridge.server.request("waitForNavigation", {}))
        await peer.wait_for_request("waitForNavigation")

    with pytest.raises(BridgeDisconnectedError, match="extension disconnected"):
        await asyncio.wait_for(pending, 3)
    await bridge.log.wait_for_count(2)
    assert bridge.log.values == [True, False]
    assert bridge.server.connection_token is None


async def test_request_without_connection_raises(bridge: Bridge) -> None:
    with pytest.raises(BridgeNotConnectedError, match="not connected"):
        await bridge.server.request("listTabs", {})


async def test_request_times_out(bridge: Bridge) -> None:
    async with fake_extension(bridge.port, hang={"listTabs"}):
        await bridge.log.wait_for_count(1)

        with pytest.raises(BridgeTimeoutError, match="listTabs timed out"):
            await bridge.server.request("listTabs", {}, timeout=0.1)


async def test_stale_token_is_rejected(bridge: Bridge) -> None:
    async with fake_extension(bridge.port) as first:
        await bridge.log.wait_for_count(1)
        token = bridge.server.connection_token
        async with fake_extension(bridge.port):
            await bridge.log.wait_for_count(2)
            await asyncio.wait_for(first.closed.wait(), 3)

            with pytest.raises(BridgeNotConnectedError):
                await bridge.server.request("listTabs", {}, token=token)
    assert bridge.log.values[:2] == [True, True]


async def test_newer_connection_fails_older_pending(bridge: Bridge) -> None:
    async with fake_extension(bridge.port, hang={"listTabs"}) as first:
        await bridge.log.wait_for_count(1)
        pending = asyncio.create_task(bridge.server.request("listTabs", {}))
        await first.wait_for_request("listTabs")

        async with fake_extension(bridge.port):
            await bridge.log.wait_for_count(2)

            with pytest.raises(BridgeDisconnectedError):
                await asyncio.wait_for(pending, 3)


async def test_failed_candidate_keeps_active_connection(bridge: Bridge) -> None:
    async with fake_extension(bridge.port) as active:
        await bridge.log.wait_for_count(1)
        async with fake_extension(bridge.port, OTHER_KEY) as candidate:
            await asyncio.wait_for(candidate.closed.wait(), 5)

            reply = await bridge.server.request("listTabs", {})

        assert not active.closed.is_set()
        assert reply.type == "response"
        assert bridge.log.values == [True]
        assert [request.method for request in active.requests] == ["listTabs"]


async def test_ignores_unknown_and_non_reply_messages(bridge: Bridge) -> None:
    async with fake_extension(bridge.port, hang={"listTabs"}) as peer:
        await bridge.log.wait_for_count(1)
        pending = asyncio.create_task(bridge.server.request("listTabs", {}))
        request = await peer.wait_for_request("listTabs")
        envelope = {"method": "listTabs", "payload": {}, "timestamp": 1}

        await peer.send({"id": "nope", "type": "response", **envelope})
        await peer.send({"id": request.id, "type": "ack", **envelope})
        await peer.send([1])
        await asyncio.sleep(0.1)

        assert not pending.done()
        assert not peer.closed.is_set()
        await peer.send(
            {"id": request.id, "type": "response", **envelope | {"payload": {"ok": 1}}}
        )
        reply = await asyncio.wait_for(pending, 3)
        assert reply.payload == {"ok": 1}


async def test_cancelled_request_is_removed_from_pending(bridge: Bridge) -> None:
    async with fake_extension(bridge.port, hang={"listTabs"}) as peer:
        await bridge.log.wait_for_count(1)
        pending = asyncio.create_task(bridge.server.request("listTabs", {}))
        request = await peer.wait_for_request("listTabs")

        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await peer.send(
            {
                "id": request.id,
                "type": "response",
                "method": "listTabs",
                "payload": {},
                "timestamp": 1,
            }
        )
        reply = await bridge.server.request("ping", {})

        assert reply.type == "response"
        assert not peer.closed.is_set()


async def test_concurrent_requests_are_all_answered(bridge: Bridge) -> None:
    async with fake_extension(bridge.port) as peer:
        await bridge.log.wait_for_count(1)

        replies = await asyncio.gather(
            *(bridge.server.request("listTabs", {}) for _ in range(20))
        )

        assert [reply.type for reply in replies] == ["response"] * 20
        assert len(peer.requests) == 20
        assert not peer.closed.is_set()


async def test_port_released_after_serve(bridge_port: int) -> None:
    server = BridgeServer(KEY)

    async with server.serve("127.0.0.1", bridge_port):
        pass

    with loopback_socket(bridge_port):
        pass


async def test_serve_raises_when_port_is_in_use(bridge_port: int) -> None:
    server = BridgeServer(KEY)
    with loopback_socket(bridge_port) as listener:
        listener.listen()

        with pytest.raises(OSError):
            async with server.serve("127.0.0.1", bridge_port):
                pass


async def test_shutdown_closes_pending_and_handshaking_sockets(
    bridge_port: int,
) -> None:
    # Arrange
    log = ConnectionLog()
    server = BridgeServer(KEY, on_connection_changed=log)
    serving = AsyncExitStack()
    await serving.enter_async_context(server.serve("127.0.0.1", bridge_port))

    # Act
    async with AsyncExitStack() as clients:
        peer = await clients.enter_async_context(
            fake_extension(bridge_port, hang={"listTabs"})
        )
        silent = await clients.enter_async_context(
            connect(f"ws://127.0.0.1:{bridge_port}")
        )
        await log.wait_for_count(1)
        pending = asyncio.create_task(server.request("listTabs", {}))
        await peer.wait_for_request("listTabs")
        await serving.aclose()

        # Assert
        with pytest.raises(BridgeDisconnectedError):
            await asyncio.wait_for(pending, 3)
        await asyncio.wait_for(peer.closed.wait(), 3)
        await asyncio.wait_for(silent.wait_closed(), 3)
    with pytest.raises(OSError):
        _, writer = await asyncio.open_connection("127.0.0.1", bridge_port)
        writer.close()
        await writer.wait_closed()
